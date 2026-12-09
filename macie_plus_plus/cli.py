"""
cli.py
======
Command line for the engine.

    macie-pp scan <path> [--mode high_precision|high_recall] [--out DIR] [--redact] [--types A,B]
    macie-pp identifiers                     list built-in and learned identifiers
    macie-pp learn --preset TAN              learn a new identifier incrementally
    macie-pp learn --file spec.json          (key, label, examples[], keywords[], regex?, checksum?)
    macie-pp model                           show model versions
    macie-pp model --activate v0002          roll back / forward

State (learned identifiers + model versions) lives in --data-dir
(env MACIE_DATA_DIR, default ./macie_pp_data).
"""

from __future__ import annotations
import argparse
import csv
import json
import os
import sys

from .coverage import classify_object, evaluate_coverage
from .detector import MaciePlusPlusDetector
from .extractors import ExtractionError, extract_documents, is_supported
from .redact import redact_html, redact_text
from .runtime import init_runtime


def iter_files(path: str):
    if os.path.isfile(path):
        yield path
        return
    for root, _dirs, files in os.walk(path):
        for fname in sorted(files):
            yield os.path.join(root, fname)


def scan_path(path, mode, do_redact, out_dir, types=None):
    os.makedirs(out_dir, exist_ok=True)
    detector = MaciePlusPlusDetector(mode=mode, enabled_types=types)
    coverage = evaluate_coverage(path) if os.path.isdir(path) else None
    all_findings, per_file = [], []
    for fp in iter_files(path):
        status, reason = classify_object(fp, os.path.getsize(fp))
        if status != "SCANNABLE":
            per_file.append({"file": fp, "status": "skipped", "reason": reason, "findings": 0})
            continue
        try:
            with open(fp, "rb") as fh:
                docs = extract_documents(fp, fh.read())
        except (ExtractionError, OSError) as e:
            per_file.append({"file": fp, "status": "skipped", "reason": str(e), "findings": 0})
            continue
        n = 0
        for name, text in docs:
            findings = detector.scan(text)
            n += len(findings)
            for f in findings:
                rec = f.to_dict()
                rec["file"] = name
                all_findings.append(rec)
            if do_redact and findings:
                base = os.path.join(out_dir, "redacted_" + os.path.basename(name).replace("!", "_"))
                with open(base + ".txt", "w", encoding="utf-8") as fh:
                    fh.write(redact_text(text, findings))
                with open(base + ".html", "w", encoding="utf-8") as fh:
                    fh.write(redact_html(text, findings, title=name))
        per_file.append({"file": fp, "status": "scanned", "findings": n})
    with open(os.path.join(out_dir, "findings_report.json"), "w", encoding="utf-8") as fh:
        json.dump({"mode": mode, "total_findings": len(all_findings),
                   "coverage": ({"total_objects": coverage.total, "scannable": coverage.scannable,
                                 "coverage_pct": coverage.coverage_pct,
                                 "skip_reason_breakdown": coverage.skip_reason_breakdown()} if coverage else None),
                   "per_file_summary": per_file, "findings": all_findings}, fh, indent=2, ensure_ascii=False)
    with open(os.path.join(out_dir, "findings_report.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "type", "label", "value_masked", "confidence", "checksum_valid", "context_matches", "reason"])
        for r in all_findings:
            w.writerow([r["file"], r["type"], r["label"], r["value_masked"], r["confidence"],
                        r["checksum_valid"], "; ".join(r["context_matches"]), r["reason"]])
    c = lambda t: sum(1 for r in all_findings if r["confidence"] == t)
    print(f"Scanned {sum(1 for p in per_file if p['status'] == 'scanned')} file(s).")
    if coverage:
        print(coverage.summary())
    print(f"Total findings: {len(all_findings)} (HIGH={c('HIGH')}, MEDIUM={c('MEDIUM')}, LOW={c('LOW')})")
    if all_findings:
        print("Findings by identifier:")
        by = {}
        for r in all_findings:
            d = by.setdefault(r["type"], {"HIGH": 0, "MEDIUM": 0, "LOW": 0})
            d[r["confidence"]] += 1
        for t, d in sorted(by.items(), key=lambda kv: -sum(kv[1].values())):
            print(f"  {t:<18}{sum(d.values()):>5}   (HIGH={d['HIGH']}, MEDIUM={d['MEDIUM']}, LOW={d['LOW']})")
    print(f"Reports written to {out_dir}/findings_report.json|csv")


def _evaluate(rt, a) -> int:
    from .ml import evalkit
    if a.key not in rt.registry.keys():
        print(f"unknown or inactive identifier {a.key}; see `macie-pp identifiers`"); return 2
    with open(a.values, encoding="utf-8") as fh:
        values = [ln.strip().split(",")[0].strip().strip('"') for ln in fh if ln.strip()]
    spec = rt.registry.get(a.key)
    det = MaciePlusPlusDetector(mode="high_precision", use_gliner=False if a.no_gliner else None)
    if a.file:
        with open(a.file, "rb") as fh:
            docs = extract_documents(a.file, fh.read())
        text = "\n".join(t for _, t in docs)
        d = evalkit.diagnose_in_text(det, a.key, text, values)
        print(f"{a.key}: found {d['found']}/{d['total']} = {d['recall']:.1%} in {a.file}")
        print("per layout (A=letter, 9=digit):")
        for lay, v in d["by_layout"].items():
            print(f"  {lay:<28}{v['found']:>5}/{v['total']:<5} {v['recall']:.1%}")
        for v, why in d["missed_examples"][:15]:
            print(f"  MISSED {v[:30]:<32}{why}")
        return 0
    r = evalkit.evaluate_identifier(det, a.key, values, label=spec.label, keywords=spec.keywords)
    print(json.dumps(r, indent=2))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(prog="macie-pp", description="Macie++ Indian PII scanner")
    p.add_argument("--data-dir", default=None)
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("scan"); s.add_argument("path")
    s.add_argument("--mode", choices=["high_precision", "high_recall"], default="high_precision")
    s.add_argument("--out", default="./macie_pp_report"); s.add_argument("--redact", action="store_true")
    s.add_argument("--types", default=None, help="comma separated identifier keys")
    sub.add_parser("identifiers")
    l = sub.add_parser("learn"); l.add_argument("--preset"); l.add_argument("--file")
    l.add_argument("--force", action="store_true", help="promote even if old identifiers degrade")
    m = sub.add_parser("model"); m.add_argument("--activate")
    e = sub.add_parser("evaluate", help="measure true recall of an identifier on YOUR labelled values")
    e.add_argument("--key", required=True, help="identifier key, e.g. POLICY_NO")
    e.add_argument("--values", required=True, help="text file: one ground-truth value per line (synthetic/anonymised)")
    e.add_argument("--file", default=None, help="a real file containing those values -> per-layout recall + why each miss happened")
    e.add_argument("--no-gliner", action="store_true")
    g = sub.add_parser("gliner", help="show whether the GLiNER backend is available; --text probes its raw output")
    g.add_argument("--text", default=None, help="probe: print what GLiNER returns for this text")
    g.add_argument("--labels", default="policy number,phone number,order number", help="comma-separated label texts for --text")
    a = p.parse_args(argv)
    rt = init_runtime(a.data_dir)

    if a.command == "scan":
        scan_path(a.path, a.mode, a.redact, a.out, a.types.split(",") if a.types else None)
    elif a.command == "identifiers":
        for k, sp in rt.registry.all_specs().items():
            print(f"{k:18} {'built-in' if sp.builtin else 'learned ':8} {'active' if sp.active else 'off   '} {sp.label}")
    elif a.command == "learn":
        from .ml import presets
        if a.preset:
            spec = presets.get_preset(a.preset)
        elif a.file:
            with open(a.file, encoding="utf-8") as fh:
                spec = json.load(fh)
        else:
            print("choose --preset", presets.preset_keys(), "or --file spec.json"); return 2
        rep = rt.learn(spec, force=a.force)
        print(json.dumps({k: v for k, v in rep.items() if k not in ("per_class_before", "per_class_after")},
                         indent=2, default=str))
    elif a.command == "gliner":
        from .gliner_backend import get_shared_extractor
        ex = get_shared_extractor()
        print(json.dumps(ex.status(), indent=2))
        if a.text and ex.available:
            labels = [x.strip() for x in a.labels.split(",") if x.strip()]
            for e in ex._model.predict_entities(a.text, labels, threshold=0.05):
                print(f"  {e['label']:<18}{e['score']:.2f}  {e['text']!r}")
    elif a.command == "evaluate":
        return _evaluate(rt, a)
    elif a.command == "model":
        if a.activate:
            rt.activate_version(a.activate)
        for mt in rt.store.all_meta():
            cur = "*" if mt["version"] == rt.store.current_version() else " "
            print(f"{cur} {mt['version']}  {mt.get('created_at','')}  classes={len(mt['classes'])-1:2}  {mt.get('note','')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
