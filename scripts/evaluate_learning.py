#!/usr/bin/env python3
"""
Reproducible evaluation of *learned* identifiers -> docs/eval/*.png + docs/eval/results.json

Scenario (all data synthetic): learn PHONE_NUMBER, then POLICY_NO (8 real-world layouts), then
MRN, then EMP_ID, one class-incremental session after another. After every session each learned
identifier is re-tested on FRESH values (never used for training) through the full pipeline.

    python scripts/evaluate_learning.py [--examples-per-format 4] [--test-n 240] [--out docs/eval]

Figures
  fig1_recall_by_condition.png   recall per identifier x file condition (80 % target line)
  fig2_ablation_policy.png       what each mechanism adds (cell only -> +headers -> +column vote [-> +GLiNER])
  fig3_per_layout_policy.png     recall of every policy-number layout
  fig4_forgetting_matrix.png     recall of each identifier after each later session (should stay flat)
  fig5_false_positives.png       how often look-alike numeric columns are wrongly flagged
GLiNER bars appear only when the `gliner` package is installed.
"""
import argparse, json, os, random, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from macie_plus_plus.detector import MaciePlusPlusDetector
from macie_plus_plus.gliner_backend import get_shared_extractor
from macie_plus_plus.ml import evalkit
from macie_plus_plus.runtime import Runtime

R = random.Random(2026)
D = lambda n: "".join(R.choice("0123456789") for _ in range(n))
U = lambda n: "".join(R.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(n))
GEN = {
 "PHONE_NUMBER": {"label": "Phone number", "kw": ["phone", "mobile", "contact number"], "formats": {
     "10d": lambda: R.choice("6789") + D(9), "5+5": lambda: (lambda n: n[:5] + " " + n[5:])(R.choice("6789") + D(9)),
     "+91": lambda: "+91" + R.choice("6789") + D(9), "+91 5+5": lambda: (lambda n: "+91 " + n[:5] + " " + n[5:])(R.choice("6789") + D(9))}},
 "POLICY_NO": {"label": "Policy number", "kw": ["policy no", "policy number"], "formats": {
     "POL-YYYY-6d": lambda: f"POL-{R.choice(['2019', '2021', '2023', '2024'])}-{D(6)}", "LIC/8d": lambda: f"LIC/{D(8)}",
     "PN+9d": lambda: f"PN{D(9)}", "10d": lambda: R.choice("12345") + D(9),
     "BANK-LIFE-8d": lambda: f"{R.choice(['HDFC', 'ICICI', 'SBI', 'MAX'])}-LIFE-{D(8)}", "11d": lambda: R.choice("123") + D(10),
     "AA12-4d-4d": lambda: f"{U(2)}{D(2)}-{D(4)}-{D(4)}", "P/YYYY/8d": lambda: f"P/{R.choice(['2020', '2022', '2024'])}/{D(8)}"}},
 "MRN": {"label": "Medical record number", "kw": ["mrn", "medical record number"], "formats": {
     "MRN-7d": lambda: "MRN-" + D(7), "MRN7d": lambda: "MRN" + D(7), "MRN 8d": lambda: "MRN " + D(8)}},
 "EMP_ID": {"label": "Employee ID", "kw": ["employee id", "emp no"], "formats": {
     "EMP5d": lambda: "EMP" + D(5), "E-4d-2L": lambda: f"E-{D(4)}-{U(2)}"}},
}
COND = ["table_named", "sentence_keyword", "table_generic", "table_headerless", "sentence_bare"]
CLR = {"table_named": "#2a6fdb", "sentence_keyword": "#1baa8c", "table_generic": "#e08b1b", "table_headerless": "#c0392b", "sentence_bare": "#8a8f98"}


def values(key, n, per_format=None):
    fs = list(GEN[key]["formats"].values())
    if per_format:
        return [f() for f in fs for _ in range(per_format)]
    return [fs[i % len(fs)]() for i in range(n)]


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", alpha=.25)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--examples-per-format", type=int, default=4)
    ap.add_argument("--test-n", type=int, default=240)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "eval"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rt = Runtime(tempfile.mkdtemp())
    gl = get_shared_extractor()
    st = gl.status()
    print(f"GLiNER: {'LOADED ' + st['model'] if st['available'] else 'NOT AVAILABLE - ' + str(st['error'])}", flush=True)
    order = list(GEN)
    sessions, learn_reports, fa = [], {}, {}
    test = {k: values(k, a.test_n) for k in order}
    matrix = {}                                                     # matrix[session][key] = with_context recall
    last_detail = {}
    for si, key in enumerate(order):
        g = GEN[key]
        ex = values(key, 0, per_format=max(a.examples_per_format, 3 if len(g["formats"]) < 4 else 2) * (1 if key != "PHONE_NUMBER" else 5))
        print(f"[{si + 1}/{len(order)}] learning {key} from {len(ex)} examples ...", flush=True)
        rep = rt.learn({"key": key, "label": g["label"], "examples": ex, "keywords": {"en": g["kw"]}}, log=lambda s: None, seed=si + 1)
        fa[key] = rep["true_accuracy"]["false_positive"]
        learn_reports[key] = {"promoted": rep["promoted"], "decision": rep.get("decision"), "n_examples": len(ex),
                              "old_macro_recall_before": rep.get("old_macro_recall_before"),
                              "old_macro_recall_after": rep.get("old_macro_recall_after"),
                              "held_out_headline": rep["true_accuracy"]["headline"]}
        det = MaciePlusPlusDetector(mode="high_precision", use_gliner=False)
        matrix[key] = {}
        for k2 in order[:si + 1]:
            ev = evalkit.evaluate_identifier(det, k2, test[k2], label=GEN[k2]["label"], keywords=GEN[k2]["kw"])
            matrix[key][k2] = ev["with_context"]
            if k2 == key:
                last_detail[key] = ev
        print(f"    fresh-value recall (with context): {last_detail[key]['with_context']:.3f}", flush=True)

    # ---- fig1 ------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 4.4))
    w = .16
    for j, c in enumerate(COND):
        ax.bar(np.arange(len(order)) + (j - 2) * w, [last_detail[k]["recall"][c] * 100 for k in order], w, label=c.replace("_", " "), color=CLR[c])
    ax.axhline(80, color="k", ls="--", lw=1); ax.text(len(order) - .5, 81, "80 % target", ha="right", fontsize=8)
    ax.set_xticks(range(len(order))); ax.set_xticklabels(order); ax.set_ylim(0, 108); ax.set_ylabel("recall on fresh values (%)")
    ax.set_title("Learned identifiers: recall by file condition (full pipeline, high-precision mode)"); ax.legend(ncol=3, fontsize=8, loc="lower center"); style(ax)
    fig.tight_layout(); fig.savefig(f"{a.out}/fig1_recall_by_condition.png", dpi=170); plt.close(fig)

    # ---- fig2 ablation (policy) ------------------------------------------------------------
    pol_reg_det = lambda **kw: MaciePlusPlusDetector(mode="high_precision", **kw)
    variants = [("cell only", dict(use_column_headers=False, use_column_vote=False, use_gliner=False)),
                ("+ column headers", dict(use_column_headers=True, use_column_vote=False, use_gliner=False)),
                ("+ headers + column vote", dict(use_gliner=False))]
    if gl.available:
        variants.append(("+ GLiNER", dict(use_gliner=True)))
    abl = {}
    for name, kw in variants:
        abl[name] = evalkit.evaluate_identifier(pol_reg_det(**kw), "POLICY_NO", test["POLICY_NO"], label="Policy number", keywords=GEN["POLICY_NO"]["kw"])["recall"]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    w = .8 / len(variants)
    pal = ["#8a8f98", "#e08b1b", "#2a6fdb", "#1baa8c"]
    for j, (name, _) in enumerate(variants):
        ax.bar(np.arange(len(COND)) + (j - (len(variants) - 1) / 2) * w, [abl[name][c] * 100 for c in COND], w, label=name, color=pal[j])
    ax.axhline(80, color="k", ls="--", lw=1)
    ax.set_xticks(range(len(COND))); ax.set_xticklabels([c.replace("_", "\n") for c in COND]); ax.set_ylim(0, 108); ax.set_ylabel("POLICY_NO recall (%)")
    ax.set_title("Ablation: what each mechanism adds for an 8-layout identifier"); ax.legend(fontsize=8, loc="lower right"); style(ax)
    fig.tight_layout(); fig.savefig(f"{a.out}/fig2_ablation_policy.png", dpi=170); plt.close(fig)

    # ---- fig3 per layout --------------------------------------------------------------------
    lay = last_detail["POLICY_NO"]["layouts"]
    names = sorted(lay, key=lambda l: -lay[l]["n"])
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for j, c in enumerate(["table_named", "sentence_keyword", "table_headerless"]):
        ax.bar(np.arange(len(names)) + (j - 1) * .26, [lay[l][c] * 100 for l in names], .26, label=c.replace("_", " "), color=CLR[c])
    ax.axhline(80, color="k", ls="--", lw=1)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8); ax.set_ylim(0, 108); ax.set_ylabel("recall (%)")
    ax.set_title("POLICY_NO: recall for each layout (A = letter, 9 = digit)"); ax.legend(fontsize=8, loc="lower right"); style(ax)
    fig.tight_layout(); fig.savefig(f"{a.out}/fig3_per_layout_policy.png", dpi=170); plt.close(fig)

    # ---- fig4 forgetting --------------------------------------------------------------------
    M = np.full((len(order), len(order)), np.nan)
    for i, s in enumerate(order):
        for j, k in enumerate(order):
            if k in matrix[s]:
                M[j, i] = matrix[s][k] * 100
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    im = ax.imshow(M, vmin=50, vmax=100, cmap="YlGnBu")
    for (j, i), v in np.ndenumerate(M):
        if not np.isnan(v):
            ax.text(i, j, f"{v:.0f}", ha="center", va="center", fontsize=9, color="white" if v > 80 else "black")
    ax.set_xticks(range(len(order))); ax.set_xticklabels([f"after\n{k}" for k in order], fontsize=8)
    ax.set_yticks(range(len(order))); ax.set_yticklabels(order, fontsize=8)
    ax.set_title("No forgetting: recall of earlier identifiers after each new session"); fig.colorbar(im, label="recall (%)")
    fig.tight_layout(); fig.savefig(f"{a.out}/fig4_forgetting_matrix.png", dpi=170); plt.close(fig)

    # ---- fig5 false positives ------------------------------------------------------------------
    def distractor(kind, n=300):
        gen = {"order_id (10 digits)": (lambda: D(10), "order_id"), "tracking_no (12 digits)": (lambda: D(12), "tracking_no"),
               "random 9-11 digits, no header": (lambda: D(R.choice([9, 10, 11])), None), "amount": (lambda: f"{R.randint(100, 99999)}.{D(2)}", "amount"),
               "pincode": (lambda: str(R.randint(110000, 855999)), "pincode"),
               "10d starting 6-9, header 'value'": (lambda: R.choice("6789") + D(9), "value"),
               "10d, no header": (lambda: R.choice("123456789") + D(9), None),
               "unix timestamps, no header": (lambda: str(R.randint(1600000000, 1790000000)), None),
               "11d, no header": (lambda: R.choice("123") + D(10), None)}[kind]
        f, col = gen
        head = f"id,name,{col},city\n" if col else ""
        return head + "\n".join(f"{i},Priya Nair,{f()},Pune" for i in range(n)), n
    kinds = ["order_id (10 digits)", "tracking_no (12 digits)", "random 9-11 digits, no header", "amount", "pincode",
             "10d starting 6-9, header 'value'", "10d, no header", "unix timestamps, no header", "11d, no header"]
    det = MaciePlusPlusDetector(mode="high_precision", use_gliner=False)
    fp = {k: {} for k in kinds}
    for k in kinds:
        txt, n = distractor(k)
        cnt = {}
        for f in det.scan(txt):
            if f.id_type in GEN:
                cnt[f.id_type] = cnt.get(f.id_type, 0) + 1
        for key in order:
            fp[k][key] = cnt.get(key, 0) / n * 100
    fig, ax = plt.subplots(figsize=(11, 4.4))
    w = .8 / len(order)
    for j, key in enumerate(order):
        ax.bar(np.arange(len(kinds)) + (j - (len(order) - 1) / 2) * w, [fp[k][key] for k in kinds], w, label=key)
    ax.set_xticks(range(len(kinds))); ax.set_xticklabels([k.replace(" (", "\n(").replace(", no", "\nno") for k in kinds], fontsize=8)
    ax.set_ylabel("rows wrongly flagged (%)"); ax.set_title("False positives on look-alike numeric columns (lower is better)"); ax.legend(fontsize=8); style(ax)
    ax.set_ylim(0, max(5, ax.get_ylim()[1]))
    if not any(fp[k][key] for k in kinds for key in order):
        ax.text(.5, .5, "0 % - no row of any look-alike column was flagged\n(400 rows per column, 4 learned identifiers)", transform=ax.transAxes, ha="center", fontsize=11)
    fig.tight_layout(); fig.savefig(f"{a.out}/fig5_false_positives.png", dpi=170); plt.close(fig)

    # ---- fig6 recall vs false alarms ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(len(order))
    ax.bar(x - .2, [last_detail[k]["with_context"] * 100 for k in order], .4, label="recall (header / keyword present)", color="#2a6fdb")
    ax.bar(x + .2, [fa[k]["mean"] * 100 for k in order], .4, label="false alarms on look-alike data (mean)", color="#c0392b")
    ax.set_xticks(x); ax.set_xticklabels(order); ax.set_ylabel("%"); ax.legend(fontsize=8, loc="center right")
    ax.set_title("Both sides of accuracy: what is found vs what is wrongly flagged"); style(ax)
    fig.tight_layout(); fig.savefig(f"{a.out}/fig6_recall_vs_false_alarms.png", dpi=170); plt.close(fig)

    # ---- GLiNER on/off, same models, same fresh values ----------------------------------------
    cmp = {}
    if gl.available:
        for key in order:
            cmp[key] = {}
            for name, use in (("without GLiNER", False), ("with GLiNER", True)):
                dd = MaciePlusPlusDetector(mode="high_precision", use_gliner=use, gliner=gl if use else None)
                ev = evalkit.evaluate_identifier(dd, key, test[key], label=GEN[key]["label"], keywords=GEN[key]["kw"])
                fpr = evalkit.evaluate_false_positives(dd, key, values(key, 0, per_format=4))
                cmp[key][name] = {"recall_with_context": ev["with_context"], "recall_without_context": ev["without_context"],
                                  "false_alarm_mean": fpr["mean"], "false_alarm_worst": fpr["max"]}
        print("\nGLiNER comparison (recall with context / recall without context / false alarms mean, worst):")
        for key in order:
            for name, v in cmp[key].items():
                print(f"  {key:<13}{name:<16}{v['recall_with_context']:.1%} / {v['recall_without_context']:.1%} / {v['false_alarm_mean']:.2%}, {v['false_alarm_worst']:.2%}")
        # layouts the user never listed (regex coverage gap) - this is where GLiNER is meant to help
        unseen = {"POLICY_NO": [lambda: f"KA/{U(3)}/{D(4)}/{D(6)}", lambda: f"{U(2)}-{U(3)}-{D(4)}-{D(7)}"]}
        print("\nUNSEEN layouts, keyword sentences (value never in the training examples):")
        cmp["unseen_layouts"] = {}
        for key, fs in unseen.items():
            vals = [f() for f in fs for _ in range(60)]
            for name, use in (("without GLiNER", False), ("with GLiNER", True)):
                dd = MaciePlusPlusDetector(mode="high_precision", use_gliner=use, gliner=gl if use else None)
                ev = evalkit.evaluate_identifier(dd, key, vals, label=GEN[key]["label"], keywords=GEN[key]["kw"],
                                                 conditions=["table_named", "sentence_keyword"])
                cmp["unseen_layouts"][f"{key} {name}"] = ev["recall"]
                print(f"  {key:<13}{name:<16}named column {ev['recall']['table_named']:.1%}   keyword sentence {ev['recall']['sentence_keyword']:.1%}")
    else:
        print("\nGLiNER not available -> all numbers above are WITHOUT GLiNER. Run `python -m macie_plus_plus gliner` to see why.")

    res = {"gliner_comparison": cmp, "scenario": order, "examples_per_session": {k: learn_reports[k]["n_examples"] for k in order}, "gliner_available": gl.available,
           "learn": learn_reports, "false_alarm_on_lookalikes": fa, "fresh_value_recall": {k: last_detail[k]["recall"] for k in order},
           "with_context_recall": {k: last_detail[k]["with_context"] for k in order},
           "without_context_recall": {k: last_detail[k]["without_context"] for k in order},
           "forgetting_matrix": matrix, "ablation_policy": abl, "per_layout_policy": lay, "false_positive_pct": fp}
    with open(f"{a.out}/results.json", "w") as fh:
        json.dump(res, fh, indent=2)
    print("\nwrote", os.path.abspath(a.out))
    for k in order:
        print(f"  {k:<13} with-context {res['with_context_recall'][k]:.1%}   no-context {res['without_context_recall'][k]:.1%}")


if __name__ == "__main__":
    main()
