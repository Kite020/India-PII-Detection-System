"""
evalkit.py
==========
Measuring *true* accuracy of an identifier through the FULL pipeline (candidate regex ->
classifier -> tier rules -> column logic), on values the user supplied - not on synthetic data.

    split_holdout(examples)                  stratified by layout, so every format is tested
    evaluate_identifier(key, values, ...)    recall per file condition and per layout
    diagnose_in_text(det, key, text, values) explain WHY individual values were missed

File conditions
    table_named      CSV whose column is called after the identifier   (typical real file)
    table_generic    CSV with a meaningless header (c1, c2, ...)
    table_headerless CSV with no header row
    sentence_keyword sentences such as "Policy number: <value>"
    sentence_bare    sentences with no identifier cue at all (reported, never gated: ambiguous)

"with-context accuracy" = mean(table_named, sentence_keyword): what a deployed scan can promise.
"no-context accuracy"   = mean(table_generic, table_headerless): reported honestly, not gated.
"""

from __future__ import annotations
import bisect
import random
import re
from typing import Optional

import numpy as np

from .featurizer import featurize_spans

MIN_TABLE_ROWS = 30
_NAMES = ["Priya Nair", "Amit Verma", "Neha Gupta", "Rahul Sharma", "Sana Khan", "Vikram Rao", "Anita Desai"]
_CITIES = ["Pune", "Delhi", "Chennai", "Kolkata", "Mumbai", "Jaipur"]
_KW_SENTENCES = ["{k}: {v}", "The {k} is {v}.", "Please update {k} {v} in the system", "{k} - {v}",
                 "Customer details ({k}) {v}, verified", "{k}={v}", '"{k}": "{v}"', "record shows {k} {v} on file"]
_BARE_SENTENCES = ["Customer wrote about {v} yesterday", "See {v} for details", "Forwarded {v} to the team",
                   "Closed the request for {v} today"]


class StaticService:
    """A ClassifierService look-alike around an in-memory bundle (evaluate a model before promoting it)."""

    def __init__(self, bundle):
        self._b = bundle

    is_available = True
    error = None

    def refresh_if_changed(self):
        pass

    @property
    def bundle(self):
        return self._b

    @property
    def version(self):
        return self._b.version

    @property
    def classes(self):
        return list(self._b.model.classes)

    def predict_proba(self, spans):
        if not spans:
            return None
        return self._b.model.predict_proba(featurize_spans(spans, self._b.model.dim))


def layout_of(value: str) -> str:
    """'POL-2023-123456' -> 'AAA-9999-999999'  (digits -> 9, letters -> A, separators kept)."""
    return re.sub(r"[A-Za-z]", "A", re.sub(r"\d", "9", value.strip()))


def split_holdout(examples: list[str], frac: float = 0.25, seed: int = 0, min_group: int = 3):
    """Stratified split by layout: each layout with >= min_group examples gives ceil(frac*n) to the
    held-out set, so no format is tested without also being trained."""
    rng = random.Random(seed)
    groups: dict[str, list[str]] = {}
    for e in examples:
        groups.setdefault(layout_of(e), []).append(e)
    train, hold = [], []
    for g in groups.values():
        rng.shuffle(g)
        k = int(np.ceil(frac * len(g))) if len(g) >= min_group else 0
        hold += g[:k]
        train += g[k:]
    return train, hold


# ---------------------------------------------------------------------------------------------
def _table(values: list[str], header: Optional[str], rng) -> tuple[str, list[tuple[int, int]], list[int]]:
    reps = max(1, -(-MIN_TABLE_ROWS // max(len(values), 1)))
    rows_v = (values * reps)[:max(len(values), MIN_TABLE_ROWS)]
    lines = [header] if header else []
    pos = len(header) + 1 if header else 0
    spans, owner = [], []
    for i, v in enumerate(rows_v):
        pre = f"{i + 1},{rng.choice(_NAMES)},"
        ln = pre + v + f",{rng.choice(_CITIES)},{rng.randint(100, 99999)}.00"
        spans.append((pos + len(pre), pos + len(pre) + len(v)))
        owner.append(i % len(values))
        lines.append(ln)
        pos += len(ln) + 1
    return "\n".join(lines), spans, owner


def _sentences(values, templates, kws, rng):
    chunks, spans, pos = [], [], 0
    for v in values:
        t = rng.choice(templates)
        a = t.index("{v}")
        pre = t[:a].format(k=rng.choice(kws) if kws else "", v=v)
        post = t[a + 3:].format(k=rng.choice(kws) if kws else "", v=v)
        s = pre + v + post + "\n"
        spans.append((pos + len(pre), pos + len(pre) + len(v)))
        chunks.append(s)
        pos += len(s)
    return "".join(chunks), spans


def _hit_flags(det, key, text, spans) -> list[bool]:
    fs = sorted((f.start, f.end) for f in det.scan(text) if f.id_type == key)
    starts = [a for a, _ in fs]
    out = []
    for a, b in spans:
        i = bisect.bisect_left(starts, a - 12)
        ok = False
        while i < len(fs) and fs[i][0] <= b:
            if fs[i][1] >= a:
                ok = True
                break
            i += 1
        out.append(ok)
    return out


def evaluate_identifier(det, key: str, values: list[str], label: str = "", keywords: Optional[list] = None,
                        seed: int = 0, conditions=None) -> dict:
    """Recall of ``det`` (default mode) for ``key`` over ``values`` in each file condition."""
    rng = random.Random(seed)
    values = [v for v in values if v and v.strip()]
    if not values:
        raise ValueError("no values to evaluate")
    col = re.sub(r"[^a-z0-9]+", "_", (label or key).lower()).strip("_")
    if isinstance(keywords, dict):
        keywords = [w for ws in keywords.values() for w in ws]
    kws = list(keywords or [])[:12] + [label or key.replace("_", " ").lower()]
    conds = conditions or ["table_named", "sentence_keyword", "table_generic", "table_headerless", "sentence_bare"]
    flags: dict[str, list[bool]] = {}
    for c in conds:
        if c == "table_named":
            t, sp, own = _table(values, f"id,name,{col},city,amount", rng)
        elif c == "table_generic":
            t, sp, own = _table(values, "c1,c2,c3,c4,c5", rng)
        elif c == "table_headerless":
            t, sp, own = _table(values, None, rng)
        elif c == "sentence_keyword":
            t, sp = _sentences(values, _KW_SENTENCES, kws, rng)
            own = list(range(len(values)))
        else:
            t, sp = _sentences(values, _BARE_SENTENCES, [], rng)
            own = list(range(len(values)))
        raw = _hit_flags(det, key, t, sp)
        per_val = [False] * len(values)
        for h, o in zip(raw, own):                      # a value counts once, at its first row
            if per_val[o] is False:
                per_val[o] = bool(h)
        flags[c] = per_val
    rec = {c: float(np.mean(f)) for c, f in flags.items()}
    layouts: dict[str, dict] = {}
    for i, v in enumerate(values):
        L = layouts.setdefault(layout_of(v), {"n": 0, **{c: 0 for c in conds}})
        L["n"] += 1
        for c in conds:
            L[c] += int(flags[c][i])
    for L in layouts.values():
        for c in conds:
            L[c] = round(L[c] / L["n"], 3)
    ctx = [rec[c] for c in ("table_named", "sentence_keyword") if c in rec]
    noctx = [rec[c] for c in ("table_generic", "table_headerless") if c in rec]
    return {
        "n_values": len(values), "recall": {c: round(r, 4) for c, r in rec.items()},
        "with_context": round(float(np.mean(ctx)), 4) if ctx else None,
        "without_context": round(float(np.mean(noctx)), 4) if noctx else None,
        "layouts": layouts,
        "weak_layouts": sorted([L for L, d in layouts.items()
                                if min(d.get("table_named", 1), d.get("sentence_keyword", 1)) < 0.8]),
    }


def diagnose_in_text(det, key: str, text: str, values: list[str], limit: int = 25) -> dict:
    """Scan ``text`` (a real file) and say, for the ground-truth ``values``, what was found and why
    each miss happened: regex never proposed it, the classifier rejected it, or it was only LOW."""
    from ..detector import MaciePlusPlusDetector
    spec = det.registry.get(key)
    fs = sorted((f.start, f.end, f.confidence) for f in det.scan(text) if f.id_type == key)
    low = MaciePlusPlusDetector(mode="high_recall", enabled_types=det.enabled_types, registry=det.registry,
                                service=det.service, use_column_headers=det.use_column_headers,
                                use_column_vote=det.use_column_vote, use_gliner=det.gliner is not None,
                                gliner=det.gliner)
    low_f = [f for f in low.scan(text) if f.id_type == key]
    starts = [a for a, _, _ in fs]
    found, missing, ptr = 0, [], 0
    by_layout: dict[str, list[int]] = {}
    for v in values:
        v = v.strip()
        if not v:
            continue
        a = text.find(v, ptr)
        if a == -1:
            a = text.find(v)
        if a == -1:
            missing.append((v, "value not found in the file text"))
            by_layout.setdefault(layout_of(v), [0, 0])[1] += 1
            continue
        ptr = a
        b = a + len(v)
        i = bisect.bisect_left(starts, a - 12)
        ok = False
        while i < len(fs) and fs[i][0] <= b:
            if fs[i][1] >= a:
                ok = True
                break
            i += 1
        L = by_layout.setdefault(layout_of(v), [0, 0])
        L[1] += 1
        if ok:
            found += 1
            L[0] += 1
        else:
            missing.append((v, _why(det, spec, key, text, a, b, low_f)))
    total = sum(x[1] for x in by_layout.values())
    return {"total": total, "found": found, "recall": found / total if total else 0.0,
            "by_layout": {k: {"found": v[0], "total": v[1], "recall": round(v[0] / v[1], 3)} for k, v in sorted(by_layout.items(), key=lambda kv: -kv[1][1])},
            "missed_examples": missing[:limit]}


def _why(det, spec, key, text, a, b, low_by_span) -> str:
    """Explain a miss using the FULL-file scan at LOW and above (so table / column context is the same)."""
    if not any(m.start() < b and a < m.end() for rx in spec.patterns
               for m in rx.finditer(text, max(0, a - 3), min(len(text), b + 3))):
        return "format not covered: the learned regex never proposed this value (add examples of this layout or edit the regex)"
    for f in low_by_span:
        if f.start <= b and f.end >= a:
            return (f"reported only at {f.confidence} (hidden in high-precision mode): " + f.reason)[:260]
    return "proposed by the regex but rejected by the classifier (looks like background text here)"


# ---------------------------------------------------------------------------------------------
# false positives: how often does the identifier fire on things that are NOT it?
# ---------------------------------------------------------------------------------------------
_OTHER_HEADERS = ["order_id", "tracking_no", "txn_ref", "invoice_no", "doc_ref", "batch"]


def _rand_digits(rng, n):
    return "".join(rng.choice("0123456789") for _ in range(n))


def _lengths(values):
    ls = sorted({len(re.sub(r"\D", "", v)) for v in values if len(re.sub(r"\D", "", v)) >= 6})
    return ls or [10]


def evaluate_false_positives(det, key: str, values: list, n: int = 240, seed: int = 0) -> dict:
    """Fraction of NON-identifier rows the detector flags as ``key`` (default high-precision mode).

    Look-alikes are built from the user's own examples: random numbers of the same digit lengths,
    other-prefixed codes with the same layout, timestamps, dates, amounts and ordinary prose."""
    rng = random.Random(seed + 77)
    ls = _lengths(values)
    rnd = lambda: _rand_digits(rng, rng.choice(ls))
    pf = [re.match(r"[A-Za-z]+", v.strip()).group(0) for v in values if re.match(r"[A-Za-z]+", v.strip())]
    prefixes = set(pf)
    # only a LITERAL shared prefix (POL-, LIC/, MRN...) defines the identifier; variable letters
    # (PAN/TAN style) mean another prefix is a legitimate value, not a look-alike
    literal = bool(pf) and len(prefixes) <= 3 and all(pf.count(x) >= 2 for x in prefixes) and len(pf) >= 0.8 * len(values)
    swapped = []
    for v in (values if literal else []):
        m = re.match(r"([A-Za-z]+)(.*)", v.strip(), re.S)
        if m:
            other = "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(len(m.group(1))))
            if other not in prefixes:
                swapped.append(other + m.group(2))
    conds = {
        "numbers_named_other_column": _table([rnd() for _ in range(n)], "id,name," + rng.choice(_OTHER_HEADERS) + ",city,amount", rng),
        "numbers_generic_header": _table([rnd() for _ in range(n)], "c1,c2,c3,c4,c5", rng),
        "numbers_headerless": _table([rnd() for _ in range(n)], None, rng),
        "timestamps": _table([str(rng.randint(1_600_000_000, 1_790_000_000)) for _ in range(n)], "id,name,ts,city,amount", rng),
        "dates_amounts": _table([f"{rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/20{rng.randint(15, 26)}" for _ in range(n)],
                                "id,name,date,city,amount", rng),
    }
    if swapped:
        conds["same_layout_other_prefix"] = _table([rng.choice(swapped) for _ in range(n)], "id,name,doc_ref,city,amount", rng)
    out = {}
    for name, (text, spans, _own) in conds.items():
        out[name] = round(float(np.mean(_hit_flags(det, key, text, spans))), 4)
    prose, sp = _sentences([rnd() for _ in range(n)],
                           ["Order {v} shipped on 12-Nov, total 4500 rupees", "Ticket {v} was opened by the helpdesk",
                            "Please quote reference {v} in your reply", "Batch {v} passed inspection"], [], rng)
    out["prose_numbers"] = round(float(np.mean(_hit_flags(det, key, prose, sp))), 4)
    vals = list(out.values())
    return {"rates": out, "mean": round(float(np.mean(vals)), 4), "max": max(vals),
            "worst": max(out, key=out.get)}
