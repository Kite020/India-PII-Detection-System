"""
trainer.py
==========
Base training and CLASS-INCREMENTAL sessions.

    train_base(...)            session 0: learn the built-in identifiers
    add_identifiers(...)       session t>0: learn NEW identifiers from a handful of
                               examples without access to the old training data -
                               only the fixed-size exemplar memory is kept

Forgetting is *measured*, not assumed: before and after each session the model is
scored on a held-out validation memory of every previously known class, and the
session is auto-rejected if old-class recall drops by more than ``max_drop``.
"""

from __future__ import annotations
import datetime as _dt
import re
import time
from typing import Callable, Optional, Sequence

import numpy as np

from ..context_keywords import find_keyword_hits
from ..registry import BACKGROUND, BUILTIN_KEYS
from . import datagen
from .featurizer import featurize_samples
from .incremental import IncrementalClassifier
from .modelstore import ModelBundle, ModelStore

DEFAULTS = dict(
    memory_budget=1800,        # total replay samples kept (NONE counts double)
    val_per_class=40,
    base_epochs=40, base_lr=2e-3, base_n_pos=800, base_beta=0.5,
    inc_epochs=30, inc_lr=1e-3, inc_n_pos=500, inc_beta=0.75,
    lam_kd=1.0, lam_feat=5.0, kd_T=2.0, token_dropout=0.15, old_head_lr_mult=0.3,
    max_drop=0.03,
)


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------

def evaluate(model: IncrementalClassifier, samples: Sequence[dict]) -> dict:
    """Per-class precision/recall on labelled samples.

    Samples tagged ``c == "bare"`` (a bare value with NO context cue) are inherently
    ambiguous for shape-only identifiers - the same string is a positive in one
    sample and background in another - so they are reported separately
    (``bare``) and excluded from the headline numbers."""
    if not samples:
        return {"n": 0, "accuracy": None, "per_class": {}, "macro_recall": None, "none_fpr": None}
    bare_s = [s for s in samples if s.get("c") == "bare"]
    main = [s for s in samples if s.get("c") != "bare"]

    def _pred(ss):
        X = featurize_samples(ss, model.dim)
        return np.array([model.classes[i] for i in model.predict(X)]), np.array([s["y"] for s in ss])

    pred_lab, y = _pred(main)
    per = {}
    for c in sorted(set(y) | set(model.classes)):
        tp = int(((pred_lab == c) & (y == c)).sum())
        fn = int(((pred_lab != c) & (y == c)).sum())
        fp = int(((pred_lab == c) & (y != c)).sum())
        if tp + fn == 0 and fp == 0:
            continue
        rec = tp / (tp + fn) if tp + fn else None
        prec = tp / (tp + fp) if tp + fp else None
        f1 = (2 * prec * rec / (prec + rec)) if prec and rec else (0.0 if (tp + fn) else None)
        per[c] = {"n": tp + fn, "recall": rec, "precision": prec, "f1": f1}
    pii = y != BACKGROUND
    none = y == BACKGROUND
    recalls = [v["recall"] for k, v in per.items() if k != BACKGROUND and v["recall"] is not None]
    out = {
        "n": int(len(y)),
        "accuracy": float((pred_lab == y).mean()),
        "per_class": per,
        "macro_recall": float(np.mean(recalls)) if recalls else None,
        "none_fpr": float((pred_lab[none] != BACKGROUND).mean()) if none.any() else None,
        "pii_recall": float((pred_lab[pii] == y[pii]).mean()) if pii.any() else None,
    }
    if bare_s:
        bp, by = _pred(bare_s)
        bpii = by != BACKGROUND
        out["bare"] = {
            "n": int(len(by)),
            "pii_flagged_as_class": float((bp[bpii] == by[bpii]).mean()) if bpii.any() else None,
            "background_flagged_as_pii": float((bp[~bpii] != BACKGROUND).mean()) if (~bpii).any() else None,
        }
    return out


def macro_recall_on(model: IncrementalClassifier, val: dict, keys: Sequence[str]) -> Optional[float]:
    samples = [s for k in keys for s in val.get(k, [])]
    if not samples:
        return None
    ev = evaluate(model, samples)
    r = [ev["per_class"][k]["recall"] for k in keys if k in ev["per_class"] and ev["per_class"][k]["recall"] is not None]
    return float(np.mean(r)) if r else None


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def class_balance_weights(y: np.ndarray, beta: float) -> np.ndarray:
    counts = np.bincount(y, minlength=int(y.max()) + 1).astype(np.float64)
    w = (1.0 / np.maximum(counts, 1)) ** beta
    w = w[y]
    return (w / w.mean()).astype(np.float32)


def herding(Z: np.ndarray, m: int) -> list[int]:
    """iCaRL herding: greedily pick samples whose running mean best matches the class mean."""
    n = len(Z)
    m = min(m, n)
    mu = Z.mean(axis=0)
    chosen: list[int] = []
    acc = np.zeros_like(mu)
    taken = np.zeros(n, bool)
    for k in range(1, m + 1):
        d = ((mu[None, :] - (acc[None, :] + Z) / k) ** 2).sum(axis=1)
        d[taken] = np.inf
        i = int(d.argmin())
        chosen.append(i)
        taken[i] = True
        acc += Z[i]
    return chosen


def per_class_budget(memory_budget: int, n_pii_classes: int) -> int:
    return max(20, memory_budget // (n_pii_classes + 2))


def select_exemplars(model: IncrementalClassifier, samples: list[dict], m: int) -> list[dict]:
    if len(samples) <= m:
        return list(samples)
    Z = model.embed(featurize_samples(samples, model.dim))
    return [samples[i] for i in herding(Z, m)]


def purge_conflicting_background(none_samples: list[dict], new_specs: list[dict]) -> tuple[list[dict], int]:
    """Background samples that look like a NEW identifier *and* carry its keyword are
    now mislabeled (they used to be "not an identifier"). Drop them so the old memory
    does not fight the new class."""
    kept, dropped = [], 0
    for s in none_samples:
        conflict = False
        for sp in new_specs:
            rx = re.compile(sp["regex"], re.IGNORECASE) if sp.get("regex") else None
            if rx is not None and rx.fullmatch(s["v"].strip()):
                if datagen._is_neutral_noise(s):          # bare value of the new shape: now a positive
                    conflict = True
                    break
                text = s.get("l", "")[-60:] + s["v"] + s.get("r", "")[:60]
                kws = {"x": [w for ws in (sp.get("keywords") or {}).values() for w in ws]}
                if find_keyword_hits(text, len(s.get("l", "")[-60:]), len(s.get("l", "")[-60:]) + len(s["v"]),
                                     sp["key"], kws):
                    conflict = True
                    break
        if conflict:
            dropped += 1
        else:
            kept.append(s)
    return kept, dropped


def _group_by_label(samples: Sequence[dict]) -> dict:
    out: dict[str, list] = {}
    for s in samples:
        out.setdefault(s["y"], []).append(s)
    return out


def _collect_val(by_label: dict, per_class: int) -> dict:
    out = {}
    for k, v in by_label.items():
        cap = per_class * (3 if k == BACKGROUND else 1)
        out[k] = v[:cap]
    return out


# ---------------------------------------------------------------------------
# session 0
# ---------------------------------------------------------------------------

def train_base(keys: Sequence[str] = tuple(BUILTIN_KEYS), seed: int = 0,
               log: Callable[[str], None] = print, **overrides) -> ModelBundle:
    cfg = {**DEFAULTS, **overrides}
    t0 = time.time()
    log(f"[session 0] generating synthetic data for {len(keys)} built-in identifiers ...")
    train = datagen.build_samples(keys, cfg["base_n_pos"], "train", seed=seed + 1)
    val_src = datagen.build_samples(keys, 60, "test", seed=seed + 2)

    model = IncrementalClassifier(seed=seed)
    model.add_classes(list(keys))
    X = featurize_samples(train, model.dim)
    y = np.array([model.class_index(s["y"]) for s in train])
    w = class_balance_weights(y, cfg["base_beta"])
    log(f"[session 0] training on {len(train)} samples, {model.n_classes} classes ...")
    model.fit(X, y, epochs=cfg["base_epochs"], lr=cfg["base_lr"], sample_weight=w,
              token_dropout=cfg["token_dropout"], seed=seed, log=log)

    by_label = _group_by_label(train)
    m = per_class_budget(cfg["memory_budget"], len(keys))
    exemplars = {}
    for k in model.classes:
        exemplars[k] = select_exemplars(model, by_label.get(k, []), m * (2 if k == BACKGROUND else 1))
    val = _collect_val(_group_by_label(val_src), cfg["val_per_class"])
    vflat = [s for v in val.values() for s in v]
    model.fit_temperature(featurize_samples(vflat, model.dim), np.array([model.class_index(s["y"]) for s in vflat]))
    ev = evaluate(model, val_src)
    log(f"[session 0] held-out accuracy={ev['accuracy']:.4f}  macro recall={ev['macro_recall']:.4f}  "
        f"background false-positive rate={ev['none_fpr']:.4f}  ({time.time() - t0:.1f}s)")
    meta = {"session": 0, "kind": "base", "hyperparameters": cfg, "metrics": ev,
            "train_samples": len(train), "seconds": round(time.time() - t0, 1), "accepted": True}
    return ModelBundle(model, exemplars, val, meta)


# ---------------------------------------------------------------------------
# session t > 0
# ---------------------------------------------------------------------------

def add_identifiers(bundle: ModelBundle, specs: list[dict], seed: int = 0,
                    log: Callable[[str], None] = print, **overrides) -> tuple[ModelBundle, dict]:
    """Learn ``specs`` (each: key,label,examples,negatives,keywords,regex,checksum)
    on top of ``bundle`` using replay + distillation. Returns (new bundle, report).
    The input bundle is never modified."""
    cfg = {**DEFAULTS, **overrides}
    t0 = time.time()
    old = bundle.model
    teacher_model = old.copy()
    model = old.copy()
    new_keys = [s["key"] for s in specs]
    for k in new_keys:
        if k in model.classes:
            raise ValueError(f"identifier {k} is already known to the model")
    old_pii = [c for c in old.classes if c != BACKGROUND]
    n_old = old.n_classes

    # 1. data for the new classes only (+ class-agnostic background) -----------------
    log(f"[learn] generating training data for {new_keys} from examples ...")
    held, train_specs = {}, []
    for sp in specs:
        ex = list(sp["examples"])
        rng = np.random.default_rng(seed)
        if len(ex) >= 10 and not cfg.get("no_internal_holdout"):
            order = rng.permutation(len(ex))
            n_hold = max(2, len(ex) // 5)
            held[sp["key"]] = [ex[i] for i in order[:n_hold]]
            ex = [ex[i] for i in order[n_hold:]]
        train_specs.append({**sp, "examples": ex})
    new_samples = datagen.build_custom_session(train_specs, cfg["inc_n_pos"], seed=seed + 11)

    # 2. replay memory of everything old ---------------------------------------------
    mem_old = {k: list(v) for k, v in bundle.exemplars.items()}
    mem_old[BACKGROUND], purged = purge_conflicting_background(mem_old.get(BACKGROUND, []), specs)
    if purged:
        log(f"[learn] removed {purged} background exemplars that now conflict with the new identifier(s)")
    replay = [s for v in mem_old.values() for s in v] if cfg.get("use_replay", True) else []
    train = new_samples + replay

    # 3. before-scores on old classes (held-out validation memory) -------------------
    val = {k: list(v) for k, v in bundle.val.items()}
    before = {k: macro_recall_on(old, val, [k]) for k in old_pii}
    before_macro = macro_recall_on(old, val, old_pii)

    # 4. grow the head by imprinting, teacher outputs, train -------------------------
    by_new = _group_by_label(new_samples)
    model.add_classes(new_keys, {k: featurize_samples(by_new.get(k, []), model.dim) for k in new_keys})
    X = featurize_samples(train, model.dim)
    y = np.array([model.class_index(s["y"]) for s in train])
    w = class_balance_weights(y, cfg["inc_beta"])
    teacher = teacher_model.teacher_outputs(X)
    # LUCIR: the feature-distillation weight GROWS with the number of new classes relative to
    # the old ones (many new classes -> more risk of drift). The previous sqrt(old/new) was the
    # inverse and froze the representation when a single class was added (lam=9).
    lam_feat = cfg["lam_feat"] * np.sqrt(len(new_keys) / max(n_old, 1))
    log(f"[learn] session training: {len(train)} samples ({len(new_samples)} new + {len(replay)} replayed), "
        f"{model.n_classes} classes, lam_feat={lam_feat:.2f}")
    model.fit(X, y, epochs=cfg["inc_epochs"], lr=cfg["inc_lr"], sample_weight=w,
              token_dropout=cfg["token_dropout"], teacher=teacher, n_old=n_old,
              lam_kd=cfg["lam_kd"], lam_feat=lam_feat, T=cfg["kd_T"],
              old_head_lr_mult=cfg["old_head_lr_mult"], seed=seed, log=log)

    # 5. memory update: herd new classes, shrink old ones to the new budget -----------
    n_pii = len(old_pii) + len(new_keys)
    m = per_class_budget(cfg["memory_budget"], n_pii)
    new_mem: dict[str, list] = {}
    for k in old.classes:
        cap = m * (2 if k == BACKGROUND else 1)
        pool = mem_old.get(k, [])
        if k == BACKGROUND:
            pool = pool + by_new.get(BACKGROUND, [])
            new_mem[k] = select_exemplars(model, pool, cap)
        else:
            new_mem[k] = pool[:cap]                 # keep herding order -> first m are best
    for k in new_keys:
        new_mem[k] = select_exemplars(model, by_new.get(k, []), m)

    # 6. validation memory for the new classes: held-out *real* examples + test-split templates
    vrng = np.random.default_rng(seed + 5)
    import random as _r
    pyrng = _r.Random(seed + 99)
    for sp in specs:
        pos = []
        kw_pool = [w for ws in (sp.get("keywords") or {"en": [sp.get("label", sp["key"])]}).values() for w in ws]
        for ex in held.get(sp["key"], []):
            for j in range(4):
                if j < 2:
                    s = datagen._compose(pyrng, ex, datagen._kw_template(pyrng, "test"), pyrng.choice(kw_pool),
                                         "test", datagen._generic_sibling)
                else:                                    # bare value, as in CSV columns
                    s = datagen._compose(pyrng, ex, pyrng.choice(datagen._CUSTOM_NEUTRAL["test"]), "",
                                         "test", datagen._generic_sibling)
                s["y"] = sp["key"]
                pos.append(s)
        if not pos:   # too few examples to hold out -> fall back to template-split synthetic positives
            pos = [s for s in datagen.custom_class_samples(pyrng, sp, 20, "test") if s["y"] == sp["key"]]
        val[sp["key"]] = pos[:cfg["val_per_class"]]
    neg_val = datagen.generic_none_samples(pyrng, 40, "test")
    val[BACKGROUND] = (val.get(BACKGROUND, []) + neg_val)[: cfg["val_per_class"] * 3 + 40]

    vflat = [s for v in val.values() for s in v]
    model.fit_temperature(featurize_samples(vflat, model.dim), np.array([model.class_index(s["y"]) for s in vflat]))

    # 7. forgetting report + acceptance gate ----------------------------------------
    after = {k: macro_recall_on(model, val, [k]) for k in old_pii}
    after_macro = macro_recall_on(model, val, old_pii)
    new_ev = {k: macro_recall_on(model, val, [k]) for k in new_keys}
    ev_all = evaluate(model, vflat)
    drop = (before_macro - after_macro) if (before_macro is not None and after_macro is not None) else 0.0
    accepted = drop <= cfg["max_drop"]
    report = {
        "new_identifiers": new_keys,
        "old_macro_recall_before": before_macro, "old_macro_recall_after": after_macro,
        "old_macro_recall_drop": drop, "max_drop_allowed": cfg["max_drop"],
        "per_class_before": before, "per_class_after": after, "new_class_recall": new_ev,
        "background_false_positive_rate": ev_all["none_fpr"],
        "held_out_examples_used": {k: len(v) for k, v in held.items()},
        "purged_background_exemplars": purged, "memory_per_class": m,
        "accepted": accepted, "seconds": round(time.time() - t0, 1),
        "decision": ("accepted" if accepted else
                     f"REJECTED: old-class recall fell by {drop * 100:.1f} points (limit {cfg['max_drop'] * 100:.0f})"),
    }
    log(f"[learn] old-class macro recall {before_macro:.4f} -> {after_macro:.4f} "
        f"(drop {drop * 100:+.2f} pts); new-class recall {new_ev}; decision: {report['decision']}")
    meta = dict(bundle.meta)
    meta.update({"session": bundle.meta.get("session", 0) + 1, "kind": "incremental",
                 "parent": bundle.version, "added": new_keys, "report": report,
                 "metrics": ev_all, "accepted": accepted, "hyperparameters": cfg})
    return ModelBundle(model, new_mem, val, meta), report
