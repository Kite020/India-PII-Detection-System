"""
benchmark.py
============
Class-incremental benchmark: does adding identifiers hurt the old ones?

Sessions
    0  base                 8 built-in identifiers
    1  + TAN, VEHICLE_REG
    2  + INDIAN_MOBILE, UPI_ID
    3  + CREDIT_CARD

New identifiers are learned from 40 EXAMPLES each (the real user workflow); testing
uses an independent ground-truth generator and the disjoint TEST templates.

Methods compared (all share the same base model and the same new-class data)
    finetune   new data only, no replay, no distillation          (catastrophic forgetting)
    lwf        distillation only (no replay)                       (Learning-without-Forgetting)
    replay     exemplar replay only (no distillation)
    ours       replay + logit & feature distillation + cosine head (this project)
    joint      retrain on ALL data each session (upper bound; NOT incremental)

Metrics (standard in the CIL literature)
    macro_recall_all    mean recall over every class seen so far, after each session
    avg_incremental     mean of macro_recall_all over sessions 1..T
    forgetting          mean over old classes of (best past recall - final recall)
"""

from __future__ import annotations
import json
import os
import time
from typing import Callable

import numpy as np

from ..registry import BACKGROUND, BUILTIN_KEYS
from . import datagen, presets, trainer
from .modelstore import ModelBundle

SESSIONS = [["TAN", "VEHICLE_REG"], ["INDIAN_MOBILE", "UPI_ID"], ["CREDIT_CARD"]]
METHODS = {
    "finetune": dict(use_replay=False, lam_kd=0.0, lam_feat=0.0, old_head_lr_mult=1.0),
    "lwf": dict(use_replay=False),
    "replay": dict(lam_kd=0.0, lam_feat=0.0),
    "ours": dict(),
}


def _eval(model, keys, seed):
    ev = datagen.build_eval_set(keys, 100, seed=seed + 500)
    r = trainer.evaluate(model, ev)
    rec = {k: r["per_class"][k]["recall"] for k in keys if k in r["per_class"]}
    return {"recall": rec, "macro_recall": float(np.mean(list(rec.values()))),
            "none_fpr": r["none_fpr"], "accuracy": r["accuracy"]}


def run(seed: int = 0, log: Callable[[str], None] = print, base: ModelBundle | None = None,
        methods=("finetune", "lwf", "replay", "ours", "joint")) -> dict:
    if base is None:
        base = trainer.train_base(seed=seed, log=lambda s: None)
    results: dict = {}
    for method in methods:
        log(f"=== {method} (seed {seed})")
        seen = list(BUILTIN_KEYS)
        hist = [{"session": 0, "classes": list(seen), **_eval(base.model, seen, seed)}]
        bundle = base
        for t, new in enumerate(SESSIONS, start=1):
            if method == "joint":
                seen = seen + new
                bundle = trainer.train_base(keys=seen, seed=seed + t, log=lambda s: None)
            else:
                specs = [presets.get_preset(k, 40, seed=7 + seed) for k in new]
                bundle, _ = trainer.add_identifiers(bundle, specs, seed=seed + t,
                                                    log=lambda s: None, **METHODS[method])
                seen = seen + new
            hist.append({"session": t, "classes": list(seen), **_eval(bundle.model, seen, seed)})
            log(f"   session {t} (+{new}): macro recall over {len(seen)} classes = {hist[-1]['macro_recall']:.3f}")
        # forgetting: for every class known before the final session
        forget = []
        for k in hist[0]["classes"] + [c for h in hist[1:-1] for c in h["classes"] if c not in hist[0]["classes"]]:
            past = [h["recall"][k] for h in hist[:-1] if k in h["recall"]]
            if past and k in hist[-1]["recall"]:
                forget.append(max(past) - hist[-1]["recall"][k])
        old_final = [hist[-1]["recall"][k] for k in BUILTIN_KEYS]
        results[method] = {
            "history": hist,
            "avg_incremental_macro_recall": float(np.mean([h["macro_recall"] for h in hist[1:]])),
            "final_macro_recall": hist[-1]["macro_recall"],
            "final_recall_on_original_8": float(np.mean(old_final)),
            "original_8_recall_at_start": float(np.mean([hist[0]["recall"][k] for k in BUILTIN_KEYS])),
            "forgetting": float(np.mean(forget)) if forget else 0.0,
            "final_background_fpr": hist[-1]["none_fpr"],
        }
    return results


def aggregate(runs: list[dict]) -> dict:
    out = {}
    for m in runs[0]:
        out[m] = {}
        for k in ("avg_incremental_macro_recall", "final_macro_recall", "final_recall_on_original_8",
                  "original_8_recall_at_start", "forgetting", "final_background_fpr"):
            v = np.array([r[m][k] for r in runs], dtype=float)
            out[m][k] = {"mean": float(v.mean()), "std": float(v.std())}
    return out


def to_markdown(agg: dict, n_seeds: int) -> str:
    names = {"finetune": "Fine-tune (naive)", "lwf": "Distillation only (LwF)", "replay": "Replay only",
             "ours": "**Ours: replay + distillation + cosine head**", "joint": "Joint retrain (upper bound, not incremental)"}
    lines = [f"Mean over {n_seeds} seed(s); +/- is the standard deviation.", "",
             "| Method | Recall on the 8 ORIGINAL identifiers (start -> end) | Forgetting | Avg. incremental macro-recall | Final macro-recall (13 classes) | Background false-positive rate |",
             "|---|---|---|---|---|---|"]
    for m in ("finetune", "lwf", "replay", "ours", "joint"):
        if m not in agg:
            continue
        a = agg[m]
        f = lambda k, p=3: f"{a[k]['mean']:.{p}f} +/- {a[k]['std']:.{p}f}"
        lines.append(f"| {names[m]} | {a['original_8_recall_at_start']['mean']:.3f} -> {a['final_recall_on_original_8']['mean']:.3f} "
                     f"| {f('forgetting')} | {f('avg_incremental_macro_recall')} | {f('final_macro_recall')} "
                     f"| {f('final_background_fpr')} |")
    return "\n".join(lines)


def save_plot(runs: list[dict], path: str) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    colors = {"finetune": "#c0392b", "lwf": "#e67e22", "replay": "#2980b9", "ours": "#16a085", "joint": "#7f8c8d"}
    for m in runs[0]:
        h = [np.mean([r[m]["history"][t]["macro_recall"] for r in runs]) for t in range(len(runs[0][m]["history"]))]
        ax[0].plot(range(len(h)), h, marker="o", label=m, color=colors.get(m), lw=2.5 if m == "ours" else 1.5)
        o = [np.mean([np.mean([r[m]["history"][t]["recall"][k] for k in BUILTIN_KEYS]) for r in runs])
             for t in range(len(runs[0][m]["history"]))]
        ax[1].plot(range(len(o)), o, marker="o", label=m, color=colors.get(m), lw=2.5 if m == "ours" else 1.5)
    ax[0].set_title("Macro recall over all classes seen so far"); ax[1].set_title("Recall on the 8 ORIGINAL identifiers")
    for a in ax:
        a.set_xlabel("incremental session"); a.set_ylim(0, 1.02); a.grid(alpha=.3); a.set_xticks(range(len(SESSIONS) + 1))
    ax[0].set_ylabel("recall"); ax[1].legend()
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)
    return True
