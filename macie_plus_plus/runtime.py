"""
runtime.py
==========
Wires the identifier registry, the versioned model store and the
class-incremental trainer into ONE object that the CLI and the web app share.

Everything stateful lives under a single ``data_dir`` so hosting on EC2 is just
"point MACIE_DATA_DIR at the EBS/EFS volume":

    <data_dir>/custom_identifiers.json     user-defined identifiers
    <data_dir>/models/                      versioned model store
    <data_dir>/macie_pp.db, s3/, reports/   (web app state)
"""

from __future__ import annotations
import os
import shutil
import threading
from typing import Callable, Optional

from . import registry as registry_mod
from . import registry as _r
from .detector import MaciePlusPlusDetector
from .gliner_backend import get_shared_extractor
from .ml import evalkit, predictor, trainer
from .ml.modelstore import ModelStore
from .ml.predictor import PACKAGE_MODEL_DIR, ClassifierService
from .registry import BACKGROUND, IdentifierRegistry, build_custom_spec

MIN_EXAMPLES = 5
MIN_HOLDOUT_EXAMPLES = 10
TARGET_ACCURACY = 0.80
MAX_FP_MEAN = 0.02          # average false-alarm rate on look-alike data
MAX_FP_WORST = 0.05         # worst single look-alike condition


class Runtime:
    def __init__(self, data_dir: str):
        self.data_dir = os.path.abspath(data_dir)
        os.makedirs(self.data_dir, exist_ok=True)
        self.models_dir = os.path.join(self.data_dir, "models")
        if not os.path.isdir(os.path.join(self.models_dir, "versions")):
            # first run: seed the writable store from the model shipped with the package
            shutil.copytree(PACKAGE_MODEL_DIR, self.models_dir, dirs_exist_ok=True)
        os.makedirs(os.path.join(self.models_dir, "versions"), exist_ok=True)
        self.registry: IdentifierRegistry = registry_mod.configure(self.data_dir)
        self.service: ClassifierService = predictor.configure_service(self.models_dir)
        self.store: ModelStore = self.service.store
        self._lock = threading.Lock()
        self.sync_registry_with_model()

    # ------------------------------------------------------------------ status
    def model_status(self) -> dict:
        b = self.service.bundle
        return {
            "available": self.service.is_available, "error": self.service.error,
            "version": self.service.version,
            "classes": [c for c in (b.model.classes if b else []) if c != BACKGROUND],
            "memory_samples": sum(len(v) for v in b.exemplars.values()) if b else 0,
            "versions": self.store.all_meta(),
        }

    def is_learning(self) -> bool:
        return self._lock.locked()

    # ---------------------------------------------------------------- learning
    def _true_accuracy(self, train_spec: dict, d: dict, bundle, hold: list, n_train: int,
                       measured_on_training: bool) -> dict:
        """Recall of the candidate model on values it never trained on, through the FULL pipeline
        (regex -> classifier -> tiers -> column logic [-> GLiNER]), in realistic file conditions."""
        reg = IdentifierRegistry(None)
        for sp in self.registry.custom_specs():
            if sp.key != train_spec["key"]:
                reg._custom[sp.key] = sp
        reg.add_custom(dict(d))
        svc = evalkit.StaticService(bundle)
        gl = get_shared_extractor()
        res = {}
        for name, use in (("rules_and_classifier", False), ("with_gliner", True)):
            if use and not gl.available:
                continue
            det = MaciePlusPlusDetector(mode="high_precision", registry=reg, service=svc,
                                        use_gliner=use, gliner=gl if use else None)
            res[name] = evalkit.evaluate_identifier(det, train_spec["key"], hold, label=train_spec["label"],
                                                    keywords=train_spec.get("keywords"))
            res[name]["false_positive"] = evalkit.evaluate_false_positives(det, train_spec["key"], d["examples"])
        best = res.get("with_gliner") or res["rules_and_classifier"]
        base = res["rules_and_classifier"]
        headline = best["with_context"]
        fp = best["false_positive"]
        # precision if look-alikes were as common as true values (a conservative stress test)
        precision = headline / (headline + fp["mean"]) if headline + fp["mean"] > 0 else 0.0
        fp_ok = fp["mean"] <= MAX_FP_MEAN and fp["max"] <= MAX_FP_WORST
        advice = []
        for lay in best["weak_layouts"]:
            advice.append(f"layout '{lay}' is recognised in under 80% of cases - add more examples of this layout")
        if best["without_context"] is not None and best["without_context"] < 0.8:
            advice.append("with no header/keyword nearby, values that look like ordinary numbers cannot be "
                          "told apart reliably; keep a header or keyword next to such data")
        if not fp_ok:
            advice.append(f"false alarms: {fp['worst'].replace('_', ' ')} is flagged {fp['max']:.1%} of the time "
                          f"(limit {MAX_FP_WORST:.0%}, mean limit {MAX_FP_MEAN:.0%}) - add negative examples of that kind "
                          "or more distinctive positive examples")
        if "with_gliner" in res and res["with_gliner"]["false_positive"]["mean"] > base["false_positive"]["mean"] + 0.005:
            advice.append("GLiNER raised false alarms for this identifier; raise MACIE_GLINER_THRESHOLD")
        return {
            "target": TARGET_ACCURACY, "headline": headline, "false_positive": fp, "precision_estimate": round(precision, 4),
            "recall_ok": headline >= TARGET_ACCURACY, "fp_ok": fp_ok,
            "passed": headline >= TARGET_ACCURACY and fp_ok,
            "measured_on": "training examples (optimistic - give 10+ examples for a true held-out figure)"
                           if measured_on_training else "held-out examples never used for training",
            "n_train": n_train, "n_heldout": len(hold),
            "gliner_used": "with_gliner" in res, "gliner": gl.status(),
            "rules_and_classifier": base, "with_gliner": res.get("with_gliner"),
            "advice": advice,
        }

    def learn(self, spec_dict: dict, log: Callable[[str], None] = print, force: bool = False,
              seed: int = 0, **overrides) -> dict:
        """Add ONE new identifier via class-incremental learning, MEASURE its true accuracy, and
        promote it only if (a) old identifiers did not degrade and (b) held-out recall >= 80 %.

        With >= 10 examples the examples are split (stratified by layout): pass 1 trains on ~75 %
        and measures on the rest; if it passes, pass 2 retrains on everything for the promoted model.
        Returns the report (report["true_accuracy"] holds the evidence)."""
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("another learning session is already running")
        try:
            spec = build_custom_spec(spec_dict)            # raises ValueError on bad input
            if spec.key in self.registry:
                raise ValueError(f"identifier '{spec.key}' already exists")
            if len(spec.examples) < MIN_EXAMPLES:
                raise ValueError(f"provide at least {MIN_EXAMPLES} example values (20+ is better)")
            if not self.service.is_available:
                raise RuntimeError("no base model available - run scripts/train_base_model.py first")
            bundle = self.store.load(self.store.current_version())
            if spec.key in bundle.model.classes:
                raise ValueError(f"model already contains a class named {spec.key}")
            full = {"key": spec.key, "label": spec.label, "examples": spec.examples,
                    "negatives": spec.negatives, "keywords": spec.keywords,
                    "regex": spec.regex_source, "checksum": spec.checksum}
            d = dict(spec_dict)
            d["regex"] = spec.regex_source
            overrides = {**overrides, "no_internal_holdout": True}
            can_split = len(spec.examples) >= MIN_HOLDOUT_EXAMPLES
            if can_split:
                tr, hold = evalkit.split_holdout(spec.examples, seed=seed)
                if not hold or len(tr) < MIN_EXAMPLES:
                    can_split = False
            if can_split:
                log(f"[learn] pass 1: training on {len(tr)} examples, holding out {len(hold)} for true accuracy")
                new_bundle, report = trainer.add_identifiers(bundle, [{**full, "examples": tr}], seed=seed, log=log, **overrides)
                d1 = {**d}
                d1["examples"] = tr
                acc = self._true_accuracy(full, d1, new_bundle, hold, len(tr), False)
            else:
                new_bundle, report = trainer.add_identifiers(bundle, [full], seed=seed, log=log, **overrides)
                acc = self._true_accuracy(full, d, new_bundle, list(spec.examples), len(spec.examples), True)
                acc["advice"].insert(0, f"only {len(spec.examples)} examples - add {MIN_HOLDOUT_EXAMPLES}+ "
                                        "(synthetic or anonymised, all layouts) to get a true held-out accuracy")
            log(f"[learn] recall {acc['headline']:.1%} (target {TARGET_ACCURACY:.0%}), false alarms {acc['false_positive']['mean']:.1%} "
                f"-> {'PASS' if acc['passed'] else 'BELOW TARGET'}")
            gate_acc = acc["fp_ok"] and (acc["recall_ok"] or not can_split)   # recall needs held-out data; false alarms do not
            if report["accepted"] and gate_acc and can_split:
                log("[learn] pass 2: retraining on ALL examples for the promoted model")
                b2, r2 = trainer.add_identifiers(bundle, [full], seed=seed, log=log, **overrides)
                if r2["accepted"]:
                    new_bundle, report = b2, r2
            report["true_accuracy"] = acc
            report["parent_version"] = bundle.version
            ok = report["accepted"] and gate_acc
            if ok or force:
                vid = self.store.save(new_bundle, note=f"added identifier {spec.key}", make_current=True)
                d["learned_in_version"] = vid
                d["true_accuracy"] = {"headline": acc["headline"], "passed": acc["passed"],
                                      "n_heldout": acc["n_heldout"]}
                self.registry.add_custom(d)
                self.service.reload()
                report.update(version=vid, promoted=True)
                log(f"[learn] promoted model {vid}; '{spec.key}' is now active")
            else:
                why = report["decision"] if not report["accepted"] else (
                    (f"recall {acc['headline']:.1%} is below the {TARGET_ACCURACY:.0%} target" if not acc["recall_ok"] else
                    f"false-alarm rate too high ({acc['false_positive']['worst']}: {acc['false_positive']['max']:.1%})"))
                vid = self.store.save(new_bundle, note=f"REJECTED session for {spec.key}", make_current=False)
                report.update(version=vid, promoted=False, decision=why)
                log(f"[learn] kept {vid} for inspection but did NOT promote it ({why})")
            return report
        finally:
            self._lock.release()

    # --------------------------------------------------------- version control
    def sync_registry_with_model(self) -> None:
        """Deactivate learned identifiers the active model does not know (after a rollback)."""
        b = self.service.bundle
        if not b:
            return
        for spec in self.registry.custom_specs():
            if spec.key not in b.model.classes and spec.active:
                self.registry.update_custom(spec.key, active=False)

    def activate_version(self, version: str) -> None:
        """Make ``version`` current (rollback or roll-forward)."""
        with self._lock:
            self.store.set_current(version)
            self.service.reload()
            b = self.service.bundle
            for spec in self.registry.custom_specs():
                should = spec.key in b.model.classes
                if spec.active != should:
                    self.registry.update_custom(spec.key, active=should)

    def remove_identifier(self, key: str) -> None:
        """Deactivate a learned identifier (its class stays in the model until the next
        rebuild but is never proposed or reported)."""
        self.registry.update_custom(key, active=False)

    def set_identifier_active(self, key: str, active: bool) -> None:
        b = self.service.bundle
        if active and b and key not in b.model.classes:
            raise ValueError("the active model version does not contain this identifier")
        self.registry.update_custom(key, active=active)


_RUNTIME: Optional[Runtime] = None
_RT_LOCK = threading.Lock()


def init_runtime(data_dir: Optional[str] = None) -> Runtime:
    global _RUNTIME
    with _RT_LOCK:
        data_dir = data_dir or os.environ.get("MACIE_DATA_DIR") or os.path.join(os.getcwd(), "macie_pp_data")
        _RUNTIME = Runtime(data_dir)
        return _RUNTIME


def get_runtime() -> Runtime:
    global _RUNTIME
    with _RT_LOCK:
        if _RUNTIME is None:
            data_dir = os.environ.get("MACIE_DATA_DIR") or os.path.join(os.getcwd(), "macie_pp_data")
            _RUNTIME = Runtime(data_dir)
        return _RUNTIME
