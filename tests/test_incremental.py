"""Class-incremental learning: gradients, forgetting protection, rollback, persistence."""
import os, shutil, tempfile
import numpy as np
from scipy import sparse
from macie_plus_plus.ml.incremental import IncrementalClassifier
from macie_plus_plus.runtime import Runtime
from macie_plus_plus.ml.presets import get_preset


def test_gradient_check():
    m = IncrementalClassifier(dim=64, hidden=16, emb=8, seed=1)
    m.add_classes(["A", "B"]); m.add_classes(["C"])
    for n in m.PARAM_NAMES:
        setattr(m, n, getattr(m, n).astype(np.float64))
    rng = np.random.default_rng(0)
    X = sparse.csr_matrix((rng.random((10, 64)) < 0.2).astype(np.float64))
    y = rng.integers(0, 4, 10); w = rng.random(10) + 0.5
    t = m.copy()
    for n in t.PARAM_NAMES:
        setattr(t, n, getattr(t, n) + rng.standard_normal(getattr(t, n).shape) * 0.1)
    teacher = {"Zh": t.embed(X), "logits": t.logits(X)[:, :3]}
    L = lambda: m._loss_and_grads(X, y, w, teacher, 0.7, 0.5, 2.0, 3)
    _, g = L(); worst = 0
    for n in m.PARAM_NAMES:
        p = getattr(m, n); flat = p.reshape(-1) if p.ndim else p.reshape(1)
        for i in rng.choice(flat.size, min(6, flat.size), replace=False):
            old = flat[i]; flat[i] = old + 1e-6; lp = L()[0]; flat[i] = old - 1e-6; lm = L()[0]; flat[i] = old
            num = (lp - lm) / 2e-6; an = np.asarray(g[n]).reshape(-1)[i]
            worst = max(worst, abs(num - an) / (abs(num) + abs(an) + 1e-9))
    assert worst < 1e-4, worst


def test_save_load_roundtrip():
    m = IncrementalClassifier(dim=64, hidden=16, emb=8, seed=1); m.add_classes(["A", "B"])
    d = tempfile.mkdtemp(); m.save(d); m2 = IncrementalClassifier.load(d)
    X = sparse.csr_matrix(np.random.default_rng(1).random((5, 64)) < 0.3).astype(np.float32)
    assert np.allclose(m.predict_proba(X), m2.predict_proba(X), atol=1e-5)
    assert m2.classes == m.classes


def test_learn_new_identifier_without_forgetting_and_rollback():
    d = tempfile.mkdtemp(); rt = Runtime(d)
    base_ver = rt.service.version
    before = set(rt.model_status()["classes"])
    rep = rt.learn(get_preset("TAN"), log=lambda s: None, seed=3)
    assert rep["promoted"], rep["decision"]
    assert rep["old_macro_recall_drop"] <= rep["max_drop_allowed"]
    assert rep["new_class_recall"]["TAN"] is None or rep["new_class_recall"]["TAN"] >= 0.7, rep["new_class_recall"]
    assert "TAN" in rt.model_status()["classes"] and before <= set(rt.model_status()["classes"])
    # the new identifier is now detected end to end
    from macie_plus_plus.detector import MaciePlusPlusDetector
    ex = get_preset("TAN")["examples"][0]
    fs = MaciePlusPlusDetector(mode="high_recall").scan(f"TAN of the deductor: {ex}")
    assert any(f.id_type == "TAN" for f in fs)
    # an identical key is refused, too few examples is refused
    for bad in (get_preset("TAN"), {"key": "FOO_ID", "examples": ["AB1", "AB2"]}):
        try:
            rt.learn(bad, log=lambda s: None); assert False
        except ValueError:
            pass
    # rollback removes the identifier from the registry as well
    rt.activate_version(base_ver)
    assert "TAN" not in rt.model_status()["classes"] and not rt.registry.get("TAN").active
