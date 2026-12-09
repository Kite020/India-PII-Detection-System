"""Regression tests for user-defined identifiers: formats the examples did not show, bare values
(CSV columns), and recall in the default (high_precision) mode."""
import random, re, tempfile
from macie_plus_plus.detector import MaciePlusPlusDetector
from macie_plus_plus.registry import infer_regex_from_examples
from macie_plus_plus.runtime import Runtime


def _rx(ex):
    return re.compile("(?<![A-Za-z0-9])(?:" + infer_regex_from_examples(ex) + ")(?![A-Za-z0-9])", re.I)


def test_inferred_regex_tolerates_separators_and_length_variation():
    rx = _rx(["MRN-1234567", "MRN0012345", "MRN 7654321", "MRN-998877"])
    for good in ["MRN-1234567", "MRN 1234567", "MRN1234567", "MRN-123-4567", "MRN-12345678", "MRN-12345"]:
        assert rx.fullmatch(good), good
    for bad in ["MRX1234567", "MRN-1", "1234567"]:
        assert not rx.fullmatch(bad), bad
    ph = _rx(["9876543210", "7001234567", "8123456789"])
    for good in ["98765 43210", "+919876543210", "09876543210", "98765-43210", "987-654-3210"]:
        assert ph.fullmatch(good), good
    assert not ph.fullmatch("98765432")


def test_many_layouts_fall_back_instead_of_failing():
    ex = ["A1", "B22", "C-333", "DD4444", "5E", "66-F", "G7H8", "9-I-9", "JJ", "kk-kk-kk"]
    assert infer_regex_from_examples(ex)


def test_learned_identifiers_are_detected_in_the_default_mode():
    rng = random.Random(3)
    D = lambda n: "".join(rng.choice("0123456789") for _ in range(n))
    rt = Runtime(tempfile.mkdtemp())
    rep = rt.learn({"key": "MRN", "label": "Medical Record Number", "keywords": {"en": ["MRN", "medical record number"]},
                    "examples": [rng.choice(["MRN-" + D(7), "MRN" + D(7), "MRN-" + D(6), "MRN " + D(8)]) for _ in range(12)]},
                   log=lambda s: None, seed=2)
    assert rep["promoted"]
    det = MaciePlusPlusDetector(mode="high_precision")
    vals = [rng.choice(["MRN-" + D(7), "MRN " + D(7), "MRN" + D(8), "MRN-" + D(3) + "-" + D(4)]) for _ in range(200)]
    bare = "id,name,mrn,city\n" + "\n".join(f"{i},Priya Nair,{v},Pune" for i, v in enumerate(vals))
    kw = "\n".join(f"Medical record number: {v}" for v in vals)
    for text in (bare, kw):
        found = sum(1 for f in det.scan(text) if f.id_type == "MRN")
        assert found / len(vals) >= 0.85, found / len(vals)
    # ...without turning ordinary numbers into MRNs
    noise = "\n".join(f"Order ID: {D(10)} amount {D(5)}.00 PIN {D(6)}" for _ in range(100))
    assert not [f for f in det.scan(noise) if f.id_type == "MRN"]
