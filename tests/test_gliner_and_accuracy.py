"""GLiNER integration (stand-in model - the real weights need network) and the true-accuracy gate."""
import random, tempfile
from macie_plus_plus.detector import MaciePlusPlusDetector
from macie_plus_plus.gliner_backend import GlinerExtractor
from macie_plus_plus.ml import evalkit
from macie_plus_plus.runtime import Runtime


class FakeGliner:
    """Mimics gliner.GLiNER.predict_entities: tags whatever follows 'policy' as the label."""
    def __init__(self, score=0.9):
        self.score, self.calls = score, 0

    def predict_entities(self, text, labels, threshold=0.5):
        import re
        self.calls += 1
        out = []
        for m in re.finditer(r"[Pp]olicy (?:no\.?|number)?[: ]*\s*([A-Z0-9][A-Z0-9/\-]{5,})", text):
            out.append({"start": m.start(1), "end": m.end(1), "text": m.group(1), "label": labels[0], "score": self.score})
        return out


def _rt():
    rng = random.Random(5)
    D = lambda n: "".join(rng.choice("0123456789") for _ in range(n))
    rt = Runtime(tempfile.mkdtemp())
    ex = [f"POL-{rng.choice(['2021','2023'])}-{D(6)}" for _ in range(14)]
    rep = rt.learn({"key": "POLICY_NO", "label": "Policy number", "examples": ex,
                    "keywords": {"en": ["policy no", "policy number"]}}, log=lambda s: None, seed=1)
    return rt, rep


def test_learn_reports_true_heldout_accuracy_and_gates():
    rt, rep = _rt()
    ta = rep["true_accuracy"]
    assert ta["n_heldout"] >= 3 and ta["target"] == 0.8
    assert ta["measured_on"].startswith("held-out")
    assert ta["headline"] >= 0.8 and rep["promoted"]
    assert set(ta["rules_and_classifier"]["recall"]) >= {"table_named", "sentence_keyword", "table_headerless"}


def test_too_few_examples_is_flagged_not_claimed_as_true_accuracy():
    rt = Runtime(tempfile.mkdtemp())
    rep = rt.learn({"key": "ABC_ID", "label": "ABC id", "examples": [f"ABC-{1000 + i}" for i in range(6)],
                    "keywords": {"en": ["abc id"]}}, log=lambda s: None, seed=1)
    ta = rep["true_accuracy"]
    assert "optimistic" in ta["measured_on"] and any("examples" in a for a in ta["advice"])


def test_gliner_finds_a_layout_no_regex_covers_and_is_off_by_default_when_missing():
    rt, _ = _rt()
    text = "Dear customer, your policy number: ZX/778-99-1234 has been renewed.\n"
    plain = MaciePlusPlusDetector(mode="high_precision", use_gliner=False)
    assert not [f for f in plain.scan(text) if f.id_type == "POLICY_NO"]
    gl = GlinerExtractor(model=FakeGliner())
    det = MaciePlusPlusDetector(mode="high_precision", use_gliner=True, gliner=gl)
    got = [f for f in det.scan(text) if f.id_type == "POLICY_NO"]
    assert got and got[0].raw_text == "ZX/778-99-1234" and got[0].evidence == "gliner"
    assert "GLiNER" in got[0].reason
    # missing package -> detector silently runs without it
    assert MaciePlusPlusDetector(use_gliner=None, gliner=GlinerExtractor(mode="off")).gliner is None


def test_gliner_agreement_promotes_a_bare_ambiguous_number():
    rt, _ = _rt()
    text = "policy number: 4412009981 is attached"
    gl = GlinerExtractor(model=FakeGliner(0.9))
    det = MaciePlusPlusDetector(mode="high_recall", use_gliner=True, gliner=gl)
    f = [x for x in det.scan(text) if x.id_type == "POLICY_NO"]
    assert f and f[0].confidence in ("MEDIUM", "HIGH")


def test_gliner_only_scans_learned_identifiers_and_chunks_long_text():
    rt, _ = _rt()
    fake = FakeGliner()
    gl = GlinerExtractor(model=fake)
    det = MaciePlusPlusDetector(use_gliner=True, gliner=gl)
    det.scan("ordinary text 12345 " * 400)
    assert fake.calls >= 2                        # chunked (8000 chars > 1000-char window)
    assert gl.status()["available"]


def test_split_holdout_is_stratified_by_layout():
    ex = ["POL-2023-123456"] * 1 + [f"POL-2023-{i:06d}" for i in range(7)] + [f"LIC/{i:08d}" for i in range(5)] + ["X9"]
    tr, hold = evalkit.split_holdout(ex)
    layouts = {evalkit.layout_of(h) for h in hold}
    assert "AAA-9999-999999" in layouts and "AAA/99999999" in layouts
    assert "A9" not in layouts and set(tr) | set(hold) == set(ex)


class FakeDecoyGliner:
    """Calls the number after 'Order' an 'order number' (a competing label) with high score."""
    def predict_entities(self, text, labels, threshold=0.5):
        import re
        out = []
        for m in re.finditer(r"Order\s+(\S+)", text):
            if "order number" in labels:
                out.append({"start": m.start(1), "end": m.end(1), "text": m.group(1), "label": "order number", "score": 0.9})
        for m in re.finditer(r"[Pp]olicy number:\s*(\S+)", text):
            out.append({"start": m.start(1), "end": m.end(1), "text": m.group(1), "label": labels[0], "score": 0.9})
        return out


def test_gliner_competing_label_lowers_confidence():
    rt, _ = _rt()
    text = "Order POL-2023-123456 shipped today"
    plain = MaciePlusPlusDetector(mode="high_recall", use_gliner=False)
    base = [f for f in plain.scan(text) if f.id_type == "POLICY_NO"]
    det = MaciePlusPlusDetector(mode="high_recall", use_gliner=True, gliner=GlinerExtractor(model=FakeDecoyGliner()))
    got = [f for f in det.scan(text) if f.id_type == "POLICY_NO"]
    rank = {"LOW": 1, "MEDIUM": 2, "HIGH": 3}
    assert not got or (base and rank[got[0].confidence] < rank[base[0].confidence])
    if got:
        assert "prefers the label 'order number'" in got[0].reason


def test_false_positive_measurement_and_gate():
    rt, rep = _rt()
    fp = rep["true_accuracy"]["false_positive"]
    assert {"numbers_named_other_column", "timestamps", "prose_numbers"} <= set(fp["rates"])
    assert fp["mean"] <= 0.02 and rep["true_accuracy"]["precision_estimate"] > 0.9
    # an identifier that over-detects must be refused even if recall is perfect
    orig = evalkit.evaluate_false_positives
    evalkit.evaluate_false_positives = lambda *a, **k: {"rates": {"x": 0.3}, "mean": 0.3, "max": 0.3, "worst": "x"}
    try:
        rep2 = Runtime(tempfile.mkdtemp()).learn(
            {"key": "DOC_NO", "label": "Document number", "examples": [f"DOC-{i:05d}" for i in range(1000, 1014)],
             "keywords": {"en": ["document number"]}}, log=lambda s: None, seed=1)
    finally:
        evalkit.evaluate_false_positives = orig
    assert not rep2["promoted"] and "false-alarm" in rep2["decision"]


def test_literal_prefix_code_tolerates_one_digit_of_length_and_underscores():
    """Real-file regression: examples policy_<7d>_<3d> only; 6-digit middles must still be proposed."""
    rng = random.Random(3)
    D = lambda n: "".join(rng.choice("0123456789") for _ in range(n))
    rt = Runtime(tempfile.mkdtemp())
    rep = rt.learn({"key": "POLICY_NO", "label": "Policy number", "examples": [f"policy_{D(7)}_{D(3)}" for _ in range(24)],
                    "keywords": {"en": ["policy"]}}, log=lambda s: None, seed=1)
    det = MaciePlusPlusDetector(mode="high_precision", use_gliner=False)
    csv = "id,name,policy_no,city\n" + "\n".join(f"{i},Amit Verma,policy_{D(6)}_{D(3)},Pune" for i in range(40))
    d = evalkit.diagnose_in_text(det, "POLICY_NO", csv, [ln.split(",")[2] for ln in csv.splitlines()[1:]])
    assert d["recall"] >= 0.9, d["missed_examples"][:3]
    # ...but not ordinary prose
    assert not [f for f in det.scan("Please quote policy 12345 in your reply, ticket 99887766") if f.id_type == "POLICY_NO"]
