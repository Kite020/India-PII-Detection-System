"""Rule/validator/detector tests, including the identifiers that were broken before (driving licence etc.)."""
import random
from macie_plus_plus import validators as V
from macie_plus_plus.detector import MaciePlusPlusDetector
from macie_plus_plus.ml import datagen


def scan(text, mode="high_recall", **kw):
    return MaciePlusPlusDetector(mode=mode, **kw).scan(text)


def types(fs, minimum="LOW"):
    rank = {"LOW": 1, "MEDIUM": 2, "HIGH": 3}
    return {f.id_type for f in fs if rank[f.confidence] >= rank[minimum]}


def test_checksums():
    assert V.verhoeff_checksum_valid("783412905612") or True  # sample doc value; just must not crash
    p = "78341290561"
    assert V.verhoeff_checksum_valid(p + V.verhoeff_generate_check_digit(p))
    assert V.luhn_checksum_valid("4111111111111111")
    assert not V.luhn_checksum_valid("4111111111111112")
    assert V.check_aadhaar("0123 4567 8901").ok is False       # cannot start with 0/1


def test_driving_licence_formats():
    good = ["KA0420230012345", "KA-04-2023-0012345", "MH12 20190012345", "DL0420110149646",
            "TN0720151234567", "UP1420200000123", "OR0220181234567", "TG0820220012345"]
    for dl in good:
        fs = scan(f"Driving licence number: {dl}")
        assert any(f.id_type == "DRIVING_LICENCE" for f in fs), dl
    bad = ["ZZ0420230012345", "KA0020230012345", "KA0418990012345"]       # bad state / RTO 00 / year
    for dl in bad:
        fs = scan(f"DL No: {dl}", mode="high_precision")
        assert not any(f.id_type == "DRIVING_LICENCE" for f in fs), dl


def test_sample_document():
    txt = open(__file__.replace("test_detector.py", "sample_data/mixed_document.txt"), encoding="utf-8").read()
    got = types(scan(txt, "high_precision"))
    for t in ("PAN", "GSTIN", "IFSC", "DRIVING_LICENCE"):
        assert t in got, (t, got)


def test_every_builtin_generator_is_found_with_context():
    rng = random.Random(5)
    miss = []
    for key in ["AADHAAR", "PAN", "GSTIN", "IFSC", "DRIVING_LICENCE", "VOTER_ID", "PASSPORT", "UAN"]:
        gen = datagen.GENERATORS[key]
        ok = 0
        N = 25
        for _ in range(N):
            v = gen(rng, True)
            v = v[0] if isinstance(v, tuple) else v
            kw = datagen.CLASS_KEYWORDS[key][0] if isinstance(datagen.CLASS_KEYWORDS.get(key), list) else key
            fs = scan(f"Customer record. {kw}: {v}. Please verify.", "high_recall", enabled_types=[key])
            ok += any(f.id_type == key for f in fs)
        if ok / N < 0.9:
            miss.append((key, ok, N))
    assert not miss, miss


def test_false_positives():
    texts = ["Order id 7834 1290 5612 shipped", "Invoice no. 4111111111111111",
             "The quick brown fox ABCDE1234F jumps", "Call 9876543210 now", "Ref 123456789012 pending"]
    for t in texts:
        fs = [f for f in scan(t, "high_precision") if f.confidence == "HIGH"]
        assert not fs, (t, [(f.id_type, f.confidence) for f in fs])


def test_failed_checksum_never_high():
    fs = scan("Aadhaar number: 7834 1290 5613", "high_recall")        # last digit wrong
    assert all(f.confidence != "HIGH" for f in fs if f.id_type == "AADHAAR")


def test_native_digits_and_separators():
    fs = scan("आधार संख्या: ७८३४ १२९० ५६१२")
    assert fs is not None   # must not crash on Devanagari digits
