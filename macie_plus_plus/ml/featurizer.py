"""
featurizer.py
=============
Turns a candidate span + its surrounding text into a sparse binary vector via
the hashing trick (fixed dimension, stable hash).

Why this matters for class-incremental learning
-----------------------------------------------
The input space is *fixed* and *class-agnostic*: every token describes the
string's shape, its characters, generic checksum properties, and the words
around it - nothing refers to a specific identifier. A brand-new identifier
therefore needs no new input column and no new code path; only the output
head grows. (The previous model embedded a per-type ``id_type_code`` feature
and a per-type ``has_real_checksum`` flag, which made it impossible to add a
class without rebuilding everything.)

Hashing uses zlib.crc32 - deterministic across processes and machines, unlike
Python's salted ``hash()``.
"""

from __future__ import annotations
import re
import unicodedata
import zlib
from typing import Iterable, Sequence

import numpy as np
from scipy import sparse

from ..validators import verhoeff_checksum_valid, luhn_checksum_valid, gstin_checksum_valid

HASH_DIM = 8192
CONTEXT_WINDOW = 80          # characters kept on each side of the candidate
_SEPS = " -/._"


def _is_word_char(ch: str) -> bool:
    # Indic vowel signs are category M*, which str.isalnum()/\w do NOT cover -
    # without this, Hindi words would be shredded into single letters.
    return ch.isalnum() or unicodedata.category(ch)[0] == "M"


def tokenize(s: str) -> list[str]:
    toks, cur = [], []
    for ch in s:
        if _is_word_char(ch):
            cur.append(ch)
        elif cur:
            toks.append("".join(cur))
            cur = []
    if cur:
        toks.append("".join(cur))
    out = []
    for t in toks:
        tl = t.lower()
        if tl.isdigit():
            out.append(f"<n{min(len(tl), 8)}>")
        elif any(c.isdigit() for c in tl):
            out.append("<mix>")
        else:
            out.append(tl)
    return out


def _kind(ch: str) -> str:
    if ch.isascii() and ch.isalpha():
        return "A"
    if ch.isascii() and ch.isdigit():
        return "D"
    return ch


def _rle(s: str) -> str:
    out, prev, n = [], None, 0
    for ch in s:
        k = _kind(ch)
        if k == " ":
            k = "_"
        if k == prev:
            n += 1
        else:
            if prev is not None:
                out.append(f"{prev}{n}")
            prev, n = k, 1
    if prev is not None:
        out.append(f"{prev}{n}")
    return "".join(out)


def _entropy(s: str) -> float:
    if not s:
        return 0.0
    from math import log2
    freq: dict[str, int] = {}
    for c in s:
        freq[c] = freq.get(c, 0) + 1
    n = len(s)
    return -sum((c / n) * log2(c / n) for c in freq.values())


def _script_tokens(s: str) -> list[str]:
    out = set()
    for ch in s:
        o = ord(ch)
        if 0x0900 <= o <= 0x097F:
            out.add("scr:deva")
        elif 0x0A80 <= o <= 0x0AFF:
            out.add("scr:gujr")
        elif 0x0980 <= o <= 0x09FF:
            out.add("scr:beng")
        elif 0x0B80 <= o <= 0x0BFF:
            out.add("scr:taml")
    return list(out)


def span_tokens(text: str, start: int, end: int, window: int = CONTEXT_WINDOW) -> list[str]:
    v = text[start:end]
    vs = re.sub(r"[\s\-\./]", "", v)
    vu = vs.upper()
    toks: list[str] = []

    # ---- the candidate string itself --------------------------------------------
    toks.append("S:" + _rle(vu))
    toks.append("SR:" + _rle(v))
    kinds = "".join(_kind(c) if _kind(c) in "AD" else "x" for c in vu)
    toks.append(f"len:{len(vu)}")
    toks.append(f"rawlen:{min(len(v), 40)}")
    nsep = sum(1 for c in v if c in _SEPS)
    toks.append(f"nsep:{min(nsep, 5)}")
    for c in set(v):
        if c in _SEPS or (not c.isalnum()):
            toks.append("sep:" + ("sp" if c == " " else c))
    for i in range(max(len(kinds) - 2, 0)):
        toks.append("t3:" + kinds[i:i + 3])
    for i, c in enumerate(vu[:8]):
        toks.append(f"c{i}:{c}")
        toks.append(f"k{i}:{_kind(c)}")
    for i in range(2):
        if len(vu) > i:
            toks.append(f"e{i}:{vu[-1 - i]}")
    lead = re.match(r"[A-Z]+", vu)
    if lead:
        L = lead.group(0)
        for k in range(1, min(len(L), 4) + 1):
            toks.append(f"pre{k}:{L[:k]}")
    dlead = re.match(r"[0-9]+", vu)
    if dlead:
        D = dlead.group(0)
        for k in range(1, min(len(D), 3) + 1):
            toks.append(f"dpre{k}:{D[:k]}")
    trail = re.search(r"[A-Z]+$", vu)
    if trail:
        toks.append("post1:" + trail.group(0)[-1])
    if vs.isalpha():
        toks.append("case:" + ("U" if vs.isupper() else "l" if vs.islower() else "M"))
    else:
        letters = [c for c in vs if c.isalpha()]
        if letters:
            toks.append("case:" + ("U" if all(c.isupper() for c in letters)
                                   else "l" if all(c.islower() for c in letters) else "M"))
    toks.append(f"ent:{int(_entropy(vu) * 2)}")

    digits = re.sub(r"\D", "", vu)
    if digits:
        toks.append(f"nd:{min(len(set(digits)), 10)}")
        if len(set(digits)) == 1 and len(digits) >= 4:
            toks.append("rep")
        if digits in "01234567890123456789" or digits in "98765432109876543210":
            toks.append("seq")
    # class-agnostic checksum properties of the string (emitted as several
    # variants so this strong, deterministic signal is not drowned by ~90 other tokens)
    ck_start = len(toks)
    if vu.isdigit():
        if len(vu) == 12:
            toks.append(f"ck:vh{int(verhoeff_checksum_valid(vu))}")
        if 13 <= len(vu) <= 19:
            toks.append(f"ck:luhn{int(luhn_checksum_valid(vu))}")
        if len(vu) in (8, 9, 10, 11):
            toks.append(f"ck:luhn{int(luhn_checksum_valid(vu))}")
    elif len(vu) == 15 and vu.isalnum():
        toks.append(f"ck:gst{int(gstin_checksum_valid(vu))}")
    for t in list(toks[ck_start:]):
        for j in range(4):
            toks.append(f"{t}#{j}")
        toks.append(f"{t}|{_rle(vu)}")

    # ---- the surrounding text ----------------------------------------------------
    left = text[max(0, start - window):start]
    right = text[end:end + window]
    lw = tokenize(left)[-8:]
    rw = tokenize(right)[:8]
    for k, w in enumerate(reversed(lw)):
        if k < 3:
            toks.append(f"L{k + 1}:{w}")
        toks.append(f"Lw:{w}")
        if k < 4 and len(w) >= 4 and not w.startswith("<"):
            for j in range(len(w) - 2):
                toks.append(f"Lc:{w[j:j + 3]}")
    for k, w in enumerate(rw):
        if k < 3:
            toks.append(f"R{k + 1}:{w}")
        toks.append(f"Rw:{w}")
        if k < 4 and len(w) >= 4 and not w.startswith("<"):
            for j in range(len(w) - 2):
                toks.append(f"Rc:{w[j:j + 3]}")
    if len(lw) >= 2:
        toks.append(f"Lb:{lw[-2]}_{lw[-1]}")
    if len(rw) >= 2:
        toks.append(f"Rb:{rw[0]}_{rw[1]}")
    toks.append("pc:" + (left[-1:] if left[-1:] and not left[-1:].isalnum() else "w") .replace(" ", "sp").replace("\n", "nl"))
    toks.append("nc:" + (right[:1] if right[:1] and not right[:1].isalnum() else "w").replace(" ", "sp").replace("\n", "nl"))
    line_left = left.rsplit("\n", 1)[-1]
    line_right = right.split("\n", 1)[0]
    if not line_left.strip() and not line_right.strip():
        toks.append("alone")
    if not lw:
        toks.append("noL")
    if not rw:
        toks.append("noR")
    toks.extend(_script_tokens(left + right))
    return toks


def hash_tokens(tokens: Iterable[str], dim: int = HASH_DIM) -> np.ndarray:
    return np.fromiter({zlib.crc32(t.encode("utf-8")) % dim for t in tokens}, dtype=np.int32)


def featurize_spans(spans: Sequence[tuple], dim: int = HASH_DIM) -> sparse.csr_matrix:
    """spans: sequence of (text, start, end). Returns an (n, dim) CSR matrix."""
    indptr = [0]
    indices: list[np.ndarray] = []
    for text, s, e in spans:
        idx = hash_tokens(span_tokens(text, s, e), dim)
        indices.append(idx)
        indptr.append(indptr[-1] + len(idx))
    if not indices:
        return sparse.csr_matrix((0, dim), dtype=np.float32)
    ind = np.concatenate(indices)
    data = np.ones(len(ind), dtype=np.float32)
    return sparse.csr_matrix((data, ind, np.array(indptr, dtype=np.int64)), shape=(len(spans), dim))


# ---- sample <-> span helpers (exemplar memory stores raw samples) ----------------

def sample_to_span(sample: dict) -> tuple:
    l = sample.get("l", "")[-CONTEXT_WINDOW:]
    v = sample["v"]
    r = sample.get("r", "")[:CONTEXT_WINDOW]
    return (l + v + r, len(l), len(l) + len(v))


def featurize_samples(samples: Sequence[dict], dim: int = HASH_DIM) -> sparse.csr_matrix:
    return featurize_spans([sample_to_span(s) for s in samples], dim)
