"""
registry.py
===========
The identifier registry: ONE place that knows every identifier the system can
detect - the 8 built-in Indian identifiers plus any number of user-defined
("learned") identifiers added later through class-incremental learning.

Each identifier is an ``IdentifierSpec``:

    patterns    candidate regex(es) - deliberately loose, they only *propose*
    check       validator returning ValidationResult (checksum / structure)
    keywords    multilingual context words
    ...

Custom identifiers are persisted to ``<data_dir>/custom_identifiers.json`` so
they survive restarts and can live on an EBS/EFS volume on EC2.

A custom identifier needs only *example values* (a regex is optional). If no
regex is given one is inferred from the examples' character-class structure,
see ``infer_regex_from_examples``.
"""

from __future__ import annotations
import datetime as _dt
import json
import os
import re
import threading
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Optional

from . import validators as V
from .context_keywords import CONTEXT_KEYWORDS

BACKGROUND = "__NONE__"          # the "not one of our identifiers" class of the ML model
_KEY_RE = re.compile(r"^[A-Z][A-Z0-9_]{1,39}$")

# OCR-tolerant "digit position" class: a scanned form may print 0 as O, 1 as I...
_D = r"[0-9OoDIl|SsBZG]"
_G = r"(?<![A-Za-z0-9])"          # not preceded by an alphanumeric
_E = r"(?![A-Za-z0-9])"           # not followed by an alphanumeric


def _strip_upper(raw: str) -> str:
    return re.sub(r"[\s\-\./]", "", raw).upper()


def _strip_nodash(raw: str) -> str:
    return re.sub(r"[\s\-]", "", raw).upper()


@dataclass
class IdentifierSpec:
    key: str
    label: str
    description: str
    category: str
    patterns: list
    check: Callable[[str], V.ValidationResult]
    normalize: Callable[[str], str]
    has_real_checksum: bool
    keywords: dict
    builtin: bool = True
    ocr_positions: Optional[set] = None
    active: bool = True
    regex_source: str = ""
    examples: list = field(default_factory=list)
    negatives: list = field(default_factory=list)
    checksum: str = ""
    ignore_values: set = field(default_factory=set)
    created_at: str = ""
    learned_in_version: str = ""
    case_sensitive: bool = False
    core_rx: object = None                      # compiled value regex (custom identifiers)
    _rand_cache: dict = field(default_factory=dict, repr=False)

    def random_match_rate(self, n_chars: int, trials: int = 120) -> float:
        """How often a random digit string of this length fits the learned format. Close to 1 means
        'a plain number of this length' already matches, so seeing many such values in a column says
        nothing about the identifier (used by the column-level vote)."""
        if self.core_rx is None:
            return 0.0
        r = self._rand_cache.get(n_chars)
        if r is None:
            import random as _r
            g = _r.Random(n_chars * 7919)
            hit = sum(1 for _ in range(trials)
                      if self.core_rx.fullmatch("".join(g.choice("0123456789") for _ in range(n_chars))))
            r = self._rand_cache[n_chars] = hit / trials
        return r

    # --- helpers used by the UI -------------------------------------------------
    @property
    def validation_kind(self) -> str:
        if self.has_real_checksum:
            return "Checksum"
        return "Structural" if self.builtin else "Learned (ML)"

    def public_dict(self) -> dict:
        return {
            "key": self.key, "label": self.label, "description": self.description,
            "category": self.category, "builtin": self.builtin, "active": self.active,
            "validation": self.validation_kind, "regex": self.regex_source,
            "checksum": self.checksum, "examples": len(self.examples),
            "keywords": sum(len(v) for v in self.keywords.values()),
            "languages": sorted(self.keywords.keys()),
            "created_at": self.created_at, "learned_in_version": self.learned_in_version,
        }


# ---------------------------------------------------------------------------
# Built-in identifiers
# ---------------------------------------------------------------------------

def _rx(p: str) -> "re.Pattern":
    return re.compile(p)


def _builtin_specs() -> dict:
    S = IdentifierSpec
    specs = [
        S("AADHAAR", "Aadhaar Number",
          "12-digit UIDAI number; last digit is a Verhoeff check digit.", "Government ID",
          [_rx(r"(?<![A-Za-z0-9])(?<![0-9]-)[2-9][0-9]{3}[\s\-.]?[0-9]{4}[\s\-.]?[0-9]{4}"
               r"(?![A-Za-z0-9])(?!-[0-9])(?!\s[0-9]{4}(?![0-9]))")],
          V.check_aadhaar, lambda r: re.sub(r"\D", "", r), True, CONTEXT_KEYWORDS["AADHAAR"]),
        S("PAN", "PAN (Permanent Account Number)",
          "10-character income-tax ID: AAAAA9999A, 4th character is the holder category.",
          "Tax", [_rx(rf"\b[A-Za-z]{{5}}[\s\-]?{_D}{{4}}[\s\-]?[A-Za-z]\b")],
          V.check_pan, _strip_upper, False, CONTEXT_KEYWORDS["PAN"], ocr_positions={5, 6, 7, 8}),
        S("GSTIN", "GST Identification Number",
          "15-character GST registration: state + PAN + entity + Z + mod-36 check character.",
          "Tax",
          [_rx(rf"\b{_D}{{2}}[\s\-]?[A-Za-z]{{5}}[\s\-]?{_D}{{4}}[\s\-]?[A-Za-z][\s\-]?"
               rf"[1-9A-Za-z][\s\-]?[Zz2][\s\-]?[0-9A-Za-z]\b")],
          V.check_gstin, _strip_upper, True, CONTEXT_KEYWORDS["GSTIN"],
          ocr_positions={0, 1, 7, 8, 9, 10}),
        S("IFSC", "Bank IFSC Code",
          "11-character bank-branch code: 4 letters + 0 + 6 alphanumerics.", "Banking",
          [_rx(rf"\b[A-Za-z]{{4}}[\s\-]?{_D}[\s\-]?[A-Za-z0-9]{{6}}\b")],
          V.check_ifsc, _strip_upper, False, CONTEXT_KEYWORDS["IFSC"], ocr_positions={4}),
        S("DRIVING_LICENCE", "Driving Licence Number",
          "State code + RTO + year of issue + 7-digit serial (e.g. KA01 20110012345).",
          "Government ID",
          [_rx(rf"\b[A-Za-z]{{2}}[\s\-/]?{_D}{{2}}[\s\-/]?(?:19|20){_D}{{2}}[\s\-/]?{_D}{{7}}\b"),
           # single-digit RTO written with a separator, e.g. "GJ-5 2011 0012345"
           _rx(rf"\b[A-Za-z]{{2}}[\s\-/]{_D}[\s\-/](?:19|20){_D}{{2}}[\s\-/]?{_D}{{7}}\b")],
          V.check_driving_licence, _strip_upper, False, CONTEXT_KEYWORDS["DRIVING_LICENCE"],
          ocr_positions=set(range(2, 15))),
        S("VOTER_ID", "Voter ID (EPIC) Number",
          "Election Photo ID card: 3 letters + 7 digits (older cards: TN/01/001/123456).",
          "Government ID",
          [_rx(rf"\b[A-Za-z]{{3}}[\s\-]?{_D}{{7}}\b"),
           _rx(r"\b[A-Za-z]{2}/[0-9]{1,3}/[0-9]{1,3}/[0-9]{4,7}\b")],
          V.check_voter_id, _strip_upper, False, CONTEXT_KEYWORDS["VOTER_ID"],
          ocr_positions={3, 4, 5, 6, 7, 8, 9}),
        S("PASSPORT", "Passport Number",
          "Indian passport: 1 letter + 7 digits.", "Government ID",
          [_rx(rf"\b[A-Za-z][\s\-]?{_D}{{7}}\b")],
          V.check_passport, _strip_upper, False, CONTEXT_KEYWORDS["PASSPORT"],
          ocr_positions={1, 2, 3, 4, 5, 6, 7}),
        S("UAN", "EPFO UAN",
          "12-digit EPFO Universal Account Number (no public checksum).", "Employment",
          [_rx(rf"{_G}(?<![0-9]-)(?:[1-9][0-9]{{11}}|[1-9][0-9]{{3}}[\s\-][0-9]{{4}}[\s\-][0-9]{{4}})"
               rf"{_E}(?!-[0-9])")],
          V.check_uan, lambda r: re.sub(r"\D", "", r), False, CONTEXT_KEYWORDS["UAN"]),
    ]
    return {s.key: s for s in specs}


BUILTIN_KEYS = ["AADHAAR", "PAN", "GSTIN", "IFSC", "DRIVING_LICENCE", "VOTER_ID", "PASSPORT", "UAN"]


# ---------------------------------------------------------------------------
# Custom identifiers: regex inference + safety
# ---------------------------------------------------------------------------

_SEP_CHARS = set(" -/.")


def _run_skeleton(example: str):
    """'MH12 AB1234' -> [('U',2),('D',2),('S',' '),('U',2),('D',4)]"""
    runs = []
    for ch in example:
        if ch.isascii() and ch.isalpha():
            kind = "U"
        elif ch.isascii() and ch.isdigit():
            kind = "D"
        else:
            kind = ch
        if runs and runs[-1][0] == kind and kind in ("U", "D"):
            runs[-1][1] += 1
        else:
            runs.append([kind, 1])
    return runs


_SEPS_TOL = r"[ \u00a0\-./()_]"          # separators tolerated *inside* a value ("98765 43210", "(987) 654-3210")


def _core_skeleton(example: str):
    """Letters/digits only, separators dropped: 'MRN-00123' -> [('U','MRN'),('D','00123')]."""
    runs = []
    for ch in example:
        if ch.isascii() and ch.isalpha():
            kind = "U"
        elif ch.isascii() and ch.isdigit():
            kind = "D"
        else:
            continue
        if runs and runs[-1][0] == kind:
            runs[-1][1] += ch
        else:
            runs.append([kind, ch])
    return runs


def infer_regex_from_examples(examples: list[str], max_shapes: int = 6) -> str:
    """Infer a case-insensitive, *separator tolerant* regex from example values.

    Real datasets format the same identifier many ways ("9876543210", "98765 43210",
    "+91-98765-43210"), so separators are ignored when comparing layouts and are
    allowed anywhere inside digit runs. What is learned is the core: the order of
    letter / digit runs, their length ranges, and fixed prefixes (e.g. "MRN") that
    every example shares. Too many distinct layouts fall back to a generic
    alphanumeric pattern with the observed length range instead of failing."""
    cleaned = [e.strip() for e in examples if e and e.strip()]
    if not cleaned:
        raise ValueError("at least one example value is required")
    groups: dict[tuple, list] = {}
    for ex in cleaned:
        sk = _core_skeleton(ex)
        if not sk:
            raise ValueError(f"example {ex!r} contains no letters or digits")
        groups.setdefault(tuple(k for k, _ in sk), []).append(sk)
    lead = "".join(sorted({ex[0] for ex in cleaned if ex[0] in "+("}))
    lead_rx = f"[{re.escape(lead)}]?" if lead else ""

    def _first_class(chars):
        """'6789' -> '[6-9]' (collapses runs into ranges)."""
        ds = sorted(set(chars)); out, i = "", 0
        while i < len(ds):
            j = i
            while j + 1 < len(ds) and ord(ds[j + 1]) == ord(ds[j]) + 1:
                j += 1
            out += ds[i] if i == j else f"{ds[i]}-{ds[j]}"
            i = j + 1
        return "[" + out + "]"

    def _digits(lo, hi, first="[0-9]"):
        return first + r"(?:" + _SEPS_TOL + r"{0,2}[0-9]){" + f"{max(lo - 1, 0)},{max(hi - 1, 0)}" + "}"

    # Indian mobile shape (10 digits, first digit 6-9): the same number is also written with a
    # country / trunk prefix attached ("+919876543210", "919876543210", "09876543210")
    mobile_like = (len(groups) == 1 and len(next(iter(groups))) == 1 and next(iter(groups))[0] == "D" and
                   all(len(sk[0][1]) == 10 and sk[0][1][0] in "6789" for g in groups.values() for sk in g))
    if mobile_like:
        lead_rx = r"(?:(?:\+91|91|0)[ \u00a0\-]?)?" + lead_rx

    if len(groups) > max_shapes:
        lens = [sum(len(r) for _, r in sk) for g in groups.values() for sk in g]
        lo, hi = min(lens), max(lens)
        return lead_rx + r"[A-Za-z0-9](?:" + _SEPS_TOL + r"{0,2}[A-Za-z0-9]){" + f"{lo - 1},{hi - 1}" + "}"
    alts = []
    for sig, sks in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        parts = []
        lit_prefix = False
        for idx, kind in enumerate(sig):
            vals = [sk[idx][1] for sk in sks]
            lo, hi = min(map(len, vals)), max(map(len, vals))
            distinct = set(v.upper() for v in vals)
            if kind == "U":
                if len(sks) >= 3 and len(distinct) <= 2:          # a shared prefix such as MRN / ACC
                    lit_prefix = True
                    parts.append("(?:" + "|".join(re.escape(v) for v in sorted(distinct)) + ")")
                elif len(sks) >= 4 and 1 <= sum(1 for d in distinct if sum(v.upper() == d for v in vals) >= 2) <= 12:
                    # prefixes seen repeatedly are literal (PN, LIC, HDFCLIFE...); letters seen once are
                    # "variable letters" (a random-looking code): accept CAPITAL runs of that length only,
                    # so ordinary words ("Ticket 0627...") never qualify
                    lits = sorted((d for d in distinct if sum(v.upper() == d for v in vals) >= 2), key=lambda x: (-len(x), x))
                    singles = [v for v in vals if sum(w.upper() == v.upper() for w in vals) == 1]
                    alts_l = [re.escape(v) for v in lits]
                    if singles:
                        sl, sh = min(map(len, singles)), max(map(len, singles))
                        cls = "[A-Z]" if all(v.isupper() for v in singles) else "[A-Za-z]"
                        alts_l.append("(?-i:" + cls + f"{{{sl},{sh}}})" if cls == "[A-Z]" else cls + f"{{{sl},{sh}}}")
                    parts.append("(?:" + "|".join(alts_l) + ")")
                elif all(v.isupper() for v in vals):
                    parts.append("(?-i:" + (f"[A-Z]{{{lo}}}" if lo == hi else f"[A-Z]{{{lo},{hi}}}") + ")")
                else:
                    parts.append(f"[A-Za-z]{{{lo}}}" if lo == hi else f"[A-Za-z]{{{lo},{hi}}}")
            else:
                first = "[0-9]"
                if idx == 0 and len(sks) >= 8:      # structure in the leading digit (Indian mobiles: 6-9)
                    fs = {v[0] for v in vals}
                    if len(fs) <= 4:
                        first = _first_class(fs)
                if hi > lo:                    # lengths vary in the examples -> real data varies a bit more
                    lo, hi = max(lo - 1, 1), hi + 1
                elif lit_prefix and hi >= 6:   # a literal prefix (policy_, MRN-) anchors the code: one digit of slack
                    lo, hi = lo - 1, hi + 1
                parts.append(_digits(lo, hi, first))
        alts.append(lead_rx + (r"[ \u00a0\-./_]?").join(parts))
    return alts[0] if len(alts) == 1 else "(?:" + "|".join(alts) + ")"


_NESTED_QUANT = re.compile(r"\((?:[^()\\]|\\.)*[+*](?:[^()\\]|\\.)*\)\s*(?:[+*]|\{\d+,\d*\})")


def validate_user_regex(src: str) -> str:
    """Normalise + sanity-check a user supplied regex (length, anchors, ReDoS)."""
    src = (src or "").strip()
    if not src:
        raise ValueError("empty regex")
    if len(src) > 300:
        raise ValueError("regex too long (max 300 characters)")
    src = src.lstrip("^").rstrip("$") if not src.endswith("\\$") else src.lstrip("^")
    if _NESTED_QUANT.search(src):
        raise ValueError("regex rejected: nested quantifiers like (a+)+ can hang the scanner")
    try:
        re.compile(src)
    except re.error as e:
        raise ValueError(f"invalid regex: {e}") from e
    return src


_KW_STOP = {"no", "num", "nbr", "number", "id", "code", "the", "of", "a", "an", "ref", "identifier", "numbers", "ids"}


def _with_derived_keywords(kws: dict, key: str, label: str) -> dict:
    """The identifier's own name is its best context cue: a column called ``policy_no`` or a line
    reading ``Policy Number:`` should count without the user having to list every spelling."""
    en = list(kws.get("en", []))
    have = {w.lower() for ws in kws.values() for w in ws}
    words = [w for w in re.split(r"[^a-z0-9]+", (label + " " + key.replace("_", " ")).lower()) if w]
    derived = [label.lower(), key.replace("_", " ").lower()]
    derived += [w for w in words if w not in _KW_STOP and len(w) >= 3]
    if len(words) >= 2:
        derived += [" ".join(words[:2])]
    for w in derived:
        w = w.strip()
        if w and w not in have and len(w) >= 3:
            en.append(w)
            have.add(w)
    out = {lang: list(ws) for lang, ws in kws.items() if lang != "en"}
    out["en"] = en
    return out


def build_custom_spec(d: dict) -> IdentifierSpec:
    key = (d.get("key") or "").strip().upper()
    if not _KEY_RE.match(key):
        raise ValueError("key must be 2-40 chars: A-Z, 0-9, underscore, starting with a letter")
    if key in BUILTIN_KEYS or key == BACKGROUND:
        raise ValueError(f"'{key}' is reserved")
    label = (d.get("label") or key.replace("_", " ").title()).strip()
    examples = [e.strip() for e in d.get("examples", []) if e and e.strip()]
    negatives = [e.strip() for e in d.get("negatives", []) if e and e.strip()]
    regex_src = (d.get("regex") or "").strip()
    if regex_src:
        regex_src = validate_user_regex(regex_src)
    elif examples:
        regex_src = infer_regex_from_examples(examples)
    else:
        raise ValueError("provide example values and/or a regex")
    flags = 0 if d.get("case_sensitive") else re.IGNORECASE
    core = re.compile(regex_src, flags)
    checksum = (d.get("checksum") or "").lower()
    if checksum in ("", "none"):
        checksum = ""
    elif checksum not in V.CHECKSUMS:
        raise ValueError(f"unknown checksum '{checksum}' (use none, luhn or verhoeff)")
    kws = d.get("keywords") or {}
    if isinstance(kws, list):
        kws = {"en": kws}
    kws = {lang: [w.strip() for w in words if w and w.strip()] for lang, words in kws.items()}
    kws = _with_derived_keywords(kws, key, label)
    cand = re.compile(_G + "(?:" + regex_src + ")" + _E, flags)
    return IdentifierSpec(
        key=key, label=label, description=(d.get("description") or "").strip(),
        category=(d.get("category") or "Custom").strip() or "Custom",
        patterns=[cand], check=V.make_custom_check(core, checksum),
        normalize=lambda r: r.strip(), has_real_checksum=bool(checksum), keywords=kws,
        builtin=False, ocr_positions=None, active=bool(d.get("active", True)),
        regex_source=regex_src, examples=examples, negatives=negatives, checksum=checksum, core_rx=core,
        ignore_values={v.strip().upper() for v in d.get("ignore_values", []) if v.strip()},
        created_at=d.get("created_at") or _dt.datetime.utcnow().isoformat(timespec="seconds"),
        learned_in_version=d.get("learned_in_version", ""), case_sensitive=bool(d.get("case_sensitive")),
    )


def custom_to_json(spec: IdentifierSpec) -> dict:
    return {
        "key": spec.key, "label": spec.label, "description": spec.description,
        "category": spec.category, "regex": spec.regex_source, "examples": spec.examples,
        "negatives": spec.negatives, "keywords": spec.keywords, "checksum": spec.checksum,
        "active": spec.active, "created_at": spec.created_at,
        "learned_in_version": spec.learned_in_version, "case_sensitive": spec.case_sensitive,
        "ignore_values": sorted(spec.ignore_values),
    }


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

class IdentifierRegistry:
    def __init__(self, custom_path: str | None = None):
        self.custom_path = custom_path
        self._lock = threading.RLock()
        self._builtin = _builtin_specs()
        self._custom: dict[str, IdentifierSpec] = {}
        self._mtime = None
        self.reload()

    # -- persistence -----------------------------------------------------------
    def reload(self) -> None:
        with self._lock:
            self._custom = {}
            if self.custom_path and os.path.exists(self.custom_path):
                with open(self.custom_path, encoding="utf-8") as fh:
                    for d in json.load(fh):
                        try:
                            self._custom[d["key"]] = build_custom_spec(d)
                        except ValueError:
                            continue  # a corrupt entry must never take the app down
                self._mtime = os.path.getmtime(self.custom_path)
            else:
                self._mtime = None

    def refresh_if_changed(self) -> None:
        """Pick up changes written by another worker process (e.g. gunicorn -w 2)."""
        if not self.custom_path:
            return
        try:
            m = os.path.getmtime(self.custom_path) if os.path.exists(self.custom_path) else None
        except OSError:
            return
        if m != self._mtime:
            self.reload()

    def _save(self) -> None:
        if not self.custom_path:
            return
        os.makedirs(os.path.dirname(self.custom_path) or ".", exist_ok=True)
        tmp = self.custom_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump([custom_to_json(s) for s in self._custom.values()], fh,
                      indent=2, ensure_ascii=False)
        os.replace(tmp, self.custom_path)
        self._mtime = os.path.getmtime(self.custom_path)

    # -- queries ---------------------------------------------------------------
    def all_specs(self) -> dict:
        with self._lock:
            out = dict(self._builtin)
            out.update(self._custom)
            return out

    def get(self, key: str) -> IdentifierSpec:
        specs = self.all_specs()
        if key not in specs:
            raise KeyError(key)
        return specs[key]

    def keys(self, only_active: bool = True) -> list[str]:
        return [k for k, s in self.all_specs().items() if s.active or not only_active]

    def custom_specs(self) -> list[IdentifierSpec]:
        with self._lock:
            return list(self._custom.values())

    def __contains__(self, key: str) -> bool:
        return key in self.all_specs()

    # -- mutations -------------------------------------------------------------
    def add_custom(self, d: dict) -> IdentifierSpec:
        spec = build_custom_spec(d)
        with self._lock:
            if spec.key in self._builtin or spec.key in self._custom:
                raise ValueError(f"identifier '{spec.key}' already exists")
            self._custom[spec.key] = spec
            self._save()
        return spec

    def update_custom(self, key: str, **fields) -> IdentifierSpec:
        with self._lock:
            if key not in self._custom:
                raise KeyError(key)
            d = custom_to_json(self._custom[key])
            d.update(fields)
            self._custom[key] = build_custom_spec(d)
            self._save()
            return self._custom[key]

    def remove_custom(self, key: str) -> None:
        with self._lock:
            if key not in self._custom:
                raise KeyError(key)
            del self._custom[key]
            self._save()


_REGISTRY: IdentifierRegistry | None = None
_REG_LOCK = threading.Lock()


def configure(data_dir: str | None = None, custom_path: str | None = None) -> IdentifierRegistry:
    """(Re)create the process-wide registry. ``data_dir`` is where the custom
    identifier list lives; ``None`` gives a purely in-memory registry."""
    global _REGISTRY
    with _REG_LOCK:
        if custom_path is None and data_dir:
            custom_path = os.path.join(data_dir, "custom_identifiers.json")
        _REGISTRY = IdentifierRegistry(custom_path)
        return _REGISTRY


def get_registry() -> IdentifierRegistry:
    global _REGISTRY
    with _REG_LOCK:
        if _REGISTRY is None:
            data_dir = os.environ.get("MACIE_DATA_DIR")
            _REGISTRY = IdentifierRegistry(
                os.path.join(data_dir, "custom_identifiers.json") if data_dir else None)
        return _REGISTRY
