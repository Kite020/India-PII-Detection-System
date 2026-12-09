"""
validators.py
=============
Structural + checksum validation for Indian sensitive-data identifiers.

Every validator returns a ``ValidationResult`` carrying *how much* evidence the
rule actually provides (``strength``):

    checksum  a published checksum passed (Aadhaar Verhoeff, GSTIN mod-36, Luhn)
    strong    a strict, officially documented structure passed (PAN category
              code, Driving-Licence state/RTO/year, IFSC with a known bank)
    weak      the shape is right but the shape alone is not convincing
              (Passport, Voter ID, UAN, IFSC of a bank we don't know). The
              detector only promotes these when a context keyword or the
              learned classifier corroborates them.
    ml        no rule at all - the learned classifier is the only evidence
              (user-defined identifiers added through incremental learning).

The legacy ``validate_*`` helpers still return plain booleans.
"""

from __future__ import annotations
import datetime as _dt
import re
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class ValidationResult:
    ok: bool
    strength: str = "strong"          # checksum | strong | weak | ml
    note: str = ""

    def __bool__(self) -> bool:       # allows `if check_x(...)`
        return self.ok


_FAIL = ValidationResult(False, "strong", "")


# ---------------------------------------------------------------------------
# Generic checksums (also exposed to the ML featuriser as class-agnostic
# string properties, so the model never needs a per-identifier code path)
# ---------------------------------------------------------------------------

_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9), (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6), (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8), (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2), (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4), (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9), (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2), (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0), (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5), (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)
_VERHOEFF_INV = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)


def verhoeff_checksum_valid(number: str) -> bool:
    if not number or not number.isdigit():
        return False
    c = 0
    for i, digit in enumerate(reversed(number)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][int(digit)]]
    return c == 0


def verhoeff_generate_check_digit(payload: str) -> str:
    c = 0
    for i, digit in enumerate(reversed(payload)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[(i + 1) % 8][int(digit)]]
    return str(_VERHOEFF_INV[c])


def luhn_checksum_valid(number: str) -> bool:
    if not number or not number.isdigit() or len(number) < 8:
        return False
    total = 0
    for i, ch in enumerate(reversed(number)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def luhn_generate_check_digit(payload: str) -> str:
    total = 0
    for i, ch in enumerate(reversed(payload)):
        d = int(ch)
        if i % 2 == 0:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return str((10 - total % 10) % 10)


_GSTIN_ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _gstin_checksum_char(gstin_14: str) -> str:
    """Compute the 15th (check) character for the first 14 GSTIN characters."""
    factor, total, mod = 1, 0, len(_GSTIN_ALPHABET)
    for ch in gstin_14:
        digit = factor * _GSTIN_ALPHABET.index(ch)
        total += (digit // mod) + (digit % mod)
        factor = 2 if factor == 1 else 1
    return _GSTIN_ALPHABET[(mod - (total % mod)) % mod]


def gstin_checksum_valid(s: str) -> bool:
    s = s.upper()
    if len(s) != 15 or any(c not in _GSTIN_ALPHABET for c in s):
        return False
    return _gstin_checksum_char(s[:14]) == s[14]


# ---------------------------------------------------------------------------
# 1. AADHAAR - 12 digits, first digit 2-9, last digit = Verhoeff check digit
# ---------------------------------------------------------------------------

_AADHAAR_SHAPE = re.compile(r"^[2-9][0-9]{11}$")


def check_aadhaar(number: str) -> ValidationResult:
    digits = re.sub(r"\D", "", number)
    if not _AADHAAR_SHAPE.match(digits):
        return _FAIL
    return ValidationResult(verhoeff_checksum_valid(digits), "checksum", "Verhoeff")


# ---------------------------------------------------------------------------
# 2. PAN - AAAAA9999A, 4th char = holder category
# ---------------------------------------------------------------------------

_PAN_SHAPE = re.compile(r"^[A-Z]{5}[0-9]{4}[A-Z]$")
# A=AOP B=BOI C=Company F=Firm G=Govt H=HUF J=Artificial juridical person
# L=Local authority P=Individual T=Trust
_PAN_VALID_4TH_CHAR = set("ABCFGHJLPT")


def check_pan(number: str) -> ValidationResult:
    s = number.strip().upper().replace(" ", "")
    if not _PAN_SHAPE.match(s):
        return _FAIL
    return ValidationResult(s[3] in _PAN_VALID_4TH_CHAR, "strong", "holder-category code")


# ---------------------------------------------------------------------------
# 3. GSTIN - state(2) + PAN(10) + entity(1) + 'Z' + checksum(1)
# ---------------------------------------------------------------------------

_GSTIN_SHAPE = re.compile(r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")
# 01-38 are the state / UT codes in use; 97 = "Other Territory", 99 = Centre
# jurisdiction. (The previous version wrongly rejected 97 and 99.)
_VALID_GST_STATE_CODES = {f"{i:02d}" for i in range(1, 39)} | {"97", "99"}


def check_gstin(number: str) -> ValidationResult:
    s = re.sub(r"\s", "", number.strip().upper())
    if not _GSTIN_SHAPE.match(s):
        return _FAIL
    if s[:2] not in _VALID_GST_STATE_CODES:
        return _FAIL
    if not check_pan(s[2:12]).ok:
        return _FAIL
    return ValidationResult(gstin_checksum_valid(s), "checksum", "mod-36")


# ---------------------------------------------------------------------------
# 4. IFSC - 4 letters (bank) + '0' + 6 alphanumerics (branch)
#    Known bank -> strong. Unknown 4-letter prefix -> still structurally valid
#    (RBI keeps adding banks / mergers retire prefixes) but only "weak", so it
#    needs a context keyword or the classifier to be reported.
# ---------------------------------------------------------------------------

_IFSC_SHAPE = re.compile(r"^[A-Z]{4}0[A-Z0-9]{6}$")

KNOWN_BANK_PREFIXES = {
    # public sector
    "SBIN", "PUNB", "BARB", "CNRB", "UBIN", "IOBA", "IDIB", "MAHB", "BKID", "CBIN",
    "UCBA", "PSIB", "ANDB", "CORP", "ORBC", "SYNB", "VIJB", "SBBJ", "SBHY", "SBMY",
    "SBTR", "SBPS", "IBKL",
    # private
    "HDFC", "ICIC", "UTIB", "KKBK", "YESB", "INDB", "FDRL", "SIBL", "KVBL", "TMBL",
    "CIUB", "DCBL", "RATN", "KARB", "LAVB", "CSBK", "DLXB", "JAKA", "NTBL", "IDFB",
    "BDBL",
    # small finance / payments / others
    "AUBL", "ESFB", "UJVN", "USFB", "JSFB", "FINO", "EQUI", "SURY", "UTKS", "NESF",
    "ESMF", "PYTM", "AIRP", "NSPB", "IPOS",
    # foreign banks
    "HSBC", "SCBL", "CITI", "DBSS", "DEUT", "BNPA", "ABNA", "MHCB", "SMBC", "BOFA",
    "CHAS", "RBOS", "SBMY", "ABBL",
    # regional rural / co-operative
    "KVGB", "APGB", "BKDN", "MSNU", "ABHY", "SRCB", "PMEC", "TJSB", "COSB", "SVCB",
    "NKGS", "HCBL", "MAHG", "ZCBL", "GBCB", "BACB", "BCBM", "KCCB", "HVBK", "GSCB",
    "TNSC", "TSAB", "DNSB", "CCBL", "APMC", "RSCB", "UCBL", "NNSB", "TBSB",
    "VARA", "SDCB", "MUBL", "CLBL", "KJSB", "AMCB", "AKJB", "PJSB", "NCUB",
    # central bank
    "RBIS",
}


def check_ifsc(code: str) -> ValidationResult:
    s = re.sub(r"[\s\-]", "", code.strip().upper())
    if not _IFSC_SHAPE.match(s):
        return _FAIL
    if s[:4] in KNOWN_BANK_PREFIXES:
        return ValidationResult(True, "strong", "known bank prefix")
    return ValidationResult(True, "weak", "well-formed IFSC but bank prefix not in table")


# ---------------------------------------------------------------------------
# 5. Driving Licence - SS RR YYYY NNNNNNN (state, RTO, year of issue, serial)
# ---------------------------------------------------------------------------

# Includes the codes still printed on older cards (OR=Odisha, UA=Uttarakhand,
# CT=Chhattisgarh, DN=Dadra&Nagar Haveli) and TG (Telangana's newer series).
# The earlier version lacked OR/UA/CT/TG/DN and therefore silently missed them.
INDIAN_DL_STATE_CODES = {
    "AN", "AP", "AR", "AS", "BR", "CG", "CH", "CT", "DD", "DL", "DN", "GA", "GJ",
    "HP", "HR", "JH", "JK", "KA", "KL", "LA", "LD", "MH", "ML", "MN", "MP", "MZ",
    "NL", "OD", "OR", "PB", "PY", "RJ", "SK", "TG", "TN", "TR", "TS", "UA", "UK",
    "UP", "WB",
}

_DL_SHAPE_15 = re.compile(r"^([A-Z]{2})([0-9]{2})((?:19|20)[0-9]{2})([0-9]{7})$")
_DL_SHAPE_14 = re.compile(r"^([A-Z]{2})([0-9])((?:19|20)[0-9]{2})([0-9]{7})$")  # 1-digit RTO


def check_driving_licence(number: str) -> ValidationResult:
    s = re.sub(r"[\s\-/.]", "", number.strip().upper())
    m = _DL_SHAPE_15.match(s) or _DL_SHAPE_14.match(s)
    if not m:
        return _FAIL
    state, rto, year, serial = m.groups()
    if state not in INDIAN_DL_STATE_CODES:
        return _FAIL
    if int(rto) == 0:
        return _FAIL
    if not (1950 <= int(year) <= _dt.date.today().year + 1):
        return _FAIL
    if int(serial) == 0:
        return _FAIL
    return ValidationResult(True, "strong", "state/RTO/year structure")


# ---------------------------------------------------------------------------
# 6. Voter ID (EPIC) - 3 letters + 7 digits; legacy "TN/01/001/123456"
# ---------------------------------------------------------------------------

_VOTER_MODERN = re.compile(r"^[A-Z]{3}[0-9]{7}$")
_VOTER_LEGACY = re.compile(r"^[A-Z]{2}[0-9]{8,14}$")  # state + AC + part + serial, separators stripped


def check_voter_id(number: str) -> ValidationResult:
    s = re.sub(r"[\s\-/]", "", number.strip().upper())
    if _VOTER_MODERN.match(s):
        return ValidationResult(True, "weak", "EPIC shape")
    if _VOTER_LEGACY.match(s):
        return ValidationResult(True, "weak", "legacy EPIC shape")
    return _FAIL


# ---------------------------------------------------------------------------
# 7. Passport (India) - 1 letter + 7 digits.
#    The earlier version excluded Q/X/Z; Z-series passports exist, so any
#    letter is accepted - precision comes from context + the classifier.
# ---------------------------------------------------------------------------

_PASSPORT_SHAPE = re.compile(r"^[A-Z][0-9]{7}$")


def check_passport(number: str) -> ValidationResult:
    s = re.sub(r"[\s\-]", "", number.strip().upper())
    if not _PASSPORT_SHAPE.match(s):
        return _FAIL
    return ValidationResult(True, "weak", "passport shape")


# ---------------------------------------------------------------------------
# 8. UAN (EPFO) - 12 digits, no public checksum -> always weak
# ---------------------------------------------------------------------------

_UAN_SHAPE = re.compile(r"^[1-9][0-9]{11}$")


def check_uan(number: str) -> ValidationResult:
    digits = re.sub(r"\D", "", number)
    if not _UAN_SHAPE.match(digits):
        return _FAIL
    return ValidationResult(True, "weak", "12-digit shape")


# ---------------------------------------------------------------------------
# Custom (user-defined / learned) identifiers
# ---------------------------------------------------------------------------

CHECKSUMS: dict[str, Callable[[str], bool]] = {
    "luhn": luhn_checksum_valid,
    "verhoeff": verhoeff_checksum_valid,
}


def make_custom_check(full_regex: "re.Pattern", checksum: str | None) -> Callable[[str], ValidationResult]:
    fn = CHECKSUMS.get((checksum or "").lower())

    def _check(value: str) -> ValidationResult:
        v = value.strip()
        if not full_regex.fullmatch(v):
            return _FAIL
        if fn is None:
            return ValidationResult(True, "ml", "format matches; classifier decides")
        digits = re.sub(r"\D", "", v)
        return ValidationResult(fn(digits), "checksum", checksum)

    return _check


# ---------------------------------------------------------------------------
# Backwards-compatible boolean helpers
# ---------------------------------------------------------------------------

def validate_aadhaar(n: str) -> bool: return check_aadhaar(n).ok
def validate_pan(n: str) -> bool: return check_pan(n).ok
def validate_gstin(n: str) -> bool: return check_gstin(n).ok
def validate_ifsc(n: str) -> bool: return check_ifsc(n).ok
def validate_driving_licence(n: str) -> bool: return check_driving_licence(n).ok
def validate_voter_id(n: str) -> bool: return check_voter_id(n).ok
def validate_passport(n: str) -> bool: return check_passport(n).ok
def validate_uan(n: str) -> bool: return check_uan(n).ok
