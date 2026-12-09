"""
patterns.py
===========
Normalisation utilities (native-script digits, separators, OCR confusables).

The candidate regexes themselves now live on each ``IdentifierSpec`` in
``registry.py`` so built-in and user-defined identifiers are handled
identically. Philosophy is unchanged: regex only PROPOSES a candidate; it is
then normalised and passed through a validator before it is ever reported.
"""

from __future__ import annotations
import re

# Native-script digit maps (Devanagari for Hindi/Marathi, Gujarati, Bengali, Tamil).
_ALL_DIGIT_MAPS = [
    str.maketrans("०१२३४५६७८९", "0123456789"),
    str.maketrans("૦૧૨૩૪૫૬૭૮૯", "0123456789"),
    str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789"),
    str.maketrans("௦௧௨௩௪௫௬௭௮௯", "0123456789"),
]


def normalize_digits(text: str) -> str:
    """Convert native-script numerals anywhere in text to ASCII digits.
    One-to-one character replacement, so match offsets stay valid."""
    for table in _ALL_DIGIT_MAPS:
        text = text.translate(table)
    return text


def strip_separators(candidate: str) -> str:
    """Remove spaces, hyphens, dots, slashes commonly used inside IDs."""
    return re.sub(r"[\s\-\./]", "", candidate)


# OCR confusable-character correction map (used only as a fallback retry -
# a correction is ACCEPTED only if it makes the validator pass).
OCR_DIGIT_CONFUSIONS = {
    "O": "0", "o": "0", "D": "0",
    "I": "1", "l": "1", "|": "1",
    "S": "5", "s": "5",
    "B": "8",
    "Z": "2",
    "G": "6",
}


def ocr_correct_digits(candidate: str) -> str:
    return "".join(OCR_DIGIT_CONFUSIONS.get(ch, ch) for ch in candidate)


# Indices (0-based, separator-stripped) that the official format defines as
# digit-bearing. OCR correction touches only these, so a genuine letter such as
# the 'D' in "HDFC" is never "corrected".
DIGIT_POSITIONS = {
    "PAN": {5, 6, 7, 8},
    "GSTIN": {0, 1, 7, 8, 9, 10},
    "IFSC": {4},
    "DRIVING_LICENCE": set(range(2, 15)),
    "VOTER_ID": {3, 4, 5, 6, 7, 8, 9},
    "PASSPORT": {1, 2, 3, 4, 5, 6, 7},
}


def ocr_correct_at_positions(candidate: str, id_type_or_positions) -> str:
    if isinstance(id_type_or_positions, (set, frozenset)):
        positions = id_type_or_positions
    else:
        positions = DIGIT_POSITIONS.get(id_type_or_positions)
    if not positions:
        return candidate
    chars = list(candidate)
    for i in positions:
        if i < len(chars):
            chars[i] = OCR_DIGIT_CONFUSIONS.get(chars[i], chars[i])
    return "".join(chars)


def count_true_digits_at(candidate: str, positions) -> int:
    return sum(1 for i in positions if i < len(candidate) and candidate[i].isdigit())


def candidate_patterns() -> dict:
    """{key: [compiled regex, ...]} for every ACTIVE identifier."""
    from .registry import get_registry
    reg = get_registry()
    return {k: reg.get(k).patterns for k in reg.keys()}


# Legacy export (built-in identifiers only; first pattern of each).
def _legacy():
    from .registry import _builtin_specs
    return {k: s.patterns[0] for k, s in _builtin_specs().items()}


CANDIDATE_PATTERNS = _legacy()
