"""
denylist.py
===========
Filters out synthetic / placeholder values that commonly appear in sample code,
tutorials, test fixtures and demo forms - including values that would pass a
checksum by coincidence (a sequential or repeated-digit number CAN satisfy
Verhoeff / mod-36 / Luhn).
"""

import re

SEQUENTIAL_ASC = "01234567890123456789"
SEQUENTIAL_DESC = "98765432109876543210"


def is_sequential(digits: str) -> bool:
    return len(digits) >= 6 and (digits in SEQUENTIAL_ASC or digits in SEQUENTIAL_DESC)


def is_repeated_digit(digits: str) -> bool:
    return len(digits) >= 6 and len(set(digits)) == 1


KNOWN_DUMMY_AADHAAR = {
    "234567890123", "999999999999", "111111111111", "234123412340", "234567890124",
}
KNOWN_DUMMY_PAN = {"AAAAA0000A", "ABCDE1234F", "AAAPA1234A"}
KNOWN_DUMMY_GSTIN = {"27AAPFU0939F1ZV", "22AAAAA0000A1Z5"}
# widely published payment-gateway test cards
KNOWN_DUMMY_CARD = {
    "4111111111111111", "4242424242424242", "5555555555554444", "378282246310005",
    "6011111111111117", "4012888888881881", "5105105105105100", "4000056655665556",
}


def is_denylisted(id_type: str, normalized_value: str, extra: set | None = None,
                  digits_only_type: bool | None = None) -> bool:
    """True if the value is a well-known dummy / placeholder."""
    digits_only = re.sub(r"\D", "", normalized_value)
    upper = normalized_value.upper()

    if extra and upper in extra:
        return True

    numeric = digits_only_type if digits_only_type is not None else (
        id_type in ("AADHAAR", "UAN") or (digits_only and digits_only == normalized_value))
    if numeric and digits_only and (is_sequential(digits_only) or is_repeated_digit(digits_only)):
        return True

    if id_type == "AADHAAR" and normalized_value in KNOWN_DUMMY_AADHAAR:
        return True
    if id_type == "PAN" and upper in KNOWN_DUMMY_PAN:
        return True
    if id_type == "GSTIN" and upper in KNOWN_DUMMY_GSTIN:
        return True
    if digits_only in KNOWN_DUMMY_CARD:
        return True
    return False
