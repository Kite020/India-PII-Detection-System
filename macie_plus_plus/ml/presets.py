"""
presets.py
==========
Ready-made definitions for common Indian identifiers that are NOT built in. They
exist for two reasons: (1) one-click demo of incremental learning in the UI,
(2) the CIL benchmark. Example values are synthetic.
"""
from __future__ import annotations
from . import datagen

_DEFS = {
    "TAN": dict(
        label="TAN (Tax Deduction Account Number)", category="Tax",
        description="10-character TDS/TCS account number: 4 letters, 5 digits, 1 letter.",
        regex=r"[A-Z]{4}[0-9]{5}[A-Z]",
        keywords={"en": ["tan", "tan no", "tan number", "tax deduction account number", "tds"],
                  "hi": ["टैन", "कर कटौती खाता संख्या"]}),
    "VEHICLE_REG": dict(
        label="Vehicle Registration Number", category="Government ID",
        description="Indian number plate, e.g. MH12AB1234.",
        regex=r"[A-Z]{2}[\s\-]?[0-9]{2}[\s\-]?[A-Z]{1,3}[\s\-]?[0-9]{4}",
        keywords={"en": ["vehicle no", "vehicle number", "registration no", "registration number",
                         "rc no", "number plate", "reg no"], "hi": ["वाहन संख्या", "वाहन क्रमांक"]}),
    "INDIAN_MOBILE": dict(
        label="Indian Mobile Number", category="Contact",
        description="10-digit mobile starting 6-9, with optional +91 / 0 prefix.",
        regex=r"(?:(?:\+91|91|0)[\s\-]?)?[6-9][0-9]{4}[\s\-]?[0-9]{5}",
        keywords={"en": ["mobile", "mobile no", "phone", "contact number", "cell", "whatsapp", "mob"],
                  "hi": ["मोबाइल नंबर", "फ़ोन", "संपर्क नंबर"]}),
    "UPI_ID": dict(
        label="UPI ID (VPA)", category="Banking",
        description="Virtual payment address such as name@okhdfcbank.",
        regex=r"[a-z0-9][a-z0-9._\-]{1,30}@[a-z][a-z0-9]{1,24}(?![A-Za-z0-9.\-]*\.[A-Za-z])",
        keywords={"en": ["upi", "upi id", "vpa", "pay to", "virtual payment address", "google pay"],
                  "hi": ["यूपीआई आईडी", "यूपीआई"]}),
    "CREDIT_CARD": dict(
        label="Credit / Debit Card Number", category="Banking", checksum="luhn",
        description="16-digit payment card number (Luhn checksum).",
        regex=r"[0-9]{4}[\s\-]?[0-9]{4}[\s\-]?[0-9]{4}[\s\-]?[0-9]{4}",
        keywords={"en": ["card number", "card no", "credit card", "debit card", "cc number", "card"],
                  "hi": ["कार्ड नंबर", "क्रेडिट कार्ड"]}),
}


def preset_keys() -> list[str]:
    return list(_DEFS)


def get_preset(key: str, n_examples: int = 40, seed: int = 7) -> dict:
    d = dict(_DEFS[key])
    d["key"] = key
    d["examples"] = datagen.preset_examples(key, n_examples, seed)
    d.setdefault("checksum", "")
    return d
