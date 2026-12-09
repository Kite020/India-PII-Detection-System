"""
datagen.py
==========
Synthetic training / evaluation data for the identifier classifier.

Real Aadhaar / PAN / GSTIN numbers cannot legally be used as training data
(Aadhaar Act 2016 s.29, DPDP Act 2023) and no public corpus of them exists, so -
like every DLP vendor - we use SYNTHETIC identifiers (checksum-valid where a
checksum exists) embedded in realistic document context.

Honest-evaluation design
------------------------
* ``split="train"`` and ``split="test"`` use DISJOINT context templates,
  filler sentences, person names and keyword phrasings. A model that merely
  memorised training templates scores poorly on the test split. (The first
  version trained and tested on the same templates and reported 100 %.)
* The test split additionally uses keyword typos/paraphrases ("adhaar",
  "licence no.") that never appear in training.
* Negatives are the hard ones: right-shaped values in order-id / invoice
  contexts, failed-checksum values in identifier contexts, and bare values.

Every sample is a dict ``{"v": value, "l": text_before, "r": text_after,
"y": label}``; ``y`` is an identifier key or ``__NONE__``.
"""

from __future__ import annotations
import os
import random
import re
import string

from .. import validators as V
from ..registry import BACKGROUND

LET = string.ascii_uppercase
CORPUS_PATH = os.path.join(os.path.dirname(__file__), "corpus", "real_world_english_corpus.txt")


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def rd(rng, n, first=None):
    s = "".join(rng.choice("0123456789") for _ in range(n))
    if first:
        s = rng.choice(first) + s[1:]
    return s


def rl(rng, n):
    return "".join(rng.choice(LET) for _ in range(n))


def group(s, size, sep):
    return sep.join(s[i:i + size] for i in range(0, len(s), size))


def pick(rng, weighted):
    r = rng.random() * sum(w for _, w in weighted)
    for item, w in weighted:
        r -= w
        if r <= 0:
            return item
    return weighted[-1][0]


# ---------------------------------------------------------------------------
# value generators  (valid / invalid)
# ---------------------------------------------------------------------------

def gen_aadhaar(rng, valid=True):
    payload = rd(rng, 11, first="23456789")
    chk = V.verhoeff_generate_check_digit(payload)
    if not valid:
        chk = rng.choice([d for d in "0123456789" if d != chk])
    n = payload + chk
    return pick(rng, [(group(n, 4, " "), 6), (group(n, 4, "-"), 1.2), (n, 2.8)])


def gen_pan(rng, valid=True):
    cat = rng.choice("ABCFGHJLPT") if valid else rng.choice("DEIKMNOQRSUVWXYZ")
    core = rl(rng, 3) + cat + rl(rng, 1) + rd(rng, 4) + rl(rng, 1)
    return pick(rng, [(core, 9), (core[:5] + " " + core[5:9] + " " + core[9], 0.6)])


def gen_gstin(rng, valid=True):
    state = rng.choice(sorted(V._VALID_GST_STATE_CODES))
    pan = rl(rng, 3) + rng.choice("ABCFGHJLPT") + rl(rng, 1) + rd(rng, 4) + rl(rng, 1)
    entity = pick(rng, [(rng.choice("123456789"), 9), (rng.choice(LET), 1)])
    core = state + pan + entity + "Z"
    chk = V._gstin_checksum_char(core)
    if not valid:
        chk = rng.choice([c for c in V._GSTIN_ALPHABET if c != chk])
    return core + chk


def gen_ifsc(rng, valid=True):
    banks = sorted(V.KNOWN_BANK_PREFIXES)
    bank = rng.choice(banks) if rng.random() < 0.88 else rl(rng, 4)   # unseen banks are legitimate too
    branch = rd(rng, 6) if rng.random() < 0.8 else "".join(rng.choice(LET + "0123456789") for _ in range(6))
    return bank + "0" + branch


def gen_dl(rng, valid=True):
    states = sorted(V.INDIAN_DL_STATE_CODES)
    if valid:
        st, rto = rng.choice(states), rng.randint(1, 99)
        year = rng.randint(1985, 2025)
    else:
        mode = rng.choice(["state", "rto", "year"])
        st = rng.choice(["ZZ", "XX", "QQ", "ZA", "XY"]) if mode == "state" else rng.choice(states)
        rto = 0 if mode == "rto" else rng.randint(1, 99)
        year = rng.randint(1930, 1949) if mode == "year" else rng.randint(1985, 2025)
    serial = rd(rng, 7)
    if valid and rng.random() < 0.06:                       # 1-digit RTO, 14 characters
        r = str(rng.randint(1, 9))
        return f"{st}-{r} {year}{serial}" if rng.random() < 0.5 else f"{st}-{r}-{year}-{serial}"
    r2 = f"{rto:02d}"
    return pick(rng, [
        (f"{st}{r2}{year}{serial}", 38), (f"{st}{r2} {year}{serial}", 24),
        (f"{st}-{r2}-{year}-{serial}", 12), (f"{st}-{r2}{year}{serial}", 10),
        (f"{st}{r2}-{year}-{serial}", 4), (f"{st} {r2} {year} {serial}", 6),
        (f"{st}-{r2} {year} {serial}", 6),
    ])


def gen_voter(rng, valid=True):
    if rng.random() < 0.10:
        return f"{rl(rng, 2)}/{rd(rng, rng.choice([2, 3]))}/{rd(rng, 3)}/{rd(rng, 6)}"
    core = rl(rng, 3) + rd(rng, 7)
    return pick(rng, [(core, 80), (core[:3] + " " + core[3:], 12), (core[:3] + "-" + core[3:], 8)])


def gen_passport(rng, valid=True):
    core = rng.choice(LET) + rd(rng, 7, first="123456789")
    return pick(rng, [(core, 9), (core[0] + " " + core[1:], 1)])


def gen_uan(rng, valid=True):
    n = "10" + rd(rng, 10) if rng.random() < 0.7 else rd(rng, 12, first="123456789")
    return pick(rng, [(n, 85), (group(n, 4, " "), 15)])


# ---- classes used as *new* identifiers in the incremental-learning demos --------

def gen_tan(rng, valid=True):
    return rl(rng, 4) + rd(rng, 5) + rl(rng, 1)


def gen_vehicle(rng, valid=True):
    st = rng.choice(["MH", "KA", "DL", "TN", "UP", "GJ", "RJ", "WB", "KL", "AP", "TS", "HR", "PB", "MP", "CH", "OD"])
    rto = f"{rng.randint(1, 99):02d}"
    series = "".join(rng.choice("ABCDEFGHJKLMNPRSTUVWXYZ") for _ in range(rng.choice([1, 2, 2, 2, 3])))
    num = f"{rng.randint(1, 9999):04d}"
    return pick(rng, [(f"{st}{rto}{series}{num}", 55), (f"{st} {rto} {series} {num}", 25),
                      (f"{st}-{rto}-{series}-{num}", 15), (f"{st}{rto} {series}{num}", 5)])


def gen_mobile(rng, valid=True):
    n = rd(rng, 10, first="6789")
    return pick(rng, [(n, 30), (n[:5] + " " + n[5:], 20), ("+91 " + n, 15), ("+91-" + n, 10),
                      ("+91 " + n[:5] + " " + n[5:], 12), ("0" + n, 5), ("91" + n, 5), (n[:5] + "-" + n[5:], 3)])


_UPI_BANKS = ["okhdfcbank", "oksbi", "okicici", "okaxis", "ybl", "paytm", "upi", "apl", "ibl", "axl",
              "sbi", "hdfcbank", "icici", "axisbank", "fbl", "pnb", "barodampay", "cnrb", "kotak",
              "yesbank", "airtel", "jupiteraxis", "freecharge", "postbank", "aubank", "idfcbank",
              "indus", "federal", "dbs", "rbl", "hsbc", "okbizaxis", "ptyes", "ptsbi", "ikwik"]


def gen_upi(rng, valid=True):
    if rng.random() < 0.3:
        handle = rd(rng, 10, first="6789")
    else:
        first = "".join(rng.choice(string.ascii_lowercase) for _ in range(rng.randint(3, 9)))
        tail = pick(rng, [("", 5), (rd(rng, rng.randint(1, 4)), 3),
                          ("." + "".join(rng.choice(string.ascii_lowercase) for _ in range(rng.randint(3, 6))), 2),
                          ("_" + "".join(rng.choice(string.ascii_lowercase) for _ in range(rng.randint(2, 5))), 1)])
        handle = first + tail
    return f"{handle}@{rng.choice(_UPI_BANKS)}"


def gen_card(rng, valid=True):
    prefix = rng.choice(["4", "4", "51", "52", "53", "54", "55", "60", "65", "35", "2221"])
    body = prefix + rd(rng, 15 - len(prefix))
    n = body + V.luhn_generate_check_digit(body)
    return pick(rng, [(group(n, 4, " "), 55), (group(n, 4, "-"), 20), (n, 25)])


GENERATORS = {
    "AADHAAR": gen_aadhaar, "PAN": gen_pan, "GSTIN": gen_gstin, "IFSC": gen_ifsc,
    "DRIVING_LICENCE": gen_dl, "VOTER_ID": gen_voter, "PASSPORT": gen_passport, "UAN": gen_uan,
    "TAN": gen_tan, "VEHICLE_REG": gen_vehicle, "INDIAN_MOBILE": gen_mobile,
    "UPI_ID": gen_upi, "CREDIT_CARD": gen_card,
}
HAS_INVALID = {"AADHAAR", "GSTIN"}   # checksum classes: the checksum token can separate them. Structural near-misses (PAN category, DL state) are rejected by the rule layer before the classifier ever sees them
NOISE_IS_POSITIVE = {"GSTIN"}   # a valid 15-char mod-36 string is not a random order id
CHECKSUM_CLASSES = {"AADHAAR", "GSTIN", "CREDIT_CARD"}              # valid neutral -> positive
BASE_KEYS = ["AADHAAR", "PAN", "GSTIN", "IFSC", "DRIVING_LICENCE", "VOTER_ID", "PASSPORT", "UAN"]
DEMO_NEW_KEYS = ["TAN", "VEHICLE_REG", "INDIAN_MOBILE", "UPI_ID", "CREDIT_CARD"]


# ---------------------------------------------------------------------------
# keyword phrases per class  (positive context)
# ---------------------------------------------------------------------------

CLASS_KEYWORDS = {
    "AADHAAR": {"en": ["Aadhaar number", "Aadhaar No", "Aadhaar", "UID", "Aadhaar card number", "UIDAI number",
                       "Aadhar number", "Aadhaar Card No."],
                "hi": ["आधार संख्या", "आधार कार्ड", "आधार नंबर"], "gu": ["આધાર નંબર", "આધાર કાર્ડ"],
                "bn": ["আধার নম্বর"], "ta": ["ஆதார் எண்"]},
    "PAN": {"en": ["PAN", "PAN Number", "PAN card", "Permanent Account Number", "PAN No", "PAN no.", "Income Tax PAN"],
            "hi": ["पैन कार्ड", "पैन नंबर", "स्थायी लेखा संख्या"], "gu": ["પાન કાર્ડ", "પાન નંબર"],
            "bn": ["প্যান"], "ta": ["பான்"]},
    "GSTIN": {"en": ["GSTIN", "GST Number", "GST No", "GST Registration Number", "GST Reg. No.", "GST Identification Number"],
              "hi": ["जीएसटी संख्या", "जीएसटीआईएन"], "gu": ["જીએસટી નંબર"], "bn": ["জিএসটি"], "ta": ["ஜிஎஸ்டி"]},
    "IFSC": {"en": ["IFSC", "IFSC Code", "Bank IFSC", "IFS Code", "Branch IFSC", "NEFT IFSC", "RTGS IFSC code"],
             "hi": ["आईएफएससी कोड", "बैंक शाखा कोड"], "gu": ["આઈએફએસસી કોડ"], "bn": ["আইএফএসসি"], "ta": ["ஐஎஃப்எஸ்சி"]},
    "DRIVING_LICENCE": {"en": ["Driving Licence", "Driving License No", "DL No", "DL", "DL Number", "Licence No",
                               "License Number", "Driving Licence Number", "RTO licence no"],
                        "hi": ["ड्राइविंग लाइसेंस", "ड्राइविंग लाइसेंस संख्या"], "gu": ["ડ્રાઇવિંગ લાયસન્સ"],
                        "bn": ["ড্রাইভিং লাইসেন্স"], "ta": ["ஓட்டுநர் உரிமம்"]},
    "VOTER_ID": {"en": ["Voter ID", "EPIC No", "Voter ID (EPIC)", "Voter Card No", "EPIC Number", "Election Commission ID",
                        "Elector Photo Identity Card"],
                 "hi": ["मतदाता पहचान पत्र", "वोटर आईडी"], "gu": ["વોટર આઈડી"], "bn": ["ভোটার পরিচয়পত্র"], "ta": ["வாக்காளர் அடையாள அட்டை"]},
    "PASSPORT": {"en": ["Passport No", "Passport Number", "Passport", "Passport no.", "Indian Passport Number"],
                 "hi": ["पासपोर्ट संख्या", "पासपोर्ट नंबर"], "gu": ["પાસપોર્ટ નંબર"], "bn": ["পাসপোর্ট"], "ta": ["கடவுச்சீட்டு"]},
    "UAN": {"en": ["UAN", "EPFO UAN", "Universal Account Number", "UAN number", "PF UAN", "EPF UAN"],
            "hi": ["यूएएन संख्या", "भविष्य निधि"], "gu": ["યુએએન"], "bn": ["ইউএএন"], "ta": ["யுஏஎன்"]},
    "TAN": {"en": ["TAN", "TAN Number", "Tax Deduction Account Number", "TAN No", "Employer TAN", "TDS TAN"],
            "hi": ["टैन", "कर कटौती खाता संख्या"]},
    "VEHICLE_REG": {"en": ["Vehicle No", "Vehicle Registration Number", "Registration No", "RC No", "Reg. No.",
                           "Vehicle Number", "Number plate", "Car number"],
                    "hi": ["वाहन संख्या", "वाहन क्रमांक", "पंजीकरण संख्या"]},
    "INDIAN_MOBILE": {"en": ["Mobile", "Mobile No", "Phone", "Contact number", "Cell", "WhatsApp", "Phone number",
                             "Mobile Number", "Contact"],
                      "hi": ["मोबाइल नंबर", "फ़ोन", "संपर्क नंबर"], "gu": ["મોબાઇલ નંબર"]},
    "UPI_ID": {"en": ["UPI ID", "UPI", "VPA", "Pay to", "UPI address", "Virtual Payment Address", "Google Pay ID"],
               "hi": ["यूपीआई आईडी", "यूपीआई"]},
    "CREDIT_CARD": {"en": ["Card number", "Credit card", "Debit card", "Card No", "CC number", "Card",
                           "Credit Card Number", "Debit Card No."],
                    "hi": ["कार्ड नंबर", "क्रेडिट कार्ड"]},
}

# Paraphrases / typos that exist ONLY in the test split (robustness probe)
TEST_EXTRA_KEYWORDS = {
    "AADHAAR": ["adhaar no", "Aadhar Card Number", "AADHAAR NO.", "UID no"],
    "PAN": ["pan no", "P.A.N.", "PAN Card No."],
    "GSTIN": ["gst no.", "GSTIN No", "GST registration"],
    "IFSC": ["ifsc no", "IFSC code of branch", "bank ifsc code"],
    "DRIVING_LICENCE": ["licence no.", "driving lic no", "D.L. No", "DL no."],
    "VOTER_ID": ["epic no.", "voter id no", "Voter Identity Card"],
    "PASSPORT": ["passport no.", "PP No", "Passport #"],
    "UAN": ["uan no", "UAN No.", "EPFO number"],
    "TAN": ["tan no", "T.A.N."],
    "VEHICLE_REG": ["veh no", "vehicle reg no", "Reg no"],
    "INDIAN_MOBILE": ["mob no", "ph no", "Tel", "Mob."],
    "UPI_ID": ["upi id no", "UPI handle", "vpa id"],
    "CREDIT_CARD": ["card no.", "cc no", "Debit/Credit card"],
}

NOISE_KEYWORDS = {
    "train": ["Order ID", "Invoice No", "Tracking number", "Ticket #", "Reference code", "SKU", "Serial No",
              "Transaction ID", "Batch", "Lot number", "Employee code", "Case number", "Receipt no", "Part number",
              "Barcode", "Booking ref", "PNR", "Docket No", "Customer ID", "Request ID", "Session", "Build",
              "Coupon code", "Shipment", "Challan No", "Account ref", "ऑर्डर नंबर", "चालान क्रमांक",
              "ટ્રેકિંગ નંબર", "Bill No", "Product code", "Model No"],
    "test": ["Order Ref", "Invoice #", "Tracking ID", "Ticket no", "Ref", "Item code", "Serial", "Txn Id",
             "Lot", "EmpID", "Case #", "Receipt", "Part no.", "Shipping label", "Booking Id", "Waybill",
             "Cust. ID", "Req id", "Token", "Release", "Voucher", "Consignment", "Docket", "Policy ref",
             "बिल नंबर", "ઓર્ડર નંબર"],
}

KW_TEMPLATES = {
    "train": [
        "{kw}: {v}", "{kw} - {v}", "{kw} is {v}", "My {kw} is {v}.", "{kw} number: {v}", "{kw}\t{v}",
        "{kw} : {v}", "{kw}: {v} (verified)", "Please update your {kw} ({v}) in the portal.",
        "Applicant's {kw}: {v}, submitted for KYC.", '"{kw}": "{v}"', "{kw},{v}", "| {kw} | {v} |",
        "{kw}\n{v}", "as per records, {kw} {v} was verified", "Enter {kw}: [{v}]", "{kw} (copy attached) {v}",
        "<td>{kw}</td><td>{v}</td>", "{kw}={v}", "Customer {kw}: {v}; status: active",
    ],
    "test": [
        "{kw} => {v}", "{kw} # {v}", "Submitted {kw}: {v}", "{kw}  {v}", "Note: {kw} on file is {v}.",
        "'{kw}' : '{v}'", "[{kw}] {v}", "{kw}:\n  {v}", "Ref. {kw} {v} please confirm", "<{kw}>{v}</{kw}>",
        "(see {kw}: {v})", "KYC form - {kw} / {v}", "{kw} was recorded as {v} on the form",
        "{kw}; {v};",
    ],
}
NEUTRAL_TEMPLATES = {
    "train": ["{v}", "ID {v}", "Value: {v}", "No. {v}", "ref: {v}", "Name: Rahul Sharma, City: Pune, {v}",
              "{v}, Rahul Sharma", "Rahul Sharma | Bengaluru | {v} | active", "1,Amit Verma,{v},approved",
              "{v} ", "details: {v}"],
    "test": ["code={v}", "# {v}", "- {v}", "Customer: Neha Gupta; {v}; Mumbai", "{v};Kolkata;active",
             "id:{v}", "(attached: {v})", "S.No 7 | {v} | pending"],
}

_BUSINESS_FILLER = {
    "train": [
        "Customer onboarding form for the Bengaluru branch.", "Submitted on 12/03/2024 by the applicant.",
        "Please attach a self-attested copy of the document.", "Verification pending with the compliance team.",
        "The account was opened at the Andheri East branch.", "Kindly retain this slip for future reference.",
        "Employee joined the Pune office in April.", "Name: Rahul Sharma", "Address: 42, MG Road, Bengaluru, Karnataka",
        "Date of birth: 14/08/1990", "Nominee: Priya Sharma (spouse)", "Status: KYC under review",
        "ग्राहक पंजीकरण फॉर्म", "कृपया सभी विवरण भरें।", "અરજદારનું નામ: અમિત પટેલ",
        "Signature of the applicant", "Branch manager remarks: none", "Form 16 issued for the assessment year 2023-24.",
        "This is a system generated document and does not require a signature.", "Page 1 of 3",
    ],
    "test": [
        "Applicant details are listed below.", "Received at the Hyderabad regional office on Monday.",
        "Docs checked by the back-office team.", "Remarks: needs re-verification.", "Ward 14, Sector 9, Gurugram",
        "Father's name: Mahesh Gupta", "Mobile verification complete.", "Form submitted through the web portal.",
        "नाम: सुनीता वर्मा", "आवेदन संख्या दर्ज की गई।", "Ref: HR/2024/117", "Approved by: S. Iyer",
        "Annexure B attached", "Generated on 03-Jul-2025 11:42 IST", "Contact the helpdesk for corrections.",
    ],
}

_NAMES = {"train": ["Rahul Sharma", "Priya Nair", "Amit Verma", "Sunita Rao", "Karan Mehta", "Anjali Desai"],
          "test": ["Neha Gupta", "Vikram Singh", "Pooja Iyer", "Rohit Joshi", "Meera Pillai"]}

_corpus_cache: dict[str, list[str]] = {}


def _austen(split: str) -> list[str]:
    if not _corpus_cache:
        try:
            with open(CORPUS_PATH, encoding="utf-8", errors="ignore") as fh:
                text = fh.read().replace("\r", "")
        except OSError:
            text = ""
        raw = [re.sub(r"\s+", " ", s.strip().replace("\n", " ")) for s in text.split(".")]
        sents = [s + "." for s in raw if 40 < len(s) < 150]
        _corpus_cache["train"] = sents[0::2]       # disjoint halves
        _corpus_cache["test"] = sents[1::2]
    return _corpus_cache.get(split) or ["The document was filed on time."]


def filler(rng, split) -> str:
    pool = _BUSINESS_FILLER[split] + _austen(split)[:60]
    k = rng.choice([0, 1, 1, 2])
    parts = []
    for _ in range(k):
        parts.append(rng.choice(_BUSINESS_FILLER[split]) if rng.random() < 0.6 else rng.choice(_austen(split)))
    return (rng.choice([" ", "\n", "\n\n"])).join(parts)


# ---------------------------------------------------------------------------
# class-agnostic noise values  (NONE-class candidates)
# ---------------------------------------------------------------------------

def _noise_family(rng, family: str) -> str:
    if family == "d12":
        n = rd(rng, 11, first="23456789")
        chk = V.verhoeff_generate_check_digit(n)
        n += rng.choice([d for d in "0123456789" if d != chk])        # fails Verhoeff
        return pick(rng, [(n, 6), (group(n, 4, " "), 3)])
    if family == "d12valid":
        n = rd(rng, 11, first="23456789")
        n += V.verhoeff_generate_check_digit(n)
        return pick(rng, [(n, 6), (group(n, 4, " "), 3)])
    if family == "d12uan":
        return rd(rng, 12, first="123456789")
    if family == "phone":
        return gen_mobile(rng)
    if family == "d16":
        n = rd(rng, 16, first="456")
        return pick(rng, [(n, 2), (group(n, 4, " "), 2)])
    if family == "pan_like":
        return rl(rng, 5) + rd(rng, 4) + rl(rng, 1)
    if family == "tan_like":
        return gen_tan(rng)
    if family == "ifsc_like":
        return rl(rng, 4) + "0" + "".join(rng.choice(LET + "0123456789") for _ in range(6))
    if family == "a8":
        return rng.choice(LET) + rd(rng, 7)
    if family == "abc10":
        return rl(rng, 3) + rd(rng, 7)
    if family == "dl_like":
        return gen_dl(rng, True)
    if family == "gst_like":
        return gen_gstin(rng, False)
    if family == "vehicle":
        return gen_vehicle(rng)
    if family == "email":
        return "".join(rng.choice(string.ascii_lowercase) for _ in range(rng.randint(4, 9))) + "@" + rng.choice(
            ["gmail.com", "yahoo.co.in", "outlook.com", "company.in"])
    if family == "date":
        return f"{rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/{rng.randint(1995, 2025)}"
    if family == "amount":
        return f"{rng.randint(1, 99)},{rd(rng, 2)},{rd(rng, 3)}.00"
    if family == "hex":
        return "".join(rng.choice("0123456789abcdef") for _ in range(rng.choice([8, 12, 16, 24, 32])))
    if family == "version":
        return f"{rng.randint(0, 9)}.{rng.randint(0, 30)}.{rng.randint(0, 99)}"
    if family == "ip":
        return ".".join(str(rng.randint(1, 254)) for _ in range(4))
    return rd(rng, rng.randint(5, 9))


SHAPE_FAMILIES = ["d12", "d12valid", "d12uan", "phone", "d16", "pan_like", "tan_like", "ifsc_like", "a8",
                  "abc10", "dl_like", "gst_like", "vehicle"]
GENERIC_FAMILIES = ["email", "date", "amount", "hex", "version", "ip", "plain"]


def _compose(rng, value, template, kw, split, siblings=None) -> dict:
    text = template.format(kw=kw, v="\x00")
    left, right = text.split("\x00", 1)
    value_tpl = template.format(kw=kw, v=value)  # (not used for placement; kept for clarity)
    pre = filler(rng, split)
    post = filler(rng, split) if rng.random() < 0.5 else ""
    sib = ""
    if siblings and rng.random() < 0.35:
        sib = siblings(rng, split) + rng.choice(["\n", " ", "\n"])
    sib_after = ""
    if siblings and rng.random() < 0.2:
        sib_after = rng.choice(["\n", " "]) + siblings(rng, split)
    glue_l = rng.choice([" ", "\n"]) if pre else ""
    glue_r = rng.choice([" ", "\n"]) if post else ""
    l = (pre + glue_l + sib + left)[-120:]
    r = (right + sib_after + glue_r + post)[:120]
    return {"v": value, "l": l, "r": r}


def _make_sibling_fn(keys):
    """A line like 'PAN: ABCPE1234F' for another identifier (teaches 'nearest keyword wins')."""
    keys = list(keys)

    def fn(rng, split):
        k = rng.choice(keys)
        kw = rng.choice(CLASS_KEYWORDS[k]["en"])
        v = GENERATORS[k](rng, True)
        return f"{kw}: {v}"
    return fn


def _generic_sibling(rng, split):
    return rng.choice(["Name: " + rng.choice(_NAMES[split]), "City: Pune", "Date: 12/03/2024",
                       "Order ID: " + rd(rng, 6), "Amount: Rs. 4,500.00", "Status: active"])


def _kw(rng, key, split):
    kws = CLASS_KEYWORDS[key]
    langs = list(kws.keys())
    lang = "en" if rng.random() < 0.72 or len(langs) == 1 else rng.choice(langs)
    pool = list(kws[lang])
    if split == "test" and lang == "en" and rng.random() < 0.35:
        pool = TEST_EXTRA_KEYWORDS.get(key, pool)
    return rng.choice(pool)


def _noise_kw(rng, split):
    return rng.choice(NOISE_KEYWORDS[split])


_SEPS = {"train": [": ", " - ", " is ", "\t", " : ", "=", ", ", " | ", ":", " -> ", ": #", " ~ "],
         "test": [" => ", " # ", "  ", " / ", ":\n  ", "; ", " was recorded as ", " :: ", ". ", " (ID) "]}
_PREFIX = {"train": ["", "", "My ", "Applicant's ", "Customer ", "Enter ", "Your ", "Provide ", "Updated ", "Primary "],
           "test": ["", "", "Submitted ", "Note: ", "Ref. ", "KYC form - ", "Old ", "New ", "Verified ", "Declared "]}
_WRAP = {"train": [("", ""), ("", ""), ("[", "]"), ('"', '"'), ("(", ")"), ("<b>", "</b>"), ("", " (verified)")],
         "test": [("", ""), ("", ""), ("'", "'"), ("<i>", "</i>"), ("<", ">"), ("", " ok")]}


_GAP = {"train": ["", "", "", " number", " no.", " (copy attached)", " submitted separately", " for KYC",
                  " (for NRI applicants)", " as per records", " details", " of the applicant", " (self attested)"],
        "test": ["", "", "", " no", " (scan)", " on file", " given above", " for verification",
                 " (original seen)", " mentioned in form", " of account holder"]}


def _kw_template(rng, split):
    """Half fixed templates, half freshly composed: prefix + keyword + separator + wrapped value."""
    if rng.random() < 0.5:
        return rng.choice(KW_TEMPLATES[split])
    a, b = rng.choice(_WRAP[split])
    return rng.choice(_PREFIX[split]) + "{kw}" + rng.choice(_GAP[split]) + rng.choice(_SEPS[split]) + a + "{v}" + b


def _neutral_template(rng, split):
    return rng.choice(NEUTRAL_TEMPLATES[split])


# ---------------------------------------------------------------------------
# dataset builders
# ---------------------------------------------------------------------------

def generic_none_samples(rng, n, split) -> list[dict]:
    """Class-agnostic background: needs no knowledge of any identifier class."""
    out = []
    for _ in range(n):
        fam = rng.choice(GENERIC_FAMILIES + SHAPE_FAMILIES)
        v = _noise_family(rng, fam)
        if rng.random() < 0.7:
            s = _compose(rng, v, _kw_template(rng, split), _noise_kw(rng, split), split, _generic_sibling)
        else:
            s = _compose(rng, v, _neutral_template(rng, split), "", split, _generic_sibling)
        s["y"] = BACKGROUND
        s["c"] = "generic"
        out.append(s)
    return out


def class_samples(rng, key, n_pos, split, sibling_keys=None) -> list[dict]:
    """Positives + the hard negatives that belong to one identifier class."""
    gen = GENERATORS[key]
    sib = _make_sibling_fn(sibling_keys) if sibling_keys else _generic_sibling
    out = []
    n_kw = int(n_pos * 0.78)
    for i in range(n_pos):
        v = gen(rng, True)
        if i < n_kw:
            s = _compose(rng, v, _kw_template(rng, split), _kw(rng, key, split), split, sib)
            s["c"] = "kw"
        else:
            s = _compose(rng, v, _neutral_template(rng, split), "", split, sib)
            s["c"] = "checked" if key in CHECKSUM_CLASSES else "bare"
        s["y"] = key
        out.append(s)

    # negatives -----------------------------------------------------------------
    n_noise = 0 if key in NOISE_IS_POSITIVE else int(n_pos * 0.55)
    for _ in range(n_noise):                       # right shape, wrong (order-id like) context
        v = gen(rng, True)
        s = _compose(rng, v, _kw_template(rng, split), _noise_kw(rng, split), split, sib)
        s["y"] = BACKGROUND
        s["c"] = "noise"
        out.append(s)
    if key in HAS_INVALID:                         # near-miss in an identifier context
        for _ in range(int(n_pos * 0.4)):
            v = gen(rng, False)
            s = _compose(rng, v, _kw_template(rng, split), _kw(rng, key, split), split, sib)
            s["y"] = BACKGROUND
            s["c"] = "invalid"
            out.append(s)
        if key in CHECKSUM_CLASSES:                # invalid-checksum, no context
            for _ in range(int(n_pos * 0.2)):
                s = _compose(rng, gen(rng, False), _neutral_template(rng, split), "", split, sib)
                s["y"] = BACKGROUND
                s["c"] = "invalid"
                out.append(s)
    if key not in CHECKSUM_CLASSES:                # bare shape with no cue is NOT enough evidence
        for _ in range(int(n_pos * 0.45)):
            s = _compose(rng, gen(rng, True), _neutral_template(rng, split), "", split, sib)
            s["y"] = BACKGROUND
            s["c"] = "bare"
            out.append(s)
    return out


def build_samples(keys, n_pos: int, split: str, seed: int, n_general_none: int | None = None) -> list[dict]:
    """Samples for a SET of builtin-style identifier classes (all in one go)."""
    rng = random.Random(seed)
    out: list[dict] = []
    for k in keys:
        out.extend(class_samples(rng, k, n_pos, split, sibling_keys=keys))
    out.extend(generic_none_samples(rng, n_general_none if n_general_none is not None else n_pos, split))
    rng.shuffle(out)
    return out


# ---------------------------------------------------------------------------
# user-defined identifiers: synthesise training data from EXAMPLES only
# ---------------------------------------------------------------------------

class ExampleSynth:
    """Generates new plausible values from a handful of examples.

    Examples are grouped by layout (letters/digits/literals). For each run of
    a layout we either re-use observed run-strings (when the run is a fixed
    code such as a state prefix) or draw fresh random characters with the
    observed length range and first-character distribution. If a checksum is
    configured the last digit is repaired so generated values are valid.
    """

    def __init__(self, examples, full_regex=None, checksum=None):
        from ..registry import _run_skeleton
        self.examples = [e.strip() for e in examples if e.strip()]
        self.full_regex = full_regex
        self.checksum = (checksum or "").lower() or None
        self.layouts: dict[tuple, list] = {}
        for ex in self.examples:
            runs, i, parts = _run_skeleton(ex), 0, []
            for kind, n in runs:
                parts.append((kind, ex[i:i + n]))
                i += n
            self.layouts.setdefault(tuple(k for k, _ in parts), []).append(parts)
        self.sigs = sorted(self.layouts, key=lambda s: -len(self.layouts[s]))

    def _run_value(self, rng, kind, observed: list[str]) -> str:
        distinct = set(observed)
        if kind not in ("U", "D"):
            return observed[0]
        fixed = len(distinct) <= max(2, len(observed) // 3)
        if fixed and len(observed) >= 2:
            return rng.choice(observed)
        lens = [len(o) for o in observed]
        lo, hi = min(lens), max(lens)
        if kind == "D" and hi > lo:             # mirror the regex slack (rejected by full_regex if not allowed)
            lo, hi = max(lo - 1, 1), hi + 1
        n = rng.randint(lo, hi)
        firsts = [o[0] for o in observed]
        pool = LET if kind == "U" else "0123456789"
        s = "".join(rng.choice(pool) for _ in range(n))
        if len(set(firsts)) <= 4 and len(observed) >= 3:
            s = rng.choice(firsts) + s[1:]
        return s

    def _reformat(self, rng, v: str) -> str:
        """Same core value, different separators/grouping ("9876543210" -> "98765 43210"):
        real datasets format one identifier many ways."""
        m = re.search(r"[0-9](?:[\s\-./()]{0,2}[0-9])+", v)
        if not m or len(re.sub(r"\D", "", m.group(0))) < 5:
            return v
        digs = re.sub(r"\D", "", m.group(0))
        n = len(digs)
        style = rng.random()
        if style < 0.25:
            grouped = digs
        else:
            size = rng.choice([2, 3, 4, 5]) if n > 6 else 3
            sep = rng.choice([" ", "-", ".", " "])
            if n == 10 and rng.random() < 0.5:
                size = rng.choice([3, 5])
            grouped = sep.join(digs[i:i + size] for i in range(0, n, size))
            if n == 10 and rng.random() < 0.15:
                grouped = f"({digs[:3]}) {digs[3:6]}-{digs[6:]}"
        out = v[:m.start()] + grouped + v[m.end():]
        if n == 10 and digs[0] in "6789" and rng.random() < 0.35:        # country / trunk prefix
            cand = rng.choice(["+91 ", "+91", "91", "0", "+91-", "91 "]) + out
            if self.full_regex is not None and self.full_regex.fullmatch(cand):
                return cand
        return out

    def sample(self, rng) -> str:
        v = self._sample(rng)
        if rng.random() < 0.55:
            w = self._reformat(rng, v)
            if self.full_regex is None or self.full_regex.fullmatch(w):
                v = w
        return v

    def _sample(self, rng) -> str:
        if self.examples and rng.random() < 0.30:
            return rng.choice(self.examples)
        sig = rng.choice(self.sigs)          # every layout the user showed is practised equally
        rows = self.layouts[sig]
        out = []
        for idx, kind in enumerate(sig):
            out.append(self._run_value(rng, kind, [r[idx][1] for r in rows]))
        v = "".join(out)
        if self.checksum:
            v = self._fix_checksum(v)
        if self.full_regex is not None and not self.full_regex.fullmatch(v):
            return rng.choice(self.examples)
        return v

    def _fix_checksum(self, v: str) -> str:
        digs = [i for i, c in enumerate(v) if c.isdigit()]
        if len(digs) < 2:
            return v
        payload = "".join(v[i] for i in digs[:-1])
        chk = (V.luhn_generate_check_digit if self.checksum == "luhn"
               else V.verhoeff_generate_check_digit)(payload)
        return v[:digs[-1]] + chk + v[digs[-1] + 1:]

    def break_checksum(self, rng, v: str) -> str:
        digs = [i for i, c in enumerate(v) if c.isdigit()]
        if not digs:
            return v
        i = digs[-1]
        return v[:i] + rng.choice([d for d in "0123456789" if d != v[i]]) + v[i + 1:]


_CUSTOM_NEUTRAL = {
    "train": ["{v}\n", "7,Priya Nair,{v},Chennai,active", "\"{v}\"", "<td>{v}</td>", '"id": "{v}"',
              "Amit Verma,{v},approved", "{v},2024-03-12,paid", "row 14 | {v} | verified", "{v}|Pune|Rahul",
              "Rahul Sharma {v} Bengaluru", "id,name,city\n12,{v},Pune"],
    "test": ["{v};Delhi;ok", "'{v}'", "n=3, {v}, x", "Neha Gupta\t{v}\tMumbai", "[{v}]", "<v>{v}</v>",
             "55,{v},Kolkata", "- {v} -"],
}


def _is_neutral_noise(sample: dict) -> bool:
    """Background sample whose context contains no 'noise keyword' (order id, invoice...):
    a bare value, which for a NEW identifier is exactly the case the user wants detected."""
    text = (sample.get("l", "")[-60:] + " " + sample.get("r", "")[:60]).lower()
    return not any(k.lower() in text for ks in NOISE_KEYWORDS.values() for k in ks)


def custom_class_samples(rng, spec: dict, n_pos: int, split: str = "train") -> list[dict]:
    """Training samples for ONE user-defined identifier.

    spec: key, label, examples, negatives, keywords {lang: [...]}, regex, checksum
    """
    key = spec["key"]
    examples = spec["examples"]
    full_rx = re.compile(spec["regex"], re.IGNORECASE) if spec.get("regex") else None
    synth = ExampleSynth(examples, full_rx, spec.get("checksum"))
    kws_map = spec.get("keywords") or {}
    kws = [w for ws in kws_map.values() for w in ws] or [spec.get("label", key).lower()]
    out = []
    n_kw = int(n_pos * 0.55)               # the rest are bare values (CSV columns, JSON fields, free text)
    for i in range(n_pos):
        v = synth.sample(rng)
        if i < n_kw:
            s = _compose(rng, v, _kw_template(rng, split), rng.choice(kws), split, _generic_sibling)
        else:
            tpl = rng.choice(_CUSTOM_NEUTRAL[split]) if rng.random() < 0.5 else _neutral_template(rng, split)
            s = _compose(rng, v, tpl, "", split, _generic_sibling)
        s["y"] = key
        out.append(s)
    # same-shaped values in order-id / reference contexts are NOT this identifier
    for _ in range(int(n_pos * 0.6)):
        s = _compose(rng, synth.sample(rng), _kw_template(rng, split), _noise_kw(rng, split), split, _generic_sibling)
        s["y"] = BACKGROUND
        out.append(s)
    if spec.get("checksum"):                       # checksum-broken values in identifier context
        for _ in range(int(n_pos * 0.5)):
            v = synth.break_checksum(rng, synth.sample(rng))
            s = _compose(rng, v, _kw_template(rng, split), rng.choice(kws), split, _generic_sibling)
            s["y"] = BACKGROUND
            out.append(s)
    for neg in spec.get("negatives") or []:        # user-supplied "this is NOT it"
        for _ in range(max(4, n_pos // max(len(spec["negatives"]), 1) // 3)):
            tpl, kw = (_kw_template(rng, split), rng.choice(kws)) if rng.random() < 0.6 else (_neutral_template(rng, split), "")
            s = _compose(rng, neg, tpl, kw, split, _generic_sibling)
            s["y"] = BACKGROUND
            out.append(s)
    return out


def build_custom_session(specs: list[dict], n_pos: int, seed: int, n_general_none: int = 300) -> list[dict]:
    rng = random.Random(seed)
    out: list[dict] = []
    for sp in specs:
        out.extend(custom_class_samples(rng, sp, n_pos))
    generic = generic_none_samples(rng, n_general_none, "train")
    rxs = [re.compile(sp["regex"], re.IGNORECASE) for sp in specs if sp.get("regex")]
    generic = [g for g in generic
               if not (_is_neutral_noise(g) and any(rx.fullmatch(g["v"].strip()) for rx in rxs))]
    out.extend(generic)
    rng.shuffle(out)
    return out


def build_eval_set(keys, n_per_class: int, seed: int, n_none_per_class: int | None = None) -> list[dict]:
    """TEST split for identifiers that have ground-truth generators."""
    rng = random.Random(seed)
    out: list[dict] = []
    for k in keys:
        cs = class_samples(rng, k, n_per_class, "test", sibling_keys=list(keys))
        out.extend(cs)
    out.extend(generic_none_samples(rng, n_per_class, "test"))
    rng.shuffle(out)
    return out


def preset_examples(key: str, n: int = 40, seed: int = 7) -> list[str]:
    rng = random.Random(seed)
    return [GENERATORS[key](rng, True) for _ in range(n)]
