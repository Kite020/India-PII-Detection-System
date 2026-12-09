"""
context_keywords.py
===================
Multilingual keyword sets used for CONTEXT PROXIMITY scoring.

A bare 12-digit number is ambiguous (Aadhaar? UAN? order id?). If a nearby
label such as "आधार संख्या" / "Aadhaar No." / "આધાર નંબર" is present the
confidence goes up sharply.

Fixes over the first version
----------------------------
* ASCII keywords are matched on WORD BOUNDARIES. Before, "pan" matched inside
  "company"/"japan"/"expand", "uan" inside "quantity", "dl" inside "handle" -
  each such accidental hit wrongly corroborated a candidate.
* Keywords carry a distance (characters between keyword and candidate) so the
  classifier can use "how close" and not just "is there one".
* More real-world labels were added (``DL:``, ``licence``, ``EPIC``, ``NEFT``...).
* User-defined identifiers contribute their own keywords at runtime.
"""

from __future__ import annotations
import re
from dataclasses import dataclass
from functools import lru_cache

CONTEXT_KEYWORDS = {
    "AADHAAR": {
        "en": ["aadhaar", "aadhar", "adhar", "uidai", "uid", "uid number", "aadhaar no",
               "aadhaar number", "unique identification", "enrolment no"],
        "hi": ["आधार", "आधार संख्या", "आधार कार्ड", "पहचान संख्या", "यूआईडी"],
        "gu": ["આધાર", "આધાર નંબર", "આધાર કાર્ડ"],
        "bn": ["আধার", "আধার নম্বর", "আধার কার্ড"],
        "ta": ["ஆதார்", "ஆதார் எண்"],
    },
    "PAN": {
        "en": ["pan", "pan no", "pan number", "pan card", "permanent account number",
               "income tax", "income-tax", "incometax", "itr"],
        "hi": ["पैन", "स्थायी लेखा संख्या", "पैन कार्ड", "आयकर"],
        "gu": ["પાન", "કાયમી ખાતા નંબર", "પાન કાર્ડ"],
        "bn": ["প্যান", "স্থায়ী হিসাব নম্বর"],
        "ta": ["பான்", "நிரந்தர கணக்கு எண்"],
    },
    "GSTIN": {
        "en": ["gstin", "gst", "gst no", "gst number", "gst reg", "gst registration",
               "gstn", "goods and services tax"],
        "hi": ["जीएसटी", "जीएसटीआईएन", "वस्तु एवं सेवा कर"],
        "gu": ["જીએસટી", "જીએસટીઆઈએન"],
        "bn": ["জিএসটি"],
        "ta": ["ஜிஎஸ்டி"],
    },
    "IFSC": {
        "en": ["ifsc", "ifsc code", "ifs code", "bank branch code", "branch code",
               "routing", "neft", "rtgs", "imps", "bank details"],
        "hi": ["आईएफएससी", "बैंक शाखा कोड"],
        "gu": ["આઈએફએસસી", "બેંક શાખા કોડ"],
        "bn": ["আইএফএসসি"],
        "ta": ["ஐஎஃப்எஸ்சி"],
    },
    "DRIVING_LICENCE": {
        "en": ["driving licence", "driving license", "driving lic", "driver's license",
               "driver licence", "dl", "d.l.", "dl no", "dl number", "dl#", "licence no",
               "license no", "licence number", "license number", "licence", "license",
               "rto", "regional transport office"],
        "hi": ["ड्राइविंग लाइसेंस", "ड्राइविंग लाइसेन्स", "चालक अनुज्ञप्ति", "आरटीओ", "लाइसेंस"],
        "gu": ["ડ્રાઇવિંગ લાયસન્સ", "ડ્રાઈવિંગ લાયસન્સ", "આરટીઓ", "લાયસન્સ"],
        "bn": ["ড্রাইভিং লাইসেন্স"],
        "ta": ["ஓட்டுநர் உரிமம்"],
    },
    "VOTER_ID": {
        "en": ["voter id", "voter", "voter card", "epic", "epic no", "epic number",
               "elector", "election commission", "eci"],
        "hi": ["मतदाता पहचान पत्र", "वोटर आईडी", "निर्वाचन आयोग", "मतदाता"],
        "gu": ["મતદાર ઓળખ કાર્ડ", "વોટર આઈડી", "મતદાર"],
        "bn": ["ভোটার পরিচয়পত্র"],
        "ta": ["வாக்காளர் அடையாள அட்டை"],
    },
    "PASSPORT": {
        "en": ["passport", "passport no", "passport number", "travel document"],
        "hi": ["पासपोर्ट", "पासपोर्ट संख्या"],
        "gu": ["પાસપોર્ટ", "પાસપોર્ટ નંબર"],
        "bn": ["পাসপোর্ট"],
        "ta": ["கடவுச்சீட்டு"],
    },
    "UAN": {
        "en": ["uan", "universal account number", "epfo", "provident fund", "epf",
               "pf no", "pf number"],
        "hi": ["यूएएन", "भविष्य निधि", "ईपीएफओ"],
        "gu": ["યુએએન", "ભવિષ્ય નિધિ"],
        "bn": ["ইউএএন", "ভবিষ্য তহবিল"],
        "ta": ["யுஏஎன்", "வருங்கால வைப்பு நிதி"],
    },
}

CONTEXT_WINDOW_CHARS = 60  # characters to look before/after a match for keywords


@dataclass(frozen=True)
class KeywordHit:
    word: str
    lang: str
    distance: int      # characters between keyword and candidate (0 = adjacent)

    def __str__(self) -> str:
        return f"{self.word} ({self.lang})"


def _is_ascii(s: str) -> bool:
    return all(ord(c) < 128 for c in s)


@lru_cache(maxsize=4096)
def _compile_ascii(word: str) -> "re.Pattern":
    # \b is unreliable around punctuation inside the keyword ("d.l.", "dl#"),
    # so use explicit alnum look-arounds instead.
    return re.compile(r"(?<![a-z0-9])" + re.escape(word.lower()) + r"(?![a-z0-9])")


def keywords_for(id_type: str, registry_keywords: dict | None = None) -> dict:
    if registry_keywords is not None:
        return registry_keywords
    return CONTEXT_KEYWORDS.get(id_type, {})


def find_keyword_hits(text: str, start: int, end: int, id_type: str,
                      registry_keywords: dict | None = None) -> list[KeywordHit]:
    """Keyword hits within CONTEXT_WINDOW_CHARS of [start, end), nearest first."""
    lo = max(0, start - CONTEXT_WINDOW_CHARS)
    hi = min(len(text), end + CONTEXT_WINDOW_CHARS)
    left = text[lo:start].lower()
    right = text[end:hi].lower()
    hits: list[KeywordHit] = []
    for lang, words in keywords_for(id_type, registry_keywords).items():
        for w in words:
            wl = w.lower()
            best = None
            if _is_ascii(wl):
                rx = _compile_ascii(wl)
                for m in rx.finditer(left):
                    best = min(best, len(left) - m.end()) if best is not None else len(left) - m.end()
                for m in rx.finditer(right):
                    best = min(best, m.start()) if best is not None else m.start()
            else:
                i = left.rfind(wl)
                if i != -1:
                    d = len(left) - (i + len(wl))
                    best = d if best is None else min(best, d)
                j = right.find(wl)
                if j != -1:
                    best = j if best is None else min(best, j)
            if best is not None:
                hits.append(KeywordHit(w, lang, best))
    hits.sort(key=lambda h: (h.distance, -len(h.word)))
    return hits


def find_nearby_keywords(text: str, start: int, end: int, id_type: str,
                         registry_keywords: dict | None = None) -> list[str]:
    """Backwards-compatible: keyword labels like ``"aadhaar (en)"``."""
    return [str(h) for h in find_keyword_hits(text, start, end, id_type, registry_keywords)]
