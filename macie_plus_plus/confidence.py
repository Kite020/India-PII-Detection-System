"""
confidence.py
=============
Combines three independent kinds of evidence into one explainable tier:

    rules     checksum / structural validation        (validators.py)
    context   multilingual keyword proximity          (context_keywords.py)
    learned   class-incremental classifier P(class|x)  (ml/incremental.py)

Tiers
-----
HIGH      strong rule evidence AND corroboration (context keyword and/or
          classifier) - safe to act on automatically.
MEDIUM    strong rule evidence alone, or weak evidence + corroboration.
LOW       matched the candidate regex but is unconvincing (failed checksum,
          weak shape without corroboration). Hidden in high_precision mode.
REJECTED  fails validation outright, or the classifier is confident it is not
          this identifier - never reported.

Hard rules that never change:
  * a failed checksum can never exceed LOW, whatever the context says;
  * the classifier can DEMOTE rule-validated findings, and can only PROMOTE
    "weak"/"ml" evidence (shape-only identifiers), never checksum/strong ones.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional

RANK = {"REJECTED": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3}
TIER = {v: k for k, v in RANK.items()}


@dataclass
class Finding:
    id_type: str
    label: str
    raw_text: str
    normalized_value: str
    start: int
    end: int
    confidence: str            # HIGH / MEDIUM / LOW
    checksum_valid: bool
    context_matches: list = field(default_factory=list)
    reason: str = ""
    ocr_corrected: bool = False
    ml_probability: Optional[float] = None   # P(this identifier | candidate, context)
    ml_top_class: Optional[str] = None       # classifier's own best guess
    ml_top_probability: Optional[float] = None
    evidence: str = ""                       # checksum | strong | weak | ml

    def to_dict(self):
        return {
            "type": self.id_type,
            "label": self.label,
            "value_masked": mask_value(self.normalized_value),
            "position": [self.start, self.end],
            "confidence": self.confidence,
            "checksum_valid": self.checksum_valid,
            "context_matches": self.context_matches,
            "reason": self.reason,
            "ocr_corrected": self.ocr_corrected,
            "ml_probability": self.ml_probability,
            "ml_top_class": self.ml_top_class,
            "evidence": self.evidence,
        }


def mask_value(value: str) -> str:
    """Show only first 2 and last 2 characters - safe for logs/reports."""
    v = value
    if len(v) <= 4:
        return "*" * len(v)
    return v[:2] + "*" * (len(v) - 4) + v[-2:]


def severity_of(confidence: str) -> str:
    return {"HIGH": "High", "MEDIUM": "Medium", "LOW": "Low"}.get(confidence, "Low")


def decide_tier(valid: bool, strength: str, has_context: bool,
                p_class: Optional[float], p_none: Optional[float], ambiguous: bool = False,
                g_score: Optional[float] = None, g_veto: Optional[float] = None) -> str:
    """Return the final tier for one (candidate, identifier) pair.

    p_class / p_none are the classifier's probabilities (None = no model).
    """
    ml = p_class is not None
    if strength == "gliner":
        tier = _gliner_only_tier(has_context, p_class, p_none, g_score or 0.0)
        return _apply_veto(tier, g_veto, g_score)
    tier = _decide_tier(valid, strength, has_context, p_class, p_none, ambiguous)
    if g_score is not None and valid and strength in ("ml", "weak"):
        # an independent semantic model also calls this span by the identifier's name
        if g_score >= 0.80 and has_context and RANK[tier] >= RANK["MEDIUM"]:
            tier = "HIGH"
        elif g_score >= 0.55 and RANK[tier] < RANK["MEDIUM"] and (p_class is None or p_class >= 0.05):
            tier = "MEDIUM"
        elif g_score >= 0.40 and tier == "REJECTED" and (p_class is None or p_class >= 0.02):
            tier = "LOW"
    if strength in ("ml", "weak"):
        tier = _apply_veto(tier, g_veto, g_score)
    return tier


def _apply_veto(tier: str, g_veto: Optional[float], g_score: Optional[float]) -> str:
    """GLiNER, offered competing labels, prefers 'order number' / 'timestamp' / ... for this span
    over the identifier -> one tier down (never up). Checksum/strong identifiers are never vetoed."""
    if g_veto is not None and g_veto >= 0.60 and (g_score is None or g_veto > g_score + 0.05):
        return TIER[max(RANK[tier] - 1, 0)]
    return tier


def _gliner_only_tier(has_context: bool, p_class, p_none, g: float) -> str:
    """Span found only by GLiNER (layout not covered by any learned regex)."""
    tier = "REJECTED"
    if g >= 0.85:
        tier = "HIGH" if has_context else "MEDIUM"
    elif g >= 0.60:
        tier = "MEDIUM"
    elif g >= 0.40:
        tier = "LOW"
    if tier != "REJECTED" and p_class is not None and not has_context and p_class < 0.03 and (p_none or 0) > 0.9:
        tier = TIER[max(RANK[tier] - 1, 1)]              # classifier firmly says background text
    return tier


def _decide_tier(valid: bool, strength: str, has_context: bool,
                 p_class: Optional[float], p_none: Optional[float], ambiguous: bool = False) -> str:
    ml = p_class is not None

    # ---- failed validation -------------------------------------------------
    if not valid:
        if strength == "checksum":
            # Mathematical proof it is NOT a valid identifier. A nearby keyword
            # must never override that - capped at LOW, hidden by default.
            return "LOW"
        return "REJECTED"

    # ---- shape-only / user-defined identifiers: the classifier decides ----------
    # The value already matches the identifier's learned format. A new class is trained from
    # few examples, so its probabilities are modest (0.4-0.8 is typical for a *correct*
    # hit); demanding p >= 0.7 hid most true values. Instead: does the class beat "not PII"?
    if strength == "ml":
        if not ml:
            return "LOW" if not has_context else "MEDIUM"
        pn = p_none or 0.0
        if has_context:
            if p_class >= 0.80:
                return "HIGH"
            if p_class >= 0.20 or p_class > pn:
                return "MEDIUM"
            return "LOW" if p_class >= 0.05 else "REJECTED"
        if ambiguous:
            # a plain run of digits with nothing around it: it fits the format, but so does any
            # other number of that length. Never asserted on its own - a column header, a keyword
            # or column-level consistency (see detector._column_vote) is needed for MEDIUM.
            if p_class >= 0.90:
                return "MEDIUM"
            return "LOW" if p_class >= 0.10 else "REJECTED"
        if p_class >= 0.98:
            return "HIGH"
        if p_class >= 0.45 or (p_class >= 0.25 and p_class > pn):
            return "MEDIUM"
        if p_class >= 0.10:
            return "LOW"
        return "REJECTED"

    # ---- weak: shape is right but not convincing on its own -----------------
    if strength == "weak":
        if has_context:
            tier = "MEDIUM"
            if ml and p_class >= 0.80:
                tier = "HIGH"
        else:
            tier = "LOW"
            if ml and p_class >= 0.90:
                tier = "MEDIUM"
        if ml and not has_context and p_class < 0.10 and (p_none or 0) > 0.5:
            tier = "REJECTED"
        return tier

    # ---- checksum / strong ----------------------------------------------------
    tier = "HIGH" if has_context else "MEDIUM"
    if ml:
        if tier == "HIGH" and p_class < 0.50:
            tier = "MEDIUM"
        if p_class < 0.25 and (p_none or 0) > p_class:
            # the surrounding text looks like a non-PII context (order id, invoice
            # number...): demote one level - but never below MEDIUM when a keyword AND
            # strong rule evidence agree (the classifier is ~90 % accurate; it must not
            # be allowed to veto both)
            floor = RANK["MEDIUM"] if has_context else RANK["LOW"]
            tier = TIER[max(RANK[tier] - 1, floor)]
    return tier


# Backwards compatible helper kept for external callers / old tests.
def score_confidence(checksum_valid: bool, has_real_checksum: bool, context_matches: list) -> str:
    strength = "checksum" if has_real_checksum else "strong"
    return decide_tier(checksum_valid, strength, bool(context_matches), None, None)
