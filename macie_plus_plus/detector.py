"""
detector.py
===========
The Macie++ detection pipeline (v2).

Per document:
    1. every ACTIVE identifier's loose candidate regex proposes spans
       (built-in identifiers and user-defined / learned ones alike)
    2. normalise (separators, native-script digits) and validate (checksum or
       structure); retry once with position-aware OCR correction
    3. denylist (sequential / repeated / known-dummy values)
    4. context-keyword proximity (word-boundary, multilingual)
    5. ONE batched pass of the class-incremental classifier over all candidates
       -> P(identifier | candidate, surrounding text) for every known class
    6. confidence.decide_tier fuses rules + context + classifier
    7. overlapping candidates compete; the best explanation of each span wins

Run modes
    high_precision (default)  HIGH and MEDIUM only
    high_recall               LOW included, for human triage
"""

from __future__ import annotations
import os
import re
from dataclasses import dataclass
from typing import List, Optional

from . import denylist, patterns, tabular
from .confidence import Finding, RANK, decide_tier
from .context_keywords import find_keyword_hits
from .gliner_backend import DECOY_LABELS, GlinerExtractor, get_shared_extractor
from .ml.predictor import ClassifierService, get_shared_service
from .registry import BACKGROUND, IdentifierRegistry, IdentifierSpec, get_registry
from .validators import ValidationResult


# a column vote needs a format that random numbers rarely fit (see IdentifierSpec.random_match_rate);
# lower = stricter. 0.25 keeps mixed-layout identifiers but not 'any 10-digit number' columns.
VOTE_MAX_RANDOM = float(os.environ.get("MACIE_VOTE_MAX_RANDOM", 0.25))


@dataclass
class _Cand:
    spec: IdentifierSpec
    start: int
    end: int
    raw: str
    normalized: str
    vr: ValidationResult
    ocr_corrected: bool
    hits: list
    order: int
    ml_row: int = -1
    header: Optional[str] = None
    col: Optional[tuple] = None
    col_share: Optional[float] = None
    g_score: Optional[float] = None
    g_only: bool = False
    g_veto: Optional[float] = None
    g_veto_label: Optional[str] = None
    tier: str = "REJECTED"
    p_class: Optional[float] = None
    p_none: Optional[float] = None
    top_class: Optional[str] = None
    top_p: Optional[float] = None


class MaciePlusPlusDetector:

    def __init__(self, mode: str = "high_precision", enabled_types: List[str] | None = None,
                 use_ml: bool = True, registry: IdentifierRegistry | None = None,
                 service: ClassifierService | None = None,
                 use_column_headers: bool = True, use_column_vote: bool = True,
                 use_gliner: Optional[bool] = None, gliner: GlinerExtractor | None = None):
        if mode not in ("high_precision", "high_recall"):
            raise ValueError("mode must be 'high_precision' or 'high_recall'")
        self.mode = mode
        self.use_column_headers = use_column_headers      # column names as context (tables)
        self.use_column_vote = use_column_vote            # column-level consistency (tables)
        # GLiNER: None = use it when installed (MACIE_GLINER=auto); False = never; True = require config
        self.gliner = None
        if use_gliner is not False:
            ex = gliner or get_shared_extractor()
            if ex.available:
                self.gliner = ex
        self.registry = registry or get_registry()
        self.registry.refresh_if_changed()
        known = self.registry.keys()
        self.enabled_types = [k for k in (enabled_types or known) if k in known]
        self.service = (service or get_shared_service()) if use_ml else None
        if self.service is not None:
            self.service.refresh_if_changed()

    # ------------------------------------------------------------------ helpers
    @property
    def ml_model(self):
        """Backwards-compatible handle used by older code/tests."""
        return self.service

    @staticmethod
    def _validate(spec: IdentifierSpec, raw: str):
        """-> (normalized, ValidationResult, ocr_corrected)"""
        norm = spec.normalize(raw)
        vr = spec.check(norm)
        if vr.ok:
            return norm, vr, False
        if spec.ocr_positions:
            corrected = patterns.ocr_correct_at_positions(norm, spec.ocr_positions)
            if corrected != norm:
                # only trust a correction when most digit positions were real digits;
                # otherwise any letter soup could be "corrected" into validity
                real = patterns.count_true_digits_at(norm, spec.ocr_positions)
                if real >= max(1, len(spec.ocr_positions) // 2):
                    vr2 = spec.check(corrected)
                    if vr2.ok:
                        return corrected, vr2, True
        return norm, vr, False

    # --------------------------------------------------------------------- scan
    def scan(self, text: str) -> List[Finding]:
        prepared = patterns.normalize_digits(text)
        header_of = tabular.header_resolver(prepared) if self.use_column_headers else None   # CSV/TSV/XLSX-style text
        cands: list[_Cand] = []
        seen = set()
        for order, key in enumerate(self.enabled_types):
            spec = self.registry.get(key)
            for rx in spec.patterns:
                for m in rx.finditer(prepared):
                    sig = (key, m.start(), m.end())
                    if sig in seen:
                        continue
                    seen.add(sig)
                    raw = m.group(0)
                    norm, vr, ocr = self._validate(spec, raw)
                    if not vr.ok and vr.strength != "checksum":
                        continue                                   # structurally impossible
                    if denylist.is_denylisted(key, norm, spec.ignore_values or None,
                                              digits_only_type=(None if spec.builtin else False)):
                        continue
                    hits = find_keyword_hits(prepared, m.start(), m.end(), key, spec.keywords)
                    loc = header_of.locate(m.start()) if header_of else None
                    col = loc[2] if loc else None
                    if col:
                        ctx = col + ": "
                        known = {h.word for h in hits}
                        hits += [h for h in find_keyword_hits(ctx, len(ctx), len(ctx), key, spec.keywords)
                                 if h.word not in known]
                    cands.append(_Cand(spec, m.start(), m.end(), raw, norm, vr, ocr, hits, order, header=col,
                                       col=(loc[0], loc[1], loc[3]) if loc else None))
        self._gliner_pass(prepared, cands, seen, header_of)
        if not cands:
            return []

        # ---- one batched classifier pass over the unique spans --------------------
        probs, classes = None, []
        if self.service is not None and self.service.is_available:
            uniq: dict[tuple, int] = {}
            spans = []
            for c in cands:
                k = (c.start, c.end)
                if k not in uniq:
                    uniq[k] = len(spans)
                    if c.header:      # classifier sees "<column>: <value>", like a keyword-labelled sample
                        left = c.header + ": "
                        v = prepared[c.start:c.end]
                        spans.append((left + v + prepared[c.end:c.end + 80], len(left), len(left) + len(v)))
                    else:
                        spans.append((prepared, c.start, c.end))
                c.ml_row = uniq[k]
            probs = self.service.predict_proba(spans)
            classes = self.service.classes
        for c in cands:
            if probs is not None and c.spec.key in classes:
                row = probs[c.ml_row]
                c.p_class = float(row[classes.index(c.spec.key)])
                c.p_none = float(row[classes.index(BACKGROUND)])
                top = int(row.argmax())
                c.top_class, c.top_p = classes[top], float(row[top])
            c.tier = decide_tier(c.vr.ok, c.vr.strength, bool(c.hits), c.p_class, c.p_none,
                                 ambiguous=(c.vr.strength == "ml" and c.raw.strip().isdigit()),
                                 g_score=c.g_score, g_veto=c.g_veto)

        # ---- column-level voting (tables): a column that is overwhelmingly one identifier --------
        if self.use_column_vote:
            self._column_vote(cands)

        # ---- overlapping candidates compete; best explanation wins ----------------
        live = [c for c in cands if c.tier != "REJECTED"]
        live.sort(key=lambda c: (-RANK[c.tier], -(c.p_class if c.p_class is not None else 0.0),
                                 -int(c.vr.strength == "checksum" and c.vr.ok), -(c.end - c.start), c.order))
        chosen: list[_Cand] = []
        for c in live:
            if any(c.start < d.end and d.start < c.end for d in chosen):
                continue
            chosen.append(c)

        findings: List[Finding] = []
        for c in sorted(chosen, key=lambda c: c.start):
            if c.tier == "LOW" and self.mode == "high_precision":
                continue
            findings.append(self._to_finding(c))
        return findings

    def _gliner_pass(self, prepared: str, cands: list, seen: set, header_of) -> None:
        """Ask GLiNER for the learned identifiers' labels; attach its score to matching regex
        candidates and add candidates for spans no learned regex proposed."""
        if self.gliner is None:
            return
        labels = {}
        for key in self.enabled_types:
            sp = self.registry.get(key)
            if not sp.builtin or os.environ.get("MACIE_GLINER_BUILTIN") == "1":
                labels[key] = sp.label
        if not labels:
            return
        order0 = len(self.enabled_types)
        decoys = DECOY_LABELS if os.environ.get("MACIE_GLINER_DECOYS", "1") != "0" else None
        found = self.gliner.extract(prepared, labels, decoys=decoys)
        vetoes = [(a, b, key[len("~decoy:"):], sc) for a, b, key, sc in found if key.startswith("~decoy:")]
        for a, b, key, score in [f for f in found if not f[2].startswith("~decoy:")]:
            while a < b and not prepared[a].isalnum():
                a += 1
            while b > a and not prepared[b - 1].isalnum():
                b -= 1
            raw = prepared[a:b]
            if not (3 <= len(raw) <= 40) or not any(ch.isdigit() for ch in raw) or "\n" in raw:
                continue
            same = [c for c in cands if c.spec.key == key and c.start < b and a < c.end]
            if same:
                for c in same:
                    c.g_score = max(c.g_score or 0.0, score)
                continue
            if (key, a, b) in seen:
                continue
            spec = self.registry.get(key)
            norm = spec.normalize(raw)
            if denylist.is_denylisted(key, norm, spec.ignore_values or None,
                                      digits_only_type=(None if spec.builtin else False)):
                continue
            seen.add((key, a, b))
            hits = find_keyword_hits(prepared, a, b, key, spec.keywords)
            loc = header_of.locate(a) if header_of else None
            col = loc[2] if loc else None
            c = _Cand(spec, a, b, raw, norm, ValidationResult(True, "gliner", f"GLiNER span score {score:.2f}"),
                      False, hits, order0 + len(cands), header=col,
                      col=(loc[0], loc[1], loc[3]) if loc else None)
            c.g_score, c.g_only = score, True
            cands.append(c)
        for a, b, lab, sc in vetoes:                       # GLiNER prefers a competing label here
            for c in cands:
                if c.start < b and a < c.end and sc > (c.g_veto or 0.0):
                    c.g_veto, c.g_veto_label = sc, lab

    @staticmethod
    def _column_vote(cands: list) -> None:
        """If >= 70 % of a table column's cells fit ONE learned / shape-only identifier and the
        classifier leans towards it on average (mean P >= 0.30), every fitting cell in that column
        is at least MEDIUM. Columns with a meaningful non-matching header are never voted. This rescues bare values that are ambiguous one by one (e.g. 10-digit numbers)
        but unambiguous as a column. Rule-verified (checksum / strong) types need no rescue."""
        groups: dict[tuple, list] = {}
        for c in cands:
            if c.col and c.vr.ok and c.vr.strength in ("ml", "weak") and c.p_class is not None:
                # a column with a real, non-matching name ("order_id", "tracking_no") is what its name
                # says; only unnamed / generic columns (none, c3, field_2, value...) may be voted
                if c.header and not c.hits and not tabular.is_generic_header(c.header):
                    continue
                groups.setdefault((c.col[0], c.col[1], c.spec.key), []).append(c)
        best: dict[tuple, tuple] = {}
        for (seg, col, key), cs in groups.items():
            rows = cs[0].col[2]
            if rows < 10:
                continue
            share = len({c.start for c in cs}) / rows
            mean_p = sum(c.p_class for c in cs) / len(cs)
            # selectivity: if random numbers of the same lengths fit the format about as often as
            # these cells do, "most cells fit" proves nothing -> no vote
            spec = cs[0].spec
            rand = sum(spec.random_match_rate(len(re.sub(r"[^0-9]", "", c.raw)))
                       if not re.search(r"[A-Za-z]", c.raw) else 0.0 for c in cs) / len(cs)
            if share >= 0.7 and mean_p >= 0.10 and rand < VOTE_MAX_RANDOM:
                score = share * mean_p
                if (seg, col) not in best or score > best[(seg, col)][0]:
                    best[(seg, col)] = (score, key, share)
        for (seg, col), (_, key, share) in best.items():
            for c in groups[(seg, col, key)]:
                c.col_share = share
                if RANK[c.tier] < RANK["MEDIUM"]:
                    c.tier = "MEDIUM"

    # ---------------------------------------------------------------- reporting
    @staticmethod
    def _to_finding(c: _Cand) -> Finding:
        s = c.spec
        parts = []
        if c.vr.strength == "checksum":
            parts.append(f"checksum verified ({c.vr.note})" if c.vr.ok else f"checksum failed ({c.vr.note})")
        elif c.vr.strength == "gliner":
            parts.append("span proposed by the GLiNER zero-shot model (no learned regex covers this layout)")
        elif c.vr.strength == "ml":
            parts.append("format matches the learned identifier definition")
        elif c.vr.strength == "weak":
            parts.append(f"shape matches ({c.vr.note}); shape alone is weak evidence")
        else:
            parts.append(f"structural format verified ({c.vr.note})")
        if c.ocr_corrected:
            parts.append("OCR-confusable characters auto-corrected and re-verified")
        if c.col_share:
            parts.append(f"column-level evidence: {c.col_share:.0%} of this table column fits {s.key}")
        if c.g_score is not None and not c.g_only:
            parts.append(f"GLiNER agrees: labelled '{s.label}' (score {c.g_score:.2f})")
        elif c.g_only:
            parts.append(f"GLiNER score {c.g_score:.2f} for '{s.label}'")
        if c.g_veto is not None and c.g_veto >= 0.60 and (c.g_score is None or c.g_veto > c.g_score + 0.05):
            parts.append(f"GLiNER prefers the label '{c.g_veto_label}' ({c.g_veto:.2f}) for this value - confidence lowered")
        if c.hits:
            parts.append("context keyword(s): " + ", ".join(str(h) for h in c.hits[:3]))
        else:
            parts.append("no corroborating context keyword nearby")
        if c.p_class is not None:
            txt = f"classifier P({s.key})={c.p_class:.2f}"
            if c.top_class and c.top_class != s.key:
                txt += f" (classifier's top guess: {'none' if c.top_class == BACKGROUND else c.top_class} {c.top_p:.2f})"
            parts.append(txt)
        return Finding(
            id_type=s.key, label=s.label, raw_text=c.raw, normalized_value=c.normalized,
            start=c.start, end=c.end, confidence=c.tier,
            checksum_valid=bool(c.vr.ok and c.vr.strength == "checksum"),
            context_matches=[str(h) for h in c.hits], reason="; ".join(parts),
            ocr_corrected=c.ocr_corrected, ml_probability=c.p_class,
            ml_top_class=c.top_class, ml_top_probability=c.top_p, evidence=c.vr.strength,
        )
