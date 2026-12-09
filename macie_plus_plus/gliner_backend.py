"""
gliner_backend.py
=================
GLiNER (Zaratiana et al., NAACL 2024, "GLiNER: Generalist Model for Named Entity Recognition
using Bidirectional Transformer") as a *second, semantic opinion* next to our regex + CIL pipeline.

Why it helps with learned identifiers
    A regex learned from examples only covers the layouts the user showed (the "policy number
    with 8 formats" problem). GLiNER is a zero-shot span model: given the label text
    ("insurance policy number") it finds spans that *mean* that, whatever their layout, using the
    words around them. We use it two ways (see detector.py):

      1. EVIDENCE   - a regex candidate that GLiNER also labels with the identifier's name is
                      promoted (a bare 10-digit number that GLiNER calls "policy number" is no
                      longer ambiguous).
      2. RECALL     - a span GLiNER proposes that no learned regex covers becomes a candidate
                      of its own (tier from GLiNER score + classifier + context), so a layout
                      the user never listed can still be found.

Safety
    * optional: nothing breaks if ``gliner``/torch/the weights are not installed;
    * only LEARNED identifiers are sent to GLiNER (built-ins already have checksums);
    * GLiNER-only spans must contain a digit, be 3-40 chars, and pass the denylist;
    * text is chunked (GLiNER has a ~384-token window) and offsets mapped back.

Configuration (environment)
    MACIE_GLINER            auto (default: use it if installed) | on (warn if missing) | off
    MACIE_GLINER_MODEL      Hugging Face id or local folder   (default urchade/gliner_multi_pii-v1)
    MACIE_GLINER_THRESHOLD  minimum span score                (default 0.40)
    MACIE_GLINER_BUILTIN    1 = also ask for built-in identifiers' labels (default 0)

Install:  pip install gliner      (pulls torch; the model downloads once, ~0.5 GB)
"""

from __future__ import annotations
import logging
import os
import threading
from collections import OrderedDict
from typing import Optional

log = logging.getLogger("macie_pp.gliner")

DEFAULT_MODEL = "urchade/gliner_multi_pii-v1"
# Competing labels (NOT 'reference number' / 'account number': too close in meaning to real identifiers -
# on a real policy file it demoted 8 genuine policy numbers).
# Competing labels. A zero-shot model only says "policy number" when nothing fits better, so we
# also offer the things 10-digit codes usually ARE. If GLiNER prefers one of these for a span,
# that is evidence AGAINST the learned identifier (see detector._gliner_pass).
DECOY_LABELS = ["order number", "tracking number", "invoice number", "transaction id", "timestamp",
                "postal code", "amount", "date"]
MAX_CHARS = 1000            # ~ 250-300 tokens: safely inside GLiNER's 384-token window


class GlinerExtractor:
    def __init__(self, model=None, model_name: Optional[str] = None, threshold: Optional[float] = None,
                 mode: Optional[str] = None):
        self.mode = (mode or os.environ.get("MACIE_GLINER", "auto")).lower()
        self.model_name = model_name or os.environ.get("MACIE_GLINER_MODEL", DEFAULT_MODEL)
        self.threshold = float(threshold if threshold is not None else os.environ.get("MACIE_GLINER_THRESHOLD", 0.40))
        self._model = model                      # tests inject a stand-in with predict_entities()
        self._tried = model is not None
        self.error: Optional[str] = None
        self._lock = threading.Lock()
        self._cache: "OrderedDict[tuple, list]" = OrderedDict()

    # ------------------------------------------------------------------ loading
    def _load(self) -> None:
        if self._tried:
            return
        with self._lock:
            if self._tried:
                return
            self._tried = True
            if self.mode == "off":
                self.error = "disabled (MACIE_GLINER=off)"
                return
            try:
                from gliner import GLiNER                        # type: ignore
                self._model = GLiNER.from_pretrained(self.model_name)
                log.info("GLiNER model %s loaded", self.model_name)
            except Exception as e:                               # missing package / no network / bad id
                self.error = f"{type(e).__name__}: {e}"
                self._model = None
                (log.warning if self.mode == "on" else log.info)("GLiNER unavailable: %s", self.error)

    @property
    def available(self) -> bool:
        self._load()
        return self._model is not None

    def status(self) -> dict:
        self._load()
        return {"available": self._model is not None, "model": self.model_name, "mode": self.mode,
                "threshold": self.threshold, "error": self.error}

    # --------------------------------------------------------------- extraction
    @staticmethod
    def chunks(text: str, max_chars: int = MAX_CHARS):
        """Yield (offset, chunk) splitting on line boundaries; over-long lines are cut."""
        start = 0
        n = len(text)
        while start < n:
            end = min(start + max_chars, n)
            if end < n:
                nl = text.rfind("\n", start, end)
                if nl > start + max_chars // 3:
                    end = nl + 1
            yield start, text[start:end]
            start = end

    def extract(self, text: str, labels: dict, decoys: Optional[list] = None) -> list:
        """labels: {identifier_key: label text}.  -> [(start, end, key, score)] in ``text`` offsets.
        ``decoys`` are competing label texts; their spans come back with key ``"~decoy:<label>"``."""
        if not labels or not text.strip() or not self.available:
            return []
        ck = (hash(text), tuple(sorted(labels.items())), tuple(decoys or ()), self.threshold)
        if ck in self._cache:
            self._cache.move_to_end(ck)
            return list(self._cache[ck])
        by_label = {}
        for k, lab in labels.items():
            by_label.setdefault(lab.lower(), k)
        decoy_names = [d for d in (decoys or []) if d.lower() not in by_label]
        names = list(by_label) + decoy_names
        out = []
        for off, chunk in self.chunks(text):
            if not any(ch.isdigit() for ch in chunk):
                continue                                       # identifiers here all contain digits
            try:
                ents = self._model.predict_entities(chunk, names, threshold=self.threshold)
            except Exception as e:
                self.error = f"inference failed: {e}"
                log.warning(self.error)
                continue
            for e in ents:
                lab = str(e.get("label", "")).lower()
                key = by_label.get(lab)
                if key is None:
                    if lab in decoy_names:
                        key = "~decoy:" + lab
                    else:
                        continue
                out.append((off + int(e["start"]), off + int(e["end"]), key, float(e.get("score", 0.0))))
        self._cache[ck] = list(out)
        while len(self._cache) > 32:
            self._cache.popitem(last=False)
        return out


_SHARED: Optional[GlinerExtractor] = None
_LOCK = threading.Lock()


def get_shared_extractor() -> GlinerExtractor:
    global _SHARED
    with _LOCK:
        if _SHARED is None:
            _SHARED = GlinerExtractor()
        return _SHARED


def set_shared_extractor(ex: Optional[GlinerExtractor]) -> None:
    global _SHARED
    with _LOCK:
        _SHARED = ex
