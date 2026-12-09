"""
predictor.py
============
Process-wide access to the *current* model version.

``ClassifierService`` watches the store's ``CURRENT`` pointer: when an
incremental-learning session promotes (or rolls back to) another version, the
next scan picks it up automatically - no restart. Failure to load a model never
takes the application down: the detector degrades to rule-only scoring.
"""

from __future__ import annotations
import os
import threading
import warnings
from typing import Optional, Sequence

import numpy as np

from .featurizer import featurize_spans
from .modelstore import ModelBundle, ModelStore

PACKAGE_MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")


class ClassifierService:
    def __init__(self, store_root: Optional[str] = None):
        self.store = ModelStore(store_root or os.environ.get("MACIE_MODEL_DIR") or PACKAGE_MODEL_DIR)
        self._lock = threading.RLock()
        self._bundle: Optional[ModelBundle] = None
        self._stamp = None
        self._error: Optional[str] = None
        self.reload()

    def reload(self) -> None:
        with self._lock:
            try:
                ver = self.store.current_version()
                if ver is None:
                    self._bundle, self._error = None, "no trained model found"
                else:
                    self._bundle, self._error = self.store.load(ver), None
            except Exception as e:                      # corrupt files, version skew ...
                self._bundle, self._error = None, f"{type(e).__name__}: {e}"
                warnings.warn(f"Macie++ classifier failed to load ({self._error}); using rules only.")
            self._stamp = (self.store.current_version(), self.store.current_mtime())

    def refresh_if_changed(self) -> None:
        stamp = (self.store.current_version(), self.store.current_mtime())
        if stamp != self._stamp:
            self.reload()

    @property
    def is_available(self) -> bool:
        return self._bundle is not None

    @property
    def error(self) -> Optional[str]:
        return self._error

    @property
    def bundle(self) -> Optional[ModelBundle]:
        return self._bundle

    @property
    def version(self) -> Optional[str]:
        return self._bundle.version if self._bundle else None

    @property
    def classes(self) -> list[str]:
        return list(self._bundle.model.classes) if self._bundle else []

    def predict_proba(self, spans: Sequence[tuple]) -> Optional[np.ndarray]:
        """spans: (text, start, end) tuples -> (n, n_classes) probabilities."""
        b = self._bundle
        if b is None or not spans:
            return None
        try:
            return b.model.predict_proba(featurize_spans(spans, b.model.dim))
        except Exception as e:
            warnings.warn(f"Macie++ classifier prediction failed ({type(e).__name__}: {e}); rules only.")
            return None


_SERVICE: Optional[ClassifierService] = None
_LOCK = threading.Lock()


def configure_service(store_root: Optional[str] = None) -> ClassifierService:
    global _SERVICE
    with _LOCK:
        _SERVICE = ClassifierService(store_root)
        return _SERVICE


def get_shared_service() -> ClassifierService:
    global _SERVICE
    with _LOCK:
        if _SERVICE is None:
            _SERVICE = ClassifierService()
        return _SERVICE
