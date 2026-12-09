"""
incremental.py
==============
A class-incremental identifier classifier in pure numpy/scipy.

    hashed sparse features --> Linear+ReLU --> Linear --> L2-normalise --> cosine head
                                  (shared encoder)                         (one row / class)

Adding a new PII identifier = appending ONE row to the cosine head and running a
short training session that combines three anti-forgetting mechanisms (the
recipe of LUCIR / iCaRL, adapted to this problem):

  1. EXEMPLAR REPLAY      a small fixed-size memory of raw samples of every old
                          class is re-trained together with the new data
                          (selected by herding, see trainer.py).
  2. DISTILLATION         the frozen previous model is a teacher:
                            * logit distillation on the old classes (iCaRL/LwF)
                            * feature distillation 1-cos(z_new, z_old) (LUCIR)
                          so the encoder can learn the new class without
                          drifting away from what it knew.
  3. COSINE HEAD + BALANCED LOSS
                          normalised features and class vectors remove the
                          classic "new class has bigger weights" bias; the loss
                          is re-weighted by inverse class frequency; new-class
                          vectors are initialised by weight imprinting so even a
                          handful of examples gives a sensible starting point.

Why numpy: no GPU / torch / pickle, tiny memory, trivial to host on a small EC2
instance, and weights are stored as plain ``.npz`` (no scikit-learn version
pitfalls like the pickled model in the first version).
"""

from __future__ import annotations
import json
import os
from typing import Optional, Sequence

import numpy as np
from scipy import sparse

from ..registry import BACKGROUND
from .featurizer import HASH_DIM


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class IncrementalClassifier:
    PARAM_NAMES = ("W1", "b1", "W2", "b2", "Wc", "scale")

    def __init__(self, dim: int = HASH_DIM, hidden: int = 192, emb: int = 96, seed: int = 0):
        self.dim, self.hidden, self.emb = dim, hidden, emb
        self.classes: list[str] = [BACKGROUND]
        self.active: dict[str, bool] = {BACKGROUND: True}
        rng = np.random.default_rng(seed)
        f = np.float32
        self.W1 = (rng.standard_normal((dim, hidden)) * 0.05).astype(f)
        self.b1 = np.zeros(hidden, f)
        self.W2 = (rng.standard_normal((hidden, emb)) * np.sqrt(2.0 / hidden)).astype(f)
        self.b2 = np.zeros(emb, f)
        self.Wc = rng.standard_normal((1, emb)).astype(f)
        self.scale = np.array(12.0, f)
        self.temperature = 1.0
        self.meta: dict = {}

    # ------------------------------------------------------------------ basics
    @property
    def n_classes(self) -> int:
        return len(self.classes)

    def class_index(self, key: str) -> int:
        return self.classes.index(key)

    def copy(self) -> "IncrementalClassifier":
        m = IncrementalClassifier.__new__(IncrementalClassifier)
        m.dim, m.hidden, m.emb = self.dim, self.hidden, self.emb
        m.classes = list(self.classes)
        m.active = dict(self.active)
        for n in self.PARAM_NAMES:
            setattr(m, n, np.array(getattr(self, n), copy=True))
        m.temperature = self.temperature
        m.meta = json.loads(json.dumps(self.meta))
        return m

    # ----------------------------------------------------------------- forward
    def _forward(self, X):
        H1p = X @ self.W1 + self.b1
        H1 = np.maximum(H1p, 0)
        Z = H1 @ self.W2 + self.b2
        nz = np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8
        Zh = Z / nz
        wn_norm = np.linalg.norm(self.Wc, axis=1, keepdims=True) + 1e-8
        Wn = self.Wc / wn_norm
        cos = Zh @ Wn.T
        logits = self.scale * cos
        return {"H1p": H1p, "H1": H1, "Z": Z, "nz": nz, "Zh": Zh, "wn_norm": wn_norm,
                "Wn": Wn, "cos": cos, "logits": logits}

    def _batched(self, X, fn, bs: int = 2048):
        outs = []
        for i in range(0, X.shape[0], bs):
            outs.append(fn(self._forward(X[i:i + bs])))
        return np.concatenate(outs, axis=0) if outs else np.zeros((0, 1), np.float32)

    def embed(self, X) -> np.ndarray:
        return self._batched(X, lambda c: c["Zh"])

    def logits(self, X) -> np.ndarray:
        return self._batched(X, lambda c: c["logits"])

    def _mask_inactive(self, lg: np.ndarray) -> np.ndarray:
        lg = lg.copy()
        for i, c in enumerate(self.classes):
            if not self.active.get(c, True):
                lg[:, i] = -1e9
        return lg

    def predict_proba(self, X, calibrated: bool = True) -> np.ndarray:
        lg = self.logits(X)
        if calibrated:
            lg = lg / self.temperature
        return _softmax(self._mask_inactive(lg))

    def predict(self, X) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)

    # -------------------------------------------------------------- class growth
    def add_classes(self, names: Sequence[str], X_by_class: Optional[dict] = None) -> list[int]:
        """Append head rows. If example features are given the new class vector is
        initialised by *weight imprinting* (mean normalised embedding)."""
        idxs = []
        for name in names:
            if name in self.classes:
                raise ValueError(f"class {name} already exists")
            if X_by_class and name in X_by_class and X_by_class[name].shape[0] > 0:
                z = self.embed(X_by_class[name]).mean(axis=0, keepdims=True)
                z = z / (np.linalg.norm(z) + 1e-8)
                row = z.astype(self.Wc.dtype)
            else:
                rng = np.random.default_rng(__import__("zlib").crc32(name.encode()))
                row = rng.standard_normal((1, self.emb)).astype(self.Wc.dtype)
                row /= np.linalg.norm(row)
            self.Wc = np.concatenate([self.Wc, row], axis=0)
            self.classes.append(name)
            self.active[name] = True
            idxs.append(len(self.classes) - 1)
        return idxs

    # ------------------------------------------------------------------ training
    def _loss_and_grads(self, Xb, yb, wb, teacher, lam_kd, lam_feat, T, n_old):
        c = self._forward(Xb)
        logits = c["logits"]
        nb = Xb.shape[0]
        P = _softmax(logits)
        sw = wb.sum() + 1e-12
        ce = -(wb * np.log(P[np.arange(nb), yb] + 1e-12)).sum() / sw
        dlog = P.copy()
        dlog[np.arange(nb), yb] -= 1.0
        dlog *= (wb / sw)[:, None]
        loss = float(ce)
        dZh_extra = None

        if teacher is not None and n_old > 0 and lam_kd > 0:
            t = teacher["logits"][:, :n_old] / T
            pt = _softmax(t)
            q = _softmax(logits[:, :n_old] / T)
            kd = (T * T) * (pt * (np.log(pt + 1e-12) - np.log(q + 1e-12))).sum(axis=1).mean()
            loss += lam_kd * float(kd)
            dlog[:, :n_old] += lam_kd * T * (q - pt) / nb
        if teacher is not None and lam_feat > 0:
            zo = teacher["Zh"]
            fd = (1.0 - (c["Zh"] * zo).sum(axis=1)).mean()
            loss += lam_feat * float(fd)
            dZh_extra = -lam_feat * zo / nb

        ds = (dlog * c["cos"]).sum()
        dcos = self.scale * dlog
        dZh = dcos @ c["Wn"]
        if dZh_extra is not None:
            dZh = dZh + dZh_extra
        dWn = dcos.T @ c["Zh"]
        dWc = (dWn - c["Wn"] * (dWn * c["Wn"]).sum(axis=1, keepdims=True)) / c["wn_norm"]
        dZ = (dZh - c["Zh"] * (dZh * c["Zh"]).sum(axis=1, keepdims=True)) / c["nz"]
        dW2 = c["H1"].T @ dZ
        db2 = dZ.sum(axis=0)
        dH1p = (dZ @ self.W2.T) * (c["H1p"] > 0)
        dW1 = np.asarray(Xb.T @ dH1p)
        db1 = dH1p.sum(axis=0)
        grads = {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2, "Wc": dWc,
                 "scale": np.array(ds, dtype=self.W1.dtype)}
        return loss, grads

    def teacher_outputs(self, X) -> dict:
        """Frozen-model outputs used as distillation targets."""
        return {"Zh": self.embed(X), "logits": self.logits(X)}

    def fit(self, X, y, *, epochs: int = 30, lr: float = 2e-3, batch_size: int = 128,
            weight_decay: float = 1e-5, token_dropout: float = 0.1,
            sample_weight: Optional[np.ndarray] = None, teacher: Optional[dict] = None,
            n_old: int = 0, lam_kd: float = 0.0, lam_feat: float = 0.0, T: float = 2.0,
            old_head_lr_mult: float = 1.0, seed: int = 0, lr_min_factor: float = 0.1,
            log=None) -> dict:
        n = X.shape[0]
        y = np.asarray(y, dtype=np.int64)
        w = np.ones(n, np.float32) if sample_weight is None else np.asarray(sample_weight, np.float32)
        rng = np.random.default_rng(seed)
        m = {k: np.zeros_like(getattr(self, k)) for k in self.PARAM_NAMES}
        v = {k: np.zeros_like(getattr(self, k)) for k in self.PARAM_NAMES}
        b1_, b2_, eps = 0.9, 0.999, 1e-8
        steps_per_epoch = max(1, int(np.ceil(n / batch_size)))
        total = epochs * steps_per_epoch
        step = 0
        history = []
        for ep in range(epochs):
            perm = rng.permutation(n)
            ep_loss, nbatches = 0.0, 0
            for b in range(0, n, batch_size):
                idx = perm[b:b + batch_size]
                Xb = X[idx]
                if token_dropout > 0 and Xb.nnz:
                    Xb = Xb.copy()
                    Xb.data = Xb.data * (rng.random(Xb.nnz) >= token_dropout)
                tb = None
                if teacher is not None:
                    tb = {k: val[idx] for k, val in teacher.items()}
                # compact the columns actually touched by this batch: the W1 gradient and
                # Adam update then cost O(touched rows) instead of O(all 8192 rows)
                cols = np.unique(Xb.indices)
                Xs = sparse.csr_matrix((Xb.data, np.searchsorted(cols, Xb.indices), Xb.indptr),
                                       shape=(Xb.shape[0], len(cols)))
                W1_full = self.W1
                self.W1 = W1_full[cols]
                try:
                    loss, grads = self._loss_and_grads(Xs, y[idx], w[idx], tb, lam_kd, lam_feat, T, n_old)
                finally:
                    self.W1 = W1_full
                step += 1
                cur_lr = lr * (lr_min_factor + (1 - lr_min_factor) * 0.5 * (1 + np.cos(np.pi * step / total)))
                if old_head_lr_mult != 1.0 and n_old > 0:
                    grads["Wc"][:n_old] *= old_head_lr_mult
                bc1, bc2 = 1 - b1_ ** step, 1 - b2_ ** step
                # lazy Adam on the touched rows of W1
                g = grads["W1"]
                if weight_decay:
                    g = g + weight_decay * W1_full[cols]
                m["W1"][cols] = b1_ * m["W1"][cols] + (1 - b1_) * g
                v["W1"][cols] = b2_ * v["W1"][cols] + (1 - b2_) * (g * g)
                W1_full[cols] = (W1_full[cols] - cur_lr * (m["W1"][cols] / bc1)
                                 / (np.sqrt(v["W1"][cols] / bc2) + eps)).astype(W1_full.dtype)
                for k in self.PARAM_NAMES:
                    if k == "W1":
                        continue
                    g = grads[k]
                    if weight_decay and k == "W2":
                        g = g + weight_decay * getattr(self, k)
                    m[k] = b1_ * m[k] + (1 - b1_) * g
                    v[k] = b2_ * v[k] + (1 - b2_) * (g * g)
                    mh = m[k] / (1 - b1_ ** step)
                    vh = v[k] / (1 - b2_ ** step)
                    setattr(self, k, (getattr(self, k) - cur_lr * mh / (np.sqrt(vh) + eps)).astype(getattr(self, k).dtype))
                self.scale = np.clip(self.scale, 5.0, 40.0).astype(self.scale.dtype)
                ep_loss += loss
                nbatches += 1
            history.append(ep_loss / max(nbatches, 1))
            if log and (ep % 5 == 0 or ep == epochs - 1):
                log(f"    epoch {ep + 1:>3}/{epochs}  loss={history[-1]:.4f}")
        return {"loss_history": history}

    # --------------------------------------------------------------- calibration
    def fit_temperature(self, X, y) -> float:
        """Single scalar temperature minimising NLL (post-hoc calibration)."""
        if X.shape[0] == 0:
            return 1.0
        lg = self.logits(X)
        y = np.asarray(y)
        best_t, best_nll = 1.0, 1e18
        for t in np.linspace(0.5, 3.0, 26):
            p = _softmax(lg / t)
            nll = -np.log(p[np.arange(len(y)), y] + 1e-12).mean()
            if nll < best_nll:
                best_t, best_nll = float(t), nll
        self.temperature = best_t
        return best_t

    # ---------------------------------------------------------------- persistence
    def save(self, directory: str) -> None:
        os.makedirs(directory, exist_ok=True)
        np.savez_compressed(
            os.path.join(directory, "weights.npz"),
            W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2, Wc=self.Wc, scale=self.scale,
            temperature=np.array(self.temperature, np.float32),
            dims=np.array([self.dim, self.hidden, self.emb], np.int64))
        with open(os.path.join(directory, "classes.json"), "w", encoding="utf-8") as fh:
            json.dump({"classes": self.classes, "active": self.active, "meta": self.meta}, fh,
                      indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, directory: str) -> "IncrementalClassifier":
        z = np.load(os.path.join(directory, "weights.npz"))
        dim, hidden, emb = (int(v) for v in z["dims"])
        m = cls.__new__(cls)
        m.dim, m.hidden, m.emb = dim, hidden, emb
        for n in cls.PARAM_NAMES:
            setattr(m, n, z[n])
        m.temperature = float(z["temperature"])
        with open(os.path.join(directory, "classes.json"), encoding="utf-8") as fh:
            info = json.load(fh)
        m.classes = info["classes"]
        m.active = info.get("active", {c: True for c in m.classes})
        m.meta = info.get("meta", {})
        return m
