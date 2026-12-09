"""
modelstore.py
=============
Versioned, file-based model storage - designed to live on an EBS/EFS volume
(or be mirrored to S3) when hosted on EC2.

    <root>/CURRENT                       text file: id of the active version
    <root>/versions/v0001/weights.npz    numpy weights
                         classes.json    class list / active flags
                         exemplars.json  replay memory (raw synthetic samples)
                         val.json        small held-out memory used to detect forgetting
                         meta.json       metrics, hyper-parameters, lineage

Every incremental-learning session writes a NEW version; the old one is kept,
so a bad session can be rolled back instantly (``set_current``).
"""

from __future__ import annotations
import datetime as _dt
import json
import os
import shutil
import threading
from dataclasses import dataclass, field

from .incremental import IncrementalClassifier


@dataclass
class ModelBundle:
    model: IncrementalClassifier
    exemplars: dict = field(default_factory=dict)     # label -> [sample, ...]
    val: dict = field(default_factory=dict)           # label -> [sample, ...]
    meta: dict = field(default_factory=dict)
    version: str = ""


class ModelStore:
    def __init__(self, root: str):
        self.root = root
        self._lock = threading.RLock()
        os.makedirs(os.path.join(root, "versions"), exist_ok=True)

    # ------------------------------------------------------------------ queries
    def versions(self) -> list[str]:
        d = os.path.join(self.root, "versions")
        return sorted(v for v in os.listdir(d) if os.path.isdir(os.path.join(d, v)))

    def current_version(self) -> str | None:
        p = os.path.join(self.root, "CURRENT")
        if os.path.exists(p):
            with open(p) as fh:
                v = fh.read().strip()
            if v and os.path.isdir(os.path.join(self.root, "versions", v)):
                return v
        vs = self.versions()
        return vs[-1] if vs else None

    def current_mtime(self) -> float:
        p = os.path.join(self.root, "CURRENT")
        return os.path.getmtime(p) if os.path.exists(p) else 0.0

    def meta(self, version: str) -> dict:
        with open(os.path.join(self.root, "versions", version, "meta.json"), encoding="utf-8") as fh:
            return json.load(fh)

    def all_meta(self) -> list[dict]:
        out = []
        for v in self.versions():
            try:
                out.append(self.meta(v))
            except OSError:
                continue
        return out

    # ------------------------------------------------------------------- load/save
    def load(self, version: str | None = None) -> ModelBundle:
        version = version or self.current_version()
        if version is None:
            raise FileNotFoundError(f"no model versions in {self.root}")
        d = os.path.join(self.root, "versions", version)
        model = IncrementalClassifier.load(d)
        def _j(name, default):
            p = os.path.join(d, name)
            if os.path.exists(p):
                with open(p, encoding="utf-8") as fh:
                    return json.load(fh)
            return default
        return ModelBundle(model, _j("exemplars.json", {}), _j("val.json", {}), _j("meta.json", {}), version)

    def next_version_id(self) -> str:
        vs = self.versions()
        n = int(vs[-1][1:]) + 1 if vs else 1
        return f"v{n:04d}"

    def save(self, bundle: ModelBundle, note: str = "", make_current: bool = True,
             extra_meta: dict | None = None) -> str:
        with self._lock:
            vid = self.next_version_id()
            d = os.path.join(self.root, "versions", vid)
            bundle.model.meta = {"version": vid}
            bundle.model.save(d)
            for name, obj in (("exemplars.json", bundle.exemplars), ("val.json", bundle.val)):
                with open(os.path.join(d, name), "w", encoding="utf-8") as fh:
                    json.dump(obj, fh, ensure_ascii=False)
            meta = dict(bundle.meta)
            meta.update({
                "version": vid, "note": note, "classes": bundle.model.classes,
                "active": bundle.model.active,
                "created_at": _dt.datetime.utcnow().isoformat(timespec="seconds"),
                "memory_samples": sum(len(v) for v in bundle.exemplars.values()),
            })
            if extra_meta:
                meta.update(extra_meta)
            with open(os.path.join(d, "meta.json"), "w", encoding="utf-8") as fh:
                json.dump(meta, fh, indent=2, ensure_ascii=False)
            bundle.version, bundle.meta = vid, meta
            if make_current:
                self.set_current(vid)
            return vid

    def set_current(self, version: str) -> None:
        with self._lock:
            if version not in self.versions():
                raise KeyError(version)
            tmp = os.path.join(self.root, "CURRENT.tmp")
            with open(tmp, "w") as fh:
                fh.write(version)
            os.replace(tmp, os.path.join(self.root, "CURRENT"))

    def delete_version(self, version: str) -> None:
        with self._lock:
            if version == self.current_version():
                raise ValueError("cannot delete the active version")
            shutil.rmtree(os.path.join(self.root, "versions", version), ignore_errors=True)

    # --------------------------------------------------------------- S3 mirroring
    def push_to_s3(self, client, bucket: str, prefix: str) -> int:
        """Upload every version + CURRENT. ``client`` is a boto3 S3 client."""
        n = 0
        prefix = prefix.strip("/")
        for dirpath, _d, files in os.walk(self.root):
            for f in files:
                if f.endswith(".tmp"):
                    continue
                full = os.path.join(dirpath, f)
                key = f"{prefix}/{os.path.relpath(full, self.root)}".replace(os.sep, "/")
                with open(full, "rb") as fh:
                    client.put_object(Bucket=bucket, Key=key, Body=fh.read())
                n += 1
        return n

    def pull_from_s3(self, client, bucket: str, prefix: str) -> int:
        n = 0
        prefix = prefix.strip("/") + "/"
        token = None
        while True:
            kw = {"Bucket": bucket, "Prefix": prefix}
            if token:
                kw["ContinuationToken"] = token
            resp = client.list_objects_v2(**kw)
            for obj in resp.get("Contents", []):
                rel = obj["Key"][len(prefix):]
                if not rel or ".." in rel.split("/"):
                    continue
                dest = os.path.join(self.root, *rel.split("/"))
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                body = client.get_object(Bucket=bucket, Key=obj["Key"])["Body"].read()
                with open(dest, "wb") as fh:
                    fh.write(body)
                n += 1
            if resp.get("IsTruncated"):
                token = resp.get("NextContinuationToken")
            else:
                break
        return n
