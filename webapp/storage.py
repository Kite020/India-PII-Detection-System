"""
storage.py
==========
Object-storage abstraction so the SAME web app runs

  * on a laptop with no AWS account  -> ``LocalBackend``  (buckets are folders)
  * on EC2 against real Amazon S3    -> ``S3Backend``     (boto3, IAM instance role)

Selected with ``STORAGE_BACKEND=local|s3``. The scanner only ever talks to this
interface: list buckets -> list objects -> get object. That is exactly the
Macie model: you put data in a bucket, then point the scanner at the bucket.
"""

from __future__ import annotations
import datetime as dt
import os
import posixpath
import re
import shutil
from dataclasses import dataclass


class StorageError(Exception):
    pass


class NotFound(StorageError):
    pass


class AccessDenied(StorageError):
    pass


@dataclass
class ObjectInfo:
    key: str
    size: int
    last_modified: dt.datetime
    storage_class: str = "STANDARD"
    etag: str = ""


@dataclass
class BucketInfo:
    name: str
    created: dt.datetime
    region: str = ""


_BUCKET_RE = re.compile(r"^[a-z0-9][a-z0-9.\-]{1,61}[a-z0-9]$")


def validate_bucket_name(name: str) -> str:
    name = (name or "").strip()
    if not _BUCKET_RE.match(name) or ".." in name or re.match(r"^\d+\.\d+\.\d+\.\d+$", name):
        raise StorageError("Bucket names must be 3-63 characters: lowercase letters, numbers, hyphens and dots, "
                           "starting and ending with a letter or number.")
    return name


def sanitize_key(key: str) -> str:
    """Normalise a user-supplied object key (folder uploads send relative paths)."""
    key = (key or "").replace("\\", "/")
    key = re.sub(r"[\x00-\x1f]", "", key)
    parts = [p for p in key.split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts) or not parts:
        raise StorageError("invalid object key")
    key = "/".join(parts)
    if len(key.encode("utf-8")) > 1024:
        raise StorageError("object key too long")
    return key


class StorageBackend:
    name = "base"
    supports_create_bucket = True

    def list_buckets(self) -> list[BucketInfo]: raise NotImplementedError
    def create_bucket(self, name: str) -> None: raise NotImplementedError
    def delete_bucket(self, name: str) -> None: raise NotImplementedError
    def bucket_exists(self, name: str) -> bool: return any(b.name == name for b in self.list_buckets())
    def list_objects(self, bucket: str, prefix: str = "") -> list[ObjectInfo]: raise NotImplementedError
    def put_object(self, bucket: str, key: str, data: bytes) -> None: raise NotImplementedError
    def get_object(self, bucket: str, key: str) -> bytes: raise NotImplementedError
    def delete_object(self, bucket: str, key: str) -> None: raise NotImplementedError
    def describe(self) -> str: return self.name


# ---------------------------------------------------------------------------
# local filesystem emulation
# ---------------------------------------------------------------------------

class LocalBackend(StorageBackend):
    name = "local"

    def __init__(self, root: str):
        self.root = os.path.abspath(root)
        os.makedirs(self.root, exist_ok=True)

    def _bucket_dir(self, bucket: str) -> str:
        validate_bucket_name(bucket)
        return os.path.join(self.root, bucket)

    def _object_path(self, bucket: str, key: str) -> str:
        base = self._bucket_dir(bucket)
        path = os.path.abspath(os.path.join(base, *sanitize_key(key).split("/")))
        if os.path.commonpath([base, path]) != base:
            raise StorageError("invalid object key")
        return path

    def list_buckets(self):
        out = []
        for n in sorted(os.listdir(self.root)):
            p = os.path.join(self.root, n)
            if os.path.isdir(p) and _BUCKET_RE.match(n):
                out.append(BucketInfo(n, dt.datetime.fromtimestamp(os.path.getctime(p), dt.timezone.utc), "local"))
        return out

    def create_bucket(self, name):
        d = self._bucket_dir(name)
        if os.path.exists(d):
            raise StorageError(f"Bucket '{name}' already exists.")
        os.makedirs(d)

    def delete_bucket(self, name):
        d = self._bucket_dir(name)
        if not os.path.isdir(d):
            raise NotFound(name)
        if self.list_objects(name):
            raise StorageError("Bucket is not empty - delete its objects first.")
        shutil.rmtree(d)

    def list_objects(self, bucket, prefix=""):
        d = self._bucket_dir(bucket)
        if not os.path.isdir(d):
            raise NotFound(bucket)
        out = []
        for dirpath, _dirs, files in os.walk(d):
            for f in files:
                full = os.path.join(dirpath, f)
                key = os.path.relpath(full, d).replace(os.sep, "/")
                if prefix and not key.startswith(prefix):
                    continue
                st = os.stat(full)
                out.append(ObjectInfo(key, st.st_size, dt.datetime.fromtimestamp(st.st_mtime, dt.timezone.utc)))
        return sorted(out, key=lambda o: o.key)

    def put_object(self, bucket, key, data):
        if not os.path.isdir(self._bucket_dir(bucket)):
            raise NotFound(bucket)
        path = self._object_path(bucket, key)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as fh:
            fh.write(data)

    def get_object(self, bucket, key):
        path = self._object_path(bucket, key)
        if not os.path.isfile(path):
            raise NotFound(key)
        if ".restricted" in os.path.basename(path):
            raise AccessDenied("Access Denied (simulated KMS / bucket-policy restriction)")
        with open(path, "rb") as fh:
            return fh.read()

    def delete_object(self, bucket, key):
        path = self._object_path(bucket, key)
        if os.path.isfile(path):
            os.remove(path)
            d = os.path.dirname(path)
            base = self._bucket_dir(bucket)
            while d != base and not os.listdir(d):
                os.rmdir(d)
                d = os.path.dirname(d)

    def describe(self):
        return f"local folder emulation ({self.root})"


# ---------------------------------------------------------------------------
# Amazon S3 via boto3
# ---------------------------------------------------------------------------

def _code(e) -> str:
    resp = getattr(e, "response", None) or {}
    return str(resp.get("Error", {}).get("Code", ""))


class S3Backend(StorageBackend):
    """Real Amazon S3. Credentials come from the standard AWS chain - on EC2 that is the
    instance's IAM role, so no keys are stored anywhere.

    ``allowlist``: comma separated bucket names. Use it when the IAM role does not have
    s3:ListAllMyBuckets (least privilege) - only those buckets are shown/scanned."""
    name = "s3"

    def __init__(self, region: str | None = None, endpoint_url: str | None = None,
                 allowlist: list[str] | None = None, client=None, sse: str | None = None):
        if client is None:
            import boto3     # imported lazily: not needed for the local backend
            client = boto3.client("s3", region_name=region, endpoint_url=endpoint_url or None)
        self.client = client
        self.region = region or "us-east-1"
        self.allowlist = [b.strip() for b in (allowlist or []) if b.strip()]
        self.sse = sse or None
        self.endpoint_url = endpoint_url

    def _map(self, e, what=""):
        c = _code(e)
        if c in ("AccessDenied", "403", "AllAccessDisabled", "InvalidObjectState", "KMS.AccessDeniedException"):
            return AccessDenied(f"{c}: {what}".strip(": "))
        if c in ("NoSuchBucket", "NoSuchKey", "404", "NotFound"):
            return NotFound(what or c)
        return StorageError(f"{c or type(e).__name__}: {e}")

    def list_buckets(self):
        if self.allowlist:
            out = []
            for n in self.allowlist:
                try:
                    self.client.head_bucket(Bucket=n)
                    out.append(BucketInfo(n, dt.datetime.now(dt.timezone.utc), self.region))
                except Exception as e:
                    err = self._map(e, n)
                    if isinstance(err, (AccessDenied, NotFound)):
                        continue
                    raise err
            return out
        try:
            resp = self.client.list_buckets()
        except Exception as e:
            raise self._map(e, "list buckets") from e
        return [BucketInfo(b["Name"], b["CreationDate"], self.region) for b in resp.get("Buckets", [])]

    def create_bucket(self, name):
        validate_bucket_name(name)
        kw = {"Bucket": name}
        if self.region != "us-east-1":
            kw["CreateBucketConfiguration"] = {"LocationConstraint": self.region}
        try:
            self.client.create_bucket(**kw)
        except Exception as e:
            raise self._map(e, name) from e
        if self.allowlist and name not in self.allowlist:
            self.allowlist.append(name)

    def delete_bucket(self, name):
        try:
            self.client.delete_bucket(Bucket=name)
        except Exception as e:
            raise self._map(e, name) from e

    def list_objects(self, bucket, prefix=""):
        out, token = [], None
        while True:
            kw = {"Bucket": bucket, "Prefix": prefix}
            if token:
                kw["ContinuationToken"] = token
            try:
                resp = self.client.list_objects_v2(**kw)
            except Exception as e:
                raise self._map(e, bucket) from e
            for o in resp.get("Contents", []):
                if o["Key"].endswith("/"):
                    continue                      # folder placeholder
                out.append(ObjectInfo(o["Key"], int(o["Size"]), o["LastModified"],
                                      o.get("StorageClass", "STANDARD"), o.get("ETag", "").strip('"')))
            if resp.get("IsTruncated"):
                token = resp.get("NextContinuationToken")
            else:
                break
        return out

    def put_object(self, bucket, key, data):
        kw = {"Bucket": bucket, "Key": sanitize_key(key), "Body": data}
        if self.sse:
            kw["ServerSideEncryption"] = self.sse
        try:
            self.client.put_object(**kw)
        except Exception as e:
            raise self._map(e, key) from e

    def get_object(self, bucket, key):
        try:
            return self.client.get_object(Bucket=bucket, Key=key)["Body"].read()
        except Exception as e:
            raise self._map(e, key) from e

    def delete_object(self, bucket, key):
        try:
            self.client.delete_object(Bucket=bucket, Key=key)
        except Exception as e:
            raise self._map(e, key) from e

    def describe(self):
        return f"Amazon S3 ({self.region}{', ' + self.endpoint_url if self.endpoint_url else ''})"

class VisitorStorage:
    """
    Provides an isolated LocalBackend for each anonymous visitor.
    Each visitor gets a separate directory and independent buckets.
    """

    def __init__(self, root: str):
        self.root = os.path.abspath(root)
        os.makedirs(self.root, exist_ok=True)

    def for_visitor(self, visitor_id: str) -> LocalBackend:
        if not visitor_id:
            raise StorageError("Visitor identity is required.")

        # Hash the visitor ID so the raw session identifier is not used
        # as a filesystem directory name.
        import hashlib

        visitor_key = hashlib.sha256(
            visitor_id.encode("utf-8")
        ).hexdigest()

        visitor_root = os.path.join(
            self.root, "visitors", visitor_key
        )

        return LocalBackend(visitor_root)

def make_backend(cfg) -> StorageBackend:
    if cfg.STORAGE_BACKEND == "s3":
        return S3Backend(region=cfg.AWS_REGION, endpoint_url=cfg.S3_ENDPOINT_URL,
                         allowlist=cfg.S3_BUCKET_ALLOWLIST, sse=cfg.S3_SSE)
    return LocalBackend(os.path.join(cfg.DATA_DIR, "s3"))
