import os, tempfile
from fake_s3 import FakeS3
from webapp.storage import (AccessDenied, LocalBackend, NotFound, S3Backend, StorageError, sanitize_key,
                            validate_bucket_name)


def _exercise(be):
    be.create_bucket("test-bucket")
    assert [b.name for b in be.list_buckets()] == ["test-bucket"]
    for i in range(7):
        be.put_object("test-bucket", f"dir/sub/f{i}.txt", f"data {i}".encode())
    be.put_object("test-bucket", "top.csv", b"a,b")
    objs = be.list_objects("test-bucket")
    assert len(objs) == 8                                     # pagination (page=3 in the fake) covered
    assert len(be.list_objects("test-bucket", "dir/")) == 7
    assert be.get_object("test-bucket", "top.csv") == b"a,b"
    try:
        be.get_object("test-bucket", "missing"); assert False
    except NotFound:
        pass
    try:
        be.delete_bucket("test-bucket"); assert False           # not empty
    except StorageError:
        pass
    for o in objs:
        be.delete_object("test-bucket", o.key)
    be.delete_bucket("test-bucket")
    assert be.list_buckets() == []


def test_local_backend():
    _exercise(LocalBackend(tempfile.mkdtemp()))


def test_s3_backend_fake():
    _exercise(S3Backend(client=FakeS3(), region="us-east-1"))


def test_s3_access_denied_and_allowlist():
    fake = FakeS3(); be = S3Backend(client=fake, allowlist=["a-bucket", "ghost-bucket"])
    fake.create_bucket(Bucket="a-bucket")
    assert [b.name for b in be.list_buckets()] == ["a-bucket"]   # unknown / forbidden ones are hidden
    be.put_object("a-bucket", "x.txt", b"1")
    fake.denied.add(("a-bucket", "x.txt"))
    try:
        be.get_object("a-bucket", "x.txt"); assert False
    except AccessDenied:
        pass


def test_key_and_bucket_validation():
    for bad in ("../x", "a/../../b", "", "/"):
        try:
            sanitize_key(bad); assert False, bad
        except StorageError:
            pass
    assert sanitize_key("\\a\\b//c.txt") == "a/b/c.txt"
    for bad in ("AB", "Upper", "a_b", "-abc", "1.2.3.4"):
        try:
            validate_bucket_name(bad); assert False, bad
        except StorageError:
            pass
    validate_bucket_name("my-bucket.01")


def test_local_backend_path_traversal():
    be = LocalBackend(tempfile.mkdtemp()); be.create_bucket("bkt")
    for k in ("../../etc/passwd", "a/../../x"):
        try:
            be.put_object("bkt", k, b"x"); assert False
        except StorageError:
            pass
