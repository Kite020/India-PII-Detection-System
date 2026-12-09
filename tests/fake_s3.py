"""Minimal in-memory stand-in for boto3's S3 client (boto3/moto cannot be installed offline).
Covers exactly the calls S3Backend makes, with botocore-style ClientError shapes."""
import datetime as dt
import io


class FakeClientError(Exception):
    def __init__(self, code, op=""):
        super().__init__(f"An error occurred ({code}) when calling the {op} operation")
        self.response = {"Error": {"Code": code}}


class FakeS3:
    def __init__(self):
        self.b = {}                  # bucket -> {key: dict(data, cls, at)}
        self.denied = set()          # (bucket, key) that raise AccessDenied on GET
        self.denied_list = set()     # buckets whose listing is denied
        self.page = 3                # tiny page size to exercise pagination

    def list_buckets(self):
        return {"Buckets": [{"Name": n, "CreationDate": dt.datetime.now(dt.timezone.utc)} for n in self.b]}

    def head_bucket(self, Bucket):
        if Bucket not in self.b:
            raise FakeClientError("404", "HeadBucket")

    def create_bucket(self, Bucket, **kw):
        if Bucket in self.b:
            raise FakeClientError("BucketAlreadyOwnedByYou", "CreateBucket")
        self.b[Bucket] = {}

    def delete_bucket(self, Bucket):
        if Bucket not in self.b:
            raise FakeClientError("NoSuchBucket", "DeleteBucket")
        if self.b[Bucket]:
            raise FakeClientError("BucketNotEmpty", "DeleteBucket")
        del self.b[Bucket]

    def put_object(self, Bucket, Key, Body, **kw):
        if Bucket not in self.b:
            raise FakeClientError("NoSuchBucket", "PutObject")
        self.b[Bucket][Key] = {"data": bytes(Body), "cls": kw.get("StorageClass", "STANDARD"),
                               "at": dt.datetime.now(dt.timezone.utc), "sse": kw.get("ServerSideEncryption")}

    def get_object(self, Bucket, Key):
        if Bucket not in self.b:
            raise FakeClientError("NoSuchBucket", "GetObject")
        if (Bucket, Key) in self.denied:
            raise FakeClientError("AccessDenied", "GetObject")
        o = self.b[Bucket].get(Key)
        if o is None:
            raise FakeClientError("NoSuchKey", "GetObject")
        if o["cls"] in ("GLACIER", "DEEP_ARCHIVE"):
            raise FakeClientError("InvalidObjectState", "GetObject")
        return {"Body": io.BytesIO(o["data"])}

    def delete_object(self, Bucket, Key):
        self.b.get(Bucket, {}).pop(Key, None)

    def list_objects_v2(self, Bucket, Prefix="", ContinuationToken=None):
        if Bucket not in self.b:
            raise FakeClientError("NoSuchBucket", "ListObjectsV2")
        if Bucket in self.denied_list:
            raise FakeClientError("AccessDenied", "ListObjectsV2")
        keys = sorted(k for k in self.b[Bucket] if k.startswith(Prefix))
        start = int(ContinuationToken or 0)
        chunk = keys[start:start + self.page]
        resp = {"Contents": [{"Key": k, "Size": len(self.b[Bucket][k]["data"]), "LastModified": self.b[Bucket][k]["at"],
                              "StorageClass": self.b[Bucket][k]["cls"], "ETag": '"x"'} for k in chunk],
                "IsTruncated": start + self.page < len(keys)}
        if resp["IsTruncated"]:
            resp["NextContinuationToken"] = str(start + self.page)
        return resp
