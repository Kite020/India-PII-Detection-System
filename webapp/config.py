"""Configuration from environment variables (12-factor style) - see deploy/.env.example."""
import os


def _list(v):
    return [x.strip() for x in (v or "").split(",") if x.strip()]


class Config:
    def __init__(self, **overrides):
        e = os.environ.get
        self.DATA_DIR = os.path.abspath(e("MACIE_DATA_DIR", os.path.join(os.getcwd(), "macie_pp_data")))
        self.STORAGE_BACKEND = e("STORAGE_BACKEND", "local").lower()          # local | s3
        self.AWS_REGION = e("AWS_REGION") or e("AWS_DEFAULT_REGION") or "us-east-1"
        self.S3_ENDPOINT_URL = e("S3_ENDPOINT_URL") or None                   # MinIO / LocalStack
        self.S3_BUCKET_ALLOWLIST = _list(e("S3_BUCKET_ALLOWLIST"))
        self.S3_SSE = e("S3_SSE") or None                                      # e.g. AES256 / aws:kms
        self.SECRET_KEY = e("SECRET_KEY")
        self.APP_USERNAME = e("APP_USERNAME")
        self.APP_PASSWORD = e("APP_PASSWORD")
        self.MAX_UPLOAD_MB = int(e("MAX_UPLOAD_MB", "500"))
        self.SCAN_WORKERS = int(e("SCAN_WORKERS", "2"))
        self.MODEL_S3_URI = e("MODEL_S3_URI")                                  # s3://bucket/prefix (optional mirror)
        self.TESTING = False
        for k, v in overrides.items():
            setattr(self, k, v)
