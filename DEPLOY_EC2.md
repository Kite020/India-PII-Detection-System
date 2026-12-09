# Hosting Macie++ on AWS EC2

All state lives in one directory (`MACIE_DATA_DIR`): `models/` (versioned model store), `custom_identifiers.json`,
`macie_pp.db` (jobs/findings), `reports/` (redacted copies). Put it on an EBS volume (or EFS) and the instance is disposable.

## 1. Prerequisites
* An EC2 instance, **t3.medium or larger** (2 vCPU / 4 GB), Amazon Linux 2023 or Ubuntu 22.04+. Learning a new identifier takes ~10–40 s on this size.
* An **IAM instance profile** built from `deploy/iam-policy.json` (replace `REPLACE-PREFIX` with the prefix of the buckets the console may manage). No access keys are ever stored; boto3 picks up the role automatically.
* Security group: inbound 80/443 from your office IP only (the console has no public-internet hardening beyond basic auth).

## 2. Option A – systemd + nginx (user-data script)
1. Zip the project, upload it to S3, edit the 3 variables at the top of `deploy/user-data.sh`.
2. Launch the instance with that script as *User data* and the instance profile attached.
3. Open `http://<public-ip>/` and log in with `APP_USERNAME` / `APP_PASSWORD` from `/etc/macie-pp.env`.

Manual equivalent: create a venv, `pip install -r requirements.txt`, copy `deploy/.env.example` to `/etc/macie-pp.env`,
install `deploy/macie-pp.service` and `deploy/nginx.conf`, `systemctl enable --now macie-pp nginx`.

## 3. Option B – Docker
```bash
cp deploy/.env.example .env     # edit values
docker compose up -d --build    # data volume: macie-data
```
(Run on EC2 with the instance profile attached; boto3 uses it from inside the container.)

## 4. Configuration (environment variables)
| Variable | Meaning |
|---|---|
| `STORAGE_BACKEND` | `s3` (real AWS) or `local` (folders on disk acting as buckets – demos/tests) |
| `AWS_REGION` | region used for bucket creation / requests |
| `S3_BUCKET_ALLOWLIST` | comma list; use if the role lacks `s3:ListAllMyBuckets` |
| `S3_ENDPOINT_URL` | MinIO / LocalStack |
| `S3_SSE` | `AES256` or `aws:kms` for uploaded objects |
| `MODEL_S3_URI` | `s3://bucket/prefix`: model store is pulled from there at start-up (optional) |
| `SECRET_KEY`, `APP_USERNAME`, `APP_PASSWORD` | session signing key, basic auth |
| `MAX_UPLOAD_MB`, `SCAN_WORKERS`, `MACIE_DATA_DIR` | limits / location |

Health check for a load balancer: `GET /healthz`.

## 5. Operating notes
* **One gunicorn worker, many threads** – the model, the job pool and the learning lock are in-process. Don't raise `workers`.
* **Backups:** snapshot the EBS volume, or copy `models/` and `custom_identifiers.json` to S3 (`aws s3 sync`). Model versions are immutable so a sync is safe at any time.
* **Rolling back a bad identifier:** *Model & versions → Activate* an older version; learned identifiers not in that version are deactivated automatically.
* **Scaling out:** run several instances behind an ALB with `MODEL_S3_URI` set and a shared job database is *not* provided – keep one instance for the console, or use one console per team.
* Learned identifiers need only synthetic/anonymised examples. Do not paste real Aadhaar/PAN numbers into the "examples" box (Aadhaar Act s.29 / DPDP Act).
* Scan findings store only **masked** values; redacted copies are written to `reports/`.
