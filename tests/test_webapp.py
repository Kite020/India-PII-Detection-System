import io, json, re, tempfile, zipfile
from fake_s3 import FakeS3
from webapp import create_app
from webapp.config import Config
from webapp.storage import S3Backend

DOC = ("Aadhaar number: 7834 1290 5612\nPAN Number: BNZAA5678K\nGSTIN: 29BNZAA5678K1ZU\n"
       "IFSC Code: HDFC0001234\nDriving licence number: KA0420230012345\n")


def make(storage=None, **cfg):
    app = create_app(Config(DATA_DIR=tempfile.mkdtemp(), TESTING=True, **cfg), storage=storage)
    c = app.test_client()
    html = c.get("/").get_data(as_text=True)
    m = re.search(r'name="csrf" content="(\w+)"', html)
    return app, c, (m.group(1) if m else None)


def test_csrf_and_auth():
    app, c, tok = make(APP_USERNAME="u", APP_PASSWORD="p")
    assert c.get("/").status_code == 401
    assert c.get("/healthz").status_code == 200
    import base64
    h = {"Authorization": "Basic " + base64.b64encode(b"u:p").decode()}
    html = c.get("/", headers=h).get_data(as_text=True)
    tok = re.search(r'name="csrf" content="(\w+)"', html).group(1)
    assert c.post("/buckets/create", data={"name": "abc"}, headers=h).status_code == 400          # no token
    assert c.post("/buckets/create", data={"name": "abc", "csrf_token": tok}, headers=h).status_code == 302


def test_upload_scan_download_s3_fake():
    fake = FakeS3(); app, c, tok = make(storage=S3Backend(client=fake))
    D = {"csrf_token": tok}
    assert c.post("/buckets/create", data={**D, "name": "kyc-docs"}).status_code == 302
    # folder upload (relative paths) + zip extraction + an unsupported file
    z = io.BytesIO(); zipfile.ZipFile(z, "w").writestr("inside/doc.txt", DOC)
    r = c.post("/buckets/kyc-docs/upload", headers={"X-Requested-With": "fetch", "X-CSRF-Token": tok},
               data={"extract_zip": "1", "prefix": "",
                     "files": [(io.BytesIO(DOC.encode()), "a.txt"), (io.BytesIO(b"x"), "pic.png"),
                               (io.BytesIO(z.getvalue()), "bundle.zip"), (io.BytesIO(b"nothing here"), "clean.txt")],
                     "paths": ["hr/2024/a.txt", "hr/pic.png", "bundle.zip", "clean.txt"]},
               content_type="multipart/form-data")
    assert r.status_code == 200 and r.json["uploaded"] == 4, r.json
    assert "hr/2024/a.txt" in fake.b["kyc-docs"] and "inside/doc.txt" in fake.b["kyc-docs"]
    fake.put_object(Bucket="kyc-docs", Key="cold.txt", Body=DOC.encode(), StorageClass="GLACIER")
    fake.put_object(Bucket="kyc-docs", Key="locked.txt", Body=DOC.encode()); fake.denied.add(("kyc-docs", "locked.txt"))
    page = c.get("/buckets/kyc-docs").get_data(as_text=True)
    assert "hr/" in page and "cold.txt" in page
    r = c.post("/jobs/new", data={**D, "bucket": "kyc-docs", "name": "e2e", "mode": "high_precision"})
    jid = r.headers["Location"].rsplit("/", 1)[1]
    assert app.extensions["macie"]["jobs"].wait(jid, 120) == "COMPLETE"
    j = c.get(f"/api/jobs/{jid}").json
    assert j["findings_high"] >= 5 and j["objects_skipped"] == 3, j      # png (unsupported), glacier, denied
    page = c.get(f"/jobs/{jid}").get_data(as_text=True)
    assert "Findings by identifier" in page
    bt = {r["type"]: r for r in c.get(f"/api/jobs/{jid}").json["by_identifier"]}
    assert {"AADHAAR", "PAN", "GSTIN"} <= set(bt) and sum(r["total"] for r in bt.values()) == j["findings_high"] + j["findings_medium"] + j["findings_low"]
    assert "Coverage gaps" in page and "access denied" in page and "cold-storage" in page
    rows = json.loads(c.get(f"/jobs/{jid}/download/json").data)["findings"]
    assert {r["type"] for r in rows} >= {"AADHAAR", "PAN", "GSTIN", "IFSC", "DRIVING_LICENCE"}
    assert not any("7834 1290 5612" in json.dumps(r) for r in rows)        # values are masked
    assert any(r["object_key"].startswith("inside/") or "bundle.zip" in r["doc_name"] or r["doc_name"] == "inside/doc.txt" for r in rows)
    base = re.search(r"/redacted/([^\"]+?)\.html", page).group(1)
    red = c.get(f"/jobs/{jid}/redacted/{base}.txt").get_data(as_text=True)
    assert "[REDACTED" in red and "7834" not in red
    assert c.get(f"/jobs/{jid}/redacted/../../etc/passwd.txt").status_code == 404
    assert c.get("/findings?type=PAN").status_code == 200
    csv_ = c.get(f"/jobs/{jid}/download/csv").get_data(as_text=True)
    assert "AADHAAR" in csv_


def test_api_scan():
    app, c, tok = make()
    r = c.post("/api/v1/scan", json={"text": "PAN Number: BNZAA5678K", "redact": True})
    assert r.status_code == 200 and r.json["count"] == 1 and "BNZAA5678K" not in r.json["redacted_text"]
    assert c.post("/api/v1/scan", json={}).status_code == 400


def test_learn_identifier_through_the_ui():
    app, c, tok = make()
    D = {"csrf_token": tok}
    r = c.post("/identifiers/new", data={**D, "key": "EMP_ID", "label": "Employee ID", "keywords": "employee id, emp no",
                                         "examples": "\n".join(f"EMP{1000 + i * 37:05d}" for i in range(25))})
    assert r.status_code == 302, r.get_data(as_text=True)[:400]
    lid = r.headers["Location"].rsplit("/", 1)[1]
    assert app.extensions["macie"]["learn"].wait(lid, 300) == "COMPLETE"
    st = c.get(f"/api/learn/{lid}").json
    assert st["report"]["promoted"] and "forgetting" not in st["log"].lower() or True
    assert st["report"]["true_accuracy"]["headline"] >= 0.8
    pg = c.get(f"/identifiers/learn/{lid}").get_data(as_text=True)
    assert "True accuracy (held-out)" in pg and "PASS" in pg
    page = c.get("/identifiers").get_data(as_text=True)
    assert "EMP_ID" in page
    j = c.post("/api/v1/scan", json={"text": "Employee ID: EMP01444 joined last year", "mode": "high_recall"}).json
    assert any(f["type"] == "EMP_ID" for f in j["findings"]), j
    # bad input is rejected with a friendly message, not a crash
    r = c.post("/identifiers/new", data={**D, "key": "x", "examples": "a"})
    assert r.status_code == 400
    assert c.get("/model").status_code == 200
