"""
jobs.py
=======
Macie-style classification jobs.

A job takes one or more S3 buckets (optionally narrowed by prefix / sampling /
size / extensions), lists their objects, fetches each one through the storage
backend, extracts text, runs the detector, and writes findings to the database
while updating live progress - the job page polls that progress.

Jobs run on a small thread pool so the web UI stays responsive.
"""

from __future__ import annotations
import datetime as dt
import json
import os
import threading
import traceback
import uuid
import zlib
from concurrent.futures import ThreadPoolExecutor

from macie_plus_plus.confidence import severity_of
from macie_plus_plus.coverage import MAX_SCAN_SIZE_BYTES, classify_object
from macie_plus_plus.detector import MaciePlusPlusDetector
from macie_plus_plus.extractors import ExtractionError, extension, extract_documents
from macie_plus_plus.redact import redact_html, redact_text

from .storage import AccessDenied, NotFound, StorageError


def _now() -> str:
    return dt.datetime.utcnow().isoformat(timespec="seconds")


def _safe_name(s: str) -> str:
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in s)[:80]


class JobManager:
    def __init__(
        self,
        db,
        storage,
        runtime,
        reports_dir: str,
        workers: int = 2,
        visitor_storage=None,
    ):
        self.db = db
        self.storage = storage
        self.visitor_storage = visitor_storage
        self.runtime = runtime
        self.reports_dir = reports_dir

        os.makedirs(reports_dir, exist_ok=True)
        self.pool = ThreadPoolExecutor(
            max_workers=workers,
            thread_name_prefix="scan",
        )
        self._cancel: dict[str, threading.Event] = {}

    # ------------------------------------------------------------------ public
    def submit(self, *, visitor_id, name, description, buckets, mode, types, sampling_pct=100,
               max_size_mb=50, include_exts=None, exclude_prefixes=None) -> str:
        """buckets: [{"name":..., "prefix": ...}]"""
        job_id = uuid.uuid4().hex[:12]
        scope = {"buckets": buckets, "sampling_pct": sampling_pct, "max_size_mb": max_size_mb,
                 "include_exts": include_exts or [], "exclude_prefixes": exclude_prefixes or []}
        with self.db.conn() as c:
            c.execute(
                "INSERT INTO jobs "
                "(id, visitor_id, name, description, status, created_at, "
                "mode, enabled_types, scope_json, backend) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    job_id,
                    visitor_id,
                    name,
                    description,
                    "QUEUED",
                    _now(),
                    mode,
                    json.dumps(types),
                    json.dumps(scope),
                    self.storage.name,
                ),
            )
            for b in buckets:
                c.execute("INSERT INTO job_buckets (job_id,bucket,prefix) VALUES (?,?,?)",
                          (job_id, b["name"], b.get("prefix", "")))
        self._cancel[job_id] = threading.Event()
        self.pool.submit(self._run, job_id)
        return job_id

    def cancel(self, job_id: str) -> None:
        ev = self._cancel.get(job_id)
        if ev:
            ev.set()

    def wait(self, job_id: str, timeout: float = 60) -> str:
        import time
        t0 = time.time()
        while time.time() - t0 < timeout:
            with self.db.conn() as c:
                st = c.execute("SELECT status FROM jobs WHERE id=?", (job_id,)).fetchone()["status"]
            if st not in ("QUEUED", "RUNNING"):
                return st
            time.sleep(0.05)
        return "TIMEOUT"

    # ----------------------------------------------------------------- worker
    def _run(self, job_id: str) -> None:
        try:
            self._run_inner(job_id)
        except Exception as e:                       # never leave a job stuck in RUNNING
            traceback.print_exc()
            with self.db.conn() as c:
                c.execute("UPDATE jobs SET status='FAILED', error=?, finished_at=? WHERE id=?",
                          (f"{type(e).__name__}: {e}", _now(), job_id))

    def _run_inner(self, job_id: str) -> None:
        cancel = self._cancel[job_id]
        with self.db.conn() as c:
            job = dict(c.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())
        visitor_id = job.get("visitor_id")

        if not visitor_id:
            raise StorageError("Job has no associated visitor identity.")

        if self.visitor_storage is None:
            raise StorageError(
                "Visitor-isolated storage is not configured. "
                "Anonymous scanning currently requires the local backend."
            )

        job_storage = self.visitor_storage.for_visitor(visitor_id)
        scope = json.loads(job["scope_json"])
        types = json.loads(job["enabled_types"])
        detector = MaciePlusPlusDetector(mode=job["mode"], enabled_types=types)
        with self.db.conn() as c:
            c.execute("UPDATE jobs SET status='RUNNING', started_at=?, model_version=? WHERE id=?",
                      (_now(), self.runtime.service.version, job_id))

        max_size = int(scope["max_size_mb"] * 1024 * 1024)
        allowed = {("." + e.lstrip(".").lower()) for e in scope["include_exts"]} or None
        pct = int(scope["sampling_pct"])
        excl = [p for p in scope["exclude_prefixes"] if p]
        red_dir = os.path.join(self.reports_dir, job_id)

        # ---- 1. inventory (like Macie's bucket inventory) ----------------------
        plan = []                                    # (bucket, ObjectInfo, status, reason)
        for b in scope["buckets"]:
            try:
                objs = job_storage.list_objects(b["name"], b.get("prefix", ""))
            except StorageError as e:
                with self.db.conn() as c:
                    c.execute("INSERT INTO job_objects (job_id,bucket,object_key,status,reason) VALUES (?,?,?,?,?)",
                              (job_id, b["name"], "(bucket)", "skipped", f"cannot list bucket: {e}"))
                continue
            for o in objs:
                if any(o.key.startswith(p) for p in excl):
                    continue
                if pct < 100 and (zlib.crc32(o.key.encode()) % 100) >= pct:
                    continue                          # deterministic sampling
                st, reason = classify_object(o.key, o.size, o.storage_class, max_size, allowed)
                plan.append((b["name"], o, st, reason))
        with self.db.conn() as c:
            c.execute("UPDATE jobs SET objects_total=? WHERE id=?", (len(plan), job_id))
            for bn in {p[0] for p in plan}:
                c.execute("UPDATE job_buckets SET objects_total=? WHERE job_id=? AND bucket=?",
                          (sum(1 for p in plan if p[0] == bn), job_id, bn))

        # ---- 2. scan -----------------------------------------------------------
        tot = {"scanned": 0, "skipped": 0, "bytes": 0, "H": 0, "M": 0, "L": 0}
        per_bucket: dict[str, dict] = {}
        n_doc = 0
        for bucket, obj, status, reason in plan:
            if cancel.is_set():
                break
            pb = per_bucket.setdefault(bucket, {"scanned": 0, "skipped": 0, "bytes": 0, "H": 0, "M": 0, "L": 0})
            n_found = 0
            if status != "SCANNABLE":
                self._record_object(job_id, bucket, obj, "skipped", reason, 0)
                tot["skipped"] += 1; pb["skipped"] += 1
            else:
                try:
                    data = job_storage.get_object(bucket, obj.key)
                    docs = extract_documents(obj.key, data)
                    rows = []
                    for doc_name, text in docs:
                        findings = detector.scan(text)
                        base = ""
                        if findings:
                            n_doc += 1
                            base = f"{n_doc:05d}_{_safe_name(os.path.basename(doc_name))}"
                            os.makedirs(red_dir, exist_ok=True)
                            with open(os.path.join(red_dir, base + ".redacted.txt"), "w", encoding="utf-8") as fh:
                                fh.write(redact_text(text, findings))
                            with open(os.path.join(red_dir, base + ".redacted.html"), "w", encoding="utf-8") as fh:
                                fh.write(redact_html(text, findings, title=f"{bucket}/{doc_name}"))
                        for f in findings:
                            rows.append((job_id, bucket, obj.key, doc_name, f.id_type, f.label,
                                         f.to_dict()["value_masked"], f.confidence, severity_of(f.confidence),
                                         int(f.checksum_valid), json.dumps(f.context_matches, ensure_ascii=False),
                                         f.reason, f.ml_top_class, f.ml_probability, f.evidence,
                                         f.start, f.end, base))
                            tot[f.confidence[0]] += 1; pb[f.confidence[0]] += 1
                    n_found = len(rows)
                    with self.db.conn() as c:
                        c.executemany("INSERT INTO findings (job_id,bucket,object_key,doc_name,type,label,value_masked,"
                                      "confidence,severity,checksum_valid,context,reason,ml_class,ml_probability,"
                                      "evidence,start_pos,end_pos,redacted_base) "
                                      "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
                    self._record_object(job_id, bucket, obj, "scanned", "", n_found)
                    tot["scanned"] += 1; pb["scanned"] += 1
                    tot["bytes"] += obj.size; pb["bytes"] += obj.size
                except AccessDenied as e:
                    self._record_object(job_id, bucket, obj, "skipped", f"access denied ({e})", 0)
                    tot["skipped"] += 1; pb["skipped"] += 1
                except NotFound:
                    self._record_object(job_id, bucket, obj, "skipped", "object disappeared during the scan", 0)
                    tot["skipped"] += 1; pb["skipped"] += 1
                except ExtractionError as e:
                    self._record_object(job_id, bucket, obj, "skipped", str(e), 0)
                    tot["skipped"] += 1; pb["skipped"] += 1
                except StorageError as e:
                    self._record_object(job_id, bucket, obj, "skipped", f"storage error: {e}", 0)
                    tot["skipped"] += 1; pb["skipped"] += 1
            with self.db.conn() as c:
                c.execute("UPDATE jobs SET objects_scanned=?, objects_skipped=?, bytes_scanned=?, findings_high=?, "
                          "findings_medium=?, findings_low=?, current_object=? WHERE id=?",
                          (tot["scanned"], tot["skipped"], tot["bytes"], tot["H"], tot["M"], tot["L"],
                           f"{bucket}/{obj.key}", job_id))

        # ---- 3. finish ---------------------------------------------------------
        with self.db.conn() as c:
            for bn, pb in per_bucket.items():
                c.execute("UPDATE job_buckets SET objects_scanned=?, objects_skipped=?, bytes_scanned=?, "
                          "findings_high=?, findings_medium=?, findings_low=? WHERE job_id=? AND bucket=?",
                          (pb["scanned"], pb["skipped"], pb["bytes"], pb["H"], pb["M"], pb["L"], job_id, bn))
            c.execute("UPDATE jobs SET status=?, finished_at=?, current_object=NULL WHERE id=?",
                      ("CANCELLED" if cancel.is_set() else "COMPLETE", _now(), job_id))
        self._cancel.pop(job_id, None)

    def _record_object(self, job_id, bucket, obj, status, reason, n):
        with self.db.conn() as c:
            c.execute("INSERT INTO job_objects (job_id,bucket,object_key,size,status,reason,findings_count) "
                      "VALUES (?,?,?,?,?,?,?)", (job_id, bucket, obj.key, obj.size, status, reason, n))


class LearnManager:
    """Runs class-incremental learning sessions in the background and streams the log."""

    def __init__(self, db, runtime):
        self.db, self.runtime = db, runtime
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="learn")

    def submit(self, spec: dict, force: bool = False) -> str:
        jid = uuid.uuid4().hex[:10]
        with self.db.conn() as c:
            c.execute("INSERT INTO learn_jobs (id,key,label,status,created_at) VALUES (?,?,?,?,?)",
                      (jid, spec["key"].upper(), spec.get("label", ""), "RUNNING", _now()))
        self.pool.submit(self._run, jid, spec, force)
        return jid

    def _append(self, jid, line):
        with self.db.conn() as c:
            c.execute("UPDATE learn_jobs SET log = log || ? WHERE id=?", (line + "\n", jid))

    def _run(self, jid, spec, force):
        try:
            report = self.runtime.learn(spec, log=lambda s: self._append(jid, s), force=force)
            with self.db.conn() as c:
                c.execute("UPDATE learn_jobs SET status=?, finished_at=?, report_json=? WHERE id=?",
                          ("COMPLETE" if report.get("promoted") else "REJECTED", _now(),
                           json.dumps(report, default=str), jid))
        except Exception as e:
            self._append(jid, f"ERROR: {e}")
            with self.db.conn() as c:
                c.execute("UPDATE learn_jobs SET status='FAILED', finished_at=?, error=? WHERE id=?",
                          (_now(), f"{type(e).__name__}: {e}", jid))

    def wait(self, jid, timeout=300):
        import time
        t0 = time.time()
        while time.time() - t0 < timeout:
            with self.db.conn() as c:
                st = c.execute("SELECT status FROM learn_jobs WHERE id=?", (jid,)).fetchone()["status"]
            if st != "RUNNING":
                return st
            time.sleep(0.1)
        return "TIMEOUT"
