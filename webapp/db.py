"""SQLite persistence (WAL mode). One connection per call - cheap and thread-safe."""
import os
import sqlite3

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
  id TEXT PRIMARY KEY,
  visitor_id TEXT NOT NULL DEFAULT '',
  name TEXT NOT NULL, description TEXT DEFAULT '',
  status TEXT NOT NULL, created_at TEXT NOT NULL, started_at TEXT, finished_at TEXT,
  mode TEXT NOT NULL, enabled_types TEXT NOT NULL, scope_json TEXT NOT NULL,
  objects_total INTEGER DEFAULT 0, objects_scanned INTEGER DEFAULT 0, objects_skipped INTEGER DEFAULT 0,
  bytes_scanned INTEGER DEFAULT 0,
  findings_high INTEGER DEFAULT 0, findings_medium INTEGER DEFAULT 0, findings_low INTEGER DEFAULT 0,
  model_version TEXT, backend TEXT, error TEXT, current_object TEXT
);
CREATE TABLE IF NOT EXISTS job_buckets (
  job_id TEXT NOT NULL, bucket TEXT NOT NULL, prefix TEXT DEFAULT '',
  objects_total INTEGER DEFAULT 0, objects_scanned INTEGER DEFAULT 0, objects_skipped INTEGER DEFAULT 0,
  bytes_scanned INTEGER DEFAULT 0,
  findings_high INTEGER DEFAULT 0, findings_medium INTEGER DEFAULT 0, findings_low INTEGER DEFAULT 0,
  PRIMARY KEY (job_id, bucket)
);
CREATE TABLE IF NOT EXISTS job_objects (
  id INTEGER PRIMARY KEY AUTOINCREMENT, job_id TEXT NOT NULL, bucket TEXT NOT NULL, object_key TEXT NOT NULL,
  size INTEGER DEFAULT 0, status TEXT NOT NULL, reason TEXT DEFAULT '', findings_count INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS ix_job_objects_job ON job_objects(job_id);
CREATE TABLE IF NOT EXISTS findings (
  id INTEGER PRIMARY KEY AUTOINCREMENT, job_id TEXT NOT NULL, bucket TEXT NOT NULL,
  object_key TEXT NOT NULL, doc_name TEXT NOT NULL, type TEXT NOT NULL, label TEXT NOT NULL,
  value_masked TEXT, confidence TEXT NOT NULL, severity TEXT NOT NULL, checksum_valid INTEGER,
  context TEXT, reason TEXT, ml_class TEXT, ml_probability REAL, evidence TEXT,
  start_pos INTEGER, end_pos INTEGER, redacted_base TEXT
);
CREATE INDEX IF NOT EXISTS ix_findings_job ON findings(job_id);
CREATE INDEX IF NOT EXISTS ix_findings_bucket ON findings(bucket, object_key);
CREATE TABLE IF NOT EXISTS learn_jobs (
  id TEXT PRIMARY KEY,
  visitor_id TEXT NOT NULL DEFAULT '',
  key TEXT NOT NULL, label TEXT, status TEXT NOT NULL,
  created_at TEXT NOT NULL, finished_at TEXT, log TEXT DEFAULT '', report_json TEXT, error TEXT
);
"""


class Database:
    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with self.conn() as c:
            c.execute("PRAGMA journal_mode=WAL")
            c.executescript(SCHEMA)
            # Add visitor ownership to existing databases.
            # Existing records remain unowned and will not be exposed to visitors.
            for table in ("jobs", "learn_jobs"):
                columns = {
                    row["name"]
                    for row in c.execute(f"PRAGMA table_info({table})").fetchall()
                }

                if "visitor_id" not in columns:
                    c.execute(
                        f"ALTER TABLE {table} "
                        "ADD COLUMN visitor_id TEXT NOT NULL DEFAULT ''"
                    )

            c.execute(
                "CREATE INDEX IF NOT EXISTS ix_jobs_visitor "
                "ON jobs(visitor_id)"
            )

            c.execute(
                "CREATE INDEX IF NOT EXISTS ix_learn_jobs_visitor "
                "ON learn_jobs(visitor_id)"
            )            
            # a restart must not leave jobs "running" forever
            c.execute("UPDATE jobs SET status='FAILED', error='interrupted by server restart' "
                      "WHERE status IN ('RUNNING','QUEUED')")
            c.execute("UPDATE learn_jobs SET status='FAILED', error='interrupted by server restart' "
                      "WHERE status='RUNNING'")

    def conn(self):
        c = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA busy_timeout=30000")
        return _Ctx(c)


class _Ctx:
    """sqlite3 connection that commits (autocommit) and closes when used as a context manager."""
    def __init__(self, c): self.c = c
    def __enter__(self): return self.c
    def __exit__(self, *a): self.c.close()
