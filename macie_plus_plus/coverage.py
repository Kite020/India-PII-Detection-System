"""
coverage.py
===========
Explicit "coverage-gap" (blind-spot) reporting.

Stock AWS Macie silently skips objects it cannot inspect - KMS-restricted
objects, objects behind a restrictive bucket policy, unsupported formats and
cold-storage tiers like Glacier - and does not say WHICH objects or WHY. This
module classifies every object as SCANNABLE or a specific SKIP reason, so
"what did we NOT check, and why" is answered explicitly.

``classify_object`` works on object metadata (what an S3 HEAD/LIST returns);
``evaluate_coverage`` applies it to a local directory tree (CLI / tests).
"""

from __future__ import annotations
import os
from dataclasses import dataclass, field

from .extractors import SUPPORTED_EXTENSIONS, extension

MAX_SCAN_SIZE_BYTES = 50 * 1024 * 1024
COLD_STORAGE_CLASSES = {"GLACIER", "DEEP_ARCHIVE", "GLACIER_IR_OFFLINE"}

# Filename markers that SIMULATE restricted / cold objects for the local demo
# backend. With a real S3 backend the true StorageClass / AccessDenied is used.
COLD_STORAGE_MARKER = ".glacier"
RESTRICTED_MARKER = ".restricted"


@dataclass
class CoverageEntry:
    path: str
    status: str          # "SCANNABLE" | "SKIPPED"
    reason: str = ""
    size_bytes: int = 0


@dataclass
class CoverageReport:
    entries: list = field(default_factory=list)

    @property
    def total(self):
        return len(self.entries)

    @property
    def scannable(self):
        return sum(1 for e in self.entries if e.status == "SCANNABLE")

    @property
    def skipped(self):
        return [e for e in self.entries if e.status == "SKIPPED"]

    @property
    def coverage_pct(self):
        return round(100 * self.scannable / self.total, 1) if self.total else 0.0

    def skip_reason_breakdown(self):
        out = {}
        for e in self.skipped:
            out[e.reason] = out.get(e.reason, 0) + 1
        return out

    def summary(self) -> str:
        lines = [f"Coverage: {self.scannable}/{self.total} objects scannable ({self.coverage_pct}%)"]
        bd = self.skip_reason_breakdown()
        if bd:
            lines.append("Skipped, by reason:")
            for reason, count in sorted(bd.items(), key=lambda x: -x[1]):
                lines.append(f"  - {reason}: {count}")
        return "\n".join(lines)


def classify_object(key: str, size: int, storage_class: str = "STANDARD",
                    max_size: int = MAX_SCAN_SIZE_BYTES, allowed_exts: set | None = None):
    """-> ("SCANNABLE", "") or ("SKIPPED", reason)"""
    name = os.path.basename(key)
    if RESTRICTED_MARKER in name:
        return "SKIPPED", "access-restricted (KMS/bucket-policy simulation)"
    if COLD_STORAGE_MARKER in name:
        return "SKIPPED", "cold-storage tier (Glacier simulation)"
    if (storage_class or "STANDARD").upper() in COLD_STORAGE_CLASSES:
        return "SKIPPED", f"cold-storage tier ({storage_class})"
    if size > max_size:
        return "SKIPPED", "exceeds size threshold"
    ext = extension(key)
    if ext not in (allowed_exts if allowed_exts is not None else SUPPORTED_EXTENSIONS):
        return "SKIPPED", f"unsupported format ({ext or 'no extension'})"
    return "SCANNABLE", ""


def evaluate_coverage(root_path: str) -> CoverageReport:
    report = CoverageReport()
    for dirpath, _dirs, files in os.walk(root_path):
        for fname in files:
            full = os.path.join(dirpath, fname)
            size = os.path.getsize(full)
            status, reason = classify_object(fname, size)
            report.entries.append(CoverageEntry(full, status, reason, size))
    return report
