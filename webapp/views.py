"""Routes of the Macie++ console."""
import csv
import io
import json
import os
import posixpath
import re
import zipfile

from flask import (Blueprint, Response, abort, current_app, flash, g, jsonify, redirect, render_template,
                   request, send_file, url_for)

from macie_plus_plus.coverage import classify_object
from macie_plus_plus.detector import MaciePlusPlusDetector
from macie_plus_plus.extractors import SUPPORTED_EXTENSIONS
from macie_plus_plus.ml import presets
from macie_plus_plus.registry import infer_regex_from_examples
from macie_plus_plus.redact import redact_text
from .storage import StorageError, sanitize_key, validate_bucket_name

bp = Blueprint("main", __name__)


def M():
    return current_app.extensions["macie"]

def visitor_storage():
    """
    Return the storage backend belonging to the current visitor.
    """
    m = M()
    visitor_id = getattr(g, "visitor_id", None)

    if not visitor_id:
        abort(403)

    storage = m.get("visitor_storage")

    if storage is None:
        abort(503, description="Visitor-isolated storage is not configured.")

    return storage.for_visitor(visitor_id)


def _rows(sql, args=()):
    with M()["db"].conn() as c:
        return [dict(r) for r in c.execute(sql, args).fetchall()]


def _row(sql, args=()):
    r = _rows(sql, args)
    return r[0] if r else None


# ------------------------------------------------------------------ dashboard
@bp.route("/")
def dashboard():
    st = visitor_storage()
    visitor_id = g.visitor_id

    try:
        buckets = st.list_buckets()
        err = None
    except StorageError as e:
        buckets, err = [], str(e)

    sev = _row(
        "SELECT COALESCE(SUM(findings_high),0) h, "
        "COALESCE(SUM(findings_medium),0) m, "
        "COALESCE(SUM(findings_low),0) l, COUNT(*) n "
        "FROM jobs WHERE status='COMPLETE' AND visitor_id=?",
        (visitor_id,),
    )

    by_type = _rows(
        "SELECT f.type, f.label, COUNT(*) n "
        "FROM findings f JOIN jobs j ON j.id=f.job_id "
        "WHERE j.visitor_id=? AND j.status='COMPLETE' "
        "GROUP BY f.type, f.label ORDER BY n DESC LIMIT 10",
        (visitor_id,),
    )

    risky = _rows(
        "SELECT f.bucket, SUM(f.confidence='HIGH') h, "
        "SUM(f.confidence='MEDIUM') m, COUNT(*) n "
        "FROM findings f JOIN jobs j ON j.id=f.job_id "
        "WHERE j.visitor_id=? "
        "GROUP BY f.bucket ORDER BY h DESC, n DESC LIMIT 6",
        (visitor_id,),
    )

    jobs = _rows(
        "SELECT * FROM jobs WHERE visitor_id=? "
        "ORDER BY created_at DESC LIMIT 5",
        (visitor_id,),
    )

    return render_template(
        "dashboard.html",
        buckets=buckets,
        sev=sev,
        by_type=by_type,
        risky=risky,
        jobs=jobs,
        error=err,
        status=M()["runtime"].model_status(),
    )


# -------------------------------------------------------------------- buckets
@bp.route("/buckets")
def buckets():
    st = visitor_storage()
    visitor_id = g.visitor_id

    try:
        bl, err = st.list_buckets(), None
    except StorageError as e:
        bl, err = [], str(e)

    stats = {}
    for r in _rows(
        "SELECT f.bucket, COUNT(*) n, "
        "SUM(f.confidence='HIGH') h "
        "FROM findings f JOIN jobs j ON j.id=f.job_id "
        "WHERE j.visitor_id=? GROUP BY f.bucket",
        (visitor_id,),
    ):
        stats[r["bucket"]] = r

    last = {
        r["bucket"]: r
        for r in _rows(
            "SELECT jb.bucket, MAX(j.finished_at) at "
            "FROM job_buckets jb JOIN jobs j ON j.id=jb.job_id "
            "WHERE j.status='COMPLETE' AND j.visitor_id=? "
            "GROUP BY jb.bucket",
            (visitor_id,),
        )
    }

    return render_template("buckets.html", buckets=bl, stats=stats, last=last, error=err)


@bp.route("/buckets/create", methods=["POST"])
def bucket_create():
    try:
        name = validate_bucket_name(request.form.get("name", ""))
        visitor_storage().create_bucket(name)
        flash(f"Bucket '{name}' created.", "success")
        return redirect(url_for("main.bucket_detail", name=name))
    except StorageError as e:
        flash(str(e), "error")
        return redirect(url_for("main.buckets"))


@bp.route("/buckets/<name>/delete", methods=["POST"])
def bucket_delete(name):
    try:
        visitor_storage().delete_bucket(name)
        flash(f"Bucket '{name}' deleted.", "success")
    except StorageError as e:
        flash(str(e), "error")
    return redirect(url_for("main.buckets"))


@bp.route("/buckets/<name>")
def bucket_detail(name):
    st = visitor_storage()
    prefix = request.args.get("prefix", "")
    try:
        objs = st.list_objects(name, "")
    except StorageError as e:
        flash(str(e), "error")
        return redirect(url_for("main.buckets"))
    # S3-console style folder view: collapse keys below the current prefix
    folders, files = {}, []
    for o in objs:
        if not o.key.startswith(prefix):
            continue
        rest = o.key[len(prefix):]
        if "/" in rest:
            f = rest.split("/", 1)[0]
            d = folders.setdefault(f, {"name": f, "count": 0, "size": 0})
            d["count"] += 1
            d["size"] += o.size
        else:
            status, reason = classify_object(o.key, o.size, o.storage_class)
            files.append({"obj": o, "name": rest, "status": status, "reason": reason})
    counts = {r["object_key"]: r["n"] for r in _rows(
        "SELECT object_key, COUNT(*) n FROM findings "
        "WHERE bucket=? AND job_id IN "
        "(SELECT id FROM jobs WHERE visitor_id=?) "
        "GROUP BY object_key",
        (name, g.visitor_id))
    }
    crumbs, acc = [], ""
    for part in [p for p in prefix.split("/") if p]:
        acc += part + "/"
        crumbs.append((part, acc))
    return render_template("bucket_detail.html", bucket=name, prefix=prefix, crumbs=crumbs,
                           folders=sorted(folders.values(), key=lambda x: x["name"]),
                           files=files, counts=counts, total=len(objs),
                           total_size=sum(o.size for o in objs),
                           exts=sorted(SUPPORTED_EXTENSIONS))


def _safe_zip_members(data: bytes, limit_total=200 * 1024 * 1024, limit_n=2000):
    """Yield (key, bytes) for a zip upload - zip-slip safe, size capped."""
    zf = zipfile.ZipFile(io.BytesIO(data))
    infos = [i for i in zf.infolist() if not i.is_dir()]
    if len(infos) > limit_n or sum(i.file_size for i in infos) > limit_total:
        raise StorageError("archive is too large to extract")
    for i in infos:
        k = posixpath.normpath(i.filename.replace("\\", "/")).lstrip("/")
        if k.startswith("..") or k in ("", "."):
            continue
        yield k, zf.read(i)


@bp.route("/buckets/<name>/upload", methods=["POST"])
def bucket_upload(name):
    st = visitor_storage()
    base = request.form.get("prefix", "")
    files = request.files.getlist("files")
    paths = request.form.getlist("paths")          # relative paths when a FOLDER was chosen
    extract = request.form.get("extract_zip") == "1"
    ok, bad = 0, []
    for i, f in enumerate(files):
        rel = paths[i] if i < len(paths) and paths[i] else f.filename
        try:
            data = f.read()
            if extract and rel.lower().endswith(".zip"):
                for k, b in _safe_zip_members(data):
                    st.put_object(name, sanitize_key(base + k), b)
                    ok += 1
            else:
                st.put_object(name, sanitize_key(base + rel), data)
                ok += 1
        except (StorageError, zipfile.BadZipFile, ValueError) as e:
            bad.append(f"{rel}: {e}")
    msg = {"uploaded": ok, "failed": bad}
    if request.headers.get("X-Requested-With") == "fetch":
        return jsonify(msg), (200 if ok or not bad else 400)
    flash(f"Uploaded {ok} object(s)." + (f" {len(bad)} failed." if bad else ""), "success" if ok else "error")
    return redirect(url_for("main.bucket_detail", name=name, prefix=base))


@bp.route("/buckets/<name>/delete-object", methods=["POST"])
def object_delete(name):
    key = request.form.get("key", "")
    try:
        visitor_storage().delete_object(name, key)
        flash("Object deleted.", "success")
    except StorageError as e:
        flash(str(e), "error")
    return redirect(url_for("main.bucket_detail", name=name, prefix=request.form.get("prefix", "")))


@bp.route("/buckets/<name>/sample", methods=["POST"])
def bucket_sample(name):
    """Seed a bucket with the bundled synthetic sample documents (for demos)."""
    root = os.path.join(os.path.dirname(__file__), "..", "tests", "sample_data")
    n = 0
    st = visitor_storage()
    try:
        for dp, _d, fs in os.walk(root):
            for fn in fs:
                full = os.path.join(dp, fn)
                key = "sample/" + os.path.relpath(full, root).replace(os.sep, "/")
                with open(full, "rb") as fh:
                    st.put_object(name, key, fh.read())
                n += 1
    except StorageError as e:
        flash(str(e), "error")
    else:
        flash(f"Added {n} synthetic sample documents under sample/.", "success")
    return redirect(url_for("main.bucket_detail", name=name))


# ----------------------------------------------------------------------- jobs
@bp.route("/jobs")
def jobs():
    visitor_id = g.visitor_id

    visitor_jobs = _rows(
        "SELECT * FROM jobs WHERE visitor_id=? "
        "ORDER BY created_at DESC LIMIT 200",
        (visitor_id,),
    )

    return render_template("jobs.html", jobs=visitor_jobs)

@bp.route("/jobs/new", methods=["GET", "POST"])
def job_new():
    st, rt = visitor_storage(), M()["runtime"]
    if request.method == "POST":
        requested = request.form.getlist("bucket")
        available = {b.name for b in st.list_buckets()}
        sel = list(dict.fromkeys(b for b in requested if b in available))
        if not sel:
            flash("Select at least one of your own buckets.", "error")
            return redirect(url_for("main.job_new"))
        prefix = request.form.get("prefix", "").strip()
        builtin_specs = [
            spec for spec in rt.registry.all_specs().values()
            if spec.public_dict().get("builtin")
        ]
        known = {spec.public_dict()["key"] for spec in builtin_specs}
        types = request.form.getlist("types") or sorted(known)
        types = [t for t in types if t in known]
        name = request.form.get("name", "").strip() or "Classification job"
        excl = [x.strip() for x in request.form.get("exclude", "").split(",") if x.strip()]
        inc = [x.strip() for x in request.form.get("exts", "").split(",") if x.strip()]
        try:
            pct = max(1, min(100, int(request.form.get("sampling", "100"))))
            mb = max(1, min(500, int(request.form.get("max_mb", "50"))))
        except ValueError:
            pct, mb = 100, 50
        jid = M()["jobs"].submit(
            visitor_id=g.visitor_id,
            name=name,
            description=request.form.get("description", ""),
            buckets=[
                {"name": b, "prefix": prefix if len(sel) == 1 else ""}
                for b in sel
            ],
            mode=request.form.get("mode", "high_precision"),
            types=types,
            sampling_pct=pct,
            max_size_mb=mb,
            include_exts=inc,
            exclude_prefixes=excl,
        )
        return redirect(url_for("main.job_detail", job_id=jid))
    try:
        bl = st.list_buckets()
    except StorageError as e:
        flash(str(e), "error")
        bl = []
    builtin_specs = [
        spec for spec in rt.registry.all_specs().values()
        if spec.public_dict().get("builtin")
    ]
    return render_template("job_new.html", buckets=bl, preselect=request.args.get("bucket", ""),
                           specs=builtin_specs)


def _job_or_404(job_id):
    j = _row(
        "SELECT * FROM jobs WHERE id=? AND visitor_id=?",
        (job_id, g.visitor_id),
    )

    if not j:
        abort(404, "Job not found")

    return j


def _job_payload(j):
    return {k: j[k] for k in ("id", "status", "objects_total", "objects_scanned", "objects_skipped",
                              "bytes_scanned", "findings_high", "findings_medium", "findings_low",
                              "current_object", "error", "finished_at")}


@bp.route("/jobs/<job_id>")
def job_detail(job_id):
    j = _job_or_404(job_id)
    j["scope"] = json.loads(j["scope_json"])
    j["types"] = json.loads(j["enabled_types"])
    buckets = _rows("SELECT * FROM job_buckets WHERE job_id=?", (job_id,))
    skipped = _rows("SELECT bucket, object_key, reason, size FROM job_objects WHERE job_id=? AND status='skipped' "
                    "ORDER BY id LIMIT 500", (job_id,))
    reasons = {}
    for s in skipped:
        reasons[s["reason"]] = reasons.get(s["reason"], 0) + 1
    findings = _rows("SELECT * FROM findings WHERE job_id=? ORDER BY CASE confidence WHEN 'HIGH' THEN 0 "
                     "WHEN 'MEDIUM' THEN 1 ELSE 2 END, bucket, object_key LIMIT 1000", (job_id,))
    by_type = _job_breakdown(job_id)
    return render_template("job_detail.html", job=j, buckets=buckets, by_type=by_type, skipped=skipped, reasons=reasons,
                           findings=findings)


def _job_breakdown(job_id):
    return _rows("SELECT type, label, COUNT(*) total, SUM(confidence='HIGH') high, SUM(confidence='MEDIUM') medium, "
                 "SUM(confidence='LOW') low, COUNT(DISTINCT bucket || '/' || object_key) objects FROM findings "
                 "WHERE job_id=? GROUP BY type, label ORDER BY total DESC, type", (job_id,))


@bp.route("/api/jobs/<job_id>")
def api_job(job_id):
    p = _job_payload(_job_or_404(job_id))
    p["by_identifier"] = _job_breakdown(job_id)
    return jsonify(p)


@bp.route("/jobs/<job_id>/cancel", methods=["POST"])
def job_cancel(job_id):
    _job_or_404(job_id)
    M()["jobs"].cancel(job_id)
    flash("Cancellation requested.", "success")
    return redirect(url_for("main.job_detail", job_id=job_id))


@bp.route("/jobs/<job_id>/download/<fmt>")
def job_download(job_id, fmt):
    j = _job_or_404(job_id)
    rows = _rows("SELECT bucket, object_key, doc_name, type, label, value_masked, confidence, severity, "
                 "checksum_valid, context, reason, ml_class, ml_probability, evidence FROM findings WHERE job_id=?",
                 (job_id,))
    if fmt == "json":
        return Response(json.dumps({"job": _job_payload(j), "by_identifier": _job_breakdown(job_id), "findings": rows}, indent=2),
                        mimetype="application/json",
                        headers={"Content-Disposition": f"attachment; filename=job-{job_id}.json"})
    if fmt == "csv":
        buf = io.StringIO()
        w = csv.writer(buf)
        cols = list(rows[0].keys()) if rows else ["bucket", "object_key", "type", "confidence"]
        w.writerow(cols)
        for r in rows:
            w.writerow([("'" + str(v)) if isinstance(v, str) and v[:1] in "=+-@" else v for v in r.values()])
        return Response(buf.getvalue(), mimetype="text/csv",
                        headers={"Content-Disposition": f"attachment; filename=job-{job_id}.csv"})
    abort(404)


@bp.route("/jobs/<job_id>/redacted/<base>.<kind>")
def job_redacted(job_id, base, kind):
    _job_or_404(job_id)
    if (
        kind not in ("txt", "html")
        or not re.fullmatch(r"\d{5}_[A-Za-z0-9._-]{1,80}", base)
        or not _row(
            "SELECT 1 x FROM findings WHERE job_id=? AND redacted_base=?",
            (job_id, base),
        )
    ):
        abort(404)
    path = os.path.join(M()["cfg"].DATA_DIR, "reports", job_id, f"{base}.redacted.{kind}")
    if not os.path.isfile(path):
        abort(404)
    return send_file(path, mimetype="text/html" if kind == "html" else "text/plain")


# ------------------------------------------------------------------- findings
@bp.route("/findings")
def findings():
    visitor_id = g.visitor_id

    q = (
        "SELECT f.*, j.name job_name "
        "FROM findings f JOIN jobs j ON j.id=f.job_id "
        "WHERE j.visitor_id=?"
    )
    args = [visitor_id]

    for col, arg in (
        ("f.type", "type"),
        ("f.confidence", "confidence"),
        ("f.bucket", "bucket"),
        ("f.job_id", "job"),
    ):
        v = request.args.get(arg, "")
        if v:
            q += f" AND {col}=?"
            args.append(v)

    q += " ORDER BY f.id DESC LIMIT 500"

    rows = _rows(q, args)

    types = _rows(
        "SELECT DISTINCT f.type FROM findings f "
        "JOIN jobs j ON j.id=f.job_id WHERE j.visitor_id=?",
        (visitor_id,),
    )

    buckets = _rows(
        "SELECT DISTINCT f.bucket FROM findings f "
        "JOIN jobs j ON j.id=f.job_id WHERE j.visitor_id=?",
        (visitor_id,),
    )

    return render_template(
        "findings.html",
        rows=rows,
        f=request.args,
        types=[r["type"] for r in types],
        buckets=[r["bucket"] for r in buckets],
    )

# ---------------------------------------------------------------- identifiers
# Anonymous visitors share one Runtime instance. To avoid one visitor's custom
# learning or activation changing detection for everyone, this public mode exposes
# built-in identifiers only and disables global mutation/learning endpoints.
@bp.route("/identifiers")
def identifiers():
    rt = M()["runtime"]
    rt.registry.refresh_if_changed()
    specs = [
        spec.public_dict()
        for spec in rt.registry.all_specs().values()
        if spec.public_dict().get("builtin")
    ]
    return render_template(
        "identifiers.html",
        builtin=specs,
        custom=[],
        learn=[],
        status=rt.model_status(),
        busy=False,
    )


@bp.route("/identifiers/new", methods=["GET", "POST"])
def identifier_new():
    abort(404)


@bp.route("/identifiers/preview-regex", methods=["POST"])
def preview_regex():
    # Stateless utility: it neither stores examples nor changes the shared runtime.
    ex = [
        x for x in (request.get_json(silent=True) or {}).get("examples", [])
        if str(x).strip()
    ]
    try:
        return jsonify(regex=infer_regex_from_examples(ex))
    except Exception as e:
        return jsonify(error=str(e)), 400


@bp.route("/identifiers/learn/<learn_id>")
def learn_status(learn_id):
    abort(404)


@bp.route("/api/learn/<learn_id>")
def api_learn(learn_id):
    abort(404)


@bp.route("/identifiers/<key>/toggle", methods=["POST"])
def identifier_toggle(key):
    abort(404)


@bp.route("/identifiers/<key>/delete", methods=["POST"])
def identifier_delete(key):
    abort(404)


# ---------------------------------------------------------------------- model
@bp.route("/model")
def model():
    rt = M()["runtime"]
    forgetting = None
    p = os.path.join(os.path.dirname(__file__), "..", "docs", "cil_results.md")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as fh:
            forgetting = fh.read()
    return render_template("model.html", status=rt.model_status(), cil=forgetting)


@bp.route("/model/activate", methods=["POST"])
def model_activate():
    # Model activation is global to the process; do not expose it to anonymous users.
    abort(404)


# ------------------------------------------------------------------ REST API
@bp.route("/api/v1/scan", methods=["POST"])
def api_scan():
    """Scan raw text:  curl -X POST -d '{"text": "...", "mode": "high_precision"}' -H 'Content-Type: application/json'"""
    d = request.get_json(silent=True) or {}
    text = d.get("text")
    if not isinstance(text, str):
        return jsonify(error="JSON body must contain a 'text' string"), 400
    # Anonymous mode exposes built-in detectors only. Custom identifiers are
    # disabled because the application currently has one shared Runtime.
    runtime = M()["runtime"]
    builtin_types = {
        spec.public_dict()["key"]
        for spec in runtime.registry.all_specs().values()
        if spec.public_dict().get("builtin")
    }
    requested_types = d.get("types")
    if requested_types is None:
        enabled_types = sorted(builtin_types)
    elif isinstance(requested_types, list):
        enabled_types = [key for key in requested_types if key in builtin_types]
    else:
        return jsonify(error="'types' must be a list of built-in identifier keys"), 400

    det = MaciePlusPlusDetector(
        mode=d.get("mode", "high_precision"),
        enabled_types=enabled_types,
    )
    fs = det.scan(text)
    out = {"count": len(fs), "findings": [f.to_dict() for f in fs]}
    if d.get("redact"):
        out["redacted_text"] = redact_text(text, fs)
    return jsonify(out)


@bp.route("/api/v1/identifiers")
def api_identifiers():
    rt = M()["runtime"]
    return jsonify([
        spec.public_dict()
        for spec in rt.registry.all_specs().values()
        if spec.public_dict().get("builtin")
    ])
