"""Macie++ web console (Flask app factory)."""
import datetime as dt
import hmac
import os
import secrets

from flask import Flask, abort, g, jsonify, request, session

from macie_plus_plus.runtime import Runtime
from .config import Config
from .db import Database
from .jobs import JobManager, LearnManager
from .storage import make_backend


def _filesize(n):
    n = float(n or 0)
    for u in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or u == "TB":
            return f"{int(n)} {u}" if u == "B" else f"{n:.1f} {u}"
        n /= 1024


def _dt(v):
    if not v:
        return "-"
    if isinstance(v, str):
        return v.replace("T", " ")[:19]
    if isinstance(v, dt.datetime):
        return v.strftime("%Y-%m-%d %H:%M")
    return str(v)


def _secret_key(cfg):
    if cfg.SECRET_KEY:
        return cfg.SECRET_KEY
    path = os.path.join(cfg.DATA_DIR, ".secret_key")
    if os.path.exists(path):
        return open(path).read().strip()
    k = secrets.token_hex(32)
    with open(path, "w") as fh:
        fh.write(k)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return k


def create_app(config: Config | None = None, storage=None) -> Flask:
    cfg = config or Config()
    os.makedirs(cfg.DATA_DIR, exist_ok=True)
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = cfg.MAX_UPLOAD_MB * 1024 * 1024
    app.config["SECRET_KEY"] = _secret_key(cfg)
    app.config["TESTING"] = bool(getattr(cfg, "TESTING", False))
    # Anonymous visitor session configuration
    app.config["SESSION_COOKIE_HTTPONLY"] = True
    app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
    app.config["SESSION_COOKIE_SECURE"] = not app.config["TESTING"]
    app.config["PERMANENT_SESSION_LIFETIME"] = dt.timedelta(days=7)
    app.jinja_env.filters["filesize"] = _filesize
    app.jinja_env.filters["dt"] = _dt

    runtime = Runtime(cfg.DATA_DIR)
    db = Database(os.path.join(cfg.DATA_DIR, "macie_pp.db"))
    backend = storage or make_backend(cfg)

    if cfg.STORAGE_BACKEND == "local":
        from .storage import VisitorStorage

        visitor_storage = VisitorStorage(
            os.path.join(cfg.DATA_DIR, "s3")
        )
    else:
        visitor_storage = None
    app.extensions["macie"] = {
        "cfg": cfg,
        "runtime": runtime,
        "db": db,
        "storage": backend,
        "visitor_storage": visitor_storage,
        "jobs": JobManager(
            db,
            backend,
            runtime,
            os.path.join(cfg.DATA_DIR, "reports"),
            cfg.SCAN_WORKERS,
            visitor_storage=visitor_storage,
        ),
        "learn": LearnManager(db, runtime),
    }
    if cfg.MODEL_S3_URI and cfg.STORAGE_BACKEND == "s3":
        _pull_model_from_s3(app, cfg)

    @app.before_request
    def _auth_and_csrf():
        if request.endpoint in ("healthz", "static"):
            return
        if cfg.APP_USERNAME and cfg.APP_PASSWORD:
            a = request.authorization
            ok = a and hmac.compare_digest(a.username or "", cfg.APP_USERNAME) and \
                hmac.compare_digest(a.password or "", cfg.APP_PASSWORD)
            if not ok:
                return ("Authentication required", 401, {"WWW-Authenticate": 'Basic realm="Macie++"'})
        if "csrf" not in session:
            session["csrf"] = secrets.token_hex(16)

        # Assign a unique identity to each anonymous browser session
        if "visitor_id" not in session:
            session["visitor_id"] = secrets.token_urlsafe(32)

        session.permanent = True
        g.visitor_id = session["visitor_id"]
        if request.method in ("POST", "PUT", "DELETE") and not request.path.startswith("/api/v1/"):
            tok = request.form.get("csrf_token") or request.headers.get("X-CSRF-Token") or ""
            if not hmac.compare_digest(tok, session.get("csrf", "")):
                abort(400, "Invalid or missing CSRF token")

    @app.context_processor
    def _ctx():
        return {"csrf_token": session.get("csrf", ""), "backend": backend,
                "model": runtime.service.version, "app_version": "0.3.2"}

    @app.after_request
    def _headers(r):
        r.headers.setdefault("X-Content-Type-Options", "nosniff")
        r.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        return r

    @app.route("/healthz")
    def healthz():
        return jsonify(status="ok", model=runtime.service.version, model_available=runtime.service.is_available,
                       storage=backend.name)

    @app.errorhandler(400)
    @app.errorhandler(404)
    @app.errorhandler(413)
    @app.errorhandler(500)
    def _err(e):
        from flask import render_template
        code = getattr(e, "code", 500)
        msg = getattr(e, "description", str(e))
        if request.path.startswith("/api/"):
            return jsonify(error=msg), code
        return render_template("error.html", code=code, message=msg), code

    from .views import bp
    app.register_blueprint(bp)
    return app


def _pull_model_from_s3(app, cfg):
    """Optional: mirror the model store from S3 at start-up (stateless EC2 / autoscaling)."""
    try:
        import boto3
        m = app.extensions["macie"]
        bucket, _, prefix = cfg.MODEL_S3_URI[5:].partition("/")
        n = m["runtime"].store.pull_from_s3(boto3.client("s3", region_name=cfg.AWS_REGION), bucket, prefix)
        if n:
            m["runtime"].service.reload()
            m["runtime"].sync_registry_with_model()
    except Exception as e:                      # best-effort; the shipped model is the fallback
        app.logger.warning("model pull from S3 failed: %s", e)
