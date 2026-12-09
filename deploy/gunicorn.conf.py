"""One worker process: learned-model state and background jobs live in-process.
Scale with threads (numpy releases the GIL); for more capacity use a bigger instance."""
import os
bind = os.environ.get("BIND", "127.0.0.1:8000")
workers = 1
threads = int(os.environ.get("GUNICORN_THREADS", "8"))
timeout = 300                      # large uploads
graceful_timeout = 30
accesslog = "-"
