#!/usr/bin/env python3
"""Local development server:  python run_webapp.py  ->  http://127.0.0.1:5000
(Production: gunicorn -c deploy/gunicorn.conf.py wsgi:app - see DEPLOY_EC2.md)"""
import os
from webapp import create_app

app = create_app()
if __name__ == "__main__":
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "5000")), debug=False, threaded=True)
