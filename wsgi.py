"""WSGI entry point:  gunicorn -c deploy/gunicorn.conf.py wsgi:app"""
from webapp import create_app

app = create_app()
