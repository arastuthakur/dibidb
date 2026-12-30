"""Compatibility entry point for uvicorn api.main:app."""

from dibidb.server import app, create_app

__all__ = ["app", "create_app"]
