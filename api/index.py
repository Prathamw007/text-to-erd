"""Vercel ASGI entrypoint re-exporting the FastAPI app from src.api.main."""

from src.api.main import app

__all__ = ["app"]
