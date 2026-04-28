"""Entry point for `uvicorn insightd.main:app`."""

from insightd.api.routes import app

__all__ = ["app"]
