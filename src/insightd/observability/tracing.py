from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from time import perf_counter
from typing import Any

import structlog

from insightd.config import settings

_langfuse = None
_configured = False


def _configure() -> None:
    global _configured
    if _configured:
        return
    logging.basicConfig(level=getattr(logging, settings.log_level.upper(), logging.INFO))
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.dict_tracebacks,
            structlog.processors.JSONRenderer(),
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )
    _configured = True


def get_logger(name: str = "insightd") -> structlog.stdlib.BoundLogger:
    _configure()
    return structlog.get_logger(name)


def get_langfuse():
    """Return a Langfuse client if credentials are set, else None."""
    global _langfuse
    if _langfuse is not None:
        return _langfuse
    if not (settings.langfuse_public_key and settings.langfuse_secret_key):
        return None
    try:
        from langfuse import Langfuse

        _langfuse = Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            host=settings.langfuse_host,
        )
        return _langfuse
    except Exception as e:
        get_logger().warning("langfuse_init_failed", error=str(e))
        return None


@asynccontextmanager
async def observe_step(name: str, **metadata: Any):
    """Lightweight step observer: logs start/end with timing, no hard Langfuse dep."""
    log = get_logger().bind(step=name, **metadata)
    start = perf_counter()
    log.info("step_start")
    try:
        yield log
    except Exception as e:
        log.error("step_error", error=str(e), error_type=type(e).__name__)
        raise
    finally:
        elapsed_ms = int((perf_counter() - start) * 1000)
        log.info("step_end", latency_ms=elapsed_ms)
