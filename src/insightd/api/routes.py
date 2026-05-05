from __future__ import annotations

import json
from contextlib import asynccontextmanager, suppress
from uuid import UUID, uuid4

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse

from insightd.api.streaming import run_research_stream
from insightd.config import settings
from insightd.db.connection import close_pool, get_pool
from insightd.observability.tracing import get_logger
from insightd.schemas.research import ResearchRequest

log = get_logger("api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("startup", model=settings.gemini_model)
    try:
        await get_pool()
    except Exception as e:
        log.warning("db_pool_init_failed", error=str(e))
    yield
    await close_pool()
    log.info("shutdown")


app = FastAPI(
    title="Insightd",
    version="0.1.0",
    description="Multi-step research agent with planning, citations, evals, and observability.",
    lifespan=lifespan,
)

# NOTE: this prototype assumes a trusted environment. The /research,
# /research/{id}, and /sessions/{user_id} endpoints have no authentication or
# per-user rate limiting; user_id is taken at face value from the request body.
# Before exposing publicly: add bearer-token auth, derive user_id from the
# token, and add per-user request quotas.


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "model": settings.gemini_model}


@app.post("/research")
async def start_research(request: ResearchRequest) -> StreamingResponse:
    """Kick off research. Streams SSE progress events; final event has the full report."""
    session_id = uuid4()
    log.info("research_start", session_id=str(session_id), user_id=request.user_id)

    try:
        pool = await get_pool()
        await pool.execute(
            """
            INSERT INTO research_sessions (id, user_id, query, status)
            VALUES ($1, $2, $3, 'running')
            """,
            session_id,
            request.user_id,
            request.query,
        )
    except Exception as e:
        log.warning("session_persist_failed", error=str(e))

    async def event_gen():
        final_report = None
        try:
            async for chunk in run_research_stream(request, session_id):
                yield chunk
                if chunk.startswith("event: complete\n"):
                    data_line = next(
                        (line for line in chunk.split("\n") if line.startswith("data: ")),
                        None,
                    )
                    if data_line:
                        with suppress(json.JSONDecodeError):
                            final_report = json.loads(data_line[len("data: "):]).get("report")
        finally:
            try:
                pool = await get_pool()
                await pool.execute(
                    """
                    UPDATE research_sessions
                    SET status = $2, report = $3, completed_at = NOW()
                    WHERE id = $1
                    """,
                    session_id,
                    "completed" if final_report else "failed",
                    json.dumps(final_report) if final_report else None,
                )
            except Exception as e:
                log.warning("session_update_failed", error=str(e))

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "X-Session-Id": str(session_id),
        },
    )


async def _get_pool_or_503():
    """Acquire the DB pool or raise a clean 503. Persistence is optional for SSE
    runs, but query endpoints can't do anything without the database."""
    try:
        return await get_pool()
    except (ConnectionRefusedError, OSError) as e:
        log.warning("db_unavailable", error=str(e))
        raise HTTPException(
            status_code=503,
            detail="Database unavailable. Run `docker compose up -d postgres`.",
        ) from e


@app.get("/research/{session_id}")
async def get_research(session_id: UUID) -> dict:
    pool = await _get_pool_or_503()
    row = await pool.fetchrow(
        "SELECT id, user_id, query, status, report, created_at, completed_at "
        "FROM research_sessions WHERE id = $1",
        session_id,
    )
    if row is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return {
        "session_id": str(row["id"]),
        "user_id": row["user_id"],
        "query": row["query"],
        "status": row["status"],
        "report": json.loads(row["report"]) if row["report"] else None,
        "created_at": row["created_at"].isoformat() if row["created_at"] else None,
        "completed_at": row["completed_at"].isoformat() if row["completed_at"] else None,
    }


@app.get("/sessions/{user_id}")
async def list_sessions(user_id: str, limit: int = 50) -> dict:
    pool = await _get_pool_or_503()
    rows = await pool.fetch(
        "SELECT id, query, status, created_at, completed_at "
        "FROM research_sessions WHERE user_id = $1 "
        "ORDER BY created_at DESC LIMIT $2",
        user_id,
        min(limit, 200),
    )
    return {
        "user_id": user_id,
        "sessions": [
            {
                "session_id": str(r["id"]),
                "query": r["query"],
                "status": r["status"],
                "created_at": r["created_at"].isoformat() if r["created_at"] else None,
                "completed_at": r["completed_at"].isoformat() if r["completed_at"] else None,
            }
            for r in rows
        ],
    }
