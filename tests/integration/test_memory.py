"""Integration tests for pgvector-backed Memory.

Skipped unless DATABASE_URL points at a reachable Postgres with pgvector.
Run via: docker-compose up -d postgres && pytest tests/integration/test_memory.py
"""

from __future__ import annotations

import os
from uuid import uuid4

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_INTEGRATION_DB") != "1",
    reason="Set RUN_INTEGRATION_DB=1 with a live Postgres+pgvector to run",
)


@pytest.fixture
async def db_pool():
    import asyncpg

    from insightd.config import settings

    pool = await asyncpg.create_pool(dsn=settings.database_url, min_size=1, max_size=2)
    yield pool
    await pool.close()


@pytest.fixture
async def session_id(db_pool):
    sid = uuid4()
    await db_pool.execute(
        "INSERT INTO research_sessions (id, user_id, query, status) VALUES ($1, $2, $3, $4)",
        sid,
        "test_user",
        "test query",
        "running",
    )
    yield sid
    await db_pool.execute("DELETE FROM research_sessions WHERE id = $1", sid)


@pytest.mark.asyncio
async def test_memory_store_and_search(db_pool, session_id):
    from insightd.tools.memory import Memory

    memory = Memory(db_pool)
    finding_id = await memory.store_finding(
        session_id=session_id,
        content="Terra UST lost its peg on May 9, 2022 due to oracle imbalance.",
        source_url="https://example.com/ust-postmortem",
    )
    assert finding_id is not None

    results = await memory.search_findings(
        session_id=session_id,
        query="When did UST depeg?",
        limit=1,
    )
    assert len(results) == 1
    assert "UST" in results[0]["content"]
