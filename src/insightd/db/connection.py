from __future__ import annotations

from pathlib import Path

import asyncpg

from insightd.config import settings
from insightd.observability.tracing import get_logger

log = get_logger("db")

_MIGRATIONS_DIR = Path(__file__).parent / "migrations"

_pool: asyncpg.Pool | None = None
_migrations_applied = False


async def get_pool() -> asyncpg.Pool:
    global _pool
    if _pool is None:
        _pool = await asyncpg.create_pool(
            dsn=settings.database_url,
            min_size=2,
            max_size=10,
            command_timeout=30,
        )
        await apply_migrations(_pool)
    return _pool


async def apply_migrations(pool: asyncpg.Pool) -> None:
    """Run every .sql file under db/migrations in lexical order.

    Files are CREATE ... IF NOT EXISTS, so reapplying is a no-op. We track
    applied migrations in a tiny `schema_migrations` table for observability.
    """
    global _migrations_applied
    if _migrations_applied:
        return

    async with pool.acquire() as conn:
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                filename TEXT PRIMARY KEY,
                applied_at TIMESTAMPTZ DEFAULT NOW()
            )
            """
        )
        files = sorted(_MIGRATIONS_DIR.glob("*.sql"))
        for path in files:
            already = await conn.fetchval(
                "SELECT 1 FROM schema_migrations WHERE filename = $1", path.name
            )
            if already:
                continue
            sql = path.read_text()
            log.info("applying_migration", filename=path.name)
            async with conn.transaction():
                await conn.execute(sql)
                await conn.execute(
                    "INSERT INTO schema_migrations (filename) VALUES ($1)",
                    path.name,
                )

    _migrations_applied = True
    log.info("migrations_complete", count=len(files))


async def close_pool() -> None:
    global _pool, _migrations_applied
    if _pool is not None:
        await _pool.close()
        _pool = None
        _migrations_applied = False
