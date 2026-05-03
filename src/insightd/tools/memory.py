from __future__ import annotations

from typing import Any
from uuid import UUID

import asyncpg

from insightd.config import settings
from insightd.observability.tracing import get_logger

log = get_logger("tools.memory")


class Memory:
    """pgvector-backed semantic memory of research findings.

    Embeddings via Voyage AI. When the Voyage key is missing, embedding-based
    operations become no-ops so callers degrade gracefully instead of breaking.
    """

    def __init__(self, db_pool: asyncpg.Pool, embedding_dim: int = 1024) -> None:
        self.db = db_pool
        self.embedding_dim = embedding_dim
        self._voyage: Any = None

    def _get_voyage(self) -> Any:
        if self._voyage is not None:
            return self._voyage
        if not settings.voyage_api_key:
            return None
        try:
            import voyageai

            self._voyage = voyageai.AsyncClient(api_key=settings.voyage_api_key)
            return self._voyage
        except Exception as e:
            log.warning("voyage_init_failed", error=str(e))
            return None

    @property
    def has_embeddings(self) -> bool:
        return self._get_voyage() is not None

    async def store_finding(
        self,
        session_id: UUID,
        content: str,
        source_url: str | None = None,
    ) -> UUID | None:
        """Store one finding. Returns None silently if Voyage isn't configured."""
        embedding = await self._embed(content)
        if embedding is None:
            return None
        finding_id = await self.db.fetchval(
            """
            INSERT INTO research_findings (session_id, content, source_url, embedding)
            VALUES ($1, $2, $3, $4)
            RETURNING id
            """,
            session_id,
            content,
            source_url,
            self._format_vector(embedding),
        )
        return finding_id

    async def bulk_store_findings(
        self,
        session_id: UUID,
        items: list[tuple[str, str | None]],
    ) -> int:
        """Store many findings in one round-trip. Returns count actually stored."""
        if not items or not self.has_embeddings:
            return 0
        client = self._get_voyage()
        result = await client.embed(
            texts=[content for content, _ in items],
            model=settings.voyage_model,
            input_type="document",
        )
        rows = [
            (session_id, content, url, self._format_vector(emb))
            for (content, url), emb in zip(items, result.embeddings, strict=True)
        ]
        await self.db.executemany(
            """
            INSERT INTO research_findings (session_id, content, source_url, embedding)
            VALUES ($1, $2, $3, $4)
            """,
            rows,
        )
        return len(rows)

    async def search_findings(
        self,
        session_id: UUID,
        query: str,
        limit: int = 5,
    ) -> list[dict]:
        """Search findings within a single session."""
        embedding = await self._embed(query)
        if embedding is None:
            return []
        rows = await self.db.fetch(
            """
            SELECT id, content, source_url,
                   1 - (embedding <=> $1) AS similarity,
                   created_at
            FROM research_findings
            WHERE session_id = $2
            ORDER BY embedding <=> $1
            LIMIT $3
            """,
            self._format_vector(embedding),
            session_id,
            limit,
        )
        return [dict(r) for r in rows]

    async def search_user_findings(
        self,
        user_id: str,
        query: str,
        limit: int = 5,
        exclude_session_id: UUID | None = None,
        min_similarity: float = 0.6,
    ) -> list[dict]:
        """Search findings across all of a user's prior sessions.

        This is the recall side of RAG: find what we already know about the
        topic, regardless of which session produced it.
        """
        embedding = await self._embed(query)
        if embedding is None:
            return []
        rows = await self.db.fetch(
            """
            SELECT f.id, f.content, f.source_url, f.session_id,
                   1 - (f.embedding <=> $1) AS similarity,
                   f.created_at
            FROM research_findings f
            JOIN research_sessions s ON s.id = f.session_id
            WHERE s.user_id = $2
              AND ($3::uuid IS NULL OR f.session_id != $3)
              AND f.embedding IS NOT NULL
              AND 1 - (f.embedding <=> $1) >= $4
            ORDER BY f.embedding <=> $1
            LIMIT $5
            """,
            self._format_vector(embedding),
            user_id,
            exclude_session_id,
            min_similarity,
            limit,
        )
        return [dict(r) for r in rows]

    async def _embed(self, text: str) -> list[float] | None:
        client = self._get_voyage()
        if client is None:
            return None
        result = await client.embed(
            texts=[text],
            model=settings.voyage_model,
            input_type="document",
        )
        return result.embeddings[0]

    def _format_vector(self, vec: list[float]) -> str:
        return "[" + ",".join(f"{v:.7f}" for v in vec) + "]"


_memory_singleton: Memory | None = None


async def get_memory() -> Memory | None:
    """Best-effort Memory factory. Returns None if the DB pool can't be acquired."""
    global _memory_singleton
    if _memory_singleton is not None:
        return _memory_singleton
    try:
        from insightd.db.connection import get_pool

        pool = await get_pool()
        _memory_singleton = Memory(pool)
        return _memory_singleton
    except Exception as e:
        log.warning("memory_unavailable", error=str(e))
        return None
