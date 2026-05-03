from __future__ import annotations

import httpx
from pydantic import BaseModel, Field
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from insightd.config import settings
from insightd.observability.tracing import get_logger

log = get_logger("tools.search")

EXA_URL = "https://api.exa.ai/search"


class SearchResult(BaseModel):
    url: str
    title: str
    snippet: str = ""
    score: float = Field(default=0.5, ge=0.0, le=1.0)


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    retry=retry_if_exception_type((httpx.HTTPError, httpx.TimeoutException)),
    reraise=True,
)
async def web_search(query: str, num_results: int = 10) -> list[SearchResult]:
    """Search the web using Exa. Returns normalized SearchResult records."""
    if not settings.exa_api_key:
        log.warning("exa_api_key_missing")
        return []

    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.post(
            EXA_URL,
            headers={"x-api-key": settings.exa_api_key, "Content-Type": "application/json"},
            json={
                "query": query,
                "numResults": num_results,
                "type": "auto",
                "contents": {"text": False, "highlights": True},
            },
        )
        response.raise_for_status()
        data = response.json()

    results: list[SearchResult] = []
    for item in data.get("results", []):
        snippet = ""
        highlights = item.get("highlights") or []
        if highlights:
            snippet = " ".join(highlights[:2])[:500]
        elif item.get("text"):
            snippet = item["text"][:500]

        results.append(
            SearchResult(
                url=item.get("url", ""),
                title=item.get("title") or item.get("url", ""),
                snippet=snippet,
                score=float(item.get("score") or 0.5),
            )
        )

    log.info("web_search", query=query, num_results=len(results))
    return results
