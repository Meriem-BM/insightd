from __future__ import annotations

import re
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel
from readability import Document
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from insightd.observability.tracing import get_logger

log = get_logger("tools.fetch")

USER_AGENT = "InsightdBot/0.1 (+https://github.com/Meriem-BM/insightd)"

# Extensions that are not HTML and would crash readability.
_NON_HTML_EXT = (".pdf", ".doc", ".docx", ".ppt", ".pptx", ".xls", ".xlsx", ".zip", ".tar", ".gz")
_HTML_CONTENT_TYPES = ("text/html", "application/xhtml")
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


class UnsupportedContentError(Exception):
    """Raised when a URL points at non-HTML content readability can't parse."""


class FetchedContent(BaseModel):
    url: str
    title: str
    text: str
    word_count: int


def _strip_html(html: str) -> str:
    text = _TAG_RE.sub(" ", html)
    text = _WS_RE.sub(" ", text)
    return text.strip()


def _is_html_url(url: str) -> bool:
    path = urlparse(url).path.lower()
    return not path.endswith(_NON_HTML_EXT)


@retry(
    stop=stop_after_attempt(2),
    wait=wait_exponential(multiplier=1, min=1, max=4),
    retry=retry_if_exception_type((httpx.TimeoutException, httpx.ConnectError)),
    reraise=True,
)
async def fetch_url(url: str, max_chars: int = 20000) -> FetchedContent:
    """Fetch a URL and extract main content via readability.

    Skips non-HTML content (PDFs, office docs, archives) by raising
    UnsupportedContentError so the caller can drop the source cleanly.
    """
    if not _is_html_url(url):
        raise UnsupportedContentError(f"non-HTML extension: {url}")

    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise UnsupportedContentError(f"disallowed scheme: {parsed.scheme}")

    async with httpx.AsyncClient(
        timeout=15.0,
        follow_redirects=True,
        max_redirects=5,
        headers={"User-Agent": USER_AGENT},
    ) as client:
        response = await client.get(url)
        # If we ended up on a non-http(s) URL via redirect chain, bail.
        final_scheme = response.url.scheme
        if final_scheme not in ("http", "https"):
            raise UnsupportedContentError(f"redirected to disallowed scheme: {final_scheme}")
        response.raise_for_status()

    content_type = response.headers.get("content-type", "").lower()
    if content_type and not any(t in content_type for t in _HTML_CONTENT_TYPES):
        raise UnsupportedContentError(f"non-HTML content-type: {content_type}")

    # Strip control bytes that lxml refuses to parse (binary slipping through, BOMs, etc.)
    raw_text = _CTRL_RE.sub(" ", response.text)

    try:
        doc = Document(raw_text)
        summary = doc.summary()
        title = doc.short_title() or url
    except Exception as e:
        raise UnsupportedContentError(f"readability failed: {e}") from e

    text = _strip_html(summary)[:max_chars]

    return FetchedContent(
        url=url,
        title=title,
        text=text,
        word_count=len(text.split()),
    )
