from unittest.mock import patch

import httpx
import pytest

from insightd.tools.fetch import UnsupportedContentError, fetch_url


@pytest.mark.asyncio
async def test_fetch_skips_pdf_by_extension():
    """URL extension check should fail fast without making any HTTP call."""
    with pytest.raises(UnsupportedContentError, match="non-HTML extension"):
        await fetch_url("https://arxiv.org/pdf/2207.13914v3.pdf")


@pytest.mark.asyncio
async def test_fetch_skips_non_html_content_type():
    """Server says application/pdf — bail before trying to parse as HTML."""

    class _MockClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return None

        async def get(self, url):
            request = httpx.Request("GET", url)
            return httpx.Response(
                200,
                headers={"content-type": "application/pdf"},
                content=b"\x00\x01\x02PDF binary bytes",
                request=request,
            )

    with (
        patch("insightd.tools.fetch.httpx.AsyncClient", return_value=_MockClient()),
        pytest.raises(UnsupportedContentError, match="non-HTML content-type"),
    ):
        await fetch_url("https://example.com/report.html")  # extension lies


@pytest.mark.asyncio
async def test_fetch_strips_control_bytes():
    """Null/control bytes in the response shouldn't blow up readability."""
    html = "<html><body><h1>Title</h1>" + "\x00\x01\x02" * 50 + (
        "<p>Real content here, long enough to register.</p>" * 5
    ) + "</body></html>"

    class _MockClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return None

        async def get(self, url):
            request = httpx.Request("GET", url)
            return httpx.Response(
                200,
                headers={"content-type": "text/html; charset=utf-8"},
                text=html,
                request=request,
            )

    with patch("insightd.tools.fetch.httpx.AsyncClient", return_value=_MockClient()):
        result = await fetch_url("https://example.com/article")

    assert result.word_count > 0
    assert "Real content here" in result.text
