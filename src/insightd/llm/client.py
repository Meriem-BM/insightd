from __future__ import annotations

from time import perf_counter
from typing import Any, TypeVar

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from pydantic import BaseModel
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from insightd.config import settings
from insightd.observability.tracing import get_langfuse, get_logger

T = TypeVar("T", bound=BaseModel)

log = get_logger("llm")


def _is_retryable(exc: BaseException) -> bool:
    """Retry server errors and 429 rate limits. Don't retry 4xx (other than 429)."""
    if isinstance(exc, genai_errors.ServerError):
        return True
    if isinstance(exc, genai_errors.ClientError):
        return getattr(exc, "code", None) == 429
    return False


class LLMUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: int = 0


class LLMClient:
    """Async wrapper around Gemini with retries, structured outputs, cost tracking.

    Defaults to gemini-2.5-flash on the free tier. Override via GEMINI_MODEL.
    """

    def __init__(self, model: str | None = None) -> None:
        self.model = model or settings.gemini_model
        self.client = genai.Client(api_key=settings.gemini_api_key)
        self._langfuse = get_langfuse()

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception(_is_retryable),
        reraise=True,
    )
    async def complete(
        self,
        system: str,
        messages: list[dict[str, Any]],
        max_tokens: int = 16000,
        tools: list[dict[str, Any]] | None = None,
    ) -> tuple[Any, LLMUsage]:
        """Plain completion. Returns the raw response and usage stats."""
        contents = self._messages_to_contents(messages)
        config = genai_types.GenerateContentConfig(
            system_instruction=system,
            max_output_tokens=max_tokens,
        )

        start = perf_counter()
        response = await self.client.aio.models.generate_content(
            model=self.model,
            contents=contents,
            config=config,
        )
        latency_ms = int((perf_counter() - start) * 1000)

        usage = self._build_usage(response.usage_metadata, latency_ms)
        log.info(
            "llm_call",
            model=self.model,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_read=usage.cache_read_input_tokens,
            cost_usd=usage.cost_usd,
            latency_ms=latency_ms,
        )
        return response, usage

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception(_is_retryable),
        reraise=True,
    )
    async def parse(
        self,
        system: str,
        messages: list[dict[str, Any]],
        response_model: type[T],
        max_tokens: int = 16000,
    ) -> tuple[T, LLMUsage]:
        """Structured-output completion using Gemini's response_schema with Pydantic."""
        contents = self._messages_to_contents(messages)
        config = genai_types.GenerateContentConfig(
            system_instruction=system,
            max_output_tokens=max_tokens,
            response_mime_type="application/json",
            response_schema=response_model,
        )

        start = perf_counter()
        response = await self.client.aio.models.generate_content(
            model=self.model,
            contents=contents,
            config=config,
        )
        latency_ms = int((perf_counter() - start) * 1000)

        parsed = response.parsed
        if parsed is None:
            raise RuntimeError(
                f"Structured parse failed for schema {response_model.__name__}. "
                f"Raw text: {(response.text or '')[:500]}"
            )

        usage = self._build_usage(response.usage_metadata, latency_ms)
        log.info(
            "llm_parse",
            model=self.model,
            schema=response_model.__name__,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cost_usd=usage.cost_usd,
            latency_ms=latency_ms,
        )
        return parsed, usage

    async def stream_text(
        self,
        system: str,
        messages: list[dict[str, Any]],
        max_tokens: int = 16000,
    ):
        """Stream text deltas. Yields strings."""
        contents = self._messages_to_contents(messages)
        config = genai_types.GenerateContentConfig(
            system_instruction=system,
            max_output_tokens=max_tokens,
        )
        async for chunk in await self.client.aio.models.generate_content_stream(
            model=self.model,
            contents=contents,
            config=config,
        ):
            if chunk.text:
                yield chunk.text

    def _messages_to_contents(self, messages: list[dict[str, Any]]) -> Any:
        """Convert OpenAI/Anthropic-style messages to Gemini contents.

        Single user message is the common case; pass it through as a string.
        Multi-turn maps role 'assistant' to Gemini's 'model'.
        """
        if len(messages) == 1 and messages[0].get("role") == "user":
            content = messages[0].get("content", "")
            return content if isinstance(content, str) else str(content)

        out: list[Any] = []
        for m in messages:
            role = "model" if m["role"] == "assistant" else m["role"]
            text = m["content"] if isinstance(m["content"], str) else str(m["content"])
            out.append(
                genai_types.Content(role=role, parts=[genai_types.Part(text=text)])
            )
        return out

    def _build_usage(self, raw_usage: Any, latency_ms: int) -> LLMUsage:
        # Gemini fields: prompt_token_count, candidates_token_count, cached_content_token_count
        in_tok = getattr(raw_usage, "prompt_token_count", 0) or 0
        out_tok = getattr(raw_usage, "candidates_token_count", 0) or 0
        cache_read = getattr(raw_usage, "cached_content_token_count", 0) or 0
        return LLMUsage(
            input_tokens=in_tok,
            output_tokens=out_tok,
            cache_read_input_tokens=cache_read,
            cache_creation_input_tokens=0,
            cost_usd=self._calculate_cost(in_tok, out_tok, cache_read),
            latency_ms=latency_ms,
        )

    def _calculate_cost(
        self, input_tokens: int, output_tokens: int, cache_read: int = 0
    ) -> float:
        """Cost in USD. Defaults to 0 on free tier; set env vars for paid pricing."""
        in_rate = settings.input_token_cost_per_million / 1_000_000
        out_rate = settings.output_token_cost_per_million / 1_000_000
        # Cached input on Gemini bills at ~25% of normal input.
        billable_input = max(input_tokens - cache_read, 0)
        cost = (
            billable_input * in_rate
            + cache_read * in_rate * 0.25
            + output_tokens * out_rate
        )
        return round(cost, 6)


_singleton: LLMClient | None = None


def get_llm() -> LLMClient:
    global _singleton
    if _singleton is None:
        _singleton = LLMClient()
    return _singleton
