from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from google.genai import errors as genai_errors

from insightd.llm.client import LLMClient


def _client_error(code: int) -> genai_errors.ClientError:
    """Build a ClientError without going through the real HTTP stack."""
    err = genai_errors.ClientError.__new__(genai_errors.ClientError)
    err.code = code
    err.status = "RESOURCE_EXHAUSTED" if code == 429 else "INVALID_ARGUMENT"
    err.message = f"http {code}"
    err.details = {}
    err.response_json = {}
    err.response = None
    return err


def _server_error() -> genai_errors.ServerError:
    err = genai_errors.ServerError.__new__(genai_errors.ServerError)
    err.code = 503
    err.status = "UNAVAILABLE"
    err.message = "service unavailable"
    err.details = {}
    err.response_json = {}
    err.response = None
    return err


def _fake_response(input_tokens: int, output_tokens: int, cache_read: int = 0):
    return SimpleNamespace(
        text="ok",
        parsed=None,
        usage_metadata=SimpleNamespace(
            prompt_token_count=input_tokens,
            candidates_token_count=output_tokens,
            cached_content_token_count=cache_read,
            total_token_count=input_tokens + output_tokens,
        ),
    )


@pytest.fixture
def paid_rates(monkeypatch):
    """Pin token rates so tests are hermetic regardless of the dev's .env."""
    from insightd import config as cfg

    monkeypatch.setattr(cfg.settings, "input_token_cost_per_million", 0.30)
    monkeypatch.setattr(cfg.settings, "output_token_cost_per_million", 2.50)


@pytest.fixture
def free_rates(monkeypatch):
    from insightd import config as cfg

    monkeypatch.setattr(cfg.settings, "input_token_cost_per_million", 0.0)
    monkeypatch.setattr(cfg.settings, "output_token_cost_per_million", 0.0)


def test_cost_calculation_zero_on_free_tier(free_rates):
    client = LLMClient()
    cost = client._calculate_cost(input_tokens=1000, output_tokens=500)
    assert cost == 0.0


def test_cost_calculation_with_paid_rates(paid_rates):
    client = LLMClient()
    cost = client._calculate_cost(input_tokens=1000, output_tokens=500)
    # 1000 * 0.30/1M + 500 * 2.50/1M = 0.0003 + 0.00125 = 0.00155
    assert cost == pytest.approx(0.00155, rel=1e-4)


def test_cost_calculation_with_cache(paid_rates):
    client = LLMClient()
    # 1000 input total, 800 of them cached, 200 output
    cost = client._calculate_cost(input_tokens=1000, output_tokens=200, cache_read=800)
    # billable_input 200 * 0.30/1M + cached 800 * 0.30/1M * 0.25 + output 200 * 2.50/1M
    # = 0.00006 + 0.00006 + 0.0005 = 0.00062
    assert cost == pytest.approx(0.00062, rel=1e-4)


def test_messages_to_contents_single_user_message():
    client = LLMClient()
    out = client._messages_to_contents([{"role": "user", "content": "hello"}])
    assert out == "hello"


def test_messages_to_contents_multi_turn():
    client = LLMClient()
    out = client._messages_to_contents([
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": "what's up"},
    ])
    assert isinstance(out, list)
    assert len(out) == 3
    assert out[0].role == "user"
    assert out[1].role == "model"  # assistant remapped to model for Gemini
    assert out[2].role == "user"


@pytest.mark.asyncio
async def test_complete_retries_on_rate_limit():
    client = LLMClient()
    rate_err = _client_error(429)
    response = _fake_response(10, 5)
    create_mock = AsyncMock(side_effect=[rate_err, rate_err, response])

    with patch.object(client.client.aio.models, "generate_content", create_mock):
        result, usage = await client.complete(
            system="test",
            messages=[{"role": "user", "content": "hi"}],
        )

    assert create_mock.call_count == 3
    assert usage.input_tokens == 10
    assert usage.output_tokens == 5


@pytest.mark.asyncio
async def test_complete_retries_on_server_error():
    client = LLMClient()
    server_err = _server_error()
    response = _fake_response(5, 3)
    create_mock = AsyncMock(side_effect=[server_err, response])

    with patch.object(client.client.aio.models, "generate_content", create_mock):
        _, usage = await client.complete(
            system="test",
            messages=[{"role": "user", "content": "hi"}],
        )

    assert create_mock.call_count == 2
    assert usage.input_tokens == 5


@pytest.mark.asyncio
async def test_complete_does_not_retry_on_bad_request():
    client = LLMClient()
    bad_request = _client_error(400)
    create_mock = AsyncMock(side_effect=bad_request)

    with (
        patch.object(client.client.aio.models, "generate_content", create_mock),
        pytest.raises(genai_errors.ClientError),
    ):
        await client.complete(
            system="test",
            messages=[{"role": "user", "content": "hi"}],
        )

    assert create_mock.call_count == 1
