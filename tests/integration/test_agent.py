"""End-to-end agent test with all external calls mocked.

Validates the LangGraph state machine wiring and that nodes pass state correctly.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from insightd.agent.graph import build_graph
from insightd.schemas.research import (
    Finding,
    ResearchPlan,
    ResearchReport,
    Source,
    SubQuestion,
)
from insightd.tools.fetch import FetchedContent
from insightd.tools.search import SearchResult


def _fake_usage():
    return SimpleNamespace(input_tokens=10, output_tokens=5, cost_usd=0.0001, latency_ms=10)


@pytest.mark.asyncio
async def test_agent_end_to_end():
    graph = build_graph()

    plan = ResearchPlan(
        main_question="Why did Terra Luna collapse?",
        sub_questions=[
            SubQuestion(question="What is UST?", rationale="basics", priority=1),
            SubQuestion(question="What was the depeg trigger?", rationale="root cause", priority=1),
        ],
        estimated_sources=5,
    )

    report = ResearchReport(
        main_question="Why did Terra Luna collapse?",
        summary=(
            "The Terra Luna collapse was triggered by a UST depeg cascading through the algorithmic "
            "stablecoin's mint-and-burn mechanism, exacerbated by Anchor Protocol withdrawals."
        ),
        findings=[
            Finding(
                claim="UST lost its peg in May 2022",
                evidence="UST traded at $0.95 on May 9.",
                source=Source(url="https://example.com/ust", title="UST", snippet=""),
                confidence=0.95,
            )
        ],
        citations=[Source(url="https://example.com/ust", title="UST", snippet="")],
        confidence="high",
    )

    findings_response = SimpleNamespace(
        findings=[
            Finding(
                claim="UST lost its peg in May 2022",
                evidence="UST traded at $0.95 on May 9.",
                source=Source(url="https://example.com/ust", title="UST", snippet=""),
                confidence=0.95,
            )
        ]
    )

    parse_mock = AsyncMock(
        side_effect=[
            (plan, _fake_usage()),
            (findings_response, _fake_usage()),
            (findings_response, _fake_usage()),
            (report, _fake_usage()),
        ]
    )

    search_mock = AsyncMock(
        return_value=[
            SearchResult(url="https://example.com/ust", title="UST", snippet="...", score=0.9),
            SearchResult(url="https://example.com/luna", title="LUNA", snippet="...", score=0.85),
        ]
    )

    fetch_mock = AsyncMock(
        return_value=FetchedContent(
            url="https://example.com/ust",
            title="UST",
            text=(
                "On May 9, 2022, UST began losing its peg to the US dollar. "
                "This triggered the death spiral in the LUNA mint-burn mechanism. "
                "Anchor Protocol withdrawals had previously drained reserves."
            ) * 3,
            word_count=80,
        )
    )

    # Memory unavailable in tests — recall + persist nodes degrade gracefully to no-ops
    memory_mock = AsyncMock(return_value=None)

    with (
        patch("insightd.agent.nodes.get_llm") as get_llm_mock,
        patch("insightd.agent.nodes.web_search", search_mock),
        patch("insightd.agent.nodes.fetch_url", fetch_mock),
        patch("insightd.agent.nodes.get_memory", memory_mock),
    ):
        get_llm_mock.return_value = SimpleNamespace(parse=parse_mock)

        result = await graph.ainvoke(
            {
                "query": "Why did Terra Luna collapse?",
                "user_id": "test_user",
                "session_id": "00000000-0000-0000-0000-000000000001",
                "max_sources": 5,
                "depth": "medium",
                "iteration": 0,
                "total_input_tokens": 0,
                "total_output_tokens": 0,
                "total_cost_usd": 0.0,
                "sources": [],
                "findings": [],
                "recalled_findings": [],
                "findings_persisted": 0,
            }
        )

    assert result["report"] is not None
    assert "Terra Luna" in result["report"].summary or "UST" in result["report"].summary
    assert len(result["sources"]) >= 1
    assert search_mock.call_count == 2  # one per sub-question
    assert result.get("recalled_findings") == []
    assert result.get("findings_persisted") == 0
    # Memory factory called twice: once by recall_node, once by persist_node
    assert memory_mock.call_count == 2


@pytest.mark.asyncio
async def test_recall_node_uses_recalled_findings_in_synthesis():
    """Verify recalled findings flow into the synthesizer prompt."""
    from insightd.agent.nodes import synthesizer_node

    parse_mock = AsyncMock(
        return_value=(
            ResearchReport(
                main_question="Q",
                summary=(
                    "Synthesis used prior findings about UST depeg from past research."
                ),
                findings=[],
                citations=[],
                confidence="medium",
            ),
            _fake_usage(),
        )
    )

    state = {
        "query": "Why did Terra Luna collapse?",
        "session_id": "test",
        "findings": [
            Finding(
                claim="LUNA spiraled",
                evidence="Mint-burn loop accelerated.",
                source=Source(url="https://example.com/luna", title="LUNA"),
                confidence=0.9,
            )
        ],
        "recalled_findings": [
            {
                "content": "UST traded at $0.95 on May 9, 2022.",
                "source_url": "https://example.com/ust-prior",
                "similarity": 0.84,
            }
        ],
        "total_input_tokens": 0,
        "total_output_tokens": 0,
        "total_cost_usd": 0.0,
    }

    with patch("insightd.agent.nodes.get_llm") as get_llm_mock:
        get_llm_mock.return_value = SimpleNamespace(parse=parse_mock)
        result = await synthesizer_node(state)

    assert result["report"] is not None
    # Prompt should mention prior findings — verify by inspecting the call
    call_args = parse_mock.call_args
    prompt = call_args.kwargs["messages"][0]["content"]
    assert "PRIOR FINDINGS" in prompt
    assert "ust-prior" in prompt
    assert "0.84" in prompt
