import pytest
from pydantic import ValidationError

from insightd.schemas.research import (
    Finding,
    ResearchPlan,
    ResearchReport,
    ResearchRequest,
    Source,
    SubQuestion,
)


def test_research_request_min_query_length():
    with pytest.raises(ValidationError):
        ResearchRequest(query="too short", user_id="u1")


def test_research_request_defaults():
    req = ResearchRequest(query="A reasonable research question?", user_id="u1")
    assert req.depth == "medium"
    assert req.max_sources == 10


def test_subquestion_priority_bounds():
    with pytest.raises(ValidationError):
        SubQuestion(question="q", rationale="r", priority=6)


def test_research_plan_round_trip():
    plan = ResearchPlan(
        main_question="What is X?",
        sub_questions=[SubQuestion(question="q1", rationale="r1", priority=1)],
        estimated_sources=5,
    )
    blob = plan.model_dump_json()
    restored = ResearchPlan.model_validate_json(blob)
    assert restored.main_question == "What is X?"
    assert len(restored.sub_questions) == 1


def test_finding_requires_valid_source():
    src = Source(url="https://example.com/a", title="A", snippet="...", relevance_score=0.8)
    f = Finding(claim="A claim", evidence="An evidence quote.", source=src, confidence=0.9)
    assert str(f.source.url).startswith("https://example.com")


def test_research_report_summary_min_length():
    src = Source(url="https://example.com/a", title="A")
    with pytest.raises(ValidationError):
        ResearchReport(
            main_question="Q",
            summary="too short",
            findings=[],
            citations=[src],
            confidence="low",
        )
