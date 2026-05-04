from __future__ import annotations

from operator import add
from typing import Annotated, TypedDict

from insightd.schemas.research import (
    Finding,
    ResearchPlan,
    ResearchReport,
    Source,
)


class AgentState(TypedDict, total=False):
    # Inputs
    query: str
    user_id: str
    session_id: str
    max_sources: int
    depth: str

    # Working state (accumulators use add reducer)
    plan: ResearchPlan | None
    sources: Annotated[list[Source], add]
    findings: Annotated[list[Finding], add]

    # RAG: prior findings recalled from cross-session memory
    recalled_findings: list[dict]
    findings_persisted: int

    # Output
    report: ResearchReport | None

    # Meta
    error: str | None
    iteration: int
    total_input_tokens: int
    total_output_tokens: int
    total_cost_usd: float
