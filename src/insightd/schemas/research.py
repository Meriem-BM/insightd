from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field, HttpUrl


class ResearchRequest(BaseModel):
    query: str = Field(min_length=10, max_length=1000)
    user_id: str = Field(min_length=1)
    max_sources: int = Field(default=10, ge=1, le=30)
    depth: Literal["shallow", "medium", "deep"] = "medium"


class SubQuestion(BaseModel):
    question: str
    rationale: str
    priority: int = Field(ge=1, le=5)


class ResearchPlan(BaseModel):
    main_question: str
    sub_questions: list[SubQuestion]
    estimated_sources: int = Field(ge=1, le=50)


class Source(BaseModel):
    url: HttpUrl
    title: str
    snippet: str = ""
    relevance_score: float = Field(default=0.5, ge=0.0, le=1.0)


class Finding(BaseModel):
    claim: str
    evidence: str
    source: Source
    confidence: float = Field(ge=0.0, le=1.0)


class ResearchReport(BaseModel):
    session_id: UUID | None = None
    main_question: str
    summary: str = Field(min_length=50)
    findings: list[Finding] = Field(default_factory=list)
    citations: list[Source] = Field(default_factory=list)
    confidence: Literal["low", "medium", "high"] = "medium"
    created_at: datetime = Field(default_factory=datetime.utcnow)


class StreamEvent(BaseModel):
    event_type: Literal[
        "recalling",
        "plan_created",
        "searching",
        "source_found",
        "extracting",
        "synthesizing",
        "persisting",
        "complete",
        "error",
    ]
    data: dict
    timestamp: datetime = Field(default_factory=datetime.utcnow)
