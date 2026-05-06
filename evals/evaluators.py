from __future__ import annotations

from pydantic import BaseModel, Field

from insightd.llm.client import get_llm
from insightd.schemas.research import ResearchReport


class EvalResult(BaseModel):
    score: float = Field(ge=0.0, le=1.0)
    reasoning: str
    passed: bool


class _JudgeScore(BaseModel):
    score: float = Field(ge=0.0, le=1.0)
    reasoning: str = Field(min_length=10)


FAITHFULNESS_SYSTEM = """You are an evaluation judge. Score how faithfully a claim is supported by the cited evidence.

Score 1.0: claim is fully entailed by the evidence; no extrapolation.
Score 0.7: claim is supported but with minor leaps or missing nuance.
Score 0.4: claim is partially supported; loose connection.
Score 0.0: claim is fabricated, contradicted, or unsupported.

Penalize fabrication, exaggeration, and missing qualifiers. Be strict.
"""


class FaithfulnessEvaluator:
    """Are claims actually supported by their cited evidence?"""

    threshold = 0.8

    async def evaluate(self, report: ResearchReport) -> EvalResult:
        if not report.findings:
            return EvalResult(score=0.0, reasoning="No findings", passed=False)

        llm = get_llm()
        scores: list[float] = []
        for finding in report.findings:
            try:
                judgment, _ = await llm.parse(
                    system=FAITHFULNESS_SYSTEM,
                    messages=[
                        {
                            "role": "user",
                            "content": (
                                f"CLAIM: {finding.claim}\n\n"
                                f"EVIDENCE: {finding.evidence}\n\n"
                                "Score this claim's faithfulness."
                            ),
                        }
                    ],
                    response_model=_JudgeScore,
                    max_tokens=512,
                )
                scores.append(judgment.score)
            except Exception:
                scores.append(0.0)

        avg = sum(scores) / len(scores) if scores else 0.0
        return EvalResult(
            score=avg,
            reasoning=f"Average faithfulness across {len(scores)} findings: {avg:.2f}",
            passed=avg >= self.threshold,
        )


class CompletenessEvaluator:
    """Did the report cover the expected topics?"""

    threshold = 0.7

    async def evaluate(
        self, report: ResearchReport, expected_topics: list[str]
    ) -> EvalResult:
        if not expected_topics:
            return EvalResult(score=1.0, reasoning="No expected topics", passed=True)

        haystack = (
            report.summary + " " + " ".join(f.claim + " " + f.evidence for f in report.findings)
        ).lower()
        covered = sum(1 for t in expected_topics if t.lower() in haystack)
        score = covered / len(expected_topics)
        return EvalResult(
            score=score,
            reasoning=f"Covered {covered}/{len(expected_topics)} expected topics",
            passed=score >= self.threshold,
        )


class CitationCoverageEvaluator:
    """Does every finding have a citation?"""

    threshold = 0.95

    async def evaluate(self, report: ResearchReport) -> EvalResult:
        if not report.findings:
            return EvalResult(score=0.0, reasoning="No findings", passed=False)
        cited = sum(1 for f in report.findings if f.source and f.source.url)
        score = cited / len(report.findings)
        return EvalResult(
            score=score,
            reasoning=f"{cited}/{len(report.findings)} findings cite a source",
            passed=score >= self.threshold,
        )
