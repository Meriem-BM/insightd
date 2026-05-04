from __future__ import annotations

import asyncio

from pydantic import BaseModel, Field

from insightd.agent.prompts import (
    EXTRACTOR_SYSTEM,
    PLANNER_SYSTEM,
    SYNTHESIZER_SYSTEM,
)
from insightd.agent.state import AgentState
from insightd.llm.client import get_llm
from insightd.observability.tracing import get_logger, observe_step
from insightd.schemas.research import (
    Finding,
    ResearchPlan,
    ResearchReport,
    Source,
)
from insightd.tools.fetch import UnsupportedContentError, fetch_url
from insightd.tools.memory import get_memory
from insightd.tools.search import web_search

log = get_logger("agent")


class _Findings(BaseModel):
    findings: list[Finding] = Field(default_factory=list)


def _depth_to_results(depth: str) -> int:
    return {"shallow": 3, "medium": 5, "deep": 8}.get(depth, 5)


async def recall_node(state: AgentState) -> dict:
    """RAG retrieval: pull similar findings from this user's past sessions."""
    user_id = state.get("user_id")
    query = state["query"]
    if not user_id:
        return {"recalled_findings": []}

    async with observe_step("recall", session_id=state.get("session_id"), user_id=user_id):
        memory = await get_memory()
        if memory is None or not memory.has_embeddings:
            log.info("recall_skipped", reason="memory_unavailable")
            return {"recalled_findings": []}

        from uuid import UUID

        try:
            exclude = UUID(state["session_id"]) if state.get("session_id") else None
        except (ValueError, KeyError):
            exclude = None

        try:
            recalled = await memory.search_user_findings(
                user_id=user_id,
                query=query,
                limit=5,
                exclude_session_id=exclude,
            )
        except Exception as e:
            log.warning("recall_failed", error=str(e))
            return {"recalled_findings": []}

    log.info("recall_complete", count=len(recalled))
    return {"recalled_findings": recalled}


async def planner_node(state: AgentState) -> dict:
    """Decompose the research question into sub-questions."""
    async with observe_step("planner", session_id=state.get("session_id")):
        llm = get_llm()
        plan, usage = await llm.parse(
            system=PLANNER_SYSTEM,
            messages=[
                {
                    "role": "user",
                    "content": (
                        f"Research question: {state['query']}\n"
                        f"Depth: {state.get('depth', 'medium')}\n"
                        f"Max sources budget: {state.get('max_sources', 10)}\n\n"
                        "Generate a research plan."
                    ),
                }
            ],
            response_model=ResearchPlan,
            max_tokens=4096,
        )
    return {
        "plan": plan,
        "iteration": state.get("iteration", 0) + 1,
        "total_input_tokens": state.get("total_input_tokens", 0) + usage.input_tokens,
        "total_output_tokens": state.get("total_output_tokens", 0) + usage.output_tokens,
        "total_cost_usd": state.get("total_cost_usd", 0.0) + usage.cost_usd,
    }


async def searcher_node(state: AgentState) -> dict:
    """Search the web for each sub-question in parallel, dedupe by URL."""
    plan = state["plan"]
    if plan is None:
        return {"error": "No plan available"}

    per_q = _depth_to_results(state.get("depth", "medium"))

    async with observe_step("searcher", session_id=state.get("session_id"), num_questions=len(plan.sub_questions)):
        tasks = [web_search(sq.question, num_results=per_q) for sq in plan.sub_questions]
        all_results = await asyncio.gather(*tasks, return_exceptions=True)

    seen: set[str] = set()
    sources: list[Source] = []
    for results in all_results:
        if isinstance(results, BaseException):
            log.warning("search_failed", error=str(results))
            continue
        for r in results:
            if r.url in seen or not r.url:
                continue
            seen.add(r.url)
            try:
                sources.append(
                    Source(
                        url=r.url,
                        title=r.title,
                        snippet=r.snippet,
                        relevance_score=min(max(r.score, 0.0), 1.0),
                    )
                )
            except Exception as e:
                log.warning("source_invalid", url=r.url, error=str(e))

    sources.sort(key=lambda s: s.relevance_score, reverse=True)
    sources = sources[: state.get("max_sources", 10)]
    log.info("sources_collected", count=len(sources))
    return {"sources": sources}


async def extractor_node(state: AgentState) -> dict:
    """Fetch each source and extract findings via LLM, with concurrency limit."""
    sources = state.get("sources", [])
    if not sources:
        return {"findings": []}

    semaphore = asyncio.Semaphore(5)
    llm = get_llm()
    query = state["query"]

    async def process_source(source: Source) -> list[Finding]:
        async with semaphore:
            try:
                content = await fetch_url(str(source.url))
            except UnsupportedContentError as e:
                log.info("source_unsupported", url=str(source.url), reason=str(e))
                return []
            except Exception as e:
                log.warning("fetch_failed", url=str(source.url), error=str(e))
                return []
            if not content.text or content.word_count < 30:
                return []
            try:
                result, _ = await llm.parse(
                    system=EXTRACTOR_SYSTEM,
                    messages=[
                        {
                            "role": "user",
                            "content": (
                                f"Research question: {query}\n"
                                f"Source URL: {source.url}\n"
                                f"Source title: {content.title}\n\n"
                                f"Source content:\n{content.text[:8000]}\n\n"
                                "Extract relevant findings as a list. Use the source URL above for the source field."
                            ),
                        }
                    ],
                    response_model=_Findings,
                    max_tokens=4096,
                )
                # Override source with the canonical Source object so downstream gets full metadata
                for f in result.findings:
                    f.source = source
                return result.findings
            except Exception as e:
                log.warning("extract_failed", url=str(source.url), error=str(e))
                return []

    async with observe_step("extractor", session_id=state.get("session_id"), num_sources=len(sources)):
        results = await asyncio.gather(*[process_source(s) for s in sources])

    findings: list[Finding] = []
    for r in results:
        findings.extend(r)
    log.info("findings_extracted", count=len(findings))
    return {"findings": findings}


async def synthesizer_node(state: AgentState) -> dict:
    """Synthesize findings into a final report."""
    findings = state.get("findings", [])
    if not findings:
        return {
            "report": ResearchReport(
                main_question=state["query"],
                summary=(
                    "Research did not surface enough verifiable findings to answer this question. "
                    "Consider broadening the question or increasing source budget."
                ),
                findings=[],
                citations=[],
                confidence="low",
            )
        }

    recalled = state.get("recalled_findings") or []

    async with observe_step(
        "synthesizer",
        session_id=state.get("session_id"),
        num_findings=len(findings),
        num_recalled=len(recalled),
    ):
        findings_text = "\n\n".join(
            f"[{i + 1}] CLAIM: {f.claim}\n    EVIDENCE: {f.evidence}\n    "
            f"SOURCE: {f.source.url}\n    CONFIDENCE: {f.confidence}"
            for i, f in enumerate(findings)
        )

        prior_block = ""
        if recalled:
            prior_lines = [
                f"[P{i + 1}] (similarity {r.get('similarity', 0):.2f}) "
                f"FROM {r.get('source_url') or 'prior research'}:\n    {r['content']}"
                for i, r in enumerate(recalled)
            ]
            prior_block = (
                "\n\nPRIOR FINDINGS FROM PAST RESEARCH (use as supporting context, "
                "do NOT cite the recall itself, cite the original source URL):\n"
                + "\n\n".join(prior_lines)
            )

        llm = get_llm()
        report, usage = await llm.parse(
            system=SYNTHESIZER_SYSTEM,
            messages=[
                {
                    "role": "user",
                    "content": (
                        f"Research question: {state['query']}\n\n"
                        f"Findings:\n{findings_text}"
                        f"{prior_block}\n\n"
                        "Synthesize a comprehensive report. Set main_question to the original question. "
                        "Include only findings that are clearly supported. "
                        "Citations should be the unique sources you cite."
                    ),
                }
            ],
            response_model=ResearchReport,
            max_tokens=8192,
        )

    return {
        "report": report,
        "total_input_tokens": state.get("total_input_tokens", 0) + usage.input_tokens,
        "total_output_tokens": state.get("total_output_tokens", 0) + usage.output_tokens,
        "total_cost_usd": state.get("total_cost_usd", 0.0) + usage.cost_usd,
    }


async def persist_node(state: AgentState) -> dict:
    """RAG storage: write the run's findings to pgvector for future recall."""
    findings = state.get("findings", [])
    session_id_str = state.get("session_id")
    if not findings or not session_id_str:
        return {"findings_persisted": 0}

    from uuid import UUID

    async with observe_step("persist", session_id=session_id_str, num_findings=len(findings)):
        memory = await get_memory()
        if memory is None or not memory.has_embeddings:
            log.info("persist_skipped", reason="memory_unavailable")
            return {"findings_persisted": 0}

        try:
            session_uuid = UUID(session_id_str)
        except ValueError:
            log.warning("persist_skipped", reason="invalid_session_id")
            return {"findings_persisted": 0}

        items = [
            (f"{f.claim}\n\n{f.evidence}", str(f.source.url) if f.source else None)
            for f in findings
        ]
        try:
            count = await memory.bulk_store_findings(session_uuid, items)
        except Exception as e:
            log.warning("persist_failed", error=str(e))
            return {"findings_persisted": 0}

    log.info("persist_complete", count=count)
    return {"findings_persisted": count}
