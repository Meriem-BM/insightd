from __future__ import annotations

import json
from collections.abc import AsyncIterator
from datetime import datetime
from uuid import UUID

from insightd.agent.graph import get_graph
from insightd.observability.tracing import get_logger
from insightd.schemas.research import ResearchRequest

log = get_logger("api.streaming")


def _sse(event: str, data: dict) -> str:
    payload = {"event": event, "ts": datetime.utcnow().isoformat(), **data}
    return f"event: {event}\ndata: {json.dumps(payload, default=str)}\n\n"


async def run_research_stream(
    request: ResearchRequest,
    session_id: UUID,
) -> AsyncIterator[str]:
    """Run the agent and yield SSE-formatted progress events."""
    graph = get_graph()
    initial_state: dict = {
        "query": request.query,
        "user_id": request.user_id,
        "session_id": str(session_id),
        "max_sources": request.max_sources,
        "depth": request.depth,
        "iteration": 0,
        "total_input_tokens": 0,
        "total_output_tokens": 0,
        "total_cost_usd": 0.0,
        "sources": [],
        "findings": [],
        "recalled_findings": [],
        "findings_persisted": 0,
    }

    yield _sse("started", {"session_id": str(session_id), "query": request.query})

    try:
        async for chunk in graph.astream(initial_state, stream_mode="updates"):
            for node_name, update in chunk.items():
                event_data: dict = {"node": node_name, "session_id": str(session_id)}

                if node_name == "recall":
                    event_data["recalled"] = len(update.get("recalled_findings", []))
                    yield _sse("recalling", event_data)

                elif node_name == "planner" and update.get("plan"):
                    plan = update["plan"]
                    event_data["sub_questions"] = [
                        {"q": sq.question, "priority": sq.priority}
                        for sq in plan.sub_questions
                    ]
                    yield _sse("plan_created", event_data)

                elif node_name == "searcher":
                    event_data["sources_found"] = len(update.get("sources", []))
                    yield _sse("searching", event_data)

                elif node_name == "extractor":
                    event_data["findings_extracted"] = len(update.get("findings", []))
                    yield _sse("extracting", event_data)

                elif node_name == "synthesizer" and update.get("report"):
                    report = update["report"]
                    event_data["report"] = report.model_dump(mode="json")
                    yield _sse("complete", event_data)

                elif node_name == "persist":
                    event_data["persisted"] = update.get("findings_persisted", 0)
                    yield _sse("persisting", event_data)
        yield _sse("done", {"session_id": str(session_id)})
    except Exception as e:
        # Full error stays in server logs; client only sees the type. Avoids
        # leaking stack details, internal hostnames, or third-party error text.
        log.error(
            "stream_error",
            session_id=str(session_id),
            error=str(e),
            error_type=type(e).__name__,
        )
        yield _sse(
            "error",
            {
                "session_id": str(session_id),
                "error_type": type(e).__name__,
                "message": "Research run failed; check server logs.",
            },
        )
