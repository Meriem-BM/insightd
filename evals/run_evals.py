"""Run the eval suite.

Usage:
    uv run python -m evals.run_evals
    uv run python -m evals.run_evals --limit 3   # smoke test on first N
"""

from __future__ import annotations

import argparse
import asyncio
import json
from datetime import datetime
from pathlib import Path

from evals.evaluators import (
    CitationCoverageEvaluator,
    CompletenessEvaluator,
    FaithfulnessEvaluator,
)
from insightd.agent.graph import get_graph
from insightd.observability.tracing import get_logger
from insightd.schemas.research import ResearchReport

log = get_logger("evals")

DATASET = Path(__file__).parent / "datasets" / "research_questions.jsonl"
RESULTS_DIR = Path(__file__).parent / "results"


async def run_one(question: dict) -> dict:
    graph = get_graph()
    log.info("eval_run", question=question["question"])

    final_state = await graph.ainvoke(
        {
            "query": question["question"],
            "user_id": "eval",
            "session_id": "eval",
            "max_sources": 8,
            "depth": "medium",
            "iteration": 0,
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "total_cost_usd": 0.0,
            "sources": [],
            "findings": [],
        }
    )

    report: ResearchReport = final_state["report"]
    sources = final_state.get("sources", [])

    faith = await FaithfulnessEvaluator().evaluate(report)
    comp = await CompletenessEvaluator().evaluate(report, question["expected_topics"])
    cite = await CitationCoverageEvaluator().evaluate(report)
    sources_pass = len(sources) >= question.get("expected_sources_min", 1)

    return {
        "question": question["question"],
        "difficulty": question.get("difficulty", "medium"),
        "scores": {
            "faithfulness": faith.model_dump(),
            "completeness": comp.model_dump(),
            "citation_coverage": cite.model_dump(),
            "sources_min": {"score": float(sources_pass), "passed": sources_pass},
        },
        "stats": {
            "num_sources": len(sources),
            "num_findings": len(final_state.get("findings", [])),
            "cost_usd": final_state.get("total_cost_usd", 0.0),
        },
        "overall_pass": all([faith.passed, comp.passed, cite.passed, sources_pass]),
    }


async def run_suite(limit: int | None = None) -> list[dict]:
    questions = [json.loads(line) for line in DATASET.read_text().splitlines() if line.strip()]
    if limit:
        questions = questions[:limit]

    results = []
    for q in questions:
        try:
            result = await run_one(q)
        except Exception as e:
            log.error("eval_failed", question=q["question"], error=str(e))
            result = {
                "question": q["question"],
                "error": str(e),
                "overall_pass": False,
            }
        results.append(result)

    return results


def summarize(results: list[dict]) -> dict:
    passed = sum(1 for r in results if r.get("overall_pass"))
    total = len(results)
    cost = sum(r.get("stats", {}).get("cost_usd", 0.0) for r in results)
    return {
        "pass_rate": passed / total if total else 0.0,
        "passed": passed,
        "total": total,
        "total_cost_usd": round(cost, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="Run first N questions only")
    args = parser.parse_args()

    results = asyncio.run(run_suite(limit=args.limit))
    summary = summarize(results)

    print("\n=== Eval Summary ===")
    print(f"Pass rate: {summary['pass_rate']:.1%} ({summary['passed']}/{summary['total']})")
    print(f"Total cost: ${summary['total_cost_usd']:.4f}")

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"run_{datetime.utcnow().strftime('%Y%m%dT%H%M%S')}.json"
    out.write_text(json.dumps({"summary": summary, "results": results}, indent=2, default=str))
    print(f"\nResults written to {out}")


if __name__ == "__main__":
    main()
