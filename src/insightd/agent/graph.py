from __future__ import annotations

from langgraph.graph import END, StateGraph

from insightd.agent.nodes import (
    extractor_node,
    persist_node,
    planner_node,
    recall_node,
    searcher_node,
    synthesizer_node,
)
from insightd.agent.state import AgentState

_compiled = None


def build_graph():
    workflow = StateGraph(AgentState)

    workflow.add_node("recall", recall_node)
    workflow.add_node("planner", planner_node)
    workflow.add_node("searcher", searcher_node)
    workflow.add_node("extractor", extractor_node)
    workflow.add_node("synthesizer", synthesizer_node)
    workflow.add_node("persist", persist_node)

    workflow.set_entry_point("recall")
    workflow.add_edge("recall", "planner")
    workflow.add_edge("planner", "searcher")
    workflow.add_edge("searcher", "extractor")
    workflow.add_edge("extractor", "synthesizer")
    workflow.add_edge("synthesizer", "persist")
    workflow.add_edge("persist", END)

    return workflow.compile()


def get_graph():
    global _compiled
    if _compiled is None:
        _compiled = build_graph()
    return _compiled
