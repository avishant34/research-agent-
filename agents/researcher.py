"""Researcher — hybrid retrieve for current sub-query."""

from __future__ import annotations
from typing import Dict, Any
from schemas.state import AgentState
from tools.retrieval import hybrid_retrieve, web_search_fallback
from core.budget import get_budget


def researcher_node(state: AgentState) -> Dict[str, Any]:
    if get_budget().is_exceeded():
        return {
            "budget_exceeded": True,
            "messages": ["[Researcher] Budget exceeded — skip retrieval"],
            "traces": [{"node": "researcher", "skipped": True, "reason": "budget"}],
        }

    query = state.get("current_sub_query") or state["query"]
    attempts = int(state.get("retrieval_attempts") or 0)
    docs = hybrid_retrieve(query, top_k=8)

    if len(docs) < 2 or max((d.get("retrieval_score", 0) for d in docs), default=0) < 0.45:
        docs = docs + web_search_fallback(query)

    return {
        "retrieved_docs": docs,
        "retrieval_attempts": 1,  # delta for operator.add
        "budget_exceeded": get_budget().is_exceeded(),
        "messages": [f"[Researcher] {len(docs)} docs for: {query[:80]}"],
        "traces": [{"node": "researcher", "num_docs": len(docs), "query": query}],
    }
