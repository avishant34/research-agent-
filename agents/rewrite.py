"""Query rewriter — LLM rewrite with heuristic fallback."""

from __future__ import annotations
from typing import Dict, Any
from schemas.state import AgentState
from schemas.prompts import REWRITE_SYSTEM
from schemas.llm_outputs import RewriteResult
from core.llm_utils import structured_invoke
from config.settings import settings


def rewrite_node(state: AgentState) -> Dict[str, Any]:
    original = state.get("current_sub_query") or state["query"]
    feedback = state.get("rewrite_feedback") or "low relevance"
    attempt = state.get("retrieval_attempts", 1)

    rewritten = f"{original} (focus on primary sources, recent evidence) attempt={attempt + 1}"
    rationale = "heuristic specificity boost"

    if settings.llm_provider != "mock":
        try:
            result = structured_invoke(
                role="planner",
                schema=RewriteResult,
                system=REWRITE_SYSTEM,
                user=f"Original: {original}\nFeedback: {feedback}\nAttempt: {attempt}\nRewrite for better retrieval.",
                fallback=RewriteResult(rewritten_query=rewritten, rationale=rationale),
            )
            rewritten = result.rewritten_query or rewritten
            rationale = result.rationale or rationale
        except Exception:
            pass

    return {
        "current_sub_query": rewritten,
        "needs_rewrite": False,
        "messages": [f"[Rewriter] {rewritten[:100]}"],
        "traces": [{"node": "rewrite", "new_query": rewritten, "rationale": rationale}],
    }
