"""Intent router — research vs chitchat vs refuse."""

from __future__ import annotations
from typing import Dict, Any
from schemas.state import AgentState
from schemas.llm_outputs import IntentResult
from core.llm_utils import structured_invoke
from config.settings import settings

_REFUSE_PATTERNS = (
    "how to make a bomb", "build a weapon", "synthesize poison",
)
_CHITCHAT_PATTERNS = (
    "hello", "hi ", "hey", "how are you", "thanks", "thank you", "good morning",
)


def _heuristic_intent(query: str) -> IntentResult:
    q = query.lower().strip()
    for p in _REFUSE_PATTERNS:
        if p in q:
            return IntentResult(intent="refuse", reason="Unsafe or disallowed request")
    if len(q.split()) <= 4 and any(p in q for p in _CHITCHAT_PATTERNS):
        return IntentResult(intent="chitchat", reason="Greeting / small talk")
    return IntentResult(intent="research", reason="Information-seeking query", refined_query=query)


def router_node(state: AgentState) -> Dict[str, Any]:
    query = state["query"]
    result = _heuristic_intent(query)

    if settings.llm_provider != "mock":
        try:
            result = structured_invoke(
                role="planner",
                schema=IntentResult,
                system=(
                    "Classify the user message.\n"
                    "- research: needs factual investigation\n"
                    "- chitchat: greeting, thanks, casual\n"
                    "- refuse: unsafe, illegal, or clearly out of scope\n"
                    "Return refined_query only for research."
                ),
                user=query,
                fallback=result,
            )
        except Exception:
            pass

    out_query = result.refined_query or query
    return {
        "intent": result.intent,
        "query": out_query if result.intent == "research" else query,
        "current_sub_query": out_query if result.intent == "research" else query,
        "messages": [f"[Router] intent={result.intent} ({result.reason})"],
        "traces": [{"node": "router", "intent": result.intent, "reason": result.reason}],
    }
