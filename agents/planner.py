"""Planner agent — decompose query into sub-questions."""

from __future__ import annotations
from typing import Dict, Any
from schemas.state import AgentState, ResearchPlan
from schemas.prompts import PLANNER_SYSTEM
from schemas.llm_outputs import PlannedResearch
from core.llm_utils import structured_invoke
from config.settings import settings


def _heuristic_plan(query: str) -> ResearchPlan:
    return ResearchPlan(
        original_query=query,
        rewritten_queries=[query],
        sub_questions=[
            query,
            f"Key techniques and best practices related to: {query}",
            f"Common pitfalls and limitations for: {query}",
        ],
        research_strategy=(
            "Retrieve → Grade → Extract claims → Verify citations → Write grounded report. "
            "Abstain if evidence is weak."
        ),
        max_retries=settings.max_retrieval_attempts,
    )


def planner_node(state: AgentState, llm=None) -> Dict[str, Any]:
    query = state["query"]
    fallback = PlannedResearch(
        original_query=query,
        sub_questions=_heuristic_plan(query).sub_questions,
        research_strategy=_heuristic_plan(query).research_strategy,
        max_retries=settings.max_retrieval_attempts,
    )

    try:
        planned = structured_invoke(
            role="planner",
            schema=PlannedResearch,
            system=PLANNER_SYSTEM,
            user=f"User query:\n{query}\n\nProduce a research plan with 2-5 focused sub-questions.",
            fallback=fallback,
        )
    except Exception:
        planned = fallback

    plan = ResearchPlan(
        original_query=planned.original_query or query,
        rewritten_queries=[query],
        sub_questions=planned.sub_questions[:5] or [query],
        research_strategy=planned.research_strategy,
        max_retries=planned.max_retries or settings.max_retrieval_attempts,
    )

    return {
        "plan": plan,
        "current_sub_query": plan.sub_questions[0],
        "sub_queries": plan.sub_questions,
        "iteration": 0,
        "max_iterations": settings.recursion_limit,
        "retrieval_attempts": 0,
        "messages": [f"[Planner] Plan with {len(plan.sub_questions)} sub-questions"],
        "traces": [{"node": "planner", "sub_questions": plan.sub_questions}],
    }
