"""
Production LangGraph multi-agent research pipeline.
- Intent router
- Parallel sub-query fan-out (Send)
- Sufficiency / gap check
- HITL, budget, citation audit
"""

from __future__ import annotations
from typing import Literal, Dict, Any, Optional, List, Union
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Command, Send

from schemas.state import AgentState, FinalReport
from agents.router import router_node
from agents.planner import planner_node
from agents.researcher import researcher_node
from agents.grader import grade_documents
from agents.claim_extractor import extract_claims
from agents.critic import critic_and_auditor
from agents.writer import writer_node
from agents.rewrite import rewrite_node
from agents.sufficiency import sufficiency_node
from agents.compress import compress_notes_node
from core.persistence import get_checkpointer
from core.budget import reset_budget, get_budget
from config.settings import settings
from observability.tracing import enable_langsmith, log_node
from evals.metrics import evaluate_report


def route_intent(state: AgentState) -> Literal["planner", "chitchat", "refuse"]:
    intent = state.get("intent") or "research"
    if intent == "chitchat":
        return "chitchat"
    if intent == "refuse":
        return "refuse"
    return "planner"


def fan_out_research(state: AgentState) -> List[Send]:
    """Parallel research: one Send per sub-query (capped)."""
    subs = state.get("sub_queries") or state.get("plan") and getattr(state["plan"], "sub_questions", None) or [state["query"]]
    if isinstance(subs, object) and not isinstance(subs, list):
        subs = [state["query"]]
    subs = list(subs)[: min(4, settings.max_concurrency)]
    if not subs:
        subs = [state["query"]]
    return [
        Send("research_branch", {
            **{k: state.get(k) for k in (
                "query", "thread_id", "tenant_id", "intent", "plan",
                "retrieval_attempts", "max_iterations", "budget_exceeded",
            )},
            "current_sub_query": sq,
            "sub_queries": subs,
            "retrieved_docs": [],
            "graded_docs": [],
            "research_notes": [],
            "messages": [],
            "traces": [],
        })
        for sq in subs
    ]


def research_branch(state: AgentState) -> Dict[str, Any]:
    """Single sub-query: retrieve → grade → compress note."""
    r = researcher_node(state)
    mid = {**state, **r}
    g = grade_documents(mid)
    mid2 = {**mid, **g}
    # Keep graded on branch for later merge via notes; also pass graded_docs through notes path
    c = compress_notes_node(mid2)
    # Attach graded docs into a note metadata channel via research_notes only to avoid fan-in conflicts
    notes = c.get("research_notes") or []
    if notes and mid2.get("graded_docs"):
        notes[0]["graded_docs"] = mid2["graded_docs"]
    return {
        "retrieved_docs": r.get("retrieved_docs") or [],
        "research_notes": notes,
        "retrieval_attempts": 1,  # delta for Annotated operator.add under parallel Send
        "messages": (r.get("messages") or []) + (g.get("messages") or []) + (c.get("messages") or []),
        "traces": (r.get("traces") or []) + (g.get("traces") or []) + (c.get("traces") or []),
    }


def merge_after_parallel(state: AgentState) -> Dict[str, Any]:
    """Merge graded docs out of research notes for claim pipeline."""
    notes = state.get("research_notes") or []
    graded = []
    seen = set()
    def _ok(d):
        c = (d.get("content") or "").lower()
        if "simulated live search" in c or "set tavily" in c:
            return False
        return True
    for n in notes:
        for d in n.get("graded_docs") or []:
            did = d.get("id")
            if did and did not in seen and _ok(d):
                seen.add(did)
                graded.append(d)
    # Also use any top-level graded_docs
    for d in state.get("graded_docs") or []:
        did = d.get("id")
        if did and did not in seen:
            seen.add(did)
            graded.append(d)
    return {
        "graded_docs": graded,
        "messages": [f"[Merge] {len(graded)} graded docs from {len(notes)} notes"],
        "traces": [log_node("merge", {"graded": len(graded), "notes": len(notes)})],
    }


def should_rewrite(state: AgentState) -> Literal["rewrite", "extract", "budget_stop"]:
    if state.get("budget_exceeded") or get_budget().is_exceeded():
        return "budget_stop"
    attempts = int(state.get("retrieval_attempts") or 0)
    if state.get("needs_rewrite") and attempts < settings.max_retrieval_attempts:
        return "rewrite"
    return "extract"


def after_sufficiency(state: AgentState) -> Literal["writer", "rewrite", "hitl_gate"]:
    traces = state.get("traces") or []
    rec = "write"
    for t in reversed(traces):
        if t.get("node") == "sufficiency":
            rec = t.get("recommendation") or "write"
            break
    if state.get("budget_exceeded") or get_budget().is_exceeded():
        return "writer"
    if rec == "research_more" and int(state.get("retrieval_attempts") or 0) < settings.max_retrieval_attempts:
        return "rewrite"
    if state.get("citation_audit_passed") and settings.enable_hitl:
        return "hitl_gate"
    return "writer"


def after_hitl(state: AgentState) -> Literal["writer", "rewrite"]:
    return "writer" if state.get("hitl_approved", True) else "rewrite"


def hitl_gate(state: AgentState) -> Dict[str, Any]:
    verified = state.get("verified_claims") or []
    if settings.enable_hitl:
        human_decision = interrupt({
            "message": "Review verified claims before final report",
            "summary": f"{len(verified)} verified claims",
            "num_claims": len(verified),
            "claims_preview": [c.text[:120] for c in verified[:5]],
            "gaps": state.get("gaps") or [],
        })
        approved, feedback = True, None
        if isinstance(human_decision, dict):
            approved = bool(human_decision.get("approved", True))
            feedback = human_decision.get("feedback")
        return {
            "hitl_approved": approved,
            "hitl_feedback": feedback,
            "messages": [f"[HITL] approved={approved}"],
            "traces": [log_node("hitl_gate", {"approved": approved})],
        }
    return {
        "hitl_approved": True,
        "messages": ["[HITL] auto-approved"],
        "traces": [log_node("hitl_gate", {"approved": True, "mode": "auto"})],
    }


def budget_stop_node(state: AgentState) -> Dict[str, Any]:
    return {
        "messages": ["[Budget] limit reached"],
        "traces": [log_node("budget_stop", get_budget().summary())],
        "budget_exceeded": True,
        "error_type": "budget",
    }


def chitchat_node(state: AgentState) -> Dict[str, Any]:
    report = FinalReport(
        answer="Hello! I can help with research questions. Ask me something to investigate.",
        claims=[],
        sources=[],
        overall_confidence=1.0,
        limitations=[],
        abstained=False,
        intent="chitchat",
    )
    return {
        "final_report": report,
        "messages": ["[Chitchat] friendly reply"],
        "traces": [log_node("chitchat", {})],
    }


def refuse_node(state: AgentState) -> Dict[str, Any]:
    report = FinalReport(
        answer="I can't help with that request.",
        claims=[],
        sources=[],
        overall_confidence=1.0,
        limitations=["Request refused by policy router"],
        abstained=True,
        abstain_reason="Refused by intent router",
        intent="refuse",
    )
    return {
        "final_report": report,
        "messages": ["[Refuse] blocked"],
        "traces": [log_node("refuse", {})],
        "error_type": "validation",
    }


def build_research_graph(llm=None):
    enable_langsmith()
    workflow = StateGraph(AgentState)

    workflow.add_node("router", router_node)
    workflow.add_node("chitchat", chitchat_node)
    workflow.add_node("refuse", refuse_node)
    workflow.add_node("planner", lambda s: planner_node(s, llm))
    workflow.add_node("research_branch", research_branch)
    workflow.add_node("merge", merge_after_parallel)
    workflow.add_node("claim_extractor", extract_claims)
    workflow.add_node("critic", critic_and_auditor)
    workflow.add_node("sufficiency", sufficiency_node)
    workflow.add_node("rewrite", rewrite_node)
    workflow.add_node("hitl_gate", hitl_gate)
    workflow.add_node("writer", writer_node)
    workflow.add_node("budget_stop", budget_stop_node)
    # Sequential fallback path when parallel not used after rewrite
    workflow.add_node("researcher", researcher_node)
    workflow.add_node("grader", grade_documents)
    workflow.add_node("compress", compress_notes_node)

    workflow.add_edge(START, "router")
    workflow.add_conditional_edges(
        "router",
        route_intent,
        {"planner": "planner", "chitchat": "chitchat", "refuse": "refuse"},
    )
    workflow.add_edge("chitchat", END)
    workflow.add_edge("refuse", END)

    # Parallel fan-out from planner
    workflow.add_conditional_edges("planner", fan_out_research, ["research_branch"])
    workflow.add_edge("research_branch", "merge")
    workflow.add_edge("merge", "claim_extractor")
    workflow.add_edge("claim_extractor", "critic")
    workflow.add_edge("critic", "sufficiency")

    workflow.add_conditional_edges(
        "sufficiency",
        after_sufficiency,
        {"writer": "writer", "rewrite": "rewrite", "hitl_gate": "hitl_gate"},
    )
    # Rewrite → sequential single-query path then back to claims
    workflow.add_edge("rewrite", "researcher")
    workflow.add_edge("researcher", "grader")
    workflow.add_conditional_edges(
        "grader",
        should_rewrite,
        {"rewrite": "rewrite", "extract": "compress", "budget_stop": "budget_stop"},
    )
    workflow.add_edge("compress", "claim_extractor")
    workflow.add_edge("budget_stop", "writer")

    workflow.add_conditional_edges(
        "hitl_gate",
        after_hitl,
        {"writer": "writer", "rewrite": "rewrite"},
    )
    workflow.add_edge("writer", END)

    return workflow.compile(checkpointer=get_checkpointer())


def _initial_state(query: str, thread_id: str, tenant_id: str = "default") -> dict:
    return {
        "query": query,
        "thread_id": thread_id,
        "tenant_id": tenant_id,
        "intent": "research",
        "retrieved_docs": [],
        "graded_docs": [],
        "research_notes": [],
        "extracted_claims": [],
        "verified_claims": [],
        "contradictions": [],
        "gaps": [],
        "sufficient": False,
        "messages": [],
        "traces": [],
        "retrieval_attempts": 0,
        "iteration": 0,
        "max_iterations": settings.recursion_limit,
        "needs_rewrite": False,
        "rewrite_feedback": "",
        "citation_audit_passed": False,
        "error": None,
        "error_type": None,
        "final_report": None,
        "plan": None,
        "current_sub_query": query,
        "sub_queries": [query],
        "hitl_approved": False,
        "hitl_feedback": None,
        "budget_exceeded": False,
    }


def run_research(
    query: str,
    thread_id: str = "default",
    resume: Optional[Dict] = None,
    tenant_id: str = "default",
) -> dict:
    reset_budget()
    graph = build_research_graph()
    config = {
        "configurable": {
            "thread_id": f"{tenant_id}:{thread_id}",
        },
        "recursion_limit": settings.recursion_limit,
    }

    try:
        if resume is not None:
            result = graph.invoke(Command(resume=resume), config=config)
        else:
            result = graph.invoke(_initial_state(query, thread_id, tenant_id), config=config)
    except Exception as e:
        err_type = "retryable" if "timeout" in str(e).lower() or "rate" in str(e).lower() else "fatal"
        return {
            **_initial_state(query, thread_id, tenant_id),
            "error": str(e),
            "error_type": err_type,
            "messages": [f"[Error] {e}"],
            "final_report": None,
        }

    report = result.get("final_report")
    if report is not None:
        report.evaluation = evaluate_report(report, query, result.get("graded_docs") or [])
        report.budget_summary = get_budget().summary()
        report.intent = result.get("intent")
        report.gaps = result.get("gaps") or []
        result["final_report"] = report
    return result
