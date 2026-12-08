import os
os.environ["LLM_PROVIDER"] = "mock"
os.environ["ENABLE_HITL"] = "false"
os.environ["USE_MEMORY_CHECKPOINTER"] = "true"

from core.graph import run_research, build_research_graph
from core.budget import reset_budget, get_budget


def test_build_graph():
    g = build_research_graph()
    assert g is not None


def test_run_research_end_to_end():
    result = run_research(
        "How to reduce hallucinations in multi-agent research systems with LangGraph?",
        thread_id="test-e2e-1",
    )
    assert result.get("error") is None
    report = result.get("final_report")
    assert report is not None
    assert report.abstained is False or report.abstain_reason
    if not report.abstained:
        assert len(report.claims) >= 1
        assert report.evaluation is not None


def test_chitchat_path():
    result = run_research("hello", thread_id="test-chat")
    report = result.get("final_report")
    assert report is not None
    assert report.intent == "chitchat" or "Hello" in report.answer


def test_budget_context_isolated():
    reset_budget()
    b1 = get_budget()
    b1.record("gpt-4o-mini", 100, 50)
    reset_budget()
    b2 = get_budget()
    assert b2.tokens_used == 0
