import os
os.environ["LLM_PROVIDER"] = "mock"
os.environ["ENABLE_HITL"] = "false"

from schemas.state import Claim
from agents.grader import grade_documents
from agents.claim_extractor import extract_claims
from agents.critic import critic_and_auditor
from agents.writer import writer_node
from agents.planner import planner_node
from agents.router import router_node
from agents.sufficiency import sufficiency_node


def _base_state(**kwargs):
    s = {
        "query": "How to reduce hallucinations?",
        "thread_id": "t",
        "tenant_id": "default",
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
        "retrieval_attempts": 1,
        "iteration": 0,
        "max_iterations": 10,
        "needs_rewrite": False,
        "rewrite_feedback": "",
        "citation_audit_passed": False,
        "error": None,
        "error_type": None,
        "final_report": None,
        "plan": None,
        "current_sub_query": "How to reduce hallucinations?",
        "sub_queries": ["How to reduce hallucinations?"],
        "hitl_approved": False,
        "hitl_feedback": None,
        "budget_exceeded": False,
    }
    s.update(kwargs)
    return s


def test_router_research():
    out = router_node(_base_state(query="LangGraph agentic RAG techniques"))
    assert out["intent"] == "research"


def test_router_chitchat():
    out = router_node(_base_state(query="hello"))
    assert out["intent"] == "chitchat"


def test_planner_returns_sub_questions():
    out = planner_node(_base_state())
    assert out["plan"] is not None
    assert len(out["plan"].sub_questions) >= 1


def test_grader_filters_weak_docs():
    docs = [
        {
            "id": "good",
            "title": "Grounding and citations",
            "content": "Mandatory grounding reduces hallucinations with citation audit.",
            "url": "https://docs.langchain.com/x",
            "credibility": 0.9,
            "retrieval_score": 0.8,
            "source_type": "primary",
        },
        {
            "id": "bad",
            "title": "Unrelated cooking",
            "content": "How to boil pasta in salt water.",
            "url": "https://example.com/pasta",
            "credibility": 0.4,
            "retrieval_score": 0.2,
            "source_type": "web",
        },
    ]
    out = grade_documents(_base_state(retrieved_docs=docs))
    ids = {d["id"] for d in out["graded_docs"]}
    assert "good" in ids


def test_claim_extractor_skips_simulated_web():
    graded = [{
        "id": "web1",
        "title": "Fake",
        "content": "Simulated live search for query. Set TAVILY_API_KEY for real results.",
        "relevance_score": 0.4,
        "source_type": "web",
        "credibility": 0.45,
    }, {
        "id": "d1",
        "title": "RAG",
        "content": "Self-correcting loops with relevance grading reduce hallucinations significantly. Citation audit validates every claim against sources.",
        "relevance_score": 0.8,
        "source_type": "primary",
        "credibility": 0.9,
    }]
    out = extract_claims(_base_state(graded_docs=graded))
    texts = " ".join(c.text for c in out["extracted_claims"])
    assert "Simulated live search" not in texts


def test_critic_supports_matching_claim_with_quote():
    graded = [{
        "id": "d1",
        "title": "Guide",
        "content": "Mandatory grounding requires answering only from retrieved passages.",
    }]
    claims = [Claim(
        claim_id="c1",
        text="Mandatory grounding requires answering only from retrieved passages.",
        supported=False,
        supporting_source_ids=["d1"],
        confidence=0.8,
    )]
    out = critic_and_auditor(_base_state(graded_docs=graded, extracted_claims=claims))
    assert out["citation_audit_passed"] is True
    assert out["verified_claims"][0].evidence_quote


def test_sufficiency_abstain_without_claims():
    out = sufficiency_node(_base_state(verified_claims=[]))
    assert out["sufficient"] is False


def test_writer_abstains_without_claims():
    out = writer_node(_base_state(verified_claims=[], graded_docs=[]))
    assert out["final_report"].abstained is True
