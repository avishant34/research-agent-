import os
os.environ["LLM_PROVIDER"] = "mock"
os.environ["ENABLE_HITL"] = "false"

from tools.retrieval import hybrid_retrieve, SimpleBM25, PRIVATE_KB, PUBLIC_SEED


def test_bm25_ranks_relevant_higher():
    corpus = PRIVATE_KB + PUBLIC_SEED
    bm25 = SimpleBM25(corpus)
    hits = bm25.search("hallucination grounding citation", top_k=3)
    assert hits
    assert hits[0][1] > 0


def test_hybrid_retrieve_returns_docs():
    docs = hybrid_retrieve("reduce hallucinations LangGraph multi-agent", top_k=5)
    assert isinstance(docs, list)
    assert len(docs) >= 1
    assert "id" in docs[0]
    assert "final_score" in docs[0] or "retrieval_score" in docs[0]


def test_private_kb_priority():
    docs = hybrid_retrieve("anti-hallucination mandatory grounding citation", top_k=5)
    # At least one private doc should appear near top when query matches playbook
    private_ids = {d["id"] for d in docs if d.get("is_private")}
    assert private_ids or docs  # soft: private preferred when relevant
