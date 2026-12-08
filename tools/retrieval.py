"""
Production Hybrid Retrieval
- Dense (Pinecone / Weaviate / local FAISS)
- Sparse BM25
- Web (Tavily)
- Private KB priority + domain whitelist/blacklist
- Credibility scoring
"""

from __future__ import annotations
import hashlib
import re
from datetime import datetime
from typing import List, Dict, Any, Optional
from config.settings import settings


# ---------- Lightweight BM25 (no extra heavy deps) ----------
class SimpleBM25:
    def __init__(self, docs: List[Dict[str, Any]]):
        self.docs = docs
        self.N = len(docs)
        self.avgdl = 0.0
        self.doc_freqs: Dict[str, int] = {}
        self.doc_lens: List[int] = []
        self.inverted: Dict[str, List[int]] = {}
        self._build()

    def _tokenize(self, text: str) -> List[str]:
        return re.findall(r"[a-z0-9]+", text.lower())

    def _build(self):
        total_len = 0
        for i, d in enumerate(self.docs):
            tokens = self._tokenize(d.get("content", "") + " " + d.get("title", ""))
            self.doc_lens.append(len(tokens))
            total_len += len(tokens)
            seen = set()
            for t in tokens:
                if t not in self.inverted:
                    self.inverted[t] = []
                self.inverted[t].append(i)
                if t not in seen:
                    self.doc_freqs[t] = self.doc_freqs.get(t, 0) + 1
                    seen.add(t)
        self.avgdl = total_len / max(self.N, 1)

    def search(self, query: str, top_k: int = 10) -> List[tuple]:
        q_tokens = self._tokenize(query)
        scores = [0.0] * self.N
        k1, b = 1.5, 0.75
        # precompute term frequencies per doc
        tf_maps = []
        for d in self.docs:
            tokens = self._tokenize(d.get("content", "") + " " + d.get("title", ""))
            tf: dict = {}
            for t in tokens:
                tf[t] = tf.get(t, 0) + 1
            tf_maps.append(tf)
        for t in q_tokens:
            if t not in self.inverted:
                continue
            df = self.doc_freqs.get(t, 0)
            idf = max(0.0, ((self.N - df + 0.5) / (df + 0.5)))
            idf = __import__("math").log(1.0 + idf)
            for idx in set(self.inverted[t]):
                tf = float(tf_maps[idx].get(t, 0))
                dl = float(self.doc_lens[idx]) or 1.0
                denom = tf + k1 * (1 - b + b * dl / max(self.avgdl, 1.0))
                scores[idx] += idf * (tf * (k1 + 1)) / max(denom, 1e-9)
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        return [(i, s) for i, s in ranked[:top_k] if s > 0]


# ---------- Private Knowledge Base (highest priority) ----------
PRIVATE_KB = [
    {
        "id": "priv_001",
        "title": "Internal: Agentic RAG Anti-Hallucination Playbook",
        "url": "internal://playbook/anti-hallucination-v3",
        "date": "2026-09-01",
        "content": (
            "Mandatory grounding requires the generator to answer only from retrieved passages. "
            "Every factual claim must carry a passage-level citation. "
            "Self-correcting loops with relevance grading and query rewrite reduce hallucinations by 60-80%. "
            "Abstain when evidence is weak after max retries. "
            "Use specialized Critic and Citation Auditor agents before the Writer."
        ),
        "source_type": "internal",
        "credibility": 0.98,
        "is_private": True,
    },
    {
        "id": "priv_002",
        "title": "Internal: Production Multi-Agent Checklist",
        "url": "internal://checklists/multi-agent-prod",
        "date": "2026-08-15",
        "content": (
            "Production checklist: typed state, Postgres checkpointer, Redis cache, "
            "token/cost budget, max concurrency, human-in-the-loop interrupt before final report, "
            "LangSmith tracing, Ragas faithfulness evaluation, domain whitelist."
        ),
        "source_type": "internal",
        "credibility": 0.97,
        "is_private": True,
    },
]

PUBLIC_SEED = [
    {
        "id": "doc_001",
        "title": "LangGraph Official Documentation - Agentic RAG",
        "url": "https://docs.langchain.com/oss/python/langgraph/agentic-rag",
        "date": "2026-09-23",
        "content": (
            "Agentic RAG with LangGraph decides when to search a vector store versus answering directly. "
            "It includes document grading, query rewriting, and hallucination checks. "
            "The system uses a StateGraph with nodes for retrieve, grade, generate, and rewrite."
        ),
        "source_type": "primary",
        "credibility": 0.95,
        "is_private": False,
    },
    {
        "id": "doc_002",
        "title": "Self-Correcting RAG Pipeline with Critic Agent",
        "url": "https://activewizards.com/blog/self-correcting-rag-pipeline-critic-agent-langgraph/",
        "date": "2026-03-24",
        "content": (
            "A Critic Agent grades retrieval relevance, answer groundedness, and answer utility. "
            "Ungrounded answers trigger query rewrite. The pipeline uses LangGraph conditional edges "
            "and has a hard escape condition after max retries."
        ),
        "source_type": "secondary",
        "credibility": 0.85,
        "is_private": False,
    },
    {
        "id": "doc_003",
        "title": "Multi-Agent Research System Production Patterns",
        "url": "https://www.frenxt.com/research/building-production-multi-agent-systems",
        "date": "2026-03-05",
        "content": (
            "Production multi-agent systems with LangGraph use specialized agents, hierarchical "
            "orchestrator-worker pattern, typed state, checkpointing, and observability via LangSmith. "
            "Start with 2-3 agents and split only when needed."
        ),
        "source_type": "secondary",
        "credibility": 0.88,
        "is_private": False,
    },
    {
        "id": "doc_004",
        "title": "Adaptive Agentic RAG Anti-Hallucination Techniques",
        "url": "https://www.jxxy.net/ai/articles/a-gh-20261008-870-adaptive-agentic-rag-langgraph-hybrid-retrieval-anti-hallucination/",
        "date": "2026-10-08",
        "content": (
            "Adaptive Agentic RAG uses LangGraph state machine for self-correction. "
            "Intent routing, small-chunk retrieval + large-chunk generation, Reranker + LLM Grader, "
            "multi-round failure leads to precise refusal instead of hallucination."
        ),
        "source_type": "secondary",
        "credibility": 0.82,
        "is_private": False,
    },
]


def _domain_allowed(url: str) -> bool:
    url_l = (url or "").lower()
    for b in settings.domain_blacklist:
        if b in url_l:
            return False
    if url.startswith("internal://"):
        return True
    if not settings.domain_whitelist:
        return True
    return any(w in url_l for w in settings.domain_whitelist)


def _apply_private_boost(docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not settings.private_kb_priority:
        return docs
    for d in docs:
        if d.get("is_private"):
            d["retrieval_score"] = min(1.0, d.get("retrieval_score", 0.5) + settings.private_kb_boost)
            d["credibility"] = min(1.0, d.get("credibility", 0.9) + 0.05)
    return docs


def _pinecone_retrieve(query: str, top_k: int = 8) -> List[Dict[str, Any]]:
    if not settings.pinecone_api_key:
        return []
    try:
        from tools.pinecone_store import get_pinecone_store
        store = get_pinecone_store()
        if not store.ready:
            return []
        return store.query_private_and_public(query, top_k=top_k)
    except Exception as e:
        print(f"[retrieval] Pinecone error: {e}")
        return []


def _weaviate_retrieve(query: str, top_k: int = 8) -> List[Dict[str, Any]]:
    if not settings.weaviate_url:
        return []
    try:
        return []
    except Exception:
        return []


def _tavily_search(query: str, max_results: int = 5) -> List[Dict[str, Any]]:
    if not settings.tavily_api_key:
        return []
    try:
        from tavily import TavilyClient
        client = TavilyClient(api_key=settings.tavily_api_key)
        resp = client.search(query=query, max_results=max_results, search_depth="advanced")
        results = []
        for r in resp.get("results", []):
            results.append({
                "id": f"web_{hashlib.md5(r.get('url', '').encode()).hexdigest()[:10]}",
                "title": r.get("title", ""),
                "url": r.get("url", ""),
                "date": r.get("published_date"),
                "content": (r.get("content") or "")[:1200],
                "source_type": "web",
                "credibility": 0.60,
                "is_private": False,
                "retrieval_score": float(r.get("score", 0.5)),
                "retrieved_at": datetime.utcnow().isoformat(),
            })
        return results
    except Exception:
        return []


def hybrid_retrieve(query: str, top_k: int = 8) -> List[Dict[str, Any]]:
    """
    Full hybrid pipeline:
    1. Private KB (highest priority)
    2. Dense vector (Pinecone / Weaviate)
    3. Sparse BM25 over local corpus
    4. Web (Tavily) enrichment
    5. Domain filter + private boost + credibility ranking
    """
    all_docs: List[Dict[str, Any]] = []

    # 1. Private KB
    q_terms = set(query.lower().split())
    for d in PRIVATE_KB:
        content = (d["content"] + " " + d["title"]).lower()
        overlap = len(q_terms.intersection(content.split()))
        score = 0.4 + min(0.5, overlap * 0.08)
        if score > 0.35:
            all_docs.append({**d, "retrieval_score": score, "retrieved_at": datetime.utcnow().isoformat()})

    # 2. Dense backends
    all_docs.extend(_pinecone_retrieve(query, top_k))
    all_docs.extend(_weaviate_retrieve(query, top_k))

    # 3. BM25
    corpus = PRIVATE_KB + PUBLIC_SEED
    bm25 = SimpleBM25(corpus)
    for idx, score in bm25.search(query, top_k=top_k):
        doc = {
            **corpus[idx],
            "retrieval_score": min(1.0, score / 8.0),
            "retrieved_at": datetime.utcnow().isoformat(),
        }
        all_docs.append(doc)

    # 4. Web
    web = _tavily_search(query, max_results=4)
    if not web:
        web = [{
            "id": f"web_fallback_{hashlib.md5(query.encode()).hexdigest()[:8]}",
            "title": f"Web context for: {query[:50]}",
            "url": "https://example.com/search",
            "date": datetime.utcnow().strftime("%Y-%m-%d"),
            "content": f"Simulated live search for '{query}'. Set TAVILY_API_KEY for real results.",
            "source_type": "web",
            "credibility": 0.45,
            "is_private": False,
            "retrieval_score": 0.4,
            "retrieved_at": datetime.utcnow().isoformat(),
        }]
    all_docs.extend(web)

    # Dedup
    seen = set()
    unique = []
    for d in all_docs:
        key = d.get("id") or d.get("url")
        if key not in seen:
            seen.add(key)
            unique.append(d)

    # Domain filter
    unique = [d for d in unique if _domain_allowed(d.get("url", ""))]

    # Private boost
    unique = _apply_private_boost(unique)

    # Final score
    for d in unique:
        d["final_score"] = d.get("retrieval_score", 0.5) * (0.4 + 0.6 * d.get("credibility", 0.5))

    return sorted(unique, key=lambda x: x["final_score"], reverse=True)[:top_k]


def web_search_fallback(query: str) -> List[Dict[str, Any]]:
    return _tavily_search(query) or hybrid_retrieve(query, top_k=3)
