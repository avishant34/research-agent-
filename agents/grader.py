"""Relevance grader — LLM structured grades with heuristic fallback."""

from __future__ import annotations
from typing import Dict, Any, List
from schemas.state import AgentState
from schemas.prompts import GRADER_SYSTEM
from schemas.llm_outputs import GradeBatch, GradeItem
from core.llm_utils import structured_invoke
from config.settings import settings


def _heuristic_grade(query: str, docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    q_terms = set(query.lower().split())
    graded = []
    for doc in docs:
        content = (doc.get("content") or "").lower()
        title = (doc.get("title") or "").lower()
        tokens = set(content.split()) | set(title.split())
        overlap = len(q_terms & tokens)
        base = float(doc.get("retrieval_score", 0.4))
        cred = float(doc.get("credibility", 0.5))
        score = min(1.0, base * 0.45 + (overlap / max(len(q_terms), 1)) * 0.35 + cred * 0.2)
        if score >= 0.45:
            graded.append({
                **doc,
                "relevance_score": round(score, 3),
                "grade_reason": f"heuristic overlap={overlap}",
            })
    return sorted(graded, key=lambda x: x["relevance_score"], reverse=True)


def grade_documents(state: AgentState) -> Dict[str, Any]:
    docs = state.get("retrieved_docs") or []
    # Prefer latest batch only (avoid unbounded growth from operator.add)
    # Keep unique by id, prefer higher retrieval_score
    by_id: Dict[str, Dict] = {}
    for d in docs:
        did = d.get("id") or d.get("url") or id(d)
        prev = by_id.get(did)
        if prev is None or float(d.get("retrieval_score", 0)) > float(prev.get("retrieval_score", 0)):
            by_id[str(did)] = d
    docs = list(by_id.values())

    query = state.get("current_sub_query") or state["query"]
    graded = _heuristic_grade(query, docs)

    if settings.llm_provider != "mock" and docs:
        doc_summaries = "\n\n".join(
            f"id={d.get('id')}\ntitle={d.get('title')}\ncontent={(d.get('content') or '')[:400]}"
            for d in docs[:8]
        )
        try:
            batch = structured_invoke(
                role="grader",
                schema=GradeBatch,
                system=GRADER_SYSTEM,
                user=f"Query: {query}\n\nDocuments:\n{doc_summaries}\n\nScore each document 0-1.",
                fallback=GradeBatch(grades=[
                    GradeItem(doc_id=d["id"], score=d.get("relevance_score", 0.5), reason="fallback")
                    for d in graded
                ]),
            )
            score_map = {g.doc_id: g for g in batch.grades}
            llm_graded = []
            for d in docs:
                g = score_map.get(d.get("id"))
                if g and g.score >= 0.45:
                    llm_graded.append({
                        **d,
                        "relevance_score": round(g.score, 3),
                        "grade_reason": g.reason or "llm",
                    })
            if llm_graded:
                graded = sorted(llm_graded, key=lambda x: x["relevance_score"], reverse=True)
        except Exception:
            pass

    needs_rewrite = len(graded) < 1
    return {
        "graded_docs": graded,
        "retrieved_docs": [],  # clear accumulator pressure for next loop
        "needs_rewrite": needs_rewrite,
        "rewrite_feedback": "No sufficiently relevant documents" if needs_rewrite else "",
        "messages": [f"[Grader] Kept {len(graded)}/{len(docs)} docs; rewrite={needs_rewrite}"],
        "traces": [{"node": "grader", "kept": len(graded), "needs_rewrite": needs_rewrite}],
    }
