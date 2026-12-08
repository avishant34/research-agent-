"""Compress graded docs into research notes (token control)."""

from __future__ import annotations
from typing import Dict, Any, List
from schemas.state import AgentState
from schemas.llm_outputs import ResearchNoteOut
from core.llm_utils import structured_invoke
from config.settings import settings


def compress_notes_node(state: AgentState) -> Dict[str, Any]:
    docs = state.get("graded_docs") or []
    sub_q = state.get("current_sub_query") or state["query"]

    if not docs:
        return {
            "research_notes": [],
            "messages": ["[Compress] no graded docs"],
            "traces": [{"node": "compress", "notes": 0}],
        }

    # Heuristic compression
    facts: List[str] = []
    source_ids: List[str] = []
    for d in docs[:6]:
        content = (d.get("content") or "").strip()
        cl = content.lower()
        if "simulated live search" in cl or "set tavily" in cl:
            continue
        if d.get("source_type") == "web" and float(d.get("credibility", 0.5)) < 0.5:
            continue
        if content:
            facts.append(content[:200])
            source_ids.append(d["id"])
    summary = f"Findings for '{sub_q}': " + " | ".join(facts[:3])
    note = {
        "sub_query": sub_q,
        "summary": summary[:800],
        "key_facts": facts[:8],
        "source_ids": source_ids,
        "confidence": float(sum(d.get("relevance_score", 0.5) for d in docs) / max(len(docs), 1)),
    }

    if settings.llm_provider != "mock":
        ctx = "\n\n".join(
            f"[{d['id']}] {(d.get('content') or '')[:400]}" for d in docs[:5]
        )
        try:
            out = structured_invoke(
                role="researcher",
                schema=ResearchNoteOut,
                system="Compress sources into a short research note. Keep only factual points. Cite source ids.",
                user=f"Sub-query: {sub_q}\n\nSources:\n{ctx}",
                fallback=ResearchNoteOut(
                    summary=note["summary"],
                    key_facts=note["key_facts"],
                    source_ids=note["source_ids"],
                    confidence=note["confidence"],
                ),
            )
            note = {
                "sub_query": sub_q,
                "summary": out.summary,
                "key_facts": out.key_facts,
                "source_ids": out.source_ids,
                "confidence": out.confidence,
            }
        except Exception:
            pass

    return {
        "research_notes": [note],
        "messages": [f"[Compress] note for: {sub_q[:60]}"],
        "traces": [{"node": "compress", "sub_query": sub_q, "facts": len(note["key_facts"])}],
    }
