"""Final writer — grounded report or abstain, with evidence quotes."""

from __future__ import annotations
from typing import Dict, Any
from schemas.state import AgentState, FinalReport, Source


def writer_node(state: AgentState) -> Dict[str, Any]:
    verified = state.get("verified_claims") or []
    graded = state.get("graded_docs") or []
    query = state["query"]
    gaps = state.get("gaps") or []
    contradictions = state.get("contradictions") or []

    sources: list[Source] = []
    seen = set()
    for doc in graded:
        did = doc.get("id")
        if did in seen:
            continue
        seen.add(did)
        sources.append(Source(
            title=doc.get("title") or "Untitled",
            url=doc.get("url") or "",
            date=doc.get("date"),
            snippet=(doc.get("content") or "")[:280] + ("..." if len(doc.get("content") or "") > 280 else ""),
            credibility_score=float(doc.get("credibility", 0.5)),
            source_type=doc.get("source_type") or "web",
        ))

    if not verified:
        reason = state.get("error") or (
            "After retrieval, grading, claim extraction and citation audit, "
            "no supported claims remained."
        )
        if state.get("budget_exceeded"):
            reason = "Token/cost budget exhausted before sufficient evidence was gathered."
        if gaps:
            reason = reason + " Gaps: " + "; ".join(gaps)
        report = FinalReport(
            answer="I don't have sufficient information in the retrieved sources to answer this query reliably.",
            claims=[],
            sources=sources,
            overall_confidence=0.15,
            limitations=["No verified claims could be extracted from available sources."] + gaps,
            abstained=True,
            abstain_reason=reason,
            gaps=gaps,
            intent=state.get("intent"),
        )
        return {
            "final_report": report,
            "messages": ["[Writer] ABSTAINED — insufficient grounded evidence"],
            "traces": [{"node": "writer", "abstained": True}],
        }

    parts = [f"**Answer to:** {query}\n"]
    for i, claim in enumerate(verified, 1):
        refs = ", ".join(claim.supporting_source_ids)
        line = f"{i}. {claim.text} [{refs}]"
        if claim.evidence_quote:
            line += f'\n   > "{claim.evidence_quote[:160]}"'
        parts.append(line)
    if contradictions:
        parts.append("\n**Possible contradictions**")
        for c in contradictions:
            parts.append(f"- {c}")
    parts.append("\n---\n**Sources**")
    for s in sources:
        parts.append(f"- [{s.title}]({s.url}) ({s.date or 'n/a'}) — credibility {s.credibility_score:.2f}")

    overall = sum(c.confidence for c in verified) / max(len(verified), 1)
    limitations = list(gaps)
    if overall < 0.7:
        limitations.append("Low-to-medium confidence — human review recommended.")
    if len(verified) < 3:
        limitations.append("Limited number of verified claims.")
    if contradictions:
        limitations.append("Contradictions detected across sources — prefer higher-credibility citations.")
    if state.get("hitl_feedback"):
        limitations.append(f"Human feedback: {state['hitl_feedback']}")

    report = FinalReport(
        answer="\n".join(parts),
        claims=verified,
        sources=sources,
        overall_confidence=round(overall, 3),
        limitations=limitations,
        abstained=False,
        gaps=gaps,
        intent=state.get("intent"),
    )
    return {
        "final_report": report,
        "messages": [f"[Writer] {len(verified)} claims, confidence={overall:.2f}"],
        "traces": [{"node": "writer", "confidence": overall, "num_claims": len(verified)}],
    }
