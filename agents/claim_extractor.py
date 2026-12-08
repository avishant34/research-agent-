"""Claim extractor with optional evidence quotes."""

from __future__ import annotations
import uuid
from typing import Dict, Any
from schemas.state import AgentState, Claim
from schemas.prompts import CLAIM_EXTRACTOR_SYSTEM
from schemas.llm_outputs import ExtractedClaimBatch, ExtractedClaimItem
from core.llm_utils import structured_invoke
from config.settings import settings


def _heuristic_claims(docs) -> list[Claim]:
    claims: list[Claim] = []
    for doc in docs:
        # Skip low-quality web fallbacks without real content signals
        if doc.get("source_type") == "web" and float(doc.get("credibility", 0.5)) < 0.5:
            content = doc.get("content") or ""
            if "simulated" in content.lower() or "set tavily" in content.lower():
                continue
        content = doc.get("content") or ""
        parts = [s.strip() for s in content.replace(". ", ".\n").split("\n") if len(s.strip()) > 40]
        for sent in parts[:3]:
            quote = sent[:180]
            claims.append(Claim(
                claim_id=str(uuid.uuid4())[:8],
                text=sent,
                supported=False,
                supporting_source_ids=[doc["id"]],
                confidence=float(doc.get("relevance_score", 0.5)),
                evidence_quote=quote,
                evidence_source_id=doc["id"],
            ))
    return claims


def extract_claims(state: AgentState) -> Dict[str, Any]:
    docs = state.get("graded_docs") or []
    # Enrich from research notes facts if present
    notes = state.get("research_notes") or []
    claims = _heuristic_claims(docs)

    for note in notes:
        for fact in (note.get("key_facts") or [])[:5]:
            if len(fact) < 40:
                continue
            sids = note.get("source_ids") or []
            claims.append(Claim(
                claim_id=str(uuid.uuid4())[:8],
                text=fact[:500],
                supported=False,
                supporting_source_ids=sids[:3],
                confidence=float(note.get("confidence", 0.5)),
                evidence_quote=fact[:180],
                evidence_source_id=sids[0] if sids else None,
            ))

    if settings.llm_provider != "mock" and docs:
        ctx = "\n\n".join(
            f"[id={d['id']}] {d.get('title','')}: {(d.get('content') or '')[:500]}"
            for d in docs[:6]
        )
        try:
            batch = structured_invoke(
                role="researcher",
                schema=ExtractedClaimBatch,
                system=CLAIM_EXTRACTOR_SYSTEM + "\nInclude evidence_quote as exact supporting span.",
                user=f"Query: {state['query']}\n\nSources:\n{ctx}",
                fallback=ExtractedClaimBatch(claims=[
                    ExtractedClaimItem(
                        text=c.text,
                        source_ids=c.supporting_source_ids,
                        confidence=c.confidence,
                        evidence_quote=c.evidence_quote,
                    )
                    for c in claims
                ]),
            )
            if batch.claims:
                claims = [
                    Claim(
                        claim_id=str(uuid.uuid4())[:8],
                        text=item.text,
                        supported=False,
                        supporting_source_ids=item.source_ids,
                        confidence=item.confidence,
                        evidence_quote=item.evidence_quote,
                        evidence_source_id=item.source_ids[0] if item.source_ids else None,
                    )
                    for item in batch.claims
                    if item.text.strip()
                ]
        except Exception:
            pass

    # Dedupe by normalized text
    seen = set()
    unique = []
    for c in claims:
        key = c.text.lower()[:100]
        if key not in seen:
            seen.add(key)
            unique.append(c)

    return {
        "extracted_claims": unique,
        "messages": [f"[ClaimExtractor] {len(unique)} claims"],
        "traces": [{"node": "claim_extractor", "num_claims": len(unique)}],
    }
