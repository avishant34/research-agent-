"""Critic + citation auditor with passage-level evidence and contradiction detection."""

from __future__ import annotations
from typing import Dict, Any, List
from schemas.state import AgentState, Claim
from schemas.prompts import CRITIC_SYSTEM, CITATION_AUDITOR_SYSTEM
from schemas.llm_outputs import VerifiedClaimBatch, VerifiedClaimItem
from core.llm_utils import structured_invoke
from config.settings import settings


def _best_quote(claim_text: str, content: str, window: int = 180) -> str:
    content_l = content.lower()
    claim_l = claim_text.lower()
    # Prefer exact snippet
    snippet = claim_l[:80]
    idx = content_l.find(snippet[:40]) if len(snippet) >= 20 else -1
    if idx >= 0:
        start = max(0, idx - 20)
        return content[start : start + window].strip()
    words = [w for w in claim_l.split() if len(w) > 3][:5]
    for w in words:
        idx = content_l.find(w)
        if idx >= 0:
            start = max(0, idx - 40)
            return content[start : start + window].strip()
    return content[:window].strip()


def _heuristic_verify(claims, docs_by_id) -> tuple[list[Claim], list[str]]:
    verified: list[Claim] = []
    for claim in claims:
        supported = False
        note = "No supporting source found"
        src_ids: List[str] = []
        quote = None
        evid_sid = None
        for sid in claim.supporting_source_ids:
            doc = docs_by_id.get(sid)
            if not doc:
                continue
            content = doc.get("content") or ""
            content_l = content.lower()
            snippet = claim.text.lower()[:80]
            words = [w for w in claim.text.lower().split() if len(w) > 3][:8]
            hit = (snippet[:40] in content_l) if len(snippet) >= 20 else False
            hit = hit or (words and sum(1 for w in words if w in content_l) >= max(2, len(words) // 2))
            if hit:
                supported = True
                note = f"Verified in {doc.get('title', sid)}"
                src_ids = [sid]
                quote = _best_quote(claim.text, content)
                evid_sid = sid
                break
        verified.append(Claim(
            claim_id=claim.claim_id,
            text=claim.text,
            supported=supported,
            supporting_source_ids=src_ids if supported else [],
            confidence=claim.confidence if supported else max(0.1, claim.confidence * 0.3),
            verification_note=note,
            evidence_quote=quote,
            evidence_source_id=evid_sid,
        ))

    # Simple contradiction: opposing keywords across supported claims
    contradictions = []
    texts = [c.text.lower() for c in verified if c.supported]
    pairs = [("increase", "decrease"), ("always", "never"), ("required", "optional")]
    for a, b in pairs:
        has_a = any(a in t for t in texts)
        has_b = any(b in t for t in texts)
        if has_a and has_b:
            contradictions.append(f"Possible conflict between claims mentioning '{a}' vs '{b}'")
    return verified, contradictions


def critic_and_auditor(state: AgentState) -> Dict[str, Any]:
    claims = state.get("extracted_claims") or []
    docs_by_id = {d["id"]: d for d in (state.get("graded_docs") or [])}
    verified, contradictions = _heuristic_verify(claims, docs_by_id)

    # Prefer LLM path whenever not forced offline — also try in mock only for schema path skip
    use_llm = settings.llm_provider != "mock"
    if use_llm and claims:
        sources_ctx = "\n\n".join(
            f"[id={did}] {doc.get('title','')}: {(doc.get('content') or '')[:600]}"
            for did, doc in list(docs_by_id.items())[:8]
        )
        claims_ctx = "\n".join(
            f"claim_id={c.claim_id} | sources={c.supporting_source_ids} | {c.text}"
            for c in claims
        )
        try:
            batch = structured_invoke(
                role="critic",
                schema=VerifiedClaimBatch,
                system=(
                    f"{CRITIC_SYSTEM}\n{CITATION_AUDITOR_SYSTEM}\n"
                    "For each supported claim, set evidence_quote to the exact supporting span "
                    "and evidence_source_id to the source id. List contradictions if sources conflict."
                ),
                user=f"Claims:\n{claims_ctx}\n\nSources:\n{sources_ctx}",
                fallback=VerifiedClaimBatch(
                    claims=[
                        VerifiedClaimItem(
                            claim_id=c.claim_id,
                            text=c.text,
                            supported=c.supported,
                            supporting_source_ids=c.supporting_source_ids,
                            confidence=c.confidence,
                            verification_note=c.verification_note or "",
                            evidence_quote=c.evidence_quote,
                            evidence_source_id=c.evidence_source_id,
                        )
                        for c in verified
                    ],
                    contradictions=contradictions,
                ),
            )
            if batch.claims:
                verified = [
                    Claim(
                        claim_id=item.claim_id,
                        text=item.text,
                        supported=item.supported,
                        supporting_source_ids=item.supporting_source_ids if item.supported else [],
                        confidence=item.confidence,
                        verification_note=item.verification_note,
                        evidence_quote=item.evidence_quote,
                        evidence_source_id=item.evidence_source_id,
                    )
                    for item in batch.claims
                ]
                contradictions = batch.contradictions or contradictions
        except Exception:
            pass

    # Prefer higher-credibility sources when contradiction flagged: demote lower-cred claims
    if contradictions and docs_by_id:
        def cred(c: Claim) -> float:
            ids = c.supporting_source_ids or ([c.evidence_source_id] if c.evidence_source_id else [])
            scores = [float(docs_by_id.get(i, {}).get("credibility", 0.5)) for i in ids if i]
            return max(scores) if scores else 0.5
        for c in verified:
            if c.supported and cred(c) < 0.6 and contradictions:
                c.confidence = min(c.confidence, 0.45)
                c.verification_note = (c.verification_note or "") + " | low-cred under contradiction"

    good = [c for c in verified if c.supported]
    return {
        "verified_claims": good,
        "citation_audit_passed": len(good) > 0,
        "contradictions": contradictions,
        "messages": [f"[Critic+Auditor] {len(good)}/{len(claims)} supported; contradictions={len(contradictions)}"],
        "traces": [{
            "node": "critic_auditor",
            "total_claims": len(claims),
            "supported": len(good),
            "contradictions": contradictions,
        }],
    }
