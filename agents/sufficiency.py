"""Gap / sufficiency checker — decide write vs more research vs abstain."""

from __future__ import annotations
from typing import Dict, Any
from schemas.state import AgentState
from schemas.llm_outputs import SufficiencyResult
from core.llm_utils import structured_invoke
from config.settings import settings


def sufficiency_node(state: AgentState) -> Dict[str, Any]:
    query = state["query"]
    claims = state.get("verified_claims") or []
    notes = state.get("research_notes") or []
    attempts = int(state.get("retrieval_attempts") or 0)
    max_attempts = int(state.get("max_iterations") or 8)

    n_claims = len(claims)
    avg_conf = (sum(c.confidence for c in claims) / n_claims) if n_claims else 0.0

    # Heuristic baseline
    gaps = []
    if n_claims == 0:
        gaps.append("No verified claims found")
    if n_claims < 2:
        gaps.append("Fewer than 2 supported claims")
    if avg_conf < 0.5 and n_claims > 0:
        gaps.append("Low average claim confidence")

    if n_claims == 0:
        rec, sufficient, cov = "abstain", False, 0.0
    elif n_claims >= 2 and avg_conf >= 0.55:
        rec, sufficient, cov = "write", True, min(1.0, 0.4 + n_claims * 0.15 + avg_conf * 0.3)
    elif attempts < min(3, max_attempts):
        rec, sufficient, cov = "research_more", False, max(0.2, avg_conf)
        if not gaps:
            gaps.append("Coverage incomplete — need more evidence")
    else:
        rec, sufficient, cov = ("write" if n_claims else "abstain"), bool(n_claims), avg_conf

    result = SufficiencyResult(
        sufficient=sufficient,
        gaps=gaps,
        coverage_score=round(cov, 3),
        recommendation=rec,
    )

    if settings.llm_provider != "mock" and (claims or notes):
        claims_txt = "\n".join(f"- {c.text} (conf={c.confidence})" for c in claims[:12])
        try:
            result = structured_invoke(
                role="critic",
                schema=SufficiencyResult,
                system=(
                    "Judge whether verified claims sufficiently answer the user query. "
                    "If gaps remain and more research could help, recommendation=research_more. "
                    "If evidence is too weak, recommendation=abstain. Else write."
                ),
                user=f"Query: {query}\n\nVerified claims:\n{claims_txt}\n\nAttempts: {attempts}",
                fallback=result,
            )
        except Exception:
            pass

    return {
        "sufficient": result.sufficient,
        "gaps": result.gaps,
        "needs_rewrite": result.recommendation == "research_more",
        "rewrite_feedback": "; ".join(result.gaps) if result.gaps else "",
        "messages": [
            f"[Sufficiency] rec={result.recommendation} coverage={result.coverage_score} gaps={len(result.gaps)}"
        ],
        "traces": [{
            "node": "sufficiency",
            "recommendation": result.recommendation,
            "coverage": result.coverage_score,
            "gaps": result.gaps,
        }],
        "_sufficiency_rec": result.recommendation,  # used by router edge via state
    }
