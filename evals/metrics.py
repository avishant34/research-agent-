"""
Lightweight evaluation metrics (Ragas-inspired).
When ENABLE_RAGAS=true and ragas is installed, use full library.
Otherwise fall back to heuristic + LLM-based checks.
"""

from __future__ import annotations
from typing import List, Dict, Any, Optional
from schemas.state import FinalReport, Claim
from config.settings import settings


def compute_faithfulness(report: FinalReport, context_docs: List[Dict[str, Any]]) -> float:
    """
    Fraction of claims that are supported by the provided context.
    (Ragas Faithfulness ≈ this)
    """
    if not report.claims:
        return 1.0 if report.abstained else 0.0
    supported = sum(1 for c in report.claims if c.supported)
    return supported / len(report.claims)


def compute_citation_accuracy(report: FinalReport) -> float:
    """
    Fraction of claims that have at least one supporting_source_id
    and were marked supported by the auditor.
    """
    if not report.claims:
        return 1.0 if report.abstained else 0.0
    good = sum(
        1 for c in report.claims
        if c.supported and len(c.supporting_source_ids) > 0
    )
    return good / len(report.claims)


def compute_answer_relevancy(report: FinalReport, query: str) -> float:
    """
    Simple lexical overlap heuristic (replace with embedding cosine in prod).
    """
    if report.abstained:
        return 0.5
    answer_terms = set(report.answer.lower().split())
    query_terms = set(query.lower().split())
    if not query_terms:
        return 0.0
    overlap = len(answer_terms & query_terms) / len(query_terms)
    return min(1.0, overlap * 1.5)


def evaluate_report(
    report: FinalReport,
    query: str,
    context_docs: List[Dict[str, Any]],
) -> Dict[str, Any]:
    faithfulness = compute_faithfulness(report, context_docs)
    citation_acc = compute_citation_accuracy(report)
    relevancy = compute_answer_relevancy(report, query)

    passed = (
        faithfulness >= settings.faithfulness_threshold
        and citation_acc >= settings.citation_accuracy_threshold
    )

    return {
        "faithfulness": round(faithfulness, 3),
        "citation_accuracy": round(citation_acc, 3),
        "answer_relevancy": round(relevancy, 3),
        "thresholds": {
            "faithfulness": settings.faithfulness_threshold,
            "citation_accuracy": settings.citation_accuracy_threshold,
        },
        "passed": passed,
        "abstained": report.abstained,
        "overall_confidence": report.overall_confidence,
    }


def try_ragas_evaluate(report: FinalReport, query: str, contexts: List[str]) -> Optional[Dict]:
    """
    Optional full Ragas evaluation when the library is installed.
    """
    if not settings.enable_ragas:
        return None
    try:
        from ragas import evaluate
        from ragas.metrics import faithfulness, answer_relevancy, context_precision
        from datasets import Dataset

        data = {
            "question": [query],
            "answer": [report.answer],
            "contexts": [contexts],
            "ground_truth": [""],  # optional
        }
        ds = Dataset.from_dict(data)
        result = evaluate(ds, metrics=[faithfulness, answer_relevancy, context_precision])
        return dict(result)
    except Exception as e:
        return {"error": str(e), "note": "Install ragas + datasets for full metrics"}
