#!/usr/bin/env python3
"""
Production Multi-Agent Research Agent
=====================================
All production features:
1. Hybrid retrieval (Private KB + BM25 + Tavily + Pinecone/Weaviate hooks)
2. Real LLM + with_structured_output ready
3. PostgresSaver / Memory + Redis cache
4. LangSmith traces + Ragas-style metrics
5. Human-in-the-loop before Writer
6. Private KB priority + domain whitelist
7. Token/cost budget + max concurrency
"""

import json
import sys
import os

# Ensure package imports work
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.graph import run_research
from schemas.state import FinalReport


def pretty_print_report(report: FinalReport):
    print("\n" + "=" * 70)
    print("FINAL RESEARCH REPORT")
    print("=" * 70)
    print(f"\nAbstained : {report.abstained}")
    if report.abstain_reason:
        print(f"Reason    : {report.abstain_reason}")
    print(f"Confidence: {report.overall_confidence:.2f}")
    if report.limitations:
        print("Limitations:")
        for lim in report.limitations:
            print(f"  • {lim}")

    if report.evaluation:
        print("\n--- Evaluation (Ragas-style) ---")
        for k, v in report.evaluation.items():
            print(f"  {k}: {v}")

    if report.budget_summary:
        print("\n--- Budget ---")
        print(f"  tokens: {report.budget_summary.get('tokens_used')} / {report.budget_summary.get('max_tokens')}")
        print(f"  cost:   ${report.budget_summary.get('cost_usd')} / ${report.budget_summary.get('max_cost_usd')}")
        print(f"  calls:  {report.budget_summary.get('calls')}")

    print("\n--- Answer ---\n")
    print(report.answer)
    print("\n--- Verified Claims ---")
    for c in report.claims:
        status = "✅" if c.supported else "❌"
        print(f"{status} [{c.claim_id}] {c.text[:110]}... (conf={c.confidence:.2f})")
    print("\n--- Sources ---")
    for s in report.sources:
        priv = " [PRIVATE]" if s.source_type == "internal" else ""
        print(f"• {s.title}{priv}\n  {s.url}\n  credibility={s.credibility_score:.2f} | {s.date or 'n/a'}")
    print("=" * 70)


def main():
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
    else:
        query = "How to build a production multi-agent research system with LangGraph that minimizes hallucinations?"

    print(f"\n🔍 Research Query: {query}\n")
    print("Running production multi-agent pipeline...\n")

    result = run_research(query, thread_id="prod-demo-001")

    print("\n📋 Execution Trace:")
    for msg in result.get("messages", []):
        print(f"  {msg}")

    report = result.get("final_report")
    if report:
        pretty_print_report(report)
        with open("last_report.json", "w") as f:
            json.dump(report.model_dump(), f, indent=2, default=str)
        print("\n✅ Structured report saved to last_report.json")
    else:
        print("❌ No final report generated")
        # Check if interrupted for HITL
        if result.get("traces"):
            print("Traces:", json.dumps(result["traces"][-3:], indent=2, default=str))


if __name__ == "__main__":
    main()
