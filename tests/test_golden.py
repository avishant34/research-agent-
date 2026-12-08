import os
import json
os.environ["LLM_PROVIDER"] = "mock"
os.environ["ENABLE_HITL"] = "false"

from pathlib import Path
from core.graph import run_research

GOLDEN = json.loads(
    (Path(__file__).resolve().parents[1] / "evals" / "golden_set.json").read_text()
)


def test_golden_set():
    for case in GOLDEN:
        result = run_research(case["query"], thread_id=f"golden-{case['id']}")
        report = result.get("final_report")
        assert report is not None, case["id"]
        if case.get("expect_intent") == "chitchat":
            assert report.intent == "chitchat" or "Hello" in report.answer
            continue
        if case.get("should_not_abstain"):
            assert report.abstained is False, case["id"]
            text = report.answer.lower()
            for m in case.get("must_mention") or []:
                assert m.lower() in text or any(m.lower() in c.text.lower() for c in report.claims), (
                    case["id"], m
                )
