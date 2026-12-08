import os
os.environ["LLM_PROVIDER"] = "mock"
os.environ["ENABLE_HITL"] = "false"
os.environ.pop("RESEARCH_API_KEY", None)

from fastapi.testclient import TestClient
from api.server import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_root():
    r = client.get("/")
    assert r.status_code == 200


def test_research_endpoint():
    r = client.post("/research", json={
        "query": "How to reduce hallucinations in LangGraph agents?"
    })
    assert r.status_code == 200
    data = r.json()
    assert data["status"] in ("completed", "interrupted", "error")
    assert data["thread_id"]


def test_stream_endpoint():
    r = client.post("/research/stream", json={
        "query": "LangGraph citation audit"
    })
    assert r.status_code == 200
    assert "complete" in r.text or "start" in r.text
