"""FastAPI server with auth, rate limit, research, resume, stream."""

from __future__ import annotations
import os
import sys
import uuid
import time
import secrets
from collections import defaultdict
from typing import Optional, Dict, Any, List
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from fastapi import FastAPI, HTTPException, Header, Request, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
import json

from config.settings import settings
from core.graph import run_research, build_research_graph
from core.budget import get_budget, reset_budget
from tools.pinecone_store import get_pinecone_store, seed_pinecone_from_local
from schemas.state import FinalReport

app = FastAPI(
    title="Production Multi-Agent Research Agent",
    version="2.0.0",
    description="Grounded multi-agent research with parallel fan-out, sufficiency checks, HITL",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------- Auth & rate limit ----------
API_KEY = os.environ.get("RESEARCH_API_KEY", "")
_RATE: Dict[str, list] = defaultdict(list)
RATE_LIMIT = int(os.environ.get("RATE_LIMIT_PER_MIN", "30"))


def _client_id(request: Request, x_api_key: Optional[str], x_tenant_id: Optional[str]) -> str:
    return x_tenant_id or x_api_key or (request.client.host if request.client else "anon")


async def require_auth(
    request: Request,
    x_api_key: Optional[str] = Header(default=None),
    x_tenant_id: Optional[str] = Header(default=None),
):
    if API_KEY:
        if not x_api_key or not secrets.compare_digest(x_api_key, API_KEY):
            raise HTTPException(status_code=401, detail="Invalid or missing API key")
    cid = _client_id(request, x_api_key, x_tenant_id)
    now = time.time()
    window = _RATE[cid]
    _RATE[cid] = [t for t in window if now - t < 60]
    if len(_RATE[cid]) >= RATE_LIMIT:
        raise HTTPException(status_code=429, detail="Rate limit exceeded")
    _RATE[cid].append(now)
    return {"tenant_id": x_tenant_id or "default", "client_id": cid}


class ResearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    thread_id: Optional[str] = None
    enable_hitl: Optional[bool] = None
    tenant_id: Optional[str] = None


class ResumeRequest(BaseModel):
    thread_id: str
    approved: bool = True
    feedback: Optional[str] = None
    tenant_id: Optional[str] = None


class ResearchResponse(BaseModel):
    thread_id: str
    status: str
    report: Optional[Dict[str, Any]] = None
    interrupt_payload: Optional[Dict[str, Any]] = None
    messages: List[str] = []
    evaluation: Optional[Dict[str, Any]] = None
    budget: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    error_type: Optional[str] = None


def _serialize_report(report: Optional[FinalReport]) -> Optional[Dict]:
    return report.model_dump() if report else None


@app.get("/health")
def health():
    store = get_pinecone_store()
    return {
        "status": "ok",
        "timestamp": datetime.utcnow().isoformat(),
        "pinecone_ready": store.ready,
        "llm_provider": settings.llm_provider,
        "hitl_enabled": settings.enable_hitl,
        "auth_required": bool(API_KEY),
    }


@app.get("/ready")
def ready():
    store = get_pinecone_store()
    checks = {
        "pinecone": store.ready or settings.llm_provider == "mock",
        "llm_configured": bool(
            settings.openai_api_key or settings.anthropic_api_key or settings.llm_provider == "mock"
        ),
        "checkpointer": True,
    }
    ok = all(checks.values())
    return JSONResponse(status_code=200 if ok else 503, content={"ready": ok, "checks": checks})


@app.post("/research", response_model=ResearchResponse)
def research(req: ResearchRequest, auth=Depends(require_auth)):
    thread_id = req.thread_id or f"api-{uuid.uuid4().hex[:12]}"
    tenant_id = req.tenant_id or auth["tenant_id"]
    original_hitl = settings.enable_hitl
    if req.enable_hitl is not None:
        settings.enable_hitl = bool(req.enable_hitl)
    try:
        reset_budget()
        result = run_research(req.query, thread_id=thread_id, tenant_id=tenant_id)
        report = result.get("final_report")
        status = "completed" if report else ("error" if result.get("error") else "interrupted")
        return ResearchResponse(
            thread_id=thread_id,
            status=status,
            report=_serialize_report(report),
            messages=result.get("messages") or [],
            evaluation=report.evaluation if report else None,
            budget=report.budget_summary if report else get_budget().summary(),
            error=result.get("error"),
            error_type=result.get("error_type"),
        )
    except Exception as e:
        name = type(e).__name__
        if "Interrupt" in name:
            return ResearchResponse(
                thread_id=thread_id,
                status="interrupted",
                interrupt_payload={"message": "Human review required", "detail": str(e)[:500]},
            )
        raise HTTPException(status_code=500, detail=str(e)[:800])
    finally:
        settings.enable_hitl = original_hitl


@app.post("/research/resume", response_model=ResearchResponse)
def research_resume(req: ResumeRequest, auth=Depends(require_auth)):
    tenant_id = req.tenant_id or auth["tenant_id"]
    try:
        result = run_research(
            query="",
            thread_id=req.thread_id,
            tenant_id=tenant_id,
            resume={"approved": req.approved, "feedback": req.feedback},
        )
        report = result.get("final_report")
        return ResearchResponse(
            thread_id=req.thread_id,
            status="completed" if report else "error",
            report=_serialize_report(report),
            messages=result.get("messages") or [],
            evaluation=report.evaluation if report else None,
            budget=report.budget_summary if report else get_budget().summary(),
            error=result.get("error"),
            error_type=result.get("error_type"),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)[:800])


@app.post("/research/stream")
def research_stream(req: ResearchRequest, auth=Depends(require_auth)):
    """NDJSON stream of node traces then final report."""
    thread_id = req.thread_id or f"api-{uuid.uuid4().hex[:12]}"
    tenant_id = req.tenant_id or auth["tenant_id"]

    def gen():
        reset_budget()
        yield json.dumps({"event": "start", "thread_id": thread_id}) + "\n"
        try:
            result = run_research(req.query, thread_id=thread_id, tenant_id=tenant_id)
            for msg in result.get("messages") or []:
                yield json.dumps({"event": "message", "data": msg}) + "\n"
            for tr in result.get("traces") or []:
                yield json.dumps({"event": "trace", "data": tr}) + "\n"
            report = result.get("final_report")
            yield json.dumps({
                "event": "complete",
                "status": "completed" if report else "error",
                "report": _serialize_report(report),
                "error": result.get("error"),
                "error_type": result.get("error_type"),
            }) + "\n"
        except Exception as e:
            yield json.dumps({"event": "error", "error": str(e), "error_type": "fatal"}) + "\n"

    return StreamingResponse(gen(), media_type="application/x-ndjson")


@app.post("/admin/pinecone/seed")
def admin_seed(auth=Depends(require_auth)):
    store = get_pinecone_store()
    if not store.ready:
        raise HTTPException(503, "Pinecone not ready")
    return {"status": "ok", "upserted": seed_pinecone_from_local()}


@app.get("/admin/pinecone/status")
def admin_pinecone(auth=Depends(require_auth)):
    store = get_pinecone_store()
    info = {"ready": store.ready, "index": settings.pinecone_index}
    if store.ready and store.index:
        try:
            info["stats"] = store.index.describe_index_stats()
        except Exception as e:
            info["stats_error"] = str(e)
    return info


@app.get("/")
def root():
    return {
        "service": "Production Multi-Agent Research Agent",
        "version": "2.0.0",
        "docs": "/docs",
        "endpoints": [
            "POST /research",
            "POST /research/resume",
            "POST /research/stream",
            "POST /admin/pinecone/seed",
        ],
    }


def main():
    import uvicorn
    uvicorn.run(
        "api.server:app",
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", "8000")),
        reload=os.environ.get("RELOAD", "false").lower() == "true",
    )


if __name__ == "__main__":
    main()
