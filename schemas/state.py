"""
Typed State for the Multi-Agent Research System.
"""

from __future__ import annotations
from typing import Annotated, List, Optional, Dict, Any, Literal
from typing_extensions import TypedDict
import operator
from pydantic import BaseModel, Field
from datetime import datetime


class Source(BaseModel):
    title: str
    url: str
    date: Optional[str] = None
    snippet: str
    credibility_score: float = Field(ge=0.0, le=1.0)
    source_type: Literal["primary", "secondary", "web", "internal"] = "web"


class Claim(BaseModel):
    claim_id: str
    text: str
    supported: bool
    supporting_source_ids: List[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    verification_note: Optional[str] = None
    # Passage-level evidence
    evidence_quote: Optional[str] = None
    evidence_source_id: Optional[str] = None


class ResearchPlan(BaseModel):
    original_query: str
    rewritten_queries: List[str] = Field(default_factory=list)
    sub_questions: List[str] = Field(default_factory=list)
    research_strategy: str = ""
    max_retries: int = 3


class FinalReport(BaseModel):
    answer: str
    claims: List[Claim]
    sources: List[Source]
    overall_confidence: float = Field(ge=0.0, le=1.0)
    limitations: List[str] = Field(default_factory=list)
    abstained: bool = False
    abstain_reason: Optional[str] = None
    generated_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
    evaluation: Optional[Dict[str, Any]] = None
    budget_summary: Optional[Dict[str, Any]] = None
    intent: Optional[str] = None
    gaps: List[str] = Field(default_factory=list)


class ResearchNote(BaseModel):
    """Compressed research note from a sub-query."""
    sub_query: str
    summary: str
    key_facts: List[str] = Field(default_factory=list)
    source_ids: List[str] = Field(default_factory=list)
    confidence: float = 0.5


class AgentState(TypedDict):
    query: str
    thread_id: str
    tenant_id: str

    # Intent routing
    intent: str  # research | chitchat | refuse

    plan: Optional[ResearchPlan]
    current_sub_query: str
    sub_queries: List[str]

    # Parallel research accumulation
    retrieved_docs: Annotated[List[Dict[str, Any]], operator.add]
    graded_docs: List[Dict[str, Any]]
    research_notes: Annotated[List[Dict[str, Any]], operator.add]
    retrieval_attempts: Annotated[int, operator.add]

    extracted_claims: List[Claim]
    verified_claims: List[Claim]
    citation_audit_passed: bool
    contradictions: List[str]
    gaps: List[str]
    sufficient: bool

    needs_rewrite: bool
    rewrite_feedback: str
    iteration: int
    max_iterations: int

    hitl_approved: bool
    hitl_feedback: Optional[str]

    final_report: Optional[FinalReport]
    messages: Annotated[List[str], operator.add]
    traces: Annotated[List[Dict[str, Any]], operator.add]
    error: Optional[str]
    error_type: Optional[str]  # retryable | fatal | budget | validation
    budget_exceeded: bool
