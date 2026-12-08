"""Pydantic schemas for structured LLM agent outputs."""

from __future__ import annotations
from typing import List, Optional, Literal
from pydantic import BaseModel, Field


class IntentResult(BaseModel):
    intent: Literal["research", "chitchat", "refuse"] = "research"
    reason: str = ""
    refined_query: Optional[str] = None


class PlannedResearch(BaseModel):
    original_query: str
    sub_questions: List[str] = Field(default_factory=list)
    research_strategy: str = ""
    max_retries: int = 3


class GradeItem(BaseModel):
    doc_id: str
    score: float = Field(ge=0.0, le=1.0)
    reason: str = ""


class GradeBatch(BaseModel):
    grades: List[GradeItem] = Field(default_factory=list)


class ExtractedClaimItem(BaseModel):
    text: str
    source_ids: List[str] = Field(default_factory=list)
    confidence: float = Field(default=0.6, ge=0.0, le=1.0)
    evidence_quote: Optional[str] = None


class ExtractedClaimBatch(BaseModel):
    claims: List[ExtractedClaimItem] = Field(default_factory=list)


class VerifiedClaimItem(BaseModel):
    claim_id: str
    text: str
    supported: bool
    supporting_source_ids: List[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    verification_note: str = ""
    evidence_quote: Optional[str] = None
    evidence_source_id: Optional[str] = None


class VerifiedClaimBatch(BaseModel):
    claims: List[VerifiedClaimItem] = Field(default_factory=list)
    contradictions: List[str] = Field(default_factory=list)


class RewriteResult(BaseModel):
    rewritten_query: str
    rationale: str = ""


class SufficiencyResult(BaseModel):
    sufficient: bool
    gaps: List[str] = Field(default_factory=list)
    coverage_score: float = Field(default=0.5, ge=0.0, le=1.0)
    recommendation: str = ""  # write | research_more | abstain


class ResearchNoteOut(BaseModel):
    summary: str
    key_facts: List[str] = Field(default_factory=list)
    source_ids: List[str] = Field(default_factory=list)
    confidence: float = 0.5
