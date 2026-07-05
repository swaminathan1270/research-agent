from pydantic import BaseModel, Field
from typing import Optional, List


class ResearchRequest(BaseModel):
    query: str = Field(..., min_length=10, description="Research question to investigate")
    thread_id: Optional[str] = Field(None, description="Provide to resume an existing session")


class ApprovalRequest(BaseModel):
    decision: str = Field(..., pattern="^(approved|rejected)$")
    feedback: Optional[str] = Field(None, description="Optional notes for the final report")


class ResearchResponse(BaseModel):
    thread_id: str
    status: str   # "running" | "awaiting_approval" | "complete" | "error"
    query: Optional[str] = None
    quality_score: Optional[float] = None
    critique: Optional[str] = None
    summaries: Optional[List[str]] = None
    final_report: Optional[str] = None
    error: Optional[str] = None
    message: Optional[str] = None