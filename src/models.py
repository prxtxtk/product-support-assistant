"""Shared state and data models for the multi-agent support pipeline."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, TypedDict


@dataclass
class DocumentChunk:
    """A section-aware text passage extracted from a support document."""
    chunk_id: str
    doc_name: str
    doc_type: str  # "manual", "faq", "warranty", "bulletin", "other"
    page: int
    section: str
    text: str

    @property
    def citation(self) -> str:
        return f"[{self.doc_name} | Page {self.page} | {self.section}]"

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["citation"] = self.citation
        return data


@dataclass
class RetrievedPassage:
    """A retrieved chunk paired with its BM25 relevance score."""
    chunk: DocumentChunk
    score: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk.chunk_id,
            "doc_name": self.chunk.doc_name,
            "doc_type": self.chunk.doc_type,
            "page": self.chunk.page,
            "section": self.chunk.section,
            "citation": self.chunk.citation,
            "score": round(self.score, 4),
            "text": self.chunk.text,
        }


class SupportState(TypedDict, total=False):
    """State passed across Triage -> Troubleshooting -> Policy Reviewer -> Revision Loop in LangGraph."""
    # Inputs
    user_query: str
    simulate_unsupported_promise: bool
    llm_provider: str  # "offline", "gemini", "openai", "ollama"
    llm_model: Optional[str]
    ollama_base_url: Optional[str]

    # Triage Agent outputs
    triage_category: str
    triage_severity: str
    error_codes: List[str]
    request_type: str
    is_safety_hazard: bool
    e05_persistent: bool
    mentions_commercial_use: bool
    mentions_out_of_warranty: bool
    detected_age_months: Optional[float]
    mentions_unauthorized_mod: bool
    triage_summary: str
    retrieval_queries: List[str]

    # Troubleshooting & Revision Agent outputs
    retrieved_troubleshooting: List[Dict[str, Any]]
    original_draft: str
    troubleshooting_draft: str
    troubleshooting_citations: List[str]
    draft_contains_replacement_promise: bool
    troubleshooting_evidence_sufficient: bool
    revision_count: int
    policy_feedback: List[str]

    # Policy Reviewer outputs
    retrieved_policy: List[Dict[str, Any]]
    review_verdict: str  # "APPROVED", "NEEDS_REVISION", "CORRECTED", "ESCALATED"
    policy_violations: List[str]
    contradictions: List[Dict[str, str]]
    review_notes: str
    final_response: str
    final_citations: List[str]
    escalation_ticket: Optional[Dict[str, Any]]

    # Diagnostics & Audit trace
    llm_warnings: List[str]
    agent_trace: List[Dict[str, Any]]
    total_duration_ms: float
