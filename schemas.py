"""Pydantic data structures shared by every module of the framework."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

# Labels used by the detector / fact-localisation layer.
DETECTOR_LABELS = ["SUPPORTED", "UNSUPPORTED", "CONTRADICTED"]
LABEL2ID = {label: i for i, label in enumerate(DETECTOR_LABELS)}
ID2LABEL = {i: label for label, i in LABEL2ID.items()}
# Labels used by the evidence verifier.
VERDICTS = ["SUPPORTED", "CONTRADICTED", "INSUFFICIENT"]
VERDICT_TO_STATUS = {"SUPPORTED": "SUPPORTED", "CONTRADICTED": "CONTRADICTED", "INSUFFICIENT": "UNSUPPORTED"}


class Claim(BaseModel):
    claim_id: str
    claim: str
    source_sentence: str
    sentence_index: int = 0
    claim_type: str = "factual"


class Evidence(BaseModel):
    evidence_id: str
    text: str
    source: str = ""
    document: str = ""
    page: int = 1
    chunk_id: int = 0
    score: float = 0.0
    metadata: Dict[str, Any] = Field(default_factory=dict)


class Detection(BaseModel):
    claim_id: str
    label: str
    probabilities: Dict[str, float]
    confidence: float
    backend: str = "unknown"


class Verification(BaseModel):
    claim_id: str
    verdict: str  # SUPPORTED | CONTRADICTED | INSUFFICIENT
    confidence: float  # confidence in the verdict itself
    support_probability: float  # estimated P(claim is supported by the evidence)
    evidence_ids: List[str] = Field(default_factory=list)
    rationale: str = ""
    per_evidence: List[Dict[str, Any]] = Field(default_factory=list)
    backend: str = "unknown"


class ClaimAnalysis(BaseModel):
    claim_id: str
    claim: str
    source_sentence: str = ""
    status: str  # SUPPORTED | UNSUPPORTED | CONTRADICTED
    detector_label: Optional[str] = None
    verdict: Optional[str] = None
    evidence: List[Evidence] = Field(default_factory=list)
    confidence: float = 0.0  # estimated probability that the ORIGINAL claim is supported
    signals: Dict[str, float] = Field(default_factory=dict)
    needs_correction: bool = False
    rationale: str = ""
