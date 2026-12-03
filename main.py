"""FastAPI backend.  Run:  uvicorn api.main:app --reload --port 8000   (interactive docs at /docs)"""
from __future__ import annotations

import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import FastAPI, HTTPException  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from app import __version__  # noqa: E402
from app.generation.llm import LLMError, build_generation_prompt  # noqa: E402
from app.workflow.graph import HallucinationPipeline, build_variant  # noqa: E402

app = FastAPI(title="Evidence-Grounded Hallucination Detection & Correction API", version=__version__)
_lock = threading.Lock()
_pipelines: Dict[str, HallucinationPipeline] = {}


def pipeline_for(variant: str = "proposed") -> HallucinationPipeline:
    with _lock:
        if variant not in _pipelines:
            try:
                _pipelines[variant] = build_variant(variant)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc))
        return _pipelines[variant]


# ----------------------------------------------------------------------------------------- schemas
class GenerateRequest(BaseModel):
    query: str = Field(..., min_length=1, examples=["Who discovered penicillin?"])


class DetectRequest(BaseModel):
    response: Optional[str] = Field(None, description="Text to analyse (claims are extracted from it).")
    claims: Optional[List[str]] = Field(None, description="Alternatively, pass claims directly.")
    context: Optional[str] = Field(None, description="Evidence text; if omitted the knowledge base is searched.")


class VerifyRequest(BaseModel):
    claims: Optional[List[str]] = None
    response: Optional[str] = None
    top_k: Optional[int] = Field(None, ge=1, le=20)


class CorrectRequest(BaseModel):
    response: str = Field(..., min_length=1)
    query: str = ""


class PipelineRequest(BaseModel):
    query: str = Field(..., min_length=1, examples=["Who discovered penicillin?"])
    response: Optional[str] = Field(None, description="Analyse this answer instead of generating one.")
    variant: str = Field("proposed", description="proposed | baseline | no_rag | no_verification | ...")


def _claims_from(p: HallucinationPipeline, response: Optional[str], claims: Optional[List[str]]):
    from app.schemas import Claim

    if claims:
        return [Claim(claim_id=f"C{i}", claim=c, source_sentence=c, sentence_index=i - 1) for i, c in enumerate(claims, 1)]
    if response and response.strip():
        return p.extractor.extract(response, atomic=True)
    raise HTTPException(status_code=422, detail="Provide either 'response' or 'claims'.")


# ---------------------------------------------------------------------------------------- endpoints
@app.get("/")
def root() -> Dict[str, Any]:
    return {"name": app.title, "version": __version__, "docs": "/docs", "endpoints": ["/health", "/generate", "/detect", "/verify", "/correct", "/pipeline"]}


@app.get("/health")
def health() -> Dict[str, Any]:
    try:
        p = pipeline_for("proposed")
    except HTTPException:
        raise
    except Exception as exc:
        return {"status": "degraded", "error": str(exc)}
    return {
        "status": "ok",
        "version": __version__,
        "demo_mode": p.settings.demo_mode,
        "llm": p.llm.name,
        "llm_is_real": p.llm.is_real,
        "detector": p.detector.name,
        "verifier": p.verifier.name,
        "embedder": getattr(p.retriever, "embedder_name", "none"),
        "indexed_chunks": len(p.retriever.store) if hasattr(p.retriever, "store") else 0,
        "langgraph": p.graph is not None,
        "warnings": p.init_warnings,
    }


@app.post("/generate")
def generate(req: GenerateRequest) -> Dict[str, Any]:
    p = pipeline_for()
    try:
        text = p.llm.generate(build_generation_prompt(req.query))
    except LLMError as exc:
        raise HTTPException(status_code=503, detail=f"LLM unavailable: {exc}")
    return {"query": req.query, "response": text, "llm": p.llm.name, "warnings": p.init_warnings}


@app.post("/detect")
def detect(req: DetectRequest) -> Dict[str, Any]:
    p = pipeline_for()
    claims = _claims_from(p, req.response, req.claims)
    out = []
    for c in claims:
        ctx = req.context if req.context is not None else " ".join(e.text for e in p.retriever.retrieve(c.claim, 2)[:2])
        out.append({"claim": c.model_dump(), "detection": p.detector.detect(c.claim_id, c.claim, ctx).model_dump()})
    return {"detector": p.detector.name, "results": out}


@app.post("/verify")
def verify(req: VerifyRequest) -> Dict[str, Any]:
    p = pipeline_for()
    claims = _claims_from(p, req.response, req.claims)
    evidence = {c.claim_id: p.retriever.retrieve(c.claim, req.top_k) for c in claims}
    ver = p.verifier.verify_claims(claims, evidence)
    return {
        "verifier": p.verifier.name,
        "results": [{"claim": c.model_dump(), "verification": v.model_dump(), "evidence": [e.model_dump() for e in evidence[c.claim_id]]} for c, v in zip(claims, ver)],
    }


@app.post("/correct")
def correct(req: CorrectRequest) -> Dict[str, Any]:
    p = pipeline_for()
    res = p.run(req.query or "(no query)", response=req.response)
    keys = ["original_response", "corrected_response", "corrections", "hallucination_analysis", "overall_confidence", "warnings", "backends"]
    return {k: res[k] for k in keys}


@app.post("/pipeline")
def run_pipeline(req: PipelineRequest) -> Dict[str, Any]:
    p = pipeline_for(req.variant)
    try:
        return p.run(req.query, response=req.response)
    except Exception as exc:  # the pipeline guards every node, so this is an unexpected failure
        raise HTTPException(status_code=500, detail=f"Pipeline error: {exc}")
