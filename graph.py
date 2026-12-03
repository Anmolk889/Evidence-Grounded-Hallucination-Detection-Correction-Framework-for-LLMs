"""LangGraph workflow: generate -> extract_claims -> detect_hallucination -> retrieve_evidence -> verify_evidence
-> correct_response -> estimate_confidence -> finalize.

The same node functions also run through a plain sequential runner when LangGraph is not installed, so the
pipeline degrades gracefully.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, replace
from typing import Any, Callable, Dict, List, Optional, TypedDict

from app.claims.extractor import ClaimExtractor
from app.confidence.estimator import ConfidenceEstimator
from app.config import Settings, get_settings
from app.correction.corrector import CorrectionResult, ResponseCorrector
from app.detection.inference import HallucinationDetector
from app.generation.llm import BaseLLM, FallbackLLM, LLMError, build_generation_prompt, build_llm
from app.retrieval.vector_store import Retriever
from app.schemas import VERDICT_TO_STATUS, Claim, ClaimAnalysis, Detection, Evidence, Verification
from app.utils.helpers import get_logger
from app.verification.verifier import EvidenceVerifier

logger = get_logger(__name__)
SIMILARITY_ONLY_THRESHOLD = 0.3  # used only by the "no verification" ablation (similarity treated as proof)


@dataclass
class PipelineOptions:
    name: str = "proposed"
    use_claim_extraction: bool = True
    use_detector: bool = True
    use_rag: bool = True
    use_verification: bool = True
    use_confidence: bool = True
    correct: bool = True
    top_k: int = 5


class PipelineState(TypedDict, total=False):
    query: str
    response_override: Optional[str]
    original_response: str
    claims: List[Claim]
    provisional_evidence: Dict[str, List[Evidence]]
    detections: Dict[str, Detection]
    evidence: Dict[str, List[Evidence]]
    verifications: Dict[str, Verification]
    correction: CorrectionResult
    analyses: List[ClaimAnalysis]
    overall_confidence: float
    final_claim_checks: List[Dict[str, Any]]
    warnings: List[str]
    timings: Dict[str, float]
    result: Dict[str, Any]


class _NullRetriever:
    """Used when the knowledge base / index is unusable: retrieval returns nothing instead of crashing."""

    is_empty = True
    embedder_name = "none"

    def retrieve(self, query: str, top_k: Optional[int] = None) -> List[Evidence]:
        return []


class HallucinationPipeline:
    def __init__(
        self,
        settings: Optional[Settings] = None,
        options: Optional[PipelineOptions] = None,
        llm: Optional[BaseLLM] = None,
        retriever: Any = None,
        extractor: Optional[ClaimExtractor] = None,
        detector: Optional[HallucinationDetector] = None,
        verifier: Optional[EvidenceVerifier] = None,
        corrector: Optional[ResponseCorrector] = None,
        estimator: Optional[ConfidenceEstimator] = None,
        detector_backend: Optional[str] = None,
        verifier_backend: Optional[str] = None,
    ):
        self.settings = settings or get_settings()
        pc = self.settings.pipeline
        self.options = options or PipelineOptions(top_k=self.settings.retrieval.top_k, use_claim_extraction=pc.use_claim_extraction, use_detector=pc.use_detector, use_rag=pc.use_rag, use_verification=pc.use_verification, use_confidence=pc.use_confidence)
        self.init_warnings: List[str] = []
        self.llm = llm or self._safe_build_llm()
        self.retriever = retriever or self._safe_build_retriever()
        self.extractor = extractor or ClaimExtractor(self.llm, mode=self.settings.pipeline.claim_extraction_mode, max_claims=self.settings.pipeline.max_claims)
        self.detector = detector or HallucinationDetector(detector_backend or self.settings.detector.backend, self.settings, self.llm)
        self.verifier = verifier or EvidenceVerifier(verifier_backend, self.llm, self.settings)
        # Default to traceable extractive correction; do not trust an unconstrained rewrite.
        self.corrector = corrector or ResponseCorrector(self.llm, mode="extractive", verifier=self.verifier if self.options.use_verification and self.options.use_rag else None)
        self.estimator = estimator or ConfidenceEstimator(weights=self.settings.confidence.weights, min_relevance=self.settings.verifier.min_relevance)
        self.init_warnings += list(self.detector.warnings) + list(self.verifier.warnings)
        if not self.settings.demo_mode and self.options.use_detector and (detector_backend or self.settings.detector.backend) == "lora" and self.detector.name != "lora":
            raise RuntimeError("Requested LoRA detector unavailable; train and configure LORA_ADAPTER_PATH.")
        if not self.settings.demo_mode and self.options.use_verification and (verifier_backend or self.settings.verifier.backend) == "nli" and self.verifier.name != "nli":
            raise RuntimeError("Requested NLI verifier unavailable; check model installation.")
        self.graph = self._build_graph()

    # -- component builders -------------------------------------------------------------------------
    def _safe_build_llm(self) -> BaseLLM:
        try:
            llm = build_llm(self.settings)
        except LLMError as exc:
            if not self.settings.llm.fallback_to_mock:
                raise
            self.init_warnings.append(str(exc))
            llm = build_llm(self.settings, provider="mock")
        if isinstance(llm, FallbackLLM) and llm.using_fallback:
            self.init_warnings.append(f"LLM provider '{self.settings.llm.provider}' is unavailable; using the offline MockLLM (canned demo answers). Start Ollama or set LLM_PROVIDER in .env for real generation.")
        return llm

    def _safe_build_retriever(self):
        try:
            r = Retriever.from_settings(self.settings)
            if r.is_empty:
                self.init_warnings.append("The knowledge base is empty: add documents to data/knowledge_base and run scripts/build_vector_store.py.")
            return r
        except Exception as exc:
            if not self.settings.demo_mode and self.options.use_rag:
                raise RuntimeError("Required retrieval backend unavailable; install the embedding model and rebuild the index.") from exc
            self.init_warnings.append(f"Vector store unavailable ({exc}); retrieval is disabled.")
            return _NullRetriever()

    # -- nodes --------------------------------------------------------------------------------------
    def node_generate(self, state: PipelineState) -> Dict[str, Any]:
        if state.get("response_override") is not None:
            return {"original_response": state["response_override"]}
        try:
            text = self.llm.generate(build_generation_prompt(state["query"]))
        except LLMError as exc:
            return {"original_response": "", "warnings": state.get("warnings", []) + [f"Generation failed: {exc}"]}
        if not text.strip():
            return {"original_response": "", "warnings": state.get("warnings", []) + ["The LLM returned an empty response."]}
        return {"original_response": text.strip()}

    def node_extract_claims(self, state: PipelineState) -> Dict[str, Any]:
        claims = self.extractor.extract(state.get("original_response", ""), atomic=self.options.use_claim_extraction)
        warnings = list(state.get("warnings", []))
        if len(claims) >= self.extractor.max_claims:
            warnings.append("Claim extraction limit reached; some facts may not have been checked.")
        if state.get("original_response") and not claims:
            warnings.append("No check-worthy claims extracted; response is not verified.")
        return {"claims": claims, "warnings": warnings}

    def node_detect(self, state: PipelineState) -> Dict[str, Any]:
        claims = state.get("claims", [])
        provisional: Dict[str, List[Evidence]] = {}
        contexts: Dict[str, str] = {}
        if self.options.use_rag:
            for c in claims:
                ev = self.retriever.retrieve(c.claim, 3)
                provisional[c.claim_id] = ev
                contexts[c.claim_id] = " ".join(e.text for e in ev[:2])
        detections: Dict[str, Detection] = {}
        if self.options.use_detector:
            for d in self.detector.detect_claims(claims, contexts):
                detections[d.claim_id] = d
        return {"detections": detections, "provisional_evidence": provisional}

    def node_retrieve(self, state: PipelineState) -> Dict[str, Any]:
        evidence: Dict[str, List[Evidence]] = {}
        if self.options.use_rag:
            for c in state.get("claims", []):
                evidence[c.claim_id] = self.retriever.retrieve(c.claim, self.options.top_k)
        warnings = list(state.get("warnings", []))
        if self.options.use_rag and state.get("claims") and not any(evidence.values()):
            warnings.append("No evidence could be retrieved for any claim (empty or missing knowledge base).")
        return {"evidence": evidence, "warnings": warnings}

    def node_verify(self, state: PipelineState) -> Dict[str, Any]:
        claims, evidence = state.get("claims", []), state.get("evidence", {})
        out: Dict[str, Verification] = {}
        if self.options.use_verification and self.options.use_rag:
            for v in self.verifier.verify_claims(claims, evidence):
                out[v.claim_id] = v
        elif self.options.use_rag:  # ablation: similarity alone is (wrongly) treated as proof
            for c in claims:
                top = max((e.score for e in evidence.get(c.claim_id, [])), default=0.0)
                ids = [e.evidence_id for e in evidence.get(c.claim_id, [])[:1]]
                sup = top >= SIMILARITY_ONLY_THRESHOLD
                out[c.claim_id] = Verification(claim_id=c.claim_id, verdict="SUPPORTED" if sup else "INSUFFICIENT", confidence=round(min(1.0, top / 0.7), 4), support_probability=round(min(1.0, top / 0.7), 4), evidence_ids=ids if sup else [], rationale="similarity threshold only (no verification)", backend="similarity-only")
        else:  # ablation: no retrieval, rely on the detector alone
            det = state.get("detections", {})
            for c in claims:
                d = det.get(c.claim_id)
                verdict = {"SUPPORTED": "SUPPORTED", "CONTRADICTED": "CONTRADICTED"}.get(d.label if d else "", "INSUFFICIENT")
                out[c.claim_id] = Verification(claim_id=c.claim_id, verdict=verdict, confidence=d.confidence if d else 0.5, support_probability=d.probabilities.get("SUPPORTED", 0.0) if d else 0.0, evidence_ids=[], rationale="no retrieval: detector label only", backend="detector-only")
        return {"verifications": out}

    def node_correct(self, state: PipelineState) -> Dict[str, Any]:
        response = state.get("original_response", "")
        claims = state.get("claims", [])
        if not self.options.correct or not claims:
            return {"correction": CorrectionResult(corrected_response=response, method="none", changed=False)}
        res = self.corrector.correct(response, claims, list(state.get("verifications", {}).values()), state.get("evidence", {}))
        return {"correction": res}

    def node_reverify(self, state: PipelineState) -> Dict[str, Any]:
        corr = state.get("correction") or CorrectionResult(corrected_response=state.get("original_response", ""))
        if not (self.options.use_verification and self.options.use_rag):
            return {"final_claim_checks": []}
        checks = []
        # Verify each emitted action against the cited evidence, retaining the original claim IDs.
        evidence = state.get("evidence", {})
        for a in corr.actions:
            if a.action == "FLAGGED_UNVERIFIED":
                checks.append({"claim_id": a.claim_id, "claim": a.original, "verdict": "ABSTAINED", "support_score": 0.0, "evidence_ids": []})
                continue
            text = a.replacement if a.action == "REPLACED" else a.original
            pool = [e for e in evidence.get(a.claim_id, []) if e.evidence_id in a.evidence_ids]
            v = self.verifier.verify(a.claim_id, text, pool)
            checks.append({"claim_id": a.claim_id, "claim": text, "verdict": v.verdict, "support_score": v.support_probability if v.verdict == "SUPPORTED" else 0.0, "evidence_ids": v.evidence_ids, "backend": v.backend})
        failed = [c for c in checks if c["verdict"] not in ("SUPPORTED", "ABSTAINED")]
        if failed or (not checks and state.get("claims")):
            # One bounded fallback: regenerate with the conservative extractive strategy.
            corr = ResponseCorrector(mode="extractive", verifier=self.verifier).correct(state.get("original_response", ""), state.get("claims", []), list(state.get("verifications", {}).values()), evidence)
            # A failed final check must not be presented as a verified assertion.
            bad = {c["claim_id"] for c in failed}
            parts = []
            for a in corr.actions:
                if a.claim_id in bad:
                    a.action, a.replacement, a.evidence_ids = "FLAGGED_UNVERIFIED", "", []
                if a.action == "FLAGGED_UNVERIFIED":
                    parts.append(f'The statement "{a.original.rstrip(".")}" could not be verified from the available evidence.')
                else:
                    parts.append((a.replacement or a.original) + " " + " ".join(f"[{i}]" for i in a.evidence_ids))
            if bad:
                corr.corrected_response = " ".join(parts) or "No factual claim could be verified from the available evidence."
                corr.changed = True
                for c in checks:
                    if c["claim_id"] in bad:
                        c.update(verdict="ABSTAINED", support_score=0.0, evidence_ids=[])
            return {"correction": corr, "final_claim_checks": checks, "warnings": state.get("warnings", []) + ["Final verification was incomplete or failed; unverified claims are flagged."]}
        return {"final_claim_checks": checks}

    def node_confidence(self, state: PipelineState) -> Dict[str, Any]:
        claims = state.get("claims", [])
        ver, det, ev = state.get("verifications", {}), state.get("detections", {}), state.get("evidence", {})
        analyses: List[ClaimAnalysis] = []
        for c in claims:
            v, d, e = ver.get(c.claim_id), det.get(c.claim_id), ev.get(c.claim_id, [])
            status = VERDICT_TO_STATUS.get(v.verdict, "UNSUPPORTED") if v else (d.label if d else "UNSUPPORTED")
            if self.options.use_confidence:
                conf, signals = self.estimator.claim_confidence(d, e, v)
            else:
                conf, signals = (round(v.support_probability, 4) if v else 0.0), {}
            analyses.append(
                ClaimAnalysis(
                    claim_id=c.claim_id,
                    claim=c.claim,
                    source_sentence=c.source_sentence,
                    status=status,
                    detector_label=d.label if d else None,
                    verdict=v.verdict if v else None,
                    evidence=[x for x in e if (v is None or x.evidence_id in v.evidence_ids)] or e[:1],
                    confidence=conf,
                    signals=signals,
                    needs_correction=status != "SUPPORTED",
                    rationale=v.rationale if v else "",
                )
            )
        checks = state.get("final_claim_checks", [])
        if not self.options.use_confidence:
            overall = 0.0  # explicitly disabled, not an estimated probability
        elif self.options.use_rag and self.options.use_verification:
            # Missing checks and abstentions contribute zero; do not reward removals.
            overall = round(sum(c["support_score"] for c in checks) / max(len(analyses), len(checks), 1), 4)
        else:
            overall = self.estimator.response_confidence(analyses, ver) if self.options.use_confidence else (round(sum(a.confidence for a in analyses) / len(analyses), 4) if analyses else 0.0)
        return {"analyses": analyses, "overall_confidence": overall}

    def node_finalize(self, state: PipelineState) -> Dict[str, Any]:
        analyses = state.get("analyses", [])
        evidence_out: Dict[str, Dict[str, Any]] = {}
        for cid, items in state.get("evidence", {}).items():
            for e in items:
                entry = evidence_out.setdefault(e.evidence_id, {**e.model_dump(), "claim_ids": []})
                entry["claim_ids"].append(cid)
                entry["score"] = max(entry["score"], e.score)
        corr = state.get("correction") or CorrectionResult(corrected_response=state.get("original_response", ""))
        warnings = list(dict.fromkeys(self.init_warnings + state.get("warnings", []) + self.detector.warnings + self.verifier.warnings))
        if isinstance(self.llm, FallbackLLM) and self.llm.using_fallback:
            warnings.append("MockLLM fallback active; generated content is synthetic demo output.")
        if self.detector.name != "lora" and self.options.use_detector:
            warnings.append("No active LoRA detector; results use the reported baseline backend.")
        if self.options.use_verification and self.verifier.name != "nli":
            warnings.append("NLI verification not active; results use the reported verifier backend.")
        result = {
            "query": state.get("query", ""),
            "original_response": state.get("original_response", ""),
            "claims": [c.model_dump() for c in state.get("claims", [])],
            "hallucination_analysis": [a.model_dump() for a in analyses],
            "evidence": sorted(evidence_out.values(), key=lambda x: -x["score"]),
            "corrected_response": corr.corrected_response,
            "overall_confidence": state.get("overall_confidence", 0.0),
            "confidence_is_calibrated": False,
            "confidence_enabled": self.options.use_confidence,
            "final_claim_checks": state.get("final_claim_checks", []),
            "generation_used_override": state.get("response_override") is not None,
            "hallucination_detected": any(a.status != "SUPPORTED" for a in analyses),
            "corrections": [a.model_dump() for a in corr.actions],
            "verifications": [v.model_dump() for v in state.get("verifications", {}).values()],
            "warnings": warnings,
            "backends": {
                "llm": self.llm.name,
                "detector": self.detector.name if self.options.use_detector else "disabled",
                "verifier": self.verifier.name if self.options.use_verification else "disabled",
                "embedder": getattr(self.retriever, "embedder_name", "none") if self.options.use_rag else "disabled",
                "corrector": corr.method,
                "claim_extraction": "atomic" if self.options.use_claim_extraction else "sentence",
            },
            "pipeline": self.options.name,
            "timings": state.get("timings", {}),
            "demo_mode": self.settings.demo_mode,
        }
        return {"result": result}

    # -- graph --------------------------------------------------------------------------------------
    NODE_ORDER = ["generate", "extract_claims", "detect_hallucination", "retrieve_evidence", "verify_evidence", "correct_response", "reverify_response", "estimate_confidence", "finalize"]

    def _nodes(self) -> Dict[str, Callable[[PipelineState], Dict[str, Any]]]:
        raw = {
            "generate": self.node_generate,
            "extract_claims": self.node_extract_claims,
            "detect_hallucination": self.node_detect,
            "retrieve_evidence": self.node_retrieve,
            "verify_evidence": self.node_verify,
            "correct_response": self.node_correct,
            "reverify_response": self.node_reverify,
            "estimate_confidence": self.node_confidence,
            "finalize": self.node_finalize,
        }
        return {name: self._guard(name, fn) for name, fn in raw.items()}

    def _guard(self, name: str, fn: Callable[[PipelineState], Dict[str, Any]]):
        def wrapped(state: PipelineState) -> Dict[str, Any]:
            t0 = time.perf_counter()
            try:
                update = fn(state)
            except Exception as exc:  # a failing node must never crash the whole pipeline
                logger.exception("Pipeline node '%s' failed", name)
                update = {"warnings": state.get("warnings", []) + [f"Step '{name}' failed: {exc}"]}
            timings = dict(state.get("timings", {}))
            timings[name] = round(time.perf_counter() - t0, 4)
            update["timings"] = timings
            return update

        return wrapped

    def _build_graph(self):
        try:
            from langgraph.graph import END, START, StateGraph
        except Exception:
            logger.info("LangGraph not installed; using the sequential runner.")
            return None
        g = StateGraph(PipelineState)
        nodes = self._nodes()
        for name in self.NODE_ORDER:
            g.add_node(name, nodes[name])
        g.add_edge(START, self.NODE_ORDER[0])
        for a, b in zip(self.NODE_ORDER, self.NODE_ORDER[1:]):
            g.add_edge(a, b)
        g.add_edge(self.NODE_ORDER[-1], END)
        return g.compile()

    def run(self, query: str, response: Optional[str] = None) -> Dict[str, Any]:
        """Run the full pipeline. ``response`` lets you analyse an existing answer instead of generating one."""
        state: PipelineState = {"query": query, "response_override": response, "warnings": [], "timings": {}}
        if self.graph is not None:
            final = self.graph.invoke(state)
        else:
            final = dict(state)
            for name, fn in self._nodes().items():
                final.update(fn(final))
        return final["result"]


# ------------------------------------------------------------------------------------------- variants
ABLATIONS = ["full", "no_claim_extraction", "no_lora_detector", "no_verification", "no_confidence", "no_rag"]


def build_variant(name: str, settings: Optional[Settings] = None, llm: Optional[BaseLLM] = None, retriever: Any = None, **kwargs: Any) -> HallucinationPipeline:
    """Build the proposed system, the baseline, or one ablation variant that shares the same LLM / retriever."""
    settings = settings or get_settings()
    pc = settings.pipeline
    base = PipelineOptions(top_k=settings.retrieval.top_k, use_claim_extraction=pc.use_claim_extraction, use_detector=pc.use_detector, use_rag=pc.use_rag, use_verification=pc.use_verification, use_confidence=pc.use_confidence)
    common = dict(settings=settings, llm=llm, retriever=retriever, **kwargs)
    if name in ("proposed", "full"):
        return HallucinationPipeline(options=replace(base, name=name), **common)
    if name == "baseline":  # LLM -> RAG -> LLM verification -> correction
        opts = replace(base, name="baseline", use_claim_extraction=False, use_detector=False, use_confidence=False)
        return HallucinationPipeline(options=opts, verifier_backend="llm", **common)
    if name == "no_claim_extraction":
        return HallucinationPipeline(options=replace(base, name=name, use_claim_extraction=False), **common)
    if name == "no_lora_detector":
        p = HallucinationPipeline(options=replace(base, name=name), detector_backend="baseline", **common)
        return p
    if name == "no_verification":
        return HallucinationPipeline(options=replace(base, name=name, use_verification=False), **common)
    if name == "no_confidence":
        return HallucinationPipeline(options=replace(base, name=name, use_confidence=False), **common)
    if name == "no_rag":
        return HallucinationPipeline(options=replace(base, name=name, use_rag=False), **common)
    raise ValueError(f"Unknown pipeline variant '{name}'. Choose from: proposed, baseline, {', '.join(ABLATIONS)}")


_PIPELINE: Optional[HallucinationPipeline] = None


def get_pipeline(refresh: bool = False) -> HallucinationPipeline:
    global _PIPELINE
    if _PIPELINE is None or refresh:
        _PIPELINE = HallucinationPipeline()
    return _PIPELINE


def run_hallucination_pipeline(query: str, response: Optional[str] = None, pipeline: Optional[HallucinationPipeline] = None) -> Dict[str, Any]:
    """One-call API: query -> {original_response, claims, hallucination_analysis, evidence, corrected_response, overall_confidence, ...}."""
    if not query or not query.strip():
        raise ValueError("query must be a non-empty string")
    return (pipeline or get_pipeline()).run(query.strip(), response=response)
