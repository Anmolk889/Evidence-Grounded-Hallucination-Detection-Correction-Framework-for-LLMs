"""Baseline hallucination detector: zero-shot LLM judgement with a lexical-heuristic fallback."""
from __future__ import annotations

from typing import Optional

from app.generation.llm import TASK_DETECT, BaseLLM, LLMError
from app.schemas import DETECTOR_LABELS, Detection
from app.utils.helpers import extract_json, get_logger
from app.utils.lexical import lexical_stance

logger = get_logger(__name__)
_STANCE_TO_LABEL = {"SUPPORTS": "SUPPORTED", "CONTRADICTS": "CONTRADICTED", "NEUTRAL": "UNSUPPORTED"}


def _normalise(probs: dict) -> dict:
    total = sum(max(0.0, v) for v in probs.values()) or 1.0
    return {k: round(max(0.0, v) / total, 4) for k, v in probs.items()}


class BaselineDetector:
    """Uses the LLM as a zero-shot judge when a real LLM is available; otherwise a transparent lexical heuristic."""

    name = "baseline"

    def __init__(self, llm: Optional[BaseLLM] = None):
        self.llm = llm

    def detect(self, claim_id: str, claim: str, context: str = "") -> Detection:
        if self.llm is not None and getattr(self.llm, "is_real", False):
            result = self._llm_detect(claim_id, claim, context)
            if result is not None:
                return result
        return self._heuristic_detect(claim_id, claim, context)

    def _llm_detect(self, claim_id: str, claim: str, context: str) -> Optional[Detection]:
        prompt = (
            f"{TASK_DETECT}\nYou judge whether a claim is factually supported.\n"
            f"Context (may be empty): {context or '(none)'}\nClaim: {claim}\n"
            'Reply ONLY with JSON: {"label": "SUPPORTED|UNSUPPORTED|CONTRADICTED", "confidence": <0..1>}. '
            "Use UNSUPPORTED when the context does not mention the claim (or when there is no context and you are unsure)."
        )
        try:
            data = extract_json(self.llm.generate(prompt, temperature=0.0, max_tokens=80))
        except LLMError:
            return None
        if not isinstance(data, dict) or str(data.get("label", "")).upper() not in DETECTOR_LABELS:
            return None
        label = str(data["label"]).upper()
        try:
            conf = min(1.0, max(0.34, float(data.get("confidence", 0.7))))
        except (TypeError, ValueError):
            conf = 0.7
        rest = (1 - conf) / 2
        probs = {l: (conf if l == label else rest) for l in DETECTOR_LABELS}
        return Detection(claim_id=claim_id, label=label, probabilities=_normalise(probs), confidence=round(conf, 4), backend="baseline-llm")

    def _heuristic_detect(self, claim_id: str, claim: str, context: str) -> Detection:
        if not context.strip():
            # Without any evidence a claim can neither be confirmed nor refuted: treat as unverified.
            probs = {"SUPPORTED": 0.25, "UNSUPPORTED": 0.6, "CONTRADICTED": 0.15}
            return Detection(claim_id=claim_id, label="UNSUPPORTED", probabilities=probs, confidence=0.6, backend="baseline-heuristic")
        st = lexical_stance(claim, context)
        probs = _normalise({"SUPPORTED": st.probs["entail"], "UNSUPPORTED": st.probs["neutral"], "CONTRADICTED": st.probs["contradict"]})
        label = _STANCE_TO_LABEL[st.label]
        return Detection(claim_id=claim_id, label=label, probabilities=probs, confidence=probs[label], backend="baseline-heuristic")
