"""Unified hallucination detector: LoRA transformer -> sklearn model -> LLM/heuristic baseline (automatic fallback chain)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from app.config import Settings, get_settings
from app.detection.baseline import BaselineDetector
from app.generation.llm import BaseLLM
from app.schemas import DETECTOR_LABELS, Claim, Detection
from app.utils.helpers import get_logger, resolve_path

logger = get_logger(__name__)


class HallucinationDetector:
    """``backend``: auto | lora | sklearn | baseline. ``auto`` picks the best backend that is available."""

    def __init__(self, backend: str = "auto", settings: Optional[Settings] = None, llm: Optional[BaseLLM] = None):
        self.settings = settings or get_settings()
        self.requested = backend
        self.baseline = BaselineDetector(llm)
        self.model: Any = None
        self.backend = "baseline"
        self.warnings: List[str] = []
        self._load(backend)

    # -- loading ------------------------------------------------------------------------------------
    def _load(self, backend: str) -> None:
        cfg = self.settings.detector
        if backend in ("auto", "lora"):
            adapter = resolve_path(cfg.adapter_path)
            if adapter and adapter.exists():
                try:
                    from app.detection.classifier import LoraDetector

                    self.model = LoraDetector(adapter, base_model=cfg.base_model, max_length=None)
                    self.backend = "lora"
                    return
                except Exception as exc:
                    self.warnings.append(f"LoRA adapter could not be loaded ({str(exc)[:160]}).")
            elif backend == "lora":
                self.warnings.append(f"LoRA adapter not found at '{cfg.adapter_path}'. Train it with the Colab notebook and set LORA_ADAPTER_PATH.")
        if backend in ("auto", "sklearn", "lora"):
            sk = resolve_path(cfg.sklearn_path)
            if sk and sk.exists():
                try:
                    from app.detection.classifier import SklearnDetector

                    self.model = SklearnDetector.load(sk)
                    self.backend = "sklearn"
                    return
                except Exception as exc:
                    self.warnings.append(f"sklearn detector could not be loaded ({str(exc)[:160]}).")
            elif backend == "sklearn":
                self.warnings.append(f"sklearn detector not found at '{cfg.sklearn_path}'. Run: python scripts/train_detector.py")
        self.backend = "baseline"
        for w in self.warnings:
            logger.warning(w)

    @property
    def name(self) -> str:
        return self.backend

    # -- inference ----------------------------------------------------------------------------------
    def predict_proba(self, claims: Sequence[str], contexts: Sequence[str]) -> np.ndarray:
        if self.model is not None:
            return self.model.predict_proba(list(claims), list(contexts))
        rows = [self.baseline.detect(str(i), c, ctx).probabilities for i, (c, ctx) in enumerate(zip(claims, contexts))]
        return np.array([[r[l] for l in DETECTOR_LABELS] for r in rows])

    def detect(self, claim_id: str, claim: str, context: str = "") -> Detection:
        if self.model is None:
            return self.baseline.detect(claim_id, claim, context)
        try:
            probs = self.model.predict_proba([claim], [context])[0]
        except Exception as exc:
            msg = f"Detector backend '{self.backend}' failed ({exc}); using the baseline detector."
            if msg not in self.warnings:
                self.warnings.append(msg)
                logger.warning(msg)
            return self.baseline.detect(claim_id, claim, context)
        idx = int(np.argmax(probs))
        return Detection(
            claim_id=claim_id,
            label=DETECTOR_LABELS[idx],
            probabilities={l: round(float(p), 4) for l, p in zip(DETECTOR_LABELS, probs)},
            confidence=round(float(probs[idx]), 4),
            backend=self.backend,
        )

    def detect_claims(self, claims: List[Claim], contexts: Dict[str, str]) -> List[Detection]:
        return [self.detect(c.claim_id, c.claim, contexts.get(c.claim_id, "")) for c in claims]
