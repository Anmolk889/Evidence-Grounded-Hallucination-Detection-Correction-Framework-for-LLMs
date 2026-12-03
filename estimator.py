"""Confidence estimation (weighted evidence signals) and calibration metrics (Brier score, ECE)."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from app.config import get_settings
from app.retrieval.vector_store import score_to_relevance
from app.schemas import ClaimAnalysis, Detection, Evidence, Verification
from app.utils.helpers import clamp

DEFAULT_WEIGHTS = {"detector": 0.25, "retrieval": 0.25, "verification": 0.30, "agreement": 0.20}


class ConfidenceEstimator:
    """Claim confidence = estimated probability that the ORIGINAL claim is supported by evidence:

        conf = w_d * P_detector(SUPPORTED) + w_r * retrieval relevance + w_v * P_verifier(SUPPORTS) + w_a * evidence agreement

    Weights are configurable (configs/config.yaml or CONF_W_* env vars) and re-normalised over the signals that are
    available (e.g. when the detector is ablated)."""

    def __init__(self, weights: Optional[Dict[str, float]] = None, min_relevance: Optional[float] = None):
        w = dict(DEFAULT_WEIGHTS)
        w.update(weights or get_settings().confidence.weights)
        self.weights = {k: max(0.0, float(v)) for k, v in w.items()}
        self.min_relevance = get_settings().verifier.min_relevance if min_relevance is None else min_relevance

    def signals(self, detection: Optional[Detection], evidence: List[Evidence], verification: Optional[Verification]) -> Dict[str, Optional[float]]:
        sig: Dict[str, Optional[float]] = {"detector": None, "retrieval": None, "verification": None, "agreement": None}
        if detection is not None:
            sig["detector"] = clamp(detection.probabilities.get("SUPPORTED", 0.0))
        sig["retrieval"] = score_to_relevance(max((e.score for e in evidence), default=0.0))
        if verification is not None:
            sig["verification"] = clamp(verification.support_probability)
            per = verification.per_evidence
            if per:
                considered = [p for p in per if p.get("evidence_id")]
                supporting = sum(1 for p in considered if p.get("verdict") == "SUPPORTS")
                sig["agreement"] = supporting / max(1, len(considered))
        return sig

    def claim_confidence(self, detection: Optional[Detection], evidence: List[Evidence], verification: Optional[Verification]) -> Tuple[float, Dict[str, float]]:
        sig = self.signals(detection, evidence, verification)
        avail = {k: v for k, v in sig.items() if v is not None and self.weights.get(k, 0) > 0}
        total = sum(self.weights[k] for k in avail)
        if not avail or total == 0:
            return 0.0, {k: v for k, v in sig.items() if v is not None}
        score = sum(self.weights[k] * v for k, v in avail.items()) / total
        return round(clamp(score), 4), {k: round(v, 4) for k, v in avail.items()}

    def response_confidence(self, analyses: Sequence[ClaimAnalysis], verifications: Dict[str, Verification]) -> float:
        """Mean evidence-support score; unverified or contradicted claims contribute zero.

        This is an uncalibrated heuristic, not a probability of truth.
        """
        if not analyses:
            return 0.0
        return round(float(np.mean([a.confidence if a.status == "SUPPORTED" else 0.0 for a in analyses])), 4)


# --------------------------------------------------------------------------- calibration metrics
def brier_score(probs: Sequence[float], labels: Sequence[int]) -> float:
    p, y = np.asarray(probs, dtype=float), np.asarray(labels, dtype=float)
    if len(p) == 0:
        return float("nan")
    return float(np.mean((p - y) ** 2))


def expected_calibration_error(probs: Sequence[float], labels: Sequence[int], n_bins: int = 10) -> Tuple[float, List[Dict[str, float]]]:
    """Equal-width-bin ECE for binary events. Returns (ECE, reliability bins)."""
    p, y = np.asarray(probs, dtype=float), np.asarray(labels, dtype=float)
    if len(p) == 0:
        return float("nan"), []
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece, bins = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p >= lo) & ((p < hi) if hi < 1.0 else (p <= hi))
        if not mask.any():
            continue
        conf, acc, w = float(p[mask].mean()), float(y[mask].mean()), float(mask.mean())
        ece += w * abs(acc - conf)
        bins.append({"bin_low": float(lo), "bin_high": float(hi), "count": int(mask.sum()), "mean_confidence": conf, "accuracy": acc})
    return float(ece), bins
