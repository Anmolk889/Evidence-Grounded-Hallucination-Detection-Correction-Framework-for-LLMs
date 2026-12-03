import math

from app.confidence.estimator import ConfidenceEstimator, brier_score, expected_calibration_error
from app.schemas import Detection, Evidence, Verification


def det(p):
    return Detection(claim_id="C1", label="SUPPORTED", probabilities={"SUPPORTED": p, "UNSUPPORTED": (1 - p) / 2, "CONTRADICTED": (1 - p) / 2}, confidence=p)


def ver(p, per=None):
    return Verification(claim_id="C1", verdict="SUPPORTED", confidence=p, support_probability=p, per_evidence=per or [{"evidence_id": "a", "verdict": "SUPPORTS"}])


def test_default_weighted_formula():
    est = ConfidenceEstimator({"detector": 0.25, "retrieval": 0.25, "verification": 0.30, "agreement": 0.20})
    ev = [Evidence(evidence_id="a", text="t", score=0.7)]  # relevance 1.0
    score, sig = est.claim_confidence(det(0.8), ev, ver(0.9))
    assert abs(score - (0.25 * 0.8 + 0.25 * 1.0 + 0.30 * 0.9 + 0.20 * 1.0)) < 1e-3
    assert set(sig) == {"detector", "retrieval", "verification", "agreement"}


def test_weights_are_configurable_and_renormalised_when_signal_missing():
    est = ConfidenceEstimator({"detector": 1.0, "retrieval": 0.0, "verification": 0.0, "agreement": 0.0})
    assert est.claim_confidence(det(0.4), [], ver(0.9))[0] == 0.4
    est2 = ConfidenceEstimator({"detector": 0.5, "retrieval": 0.0, "verification": 0.5, "agreement": 0.0})
    assert abs(est2.claim_confidence(None, [], ver(0.8))[0] - 0.8) < 1e-6  # detector ablated -> renormalised


def test_no_evidence_lowers_confidence():
    est = ConfidenceEstimator()
    weak = Verification(claim_id="C1", verdict="INSUFFICIENT", confidence=0.9, support_probability=0.0)
    assert est.claim_confidence(det(0.2), [], weak)[0] < 0.2


def test_brier_and_ece_known_values():
    assert brier_score([1.0, 0.0], [1, 0]) == 0.0
    assert abs(brier_score([0.5, 0.5], [1, 0]) - 0.25) < 1e-12
    ece, bins = expected_calibration_error([0.9, 0.9, 0.9, 0.9], [1, 1, 1, 0], n_bins=10)
    assert abs(ece - 0.15) < 1e-9 and bins[0]["count"] == 4
    perfect, _ = expected_calibration_error([1.0, 0.0], [1, 0])
    assert perfect == 0.0
    assert math.isnan(brier_score([], []))
