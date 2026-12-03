"""Detection metrics: accuracy, per-class P/R/F1, macro-F1, confusion matrix (+ binary hallucination view)."""
from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np

from app.schemas import DETECTOR_LABELS


def compute_detection_metrics(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str] = tuple(DETECTOR_LABELS)) -> Dict[str, Any]:
    from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

    labels = list(labels)
    if len(y_true) == 0:
        return {"available": False, "reason": "no evaluation samples"}
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    macro = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    weighted = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    truth_bin = [t != "SUPPORTED" for t in y_true]
    pred_bin = [t != "SUPPORTED" for t in y_pred]
    bp, br, bf, _ = precision_recall_fscore_support(truth_bin, pred_bin, average="binary", zero_division=0)
    return {
        "available": True,
        "n_samples": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(macro[0]),
        "macro_recall": float(macro[1]),
        "macro_f1": float(macro[2]),
        "weighted_f1": float(weighted[2]),
        "per_class": {l: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])} for i, l in enumerate(labels)},
        "confusion_matrix": {"labels": labels, "matrix": cm.tolist()},
        "hallucination_binary": {"precision": float(bp), "recall": float(br), "f1": float(bf)},
    }


def evaluate_detector(detector, records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Run ``detector`` (anything with predict_proba(claims, contexts)) on labelled records."""
    if not records:
        return {"available": False, "reason": "no evaluation samples"}
    probs = np.asarray(detector.predict_proba([r["claim"] for r in records], [r.get("context", "") for r in records]))
    preds = [DETECTOR_LABELS[i] for i in probs.argmax(axis=1)]
    metrics = compute_detection_metrics([r["label"] for r in records], preds)
    metrics["predictions"] = preds
    metrics["prob_supported"] = probs[:, DETECTOR_LABELS.index("SUPPORTED")].tolist()
    return metrics
