"""Matplotlib figures for the evaluation results (saved as PNG)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def plot_confusion_matrix(matrix: Sequence[Sequence[int]], labels: Sequence[str], path: str | Path, title: str = "Detector confusion matrix") -> Path:
    m = np.asarray(matrix)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    im = ax.imshow(m, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=25, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, int(m[i, j]), ha="center", va="center", color="white" if m[i, j] > m.max() / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def plot_reliability(bins: List[Dict[str, Any]], path: str | Path, title: str = "Confidence reliability diagram") -> Path:
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="perfect calibration")
    if bins:
        ax.plot([b["mean_confidence"] for b in bins], [b["accuracy"] for b in bins], "o-", label="model")
    ax.set_xlabel("Mean predicted confidence")
    ax.set_ylabel("Observed fraction supported")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def plot_system_comparison(rows: List[Dict[str, Any]], path: str | Path, metrics: Sequence[str] = ("hallucination_rate_after", "factuality_after", "gold_error_removed"), title: str = "System comparison") -> Path:
    fig, ax = plt.subplots(figsize=(1.6 * max(4, len(rows)) + 2, 4))
    width = 0.8 / len(metrics)
    x = np.arange(len(rows))
    for k, m in enumerate(metrics):
        vals = [0.0 if (r[m] is None or (isinstance(r[m], float) and np.isnan(r[m]))) else r[m] for r in rows]
        ax.bar(x + k * width, vals, width, label=m.replace("_", " "))
    ax.set_xticks(x + width * (len(metrics) - 1) / 2, [r["system"] for r in rows], rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_title(title)
    ax.legend(fontsize=7)
    fig.tight_layout()
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p
