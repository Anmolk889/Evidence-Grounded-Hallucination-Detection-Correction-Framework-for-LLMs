"""Train a hallucination detector.

    python scripts/train_detector.py --backend sklearn                 # CPU, seconds, synthetic demo data
    python scripts/train_detector.py --backend lora --dataset ragtruth # needs a GPU (or lots of patience); see the Colab notebook
"""
import argparse
import json

try:
    import _bootstrap  # noqa: F401  (adds the project root to sys.path when run as a script)
except ImportError:  # imported as a package module
    pass
from app.config import get_settings
from app.evaluation.detection_metrics import evaluate_detector
from app.utils.demo_data import build_demo_records, split_by_fact
from app.utils.helpers import PROJECT_ROOT, resolve_path, write_json


def load_splits(dataset: str, max_per_label: int):
    if dataset == "ragtruth":
        try:
            from app.utils.ragtruth import load_ragtruth

            return load_ragtruth(max_per_label=max_per_label), "RAGTruth (sentence-level)"
        except Exception as exc:
            raise RuntimeError("RAGTruth is required for --dataset ragtruth. Use --dataset demo explicitly for synthetic tests.") from exc
    return split_by_fact(build_demo_records()), "SYNTHETIC demo data (not a benchmark)"


def train_sklearn(dataset: str = "demo", quiet: bool = False):
    from app.detection.classifier import SklearnDetector

    splits, name = load_splits(dataset, 1500)
    det = SklearnDetector().fit(splits["train"])
    path = det.save(resolve_path(get_settings().detector.sklearn_path))
    metrics = evaluate_detector(det, splits["test"])
    metrics.pop("predictions", None)
    metrics.pop("prob_supported", None)
    metrics["dataset"] = name
    write_json(metrics, PROJECT_ROOT / "results" / "metrics" / "detector_sklearn.json")
    if not quiet:
        print(f"saved {path}\ndataset: {name}")
        print(json.dumps({k: metrics.get(k) for k in ("n_samples", "accuracy", "macro_f1")}, indent=2))
    return det, metrics


def train_lora(dataset: str, epochs: float, output_dir: str, base_model: str, max_per_label: int):
    from app.detection.classifier import LoraDetector, train_lora_detector

    splits, name = load_splits(dataset, max_per_label)
    summary = train_lora_detector(splits["train"], splits["validation"], base_model=base_model, output_dir=output_dir, epochs=epochs)
    det = LoraDetector(output_dir)
    metrics = evaluate_detector(det, splits["test"])
    metrics.pop("predictions", None)
    metrics.pop("prob_supported", None)
    metrics["dataset"] = name
    metrics["training"] = summary
    write_json(metrics, PROJECT_ROOT / "results" / "metrics" / "detector_lora.json")
    print(json.dumps({k: metrics.get(k) for k in ("n_samples", "accuracy", "macro_f1")}, indent=2))
    print(f"Adapter saved to {output_dir}. Set LORA_ADAPTER_PATH={output_dir} in .env to use it.")


if __name__ == "__main__":
    cfg = get_settings().detector
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend", choices=["sklearn", "lora"], default="sklearn")
    ap.add_argument("--dataset", choices=["demo", "ragtruth"], default="demo")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--output-dir", default="models/lora_detector")
    ap.add_argument("--base-model", default=cfg.base_model)
    ap.add_argument("--max-per-label", type=int, default=1500)
    a = ap.parse_args()
    if a.backend == "sklearn":
        train_sklearn(a.dataset)
    else:
        train_lora(a.dataset, a.epochs, a.output_dir, a.base_model, a.max_per_label)
