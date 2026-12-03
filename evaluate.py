"""Run the evaluation suite and write metrics / figures to results/.

    python scripts/evaluate.py --what all
    python scripts/evaluate.py --what ablation --max-examples 15

DEFAULT DATA IS THE SYNTHETIC DEMO SET - metrics computed on it are smoke-test numbers, NOT benchmark results.
For real results run the Colab notebook (RAGTruth) or pass --dataset ragtruth.
"""
import argparse
import json

try:
    import _bootstrap  # noqa: F401  (adds the project root to sys.path when run as a script)
except ImportError:  # imported as a package module
    pass
import pandas as pd

from app.evaluation import compare_systems, evaluate_detector, evaluate_retrieval, run_ablation
from app.evaluation.end_to_end import flatten_comparison
from app.evaluation.plots import plot_confusion_matrix, plot_reliability, plot_system_comparison
from app.utils.demo_data import build_demo_records, build_e2e_examples, build_retrieval_eval, split_by_fact
from app.utils.helpers import PROJECT_ROOT, write_json
from app.workflow.graph import build_variant

M = PROJECT_ROOT / "results" / "metrics"
F = PROJECT_ROOT / "results" / "figures"
NOTICE = "Computed on SYNTHETIC demo data generated from the bundled sample knowledge base; not a real-world benchmark."


def eval_detection(pipeline, dataset: str):
    from scripts.train_detector import load_splits

    splits, name = load_splits(dataset, 1000)
    res = evaluate_detector(pipeline.detector, splits["test"])
    if res.get("available"):
        cm = res["confusion_matrix"]
        plot_confusion_matrix(cm["matrix"], cm["labels"], F / "detector_confusion_matrix.png", f"Detector: {pipeline.detector.name}")
    res.pop("predictions", None)
    res.pop("prob_supported", None)
    res.update({"dataset": name, "detector_backend": pipeline.detector.name})
    write_json(res, M / "detection_metrics.json")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--what", choices=["all", "retrieval", "detection", "e2e", "ablation"], default="all")
    ap.add_argument("--dataset", choices=["demo", "ragtruth"], default="demo", help="dataset for detection metrics")
    ap.add_argument("--max-examples", type=int, default=None)
    a = ap.parse_args()

    pipe = build_variant("proposed")
    print("Backends -> detector:", pipe.detector.name, "| verifier:", pipe.verifier.name, "| embedder:", getattr(pipe.retriever, "embedder_name", "none"), "| llm:", pipe.llm.name)
    print(NOTICE, "\n")
    out = {}
    if a.what in ("all", "retrieval"):
        out["retrieval"] = evaluate_retrieval(pipe.retriever, build_retrieval_eval())
        write_json(out["retrieval"], M / "retrieval_metrics.json")
        print("RETRIEVAL", json.dumps(out["retrieval"], indent=1))
    if a.what in ("all", "detection"):
        out["detection"] = eval_detection(pipe, a.dataset)
        d = out["detection"]
        print("DETECTION", {k: d.get(k) for k in ("dataset", "detector_backend", "n_samples", "accuracy", "macro_f1", "hallucination_binary")})
    if a.what in ("all", "e2e"):
        comp = compare_systems(build_e2e_examples(), names=["baseline", "proposed"], max_examples=a.max_examples)
        write_json(comp, M / "baseline_vs_proposed.json")
        rows = flatten_comparison(comp)
        print("\nBASELINE vs PROPOSED\n", pd.DataFrame(rows).round(3).to_string(index=False))
        if rows:
            plot_system_comparison(rows, F / "baseline_vs_proposed.png", title="Baseline vs proposed (synthetic demo data)")
            cal = comp["systems"]["proposed"]["calibration"]
            plot_reliability(cal["bins"], F / "reliability_proposed.png")
            write_json(cal, M / "calibration_proposed.json")
            print("CALIBRATION (proposed)", {k: cal[k] for k in ("n_claims", "brier", "ece")})
    if a.what in ("all", "ablation"):
        abl = run_ablation(build_e2e_examples(), max_examples=a.max_examples)
        write_json(abl, M / "ablation.json")
        rows = flatten_comparison(abl)
        print("\nABLATION\n", pd.DataFrame(rows).round(3).to_string(index=False))
        if rows:
            plot_system_comparison(rows, F / "ablation.png", title="Ablation study (synthetic demo data)")
    print("\nMetrics written to results/metrics/, figures to results/figures/.")


if __name__ == "__main__":
    main()
