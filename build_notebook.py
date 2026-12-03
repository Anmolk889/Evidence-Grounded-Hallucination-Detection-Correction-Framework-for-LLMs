"""Regenerate notebooks/complete_lora_training_and_evaluation.ipynb.

The notebook embeds a compressed copy of the project source (app/, configs/, scripts/, data/) so that it can be uploaded to
Google Colab on its own and still run top to bottom. When it is executed inside the project checkout (VS Code / Jupyter) the
embedded copy is ignored and the checkout is used.

    python scripts/build_notebook.py
"""
import base64
import io
import zipfile
from pathlib import Path

try:
    import _bootstrap  # noqa: F401
except ImportError:
    pass
import nbformat as nbf

from app.utils.helpers import PROJECT_ROOT

INCLUDE = ["app", "configs", "scripts", "data/knowledge_base", "data/processed", ".env.example", "requirements-colab.txt"]
SKIP = {"__pycache__", ".ipynb_checkpoints", "build_notebook.py"}


def make_payload() -> str:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for item in INCLUDE:
            p = PROJECT_ROOT / item
            files = [p] if p.is_file() else sorted(f for f in p.rglob("*") if f.is_file())
            for f in files:
                if any(part in SKIP for part in f.parts) or f.suffix in {".pyc", ".joblib"}:
                    continue
                z.write(f, f.relative_to(PROJECT_ROOT).as_posix())
    return base64.b64encode(buf.getvalue()).decode("ascii")


MD_TITLE = """# Model-Agnostic Framework for Evidence-Grounded Hallucination Detection and Correction
### Complete LoRA training + evaluation notebook (Google Colab / Jupyter)

Run **Runtime → Run all**. On a GPU runtime (Runtime → Change runtime type → T4) the notebook trains the LoRA detector on RAGTruth with the full configuration;
on CPU it automatically switches to a small demonstration configuration. Everything that is reported is **computed when the cells run** - no numbers are pre-filled.

Pipeline covered: install → GPU detection → dataset → preprocessing → LoRA training → detector evaluation → RAG index → detection / verification / correction / confidence → end-to-end evaluation (baseline vs proposed, ablations) → plots → saved results and adapter."""

CELLS = []


def md(s):
    CELLS.append(("md", s))


def code(s):
    CELLS.append(("code", s))


md(MD_TITLE)
md("## 1. Install dependencies")
code("""%pip install -q "transformers>=4.51,<5" "peft>=0.15,<1" accelerate datasets "sentence-transformers>=4.1,<6" faiss-cpu langgraph langchain-core pydantic python-dotenv pypdf pyyaml seaborn joblib requests scikit-learn sentencepiece""")

md("## 2. Project source\nThe next cell holds a compressed copy of the project code (used only when the notebook is run outside the project folder, e.g. on Colab).")
code("PAYLOAD = " + repr("__PAYLOAD__"))
code('''import base64, io, os, sys, zipfile
from pathlib import Path


def _find_root():
    for p in [Path.cwd(), *Path.cwd().parents]:
        if (p / "app" / "config.py").exists():
            return p
    return None


ROOT = _find_root()
if ROOT is None:  # e.g. Google Colab: unpack the embedded copy of the project
    ROOT = Path("/content/hallucination-framework") if Path("/content").exists() else Path.cwd() / "hallucination-framework"
    ROOT.mkdir(parents=True, exist_ok=True)
    zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD))).extractall(ROOT)
    print("Extracted embedded project to", ROOT)
else:
    print("Using project checkout at", ROOT)
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
for d in ["data/raw", "data/processed", "models", "vector_db", "results/figures", "results/metrics", "results/examples"]:
    (ROOT / d).mkdir(parents=True, exist_ok=True)''')

md("## 3. Detect GPU and choose the configuration")
code('''import json, time, platform
import numpy as np
import pandas as pd

try:
    import torch
    HAS_GPU = torch.cuda.is_available()
    GPU_NAME = torch.cuda.get_device_name(0) if HAS_GPU else "none"
except ImportError:
    torch, HAS_GPU, GPU_NAME = None, False, "none"

FORCE_FULL = False          # set True to run the full configuration even without a GPU (very slow)
FULL_RUN = HAS_GPU or FORCE_FULL
CFG = dict(
    base_model="answerdotai/ModernBERT-base",
    epochs=3 if FULL_RUN else 1,
    max_per_label=1500 if FULL_RUN else 120,      # RAGTruth sentences kept per label and split
    max_length=512 if FULL_RUN else 128,
    batch_size=8 if FULL_RUN else 2,
    max_train_samples=None if FULL_RUN else 200,
    e2e_examples=None if FULL_RUN else 12,
)
print(f"Python {platform.python_version()} | torch {getattr(torch, '__version__', 'not installed')} | GPU: {GPU_NAME}")
print("MODE:", "FULL (GPU)" if FULL_RUN else "SMALL DEMONSTRATION CONFIGURATION (no GPU detected)")
print(json.dumps(CFG, indent=2))''')

md("## 4. Load the dataset\nRAGTruth is downloaded from its public GitHub repository. Select the demo dataset explicitly for offline smoke tests. A failed real dataset download stops the notebook.")
code('''from app.utils.ragtruth import load_ragtruth
from app.utils.demo_data import build_demo_records, build_e2e_examples, build_retrieval_eval, split_by_fact

USE_DEMO_DATA = False  # set True only for an explicitly synthetic smoke test
if USE_DEMO_DATA:
    SPLITS = split_by_fact(build_demo_records())
    DATASET_NAME = "SYNTHETIC demo data (NOT a benchmark)"
else:
    SPLITS = load_ragtruth(max_per_label=CFG["max_per_label"])
    DATASET_NAME = "RAGTruth (sentence-level conversion, capped subsample)"
print("DATASET:", DATASET_NAME)
summary = pd.DataFrame({k: pd.Series([r["label"] for r in v]).value_counts() for k, v in SPLITS.items()}).fillna(0).astype(int)
summary.loc["TOTAL"] = summary.sum()
summary''')

md("## 5. Preprocess: inspect records and tokenisation")
code('''from app.utils.helpers import write_jsonl
for name, rows in SPLITS.items():
    write_jsonl(rows, ROOT / "data" / "processed" / f"detector_{name}.jsonl")
sample = SPLITS["train"][0]
print("Example record\\n  claim  :", sample["claim"], "\\n  label  :", sample["label"], "\\n  context:", sample["context"][:300])
try:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(CFG["base_model"])
    lens = [len(tok(r["claim"], r["context"], truncation=False)["input_ids"]) for r in SPLITS["train"][:300]]
    print(f"Token length of (claim, evidence) pairs: median={int(np.median(lens))}, 95th pct={int(np.percentile(lens, 95))}, max_length used={CFG['max_length']}")
except Exception as exc:
    print("Tokenizer statistics skipped:", exc)''')

md("## 6. Train the LoRA detector\nA small encoder is fine-tuned with PEFT/LoRA as a 3-way classifier (SUPPORTED / UNSUPPORTED / CONTRADICTED) on (claim, evidence) pairs. The adapter is saved to `models/lora_detector`.")
code('''ADAPTER_DIR = ROOT / "models" / "lora_detector"
TRAIN_SUMMARY = {"status": "not run"}
t0 = time.time()
try:
    from app.detection.classifier import train_lora_detector
    TRAIN_SUMMARY = train_lora_detector(
        SPLITS["train"], SPLITS["validation"], base_model=CFG["base_model"], output_dir=ADAPTER_DIR,
        epochs=CFG["epochs"], batch_size=CFG["batch_size"], max_length=CFG["max_length"], max_train_samples=CFG["max_train_samples"],
    )
    TRAIN_SUMMARY["status"] = "trained"
    TRAIN_SUMMARY["wall_time_sec"] = round(time.time() - t0, 1)
    print(json.dumps({k: v for k, v in TRAIN_SUMMARY.items() if k != "eval"}, indent=2))
    print("validation:", TRAIN_SUMMARY.get("eval"))
except Exception as exc:  # no GPU / no internet / missing package: report honestly instead of fabricating results
    TRAIN_SUMMARY = {"status": "skipped", "reason": repr(exc)}
    print("LoRA training was SKIPPED:", repr(exc))
    if FULL_RUN:
        raise
if not FULL_RUN:
    print("NOTE: CPU run - small demonstration configuration; results are indicative only.")''')

md("## 7. Evaluate the detector\nThe LoRA detector (if trained) is compared with a CPU-friendly feature-based classifier and the heuristic baseline on the same held-out test split.")
code('''from app.detection.classifier import SklearnDetector
from app.detection.inference import HallucinationDetector
from app.evaluation.detection_metrics import evaluate_detector
from app.evaluation.plots import plot_confusion_matrix, plot_reliability, plot_system_comparison

sk_detector = SklearnDetector().fit(SPLITS["train"])
sk_detector.save(ROOT / "models" / "sklearn_detector.joblib")
detectors = {"feature_classifier (sklearn)": sk_detector, "lexical_baseline": HallucinationDetector("baseline")}
if TRAIN_SUMMARY.get("status") == "trained":
    from app.detection.classifier import LoraDetector
    detectors = {"lora_detector": LoraDetector(ADAPTER_DIR), **detectors}

DET_RESULTS = {}
for name, det in detectors.items():
    DET_RESULTS[name] = evaluate_detector(det, SPLITS["test"])
table = pd.DataFrame(
    [{"detector": n, "n_test": r["n_samples"], "accuracy": r["accuracy"], "macro_precision": r["macro_precision"], "macro_recall": r["macro_recall"],
      "macro_f1": r["macro_f1"], "halluc_binary_f1": r["hallucination_binary"]["f1"]} for n, r in DET_RESULTS.items()]
).set_index("detector").round(4)
print("Test set:", DATASET_NAME)
display(table) if "display" in globals() else print(table)
best = next(iter(DET_RESULTS))
cm = DET_RESULTS[best]["confusion_matrix"]
plot_confusion_matrix(cm["matrix"], cm["labels"], ROOT / "results" / "figures" / "detector_confusion_matrix.png", f"{best} - {DATASET_NAME[:18]}")
print("Per-class report for", best)
print(pd.DataFrame(DET_RESULTS[best]["per_class"]).T.round(4))
metrics_out = {n: {k: v for k, v in r.items() if k not in ("predictions", "prob_supported")} for n, r in DET_RESULTS.items()}
metrics_out["_meta"] = {"dataset": DATASET_NAME, "training": TRAIN_SUMMARY, "config": CFG, "gpu": GPU_NAME}
(ROOT / "results" / "metrics" / "detector_evaluation.json").write_text(json.dumps(metrics_out, indent=2, default=str))''')

md("## 8. Build the RAG index and evaluate retrieval")
code('''from app.config import get_settings, reset_settings_cache
from app.retrieval import Retriever
from app.evaluation.retrieval_metrics import evaluate_retrieval

reset_settings_cache()
settings = get_settings()
settings.demo_mode = not FULL_RUN
settings.llm.fallback_to_mock = not FULL_RUN
if FULL_RUN:
    settings.embedding.fallback = "error"
else:
    settings.embedding.model = "hashing"
retriever = Retriever.from_settings(settings, rebuild=True, save=True, force_save=True)
print(f"Indexed {len(retriever.store)} chunks | embedder: {retriever.embedder_name}")
RETRIEVAL = evaluate_retrieval(retriever, build_retrieval_eval())
print("Retrieval on the SYNTHETIC demo queries (document-level):", json.dumps(RETRIEVAL, indent=1))
(ROOT / "results" / "metrics" / "retrieval_metrics.json").write_text(json.dumps(RETRIEVAL, indent=2))''')

md("## 9. Assemble the full pipeline (LLM, LoRA detector, verifier, corrector, confidence)")
code('''from app.workflow import build_variant

if HAS_GPU:
    settings.llm.provider = "huggingface"
    settings.llm.huggingface.model = "Qwen/Qwen3-4B-Instruct-2507"
else:
    settings.llm.provider = "mock"          # offline canned answers (see README); use Ollama/HF locally for real generation
if TRAIN_SUMMARY.get("status") == "trained":
    settings.detector.adapter_path = str(ADAPTER_DIR)
settings.detector.sklearn_path = str(ROOT / "models" / "sklearn_detector.joblib")
settings.detector.backend = "lora" if FULL_RUN else "auto"
if FULL_RUN:
    settings.verifier.backend = "nli"
    settings.embedding.fallback = "error"

proposed = build_variant("proposed", settings=settings, retriever=retriever)
print(json.dumps({"llm": proposed.llm.name, "detector": proposed.detector.name, "verifier": proposed.verifier.name,
                  "embedder": proposed.retriever.embedder_name, "langgraph": proposed.graph is not None}, indent=2))
for w in proposed.init_warnings:
    print("WARNING:", w)''')

md("## 10. Run detection → localisation → retrieval → verification → correction → confidence")
code('''QUERIES = ["Tell me about Albert Einstein", "Who discovered penicillin?", "Tell me about Marie Curie", "Why is Python called Python?", "Tell me about Mount Everest"]
EXAMPLES = []
for q in QUERIES:
    res = proposed.run(q)
    EXAMPLES.append(res)
    print("=" * 100, "\\nQUERY:", q, "\\nORIGINAL :", res["original_response"], "\\nCORRECTED:", res["corrected_response"], f"\\nOVERALL CONFIDENCE: {res['overall_confidence']:.2f}")
    print(pd.DataFrame([{"id": a["claim_id"], "status": a["status"], "conf": a["confidence"], "detector": a["detector_label"], "claim": a["claim"][:80]} for a in res["hallucination_analysis"]]).to_string(index=False))
(ROOT / "results" / "examples" / "notebook_examples.json").write_text(json.dumps(EXAMPLES, indent=2, default=str))''')

md("## 11. End-to-end evaluation, baseline vs proposed, ablation study\nEvaluated on the **synthetic** correction examples (each response mixes one correct and one deliberately wrong claim about the bundled knowledge base). "
   "The same judge (claim extraction + retrieval + verifier of the proposed system) scores every system; gold metrics use the known injected error.")
code('''from app.evaluation.end_to_end import compare_systems, run_ablation, flatten_comparison

E2E = build_e2e_examples()
COMPARISON = compare_systems(E2E, names=["baseline", "proposed"], settings=settings, retriever=retriever, max_examples=CFG["e2e_examples"])
comp_df = pd.DataFrame(flatten_comparison(COMPARISON)).set_index("system").round(4)
print("BASELINE vs PROPOSED (synthetic demo data)")
display(comp_df) if "display" in globals() else print(comp_df)

ABLATION = run_ablation(E2E, settings=settings, retriever=retriever, max_examples=CFG["e2e_examples"])
abl_df = pd.DataFrame(flatten_comparison(ABLATION)).set_index("system").round(4)
print("ABLATION STUDY (synthetic demo data)")
display(abl_df) if "display" in globals() else print(abl_df)''')

md("## 12. Plots")
code('''import matplotlib.pyplot as plt
try:
    from IPython.display import Image, display as _display
except ImportError:  # plain Python run
    Image = _display = None

FIG = ROOT / "results" / "figures"
plot_system_comparison(flatten_comparison(COMPARISON), FIG / "baseline_vs_proposed.png", title="Baseline vs proposed (synthetic demo data)")
plot_system_comparison(flatten_comparison(ABLATION), FIG / "ablation.png", title="Ablation study (synthetic demo data)")
cal = COMPARISON["systems"]["proposed"]["calibration"]
plot_reliability(cal["bins"], FIG / "reliability_proposed.png")
print(f"Confidence calibration of the proposed system: Brier={cal['brier']:.4f}  ECE={cal['ece']:.4f}  (n={cal['n_claims']} claims)")
for f in ["detector_confusion_matrix.png", "baseline_vs_proposed.png", "ablation.png", "reliability_proposed.png"]:
    if _display is not None:
        _display(Image(filename=str(FIG / f)))
    else:
        print("figure saved:", FIG / f)''')

md("## 13. Save results, metrics and the model adapter")
code('''import shutil
(ROOT / "results" / "metrics" / "baseline_vs_proposed.json").write_text(json.dumps(COMPARISON, indent=2, default=str))
(ROOT / "results" / "metrics" / "ablation.json").write_text(json.dumps(ABLATION, indent=2, default=str))
(ROOT / "results" / "metrics" / "calibration_proposed.json").write_text(json.dumps(cal, indent=2, default=str))
(ROOT / "results" / "metrics" / "run_info.json").write_text(json.dumps({"dataset": DATASET_NAME, "full_run": FULL_RUN, "gpu": GPU_NAME, "config": CFG,
    "lora_training": TRAIN_SUMMARY.get("status"), "llm": proposed.llm.name, "note": "e2e/ablation/retrieval metrics use SYNTHETIC demo data"}, indent=2))

bundle_dir = Path("/content") if Path("/content").exists() else ROOT
results_zip = shutil.make_archive(str(bundle_dir / "hallucination_results"), "zip", root_dir=ROOT, base_dir="results")
print("Saved:", results_zip)
if ADAPTER_DIR.exists():
    adapter_zip = shutil.make_archive(str(bundle_dir / "lora_detector_adapter"), "zip", root_dir=ADAPTER_DIR)
    print("Saved:", adapter_zip)
try:  # Colab: download both archives
    from google.colab import files
    files.download(results_zip)
    if ADAPTER_DIR.exists():
        files.download(adapter_zip)
except ImportError:
    print("(not on Colab - files stay in", bundle_dir, ")")''')

md("""## Notes
* **Measured vs synthetic:** detector metrics come from the dataset named in section 4. Retrieval, end-to-end, ablation and calibration metrics use the *synthetic demo* set generated from the sample knowledge base and are smoke-test numbers, **not benchmark results**.
* To use the trained adapter in the VS Code application: unzip `lora_detector_adapter.zip` into `models/lora_detector/` and set `LORA_ADAPTER_PATH=models/lora_detector` in `.env`.
* To evaluate on real documents, replace the files in `data/knowledge_base/` and rebuild the index (section 8).""")


def build(path: Path) -> Path:
    nb = nbf.v4.new_notebook()
    payload = make_payload()
    cells = []
    for kind, src in CELLS:
        if kind == "code" and "__PAYLOAD__" in src:
            src = src.replace(repr("__PAYLOAD__"), repr(payload))
        cells.append(nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src))
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4"},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, path)
    return path


if __name__ == "__main__":
    out = build(PROJECT_ROOT / "notebooks" / "complete_lora_training_and_evaluation.ipynb")
    print("wrote", out, f"({out.stat().st_size // 1024} KB)")
