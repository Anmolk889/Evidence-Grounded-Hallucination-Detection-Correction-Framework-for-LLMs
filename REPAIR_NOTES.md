> Historical repair record: the model stack described below has been superseded by [MODEL_UPGRADE.md](MODEL_UPGRADE.md). Use the new model configuration and migration instructions.

# Submission repair and validation

This revision preserves the original capstone scope and model architecture. It is a tested offline implementation, not a completed research benchmark. The supplied ZIP did not include trained LoRA weights or a manually annotated custom dataset; neither has been fabricated.

## Quick start (Python 3.11)

Install `uv` if needed, then run from this project directory:

```bash
uv venv --python 3.11
uv pip install -r requirements-offline.txt
DEMO_MODE=true LLM_PROVIDER=mock EMBEDDING_MODEL=hashing uv run python scripts/setup_project.py
DEMO_MODE=true LLM_PROVIDER=mock EMBEDDING_MODEL=hashing uv run python scripts/run_pipeline.py --query 'When was Einstein born?' --response 'Albert Einstein was born in 1878.' --json
uv run pytest -q
```

For the full application, install `requirements.txt` instead (or additionally), then start Ollama and run `ollama pull qwen2.5:3b`. Configure `.env` from `.env.example` and run `uv run streamlit run frontend/streamlit_app.py` or `uv run uvicorn api.main:app --port 8000`. For PowerShell, set environment variables using `$env:NAME = "value"` or configure `.env` before starting the app. No secrets are included.

## Full model configuration

| Role | Model |
|---|---|
| Generation | Qwen2.5-3B-Instruct (Ollama `qwen2.5:3b`; HF `Qwen/Qwen2.5-3B-Instruct`) |
| Detector training | `distilroberta-base` with PEFT LoRA (3 classes) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Verification | `cross-encoder/nli-deberta-v3-small` |
| Correction | Extractive evidence-grounded replacements; checked against cited evidence |

Upload the regenerated `notebooks/complete_lora_training_and_evaluation.ipynb` to Colab, select a GPU and execute it. Alternatively run `uv run python scripts/train_detector.py --backend lora --dataset ragtruth --epochs 3 --output-dir models/lora_detector` on a compatible GPU. After copying the adapter into the project, set `DEMO_MODE=false`, `LLM_PROVIDER=ollama`, `LLM_FALLBACK_TO_MOCK=false`, `DETECTOR_BACKEND=lora`, `LORA_ADAPTER_PATH=models/lora_detector` and `VERIFIER_BACKEND=nli`. Use `EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2`; rebuild the vector index. Inspect backend names and warnings before reporting results. If deliberately analysing an existing response, the `generation_used_override` field indicates the generator was bypassed.

## Changes

- Missing/invalid verification no longer silently endorses unchecked factual sentences; insufficient evidence produces explicit abstentions.
- Extractive corrections are checked against their cited evidence, and a bounded final action verification step is included in the pipeline. A failed replacement is flagged, not counted as a verified fact. The default pipeline deliberately uses extractive correction instead of unconstrained LLM rewriting. Optional standalone LLM rewriting remains experimental; fabricated citation IDs are rejected.
- Final support score is based on rechecked assertions, not original contradiction confidence. Abstentions contribute zero and calibration is explicitly marked false. Per-claim weighted confidence remains a heuristic.
- Low-relevance evidence cannot automatically become proof; invalid LLM verifier citations no longer get a fabricated substitute.
- Invalid YAML raises rather than silently resetting configuration; explicit full-mode model requests expose unavailable backends. Settings passed to the pipeline are respected. Runtime fallback information is surfaced.
- Missing or corrupt vector matrices trigger a rebuild instead of returning an apparently loaded but unusable index. Recall@K now counts the fraction of relevant documents recovered.
- RAGTruth loading no longer automatically replaces real data with synthetic data, prevents train/test source overlap, guards against empty splits, and treats implicitly true but context-unsupported labels separately from contradictions. Sentence offsets are recovered where possible. The notebook uses DistilRoBERTa consistently and is regenerated with the repaired embedded source.
- Evaluation does not count a completely removed answer as successful correction; it checks gold fact insertion and preservation and discloses the shared-judge proxy and assertion coverage. Undefined JSON metrics are serialized as null by the CLI writer.
- Added offline installation requirements, regression tests, and updated team responsibilities to match the synopsis.

## Actual validation performed in this environment

- Original offline suite: 63 passed, 1 skipped.
- Revised offline suite: **74 passed, 1 skipped** (11 additional regression tests).
- The skipped test requires LangGraph, which was not installed here. The sequential fallback was tested; FastAPI endpoint tests were included in the suite.
- Offline setup completed: demo sklearn classifier trained and 15 sample chunks indexed using the hashing embedder and NumPy fallback.
- CLI smoke example completed: wrong birth year 1878 corrected to 1879 with evidence ID `einstein_CHUNK0`; final heuristic verification returned SUPPORTED. The computed example is in `results/examples/demo_run_mock_llm.json`.
- `scripts/evaluate.py --what all --max-examples 4` completed for the synthetic demo. Metrics and figures produced by that run are not genuine benchmarks; they are deliberately excluded from the submission ZIP to avoid misinterpretation.
- Python compileall, notebook schema validation and Python syntax checks for all ordinary notebook code cells passed. Colab notebook execution and model downloads were not performed.

## Remaining academic and technical work before claiming research completion

- Obtain and manually annotate the custom dataset specified in the synopsis; merge with RAGTruth using source-grouped partitions. The included generated data is explicitly synthetic, not a substitute for human annotation.
- Train the LoRA detector and save the adapter; run full RAGTruth evaluation on the held-out test set. Verify actual MiniLM, FAISS, LangGraph, DeBERTa, Ollama/Groq/HF and Streamlit integration in the target environment.
- Replace the small sample knowledge base with sourced, trustworthy documents and validate citations. Current scores measure support relative to the corpus and verifier, not objective truth.
- Calibrate confidence using independently labelled validation data. Evaluate final answer factuality using independent human or external annotations, not the pipeline's own verifier alone. The detector supplies original-claim labels and confidence features; when retrieval and verification are enabled, evidence verdicts govern correction. Do not claim that LoRA improves corrections without a controlled experiment.
- Evaluate identical questions across different generation model families, without response overrides for the generation experiment. The supplied evaluation uses fixed synthetic responses and cannot establish model-agnostic performance in practice.
- Claim extraction and heuristic verification are imperfect; final action checks are not a guarantee of complete factuality, and the optional standalone LLM rewriting mode is experimental. Dependency compatibility for real model execution still needs verification on the target GPU. No claim that every possible defect is eliminated is made.
