# Model upgrade (November 2026)

This is the repaired capstone with a refreshed, task-specific model stack. The original research objectives, API, user interface and post-correction checks are retained. `REPAIR_NOTES.md` records the previous repair and its historical model choices; this file supersedes those choices.

| Component | Previous | New default / option |
|---|---|---|
| Ollama generation | Qwen2.5 3B | `qwen3.5:4b` (non-thinking mode, 8K runtime context) |
| Transformers generation | Qwen2.5 3B | `Qwen/Qwen3-4B-Instruct-2507` (text-only non-thinking checkpoint compatible with Transformers 4.x) |
| Transformers small demo | Qwen2.5 0.5B | `Qwen/Qwen3-0.6B` (thinking disabled) |
| Cloud generation | Llama 3.1 8B Instant | `openai/gpt-oss-20b` through Groq; optional `qwen/qwen3.8-27b` |
| Trainable detector | DistilRoBERTa | `answerdotai/ModernBERT-base` (149M parameters, LoRA on fused Wqkv; trainable classifier and head) |
| Embeddings | MiniLM L6 | `Qwen/Qwen3-Embedding-0.6B` (1024-dimensional normalized embeddings, query instruction, plain document embeddings) |
| NLI verification | DeBERTa v3 small | `dleemiller/ModernCE-large-nli` (395M, independently trained checkpoint) |

Model cards and references:
- https://ollama.com/library/qwen3.5:4b
- https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507
- https://huggingface.co/Qwen/Qwen3-0.6B
- https://huggingface.co/Qwen/Qwen3-Embedding-0.6B
- https://huggingface.co/answerdotai/ModernBERT-base
- https://huggingface.co/dleemiller/ModernCE-large-nli
- https://console.groq.com/docs/models
- https://console.groq.com/docs/reasoning

These are selected for recent architectures and suitability for the task, not because the complete pipeline has been empirically shown to outperform the previous version. The Ollama and Transformers backends deliberately use different checkpoints: the latter avoids requiring Transformers 5.x. Actual relative quality must be measured on a held-out dataset.

## Run a genuine model-backed pipeline

Use Python 3.11 and install with `uv`:

```bash
uv venv --python 3.11
uv pip install -r requirements.txt
ollama pull qwen3.5:4b
```

First train ModernBERT using the supplied self-contained Colab notebook (`notebooks/complete_lora_training_and_evaluation.ipynb`) on a GPU, or:

```bash
uv run python scripts/train_detector.py --backend lora --dataset ragtruth --epochs 3 --base-model answerdotai/ModernBERT-base --output-dir models/lora_detector
```

A Colab adapter export must be extracted into `models/lora_detector/` (adapter_config.json and adapter_model.safetensors directly inside that directory). An old DistilRoBERTa adapter cannot be reused with ModernBERT. The inference loader checks for incompatible base models. Training uses a maximum sequence length of 512, batch size 8, LoRA rank 16 and FP16/BF16 as appropriate. CPU-only demo runs use smaller settings. GPU memory requirements depend on sequence length and installed runtime; T4 is the intended starting point, not a verified guarantee.

Copy the full-mode template to `.env` **after** training, retaining any API credentials separately:

```bash
cp .env.full.example .env
uv run python scripts/build_vector_store.py --rebuild
uv run python scripts/run_pipeline.py --query 'When was Albert Einstein born?' --response 'Einstein was born in 1878.' --json
uv run streamlit run frontend/streamlit_app.py
```

The response override tests verification without calling initial generation; omit `--response` to exercise the generator. The index must be regenerated with the new embedding model. The index metadata also tracks an encoding protocol version to prevent stale Qwen3 indexes from being reused. Full mode refuses a missing required retrieval backend rather than silently disabling RAG.

For a stronger cloud generator, set `LLM_PROVIDER=openai_compatible`, `OPENAI_BASE_URL=https://api.groq.com/openai/v1`, `OPENAI_MODEL=qwen/qwen3.8-27b` or `openai/gpt-oss-20b`, and supply your own `OPENAI_API_KEY`. Actual availability depends on provider/account limits. The Groq request adapter sets the appropriate reasoning effort and token budget for those models.

For a fully offline smoke test use `DEMO_MODE=true`, `LLM_PROVIDER=mock`, `EMBEDDING_MODEL=hashing` and the heuristic verifier. This is NOT a benchmark or a neural-model run.

## Validation and limitations

- Offline tests: **81 passed, 1 skipped** (LangGraph unavailable). Includes seven added model-upgrade regression tests using mocks; they exercise fused-QKV selection, model defaults, query/document encoding, stale-index rejection, exact Ollama tags/non-thinking requests and Groq payloads.
- Regenerated the embedded-source notebook and validated its format and Python code-cell compilation.
- Real model weights, external API credentials, GPU training and model-backed runtime execution were unavailable in the repair environment. No learned adapter or genuine benchmark numbers are included. Model download and runtime compatibility must still be tested in Colab or the deployment environment.
- Embedding and NLI models are intentionally placed on CPU to reduce GPU contention with the generator; they may require substantial system RAM. Prefer 16 GB or more and sufficient storage. The HF 4B generator uses FP16 on CUDA and is heavier than quantized Ollama. On limited hardware prefer Groq or a smaller Ollama model rather than loading every model on a small GPU.
- The demo configuration remains the initial default to support offline testing; it must not be presented as the trained system. Full mode is explicitly configured using `.env.full.example`.
- Retained conservative extractive correction and post-correction verification rather than changing correction to an unconstrained LLM rewrite. Confidence remains a heuristic pending calibration. The small demo knowledge base and synthetic end-to-end examples still need replacing with cited sources and independently annotated evaluation data. RAGTruth-derived labels still require research-quality review.
