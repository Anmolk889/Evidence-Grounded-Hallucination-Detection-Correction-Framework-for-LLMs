"""Configuration: configs/config.yaml, overridden by environment variables / .env."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from pydantic import BaseModel, Field

from app.utils.helpers import PROJECT_ROOT

try:  # python-dotenv is optional at import time
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
except Exception:  # pragma: no cover
    pass


class OllamaCfg(BaseModel):
    model: str = "qwen3.5:4b"
    base_url: str = "http://localhost:11434"


class HFCfg(BaseModel):
    model: str = "Qwen/Qwen3-4B-Instruct-2507"
    demo_model: str = "Qwen/Qwen3-0.6B"
    device: str = "auto"


class OpenAICfg(BaseModel):
    model: str = "openai/gpt-oss-20b"
    base_url: str = "https://api.groq.com/openai/v1"
    api_key_env: str = "OPENAI_API_KEY"
    api_key: str = ""


class LLMCfg(BaseModel):
    provider: str = "ollama"
    temperature: float = 0.2
    max_tokens: int = 512
    timeout: int = 120
    fallback_to_mock: bool = True
    ollama: OllamaCfg = Field(default_factory=OllamaCfg)
    huggingface: HFCfg = Field(default_factory=HFCfg)
    openai_compatible: OpenAICfg = Field(default_factory=OpenAICfg)


class EmbeddingCfg(BaseModel):
    model: str = "Qwen/Qwen3-Embedding-0.6B"
    fallback: str = "hashing"


class RetrievalCfg(BaseModel):
    top_k: int = 5
    chunk_size: int = 80
    chunk_overlap: int = 20
    min_score: float = 0.05
    kb_dir: str = "data/knowledge_base"
    vector_db_dir: str = "vector_db"


class DetectorCfg(BaseModel):
    backend: str = "auto"
    base_model: str = "answerdotai/ModernBERT-base"
    demo_base_model: str = "answerdotai/ModernBERT-base"
    adapter_path: str = ""
    sklearn_path: str = "models/sklearn_detector.joblib"
    max_length: int = 512


class VerifierCfg(BaseModel):
    backend: str = "auto"
    nli_model: str = "dleemiller/ModernCE-large-nli"
    support_threshold: float = 0.5
    contradict_threshold: float = 0.5
    min_relevance: float = 0.15


class ConfidenceCfg(BaseModel):
    weights: Dict[str, float] = Field(
        default_factory=lambda: {"detector": 0.25, "retrieval": 0.25, "verification": 0.30, "agreement": 0.20}
    )


class PipelineCfg(BaseModel):
    use_claim_extraction: bool = True
    use_detector: bool = True
    use_rag: bool = True
    use_verification: bool = True
    use_confidence: bool = True
    claim_extraction_mode: str = "auto"
    max_claims: int = 20


class Settings(BaseModel):
    demo_mode: bool = True
    llm: LLMCfg = Field(default_factory=LLMCfg)
    embedding: EmbeddingCfg = Field(default_factory=EmbeddingCfg)
    retrieval: RetrievalCfg = Field(default_factory=RetrievalCfg)
    detector: DetectorCfg = Field(default_factory=DetectorCfg)
    verifier: VerifierCfg = Field(default_factory=VerifierCfg)
    confidence: ConfidenceCfg = Field(default_factory=ConfidenceCfg)
    pipeline: PipelineCfg = Field(default_factory=PipelineCfg)


def _truthy(value: str) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _apply_env(cfg: Settings) -> Settings:
    env = os.environ
    if env.get("DEMO_MODE"):
        cfg.demo_mode = _truthy(env["DEMO_MODE"])
    if env.get("LLM_FALLBACK_TO_MOCK"):
        cfg.llm.fallback_to_mock = _truthy(env["LLM_FALLBACK_TO_MOCK"])
    elif not cfg.demo_mode:
        cfg.llm.fallback_to_mock = False
    if env.get("DETECTOR_BACKEND"):
        cfg.detector.backend = env["DETECTOR_BACKEND"].strip().lower()
    if env.get("VERIFIER_BACKEND"):
        cfg.verifier.backend = env["VERIFIER_BACKEND"].strip().lower()
    if env.get("LLM_PROVIDER"):
        cfg.llm.provider = env["LLM_PROVIDER"].strip().lower()
    if env.get("OLLAMA_MODEL"):
        cfg.llm.ollama.model = env["OLLAMA_MODEL"]
    if env.get("OLLAMA_BASE_URL"):
        cfg.llm.ollama.base_url = env["OLLAMA_BASE_URL"]
    if env.get("HF_MODEL"):
        cfg.llm.huggingface.model = env["HF_MODEL"]
    if env.get("OPENAI_BASE_URL"):
        cfg.llm.openai_compatible.base_url = env["OPENAI_BASE_URL"]
    if env.get("OPENAI_MODEL"):
        cfg.llm.openai_compatible.model = env["OPENAI_MODEL"]
    cfg.llm.openai_compatible.api_key = env.get(cfg.llm.openai_compatible.api_key_env, "") or env.get("GROQ_API_KEY", "")
    if env.get("EMBEDDING_MODEL"):
        cfg.embedding.model = env["EMBEDDING_MODEL"]
    if env.get("EMBEDDING_FALLBACK"):
        cfg.embedding.fallback = env["EMBEDDING_FALLBACK"]
    elif not cfg.demo_mode:
        cfg.embedding.fallback = "error"
    if env.get("TOP_K"):
        try:
            cfg.retrieval.top_k = int(env["TOP_K"])
        except ValueError:
            pass
    if env.get("DETECTOR_MODEL"):
        cfg.detector.base_model = env["DETECTOR_MODEL"]
    if env.get("LORA_ADAPTER_PATH"):
        cfg.detector.adapter_path = env["LORA_ADAPTER_PATH"]
    if env.get("NLI_MODEL"):
        cfg.verifier.nli_model = env["NLI_MODEL"]
    for key in ("detector", "retrieval", "verification", "agreement"):
        var = f"CONF_W_{key.upper()}"
        if env.get(var):
            try:
                cfg.confidence.weights[key] = float(env[var])
            except ValueError:
                pass
    return cfg


def load_settings(path: Optional[str | os.PathLike] = None) -> Settings:
    """Load YAML and environment. Missing default file uses defaults; invalid YAML raises."""
    cfg_path = Path(path) if path else PROJECT_ROOT / "configs" / "config.yaml"
    raw: Dict[str, Any] = {}
    if cfg_path.exists():
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    elif path is not None:
        raise FileNotFoundError(cfg_path)
    cfg = _apply_env(Settings(**raw))
    if cfg.retrieval.top_k <= 0 or not 0 <= cfg.retrieval.chunk_overlap < cfg.retrieval.chunk_size:
        raise ValueError("Invalid retrieval top_k or chunk_size/chunk_overlap")
    if cfg.pipeline.max_claims <= 0 or cfg.detector.max_length <= 0:
        raise ValueError("max_claims and max_length must be positive")
    return cfg


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()


def reset_settings_cache() -> None:
    get_settings.cache_clear()
