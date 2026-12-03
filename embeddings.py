"""Embedding backends. SentenceTransformer is preferred; a deterministic lexical hashing embedder is the offline fallback."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional

import numpy as np

from app.utils.helpers import content_tokens, get_logger

logger = get_logger(__name__)
HASHING_NAME = "hashing-lexical-2048"


class BaseEmbedder(ABC):
    name: str = "base"
    dim: int = 0

    @abstractmethod
    def encode(self, texts: List[str]) -> np.ndarray:
        """Return L2-normalised float32 embeddings of shape (len(texts), dim)."""


    def encode_query(self, texts: List[str]) -> np.ndarray:
        return self.encode(texts)


class SentenceTransformerEmbedder(BaseEmbedder):
    def __init__(self, model_name: str = "Qwen/Qwen3-Embedding-0.6B"):
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self._model = SentenceTransformer(model_name, device="cpu")
        self._query_prompt = "query" if model_name.startswith("Qwen/Qwen3-Embedding-") else None
        if self._query_prompt:
            # Short evidence chunks do not need the model's full 32K context.
            self._model.max_seq_length = 1024
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def encode(self, texts: List[str]) -> np.ndarray:
        return self._encode(texts, None)

    def encode_query(self, texts: List[str]) -> np.ndarray:
        return self._encode(texts, self._query_prompt)

    def _encode(self, texts: List[str], prompt_name: Optional[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dim), dtype="float32")
        kwargs = {"prompt_name": prompt_name} if prompt_name else {"prompt": ""}
        vecs = self._model.encode(list(texts), batch_size=8, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False, **kwargs)
        return np.asarray(vecs, dtype="float32")


class HashingEmbedder(BaseEmbedder):
    """Bag of stemmed content unigrams + bigrams hashed to a fixed size. No download, fully deterministic."""

    def __init__(self, n_features: int = 2048):
        from sklearn.feature_extraction.text import HashingVectorizer

        self.name = HASHING_NAME
        self.dim = n_features
        self._vec = HashingVectorizer(n_features=n_features, analyzer=self._analyzer, alternate_sign=False, norm="l2")

    @staticmethod
    def _analyzer(text: str) -> List[str]:
        toks = content_tokens(text)
        return toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]

    def encode(self, texts: List[str]) -> np.ndarray:
        return np.asarray(self._vec.transform(list(texts)).todense(), dtype="float32")


def get_embedder(model_name: Optional[str] = None, fallback: str = "hashing") -> BaseEmbedder:
    """Load the requested embedder; fall back to the hashing embedder when it cannot be loaded."""
    if model_name in (None, "", "hashing", HASHING_NAME):
        return HashingEmbedder()
    try:
        return SentenceTransformerEmbedder(model_name)
    except Exception as exc:
        if fallback == "hashing":
            logger.warning("Could not load embedding model '%s' (%s). Falling back to the offline hashing embedder.", model_name, str(exc)[:200])
            return HashingEmbedder()
        raise
