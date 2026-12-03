"""FAISS-backed vector store (numpy fallback) and the high-level Retriever used by the pipeline."""
from __future__ import annotations

import json
import time
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from app.config import Settings, get_settings
from app.retrieval.chunker import Chunk, chunk_documents
from app.retrieval.document_loader import load_documents
from app.retrieval.embeddings import HASHING_NAME, BaseEmbedder, get_embedder
from app.schemas import Evidence
from app.utils.helpers import get_logger, resolve_path

logger = get_logger(__name__)
RELEVANCE_SCALE = 0.7  # cosine score treated as "fully relevant" when converting a score to a [0,1] relevance


class RetrievalError(RuntimeError):
    pass


def score_to_relevance(score: float) -> float:
    return float(max(0.0, min(1.0, score / RELEVANCE_SCALE)))


class VectorStore:
    """Inner-product index over L2-normalised chunk embeddings (cosine similarity)."""

    def __init__(self, embedder: BaseEmbedder):
        self.embedder = embedder
        self.chunks: List[Chunk] = []
        self._matrix: Optional[np.ndarray] = None
        self._index = None

    def __len__(self) -> int:
        return len(self.chunks)

    def build(self, chunks: List[Chunk]) -> None:
        self.chunks = list(chunks)
        if not self.chunks:
            self._matrix, self._index = None, None
            return
        self._matrix = self.embedder.encode([c.text for c in self.chunks]).astype("float32")
        self._make_index()

    def _make_index(self) -> None:
        self._index = None
        try:
            import faiss

            index = faiss.IndexFlatIP(self._matrix.shape[1])
            index.add(self._matrix)
            self._index = index
        except Exception:
            logger.info("FAISS not available; using numpy exact search.")

    def search(self, query: str, top_k: int = 5) -> List[Tuple[Chunk, float]]:
        if self._matrix is None or not self.chunks or top_k <= 0:
            return []
        q = self.embedder.encode_query([query]).astype("float32")
        k = min(top_k, len(self.chunks))
        if self._index is not None:
            scores, idx = self._index.search(q, k)
            pairs = [(int(i), float(s)) for i, s in zip(idx[0], scores[0]) if i >= 0]
        else:
            sims = (self._matrix @ q[0]).astype("float32")
            order = np.argsort(-sims)[:k]
            pairs = [(int(i), float(sims[i])) for i in order]
        return [(self.chunks[i], s) for i, s in pairs]

    # persistence ---------------------------------------------------------------------------------
    def save(self, directory: str | Path) -> Path:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        (d / "chunks.json").write_text(json.dumps([c.to_dict() for c in self.chunks], ensure_ascii=False, indent=1), encoding="utf-8")
        meta = {"encoding_version": 2, "embedder": self.embedder.name, "dim": self.embedder.dim, "num_chunks": len(self.chunks), "created": time.strftime("%Y-%m-%d %H:%M:%S")}
        (d / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if self._matrix is not None:
            np.save(d / "embeddings.npy", self._matrix)
            try:
                import faiss

                faiss.write_index(self._index, str(d / "index.faiss"))
            except Exception:
                pass
        return d

    @classmethod
    def load(cls, directory: str | Path, embedder: Optional[BaseEmbedder] = None, fallback: str = "hashing") -> "VectorStore":
        d = Path(directory)
        meta_p, chunks_p = d / "meta.json", d / "chunks.json"
        if not meta_p.exists() or not chunks_p.exists():
            raise RetrievalError(f"No vector store found in '{d}'. Build it with: python scripts/build_vector_store.py")
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if embedder is None:
            embedder = get_embedder(meta["embedder"], fallback=fallback)
        if meta.get("encoding_version") != 2 and embedder.name.startswith("Qwen/Qwen3-Embedding-"):
            raise RetrievalError("Qwen3 embedding index uses an old encoding protocol; rebuild it.")
        if embedder.name != meta["embedder"]:
            raise RetrievalError(f"Index was built with '{meta['embedder']}' but '{embedder.name}' is loaded. Rebuild the index.")
        store = cls(embedder)
        store.chunks = [Chunk.from_dict(c) for c in json.loads(chunks_p.read_text(encoding="utf-8"))]
        emb_p = d / "embeddings.npy"
        if store.chunks:
            if not emb_p.exists():
                raise RetrievalError("Missing embedding matrix; rebuild the index.")
            store._matrix = np.load(emb_p, allow_pickle=False).astype("float32")
            if store._matrix.shape != (len(store.chunks), embedder.dim) or not np.isfinite(store._matrix).all():
                raise RetrievalError("Invalid embedding matrix; rebuild the index.")
            store._make_index()
        return store


class Retriever:
    """Query -> top-k :class:`Evidence` with full metadata. Results are cached per (query, k)."""

    def __init__(self, store: VectorStore, top_k: int = 5, min_score: float = 0.0, cache_size: int = 512):
        self.store = store
        self.top_k = top_k
        self.min_score = min_score
        self._cache: "OrderedDict[Tuple[str, int], List[Evidence]]" = OrderedDict()
        self._cache_size = cache_size

    @property
    def is_empty(self) -> bool:
        return len(self.store) == 0

    @property
    def embedder_name(self) -> str:
        return self.store.embedder.name

    def retrieve(self, query: str, top_k: Optional[int] = None) -> List[Evidence]:
        k = self.top_k if top_k is None else top_k
        if k <= 0 or not query.strip():
            return []
        key = (query, k)
        if key in self._cache:
            self._cache.move_to_end(key)
            return [e.model_copy(deep=True) for e in self._cache[key]]
        results = [
            Evidence(
                evidence_id=c.evidence_id,
                text=c.text,
                source=c.source,
                document=c.document,
                page=c.page,
                chunk_id=c.chunk_id,
                score=round(s, 4),
                metadata=c.metadata,
            )
            for c, s in self.store.search(query, k)
            if s >= self.min_score
        ]
        self._cache[key] = results
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return [e.model_copy(deep=True) for e in results]

    # factories -----------------------------------------------------------------------------------
    @classmethod
    def from_directory(cls, kb_dir: str | Path, embedder: BaseEmbedder, top_k: int = 5, chunk_size: int = 120, chunk_overlap: int = 30, min_score: float = 0.0) -> "Retriever":
        docs = load_documents(kb_dir)
        store = VectorStore(embedder)
        store.build(chunk_documents(docs, chunk_size, chunk_overlap))
        return cls(store, top_k=top_k, min_score=min_score)

    @classmethod
    def from_settings(cls, settings: Optional[Settings] = None, rebuild: bool = False, save: bool = True, force_save: bool = False) -> "Retriever":
        """Load the saved index; build (and save) it from the knowledge base when missing or stale."""
        settings = settings or get_settings()
        r = settings.retrieval
        db_dir = resolve_path(r.vector_db_dir)
        kb_dir = resolve_path(r.kb_dir)
        embedder = get_embedder(settings.embedding.model, settings.embedding.fallback)
        used_fallback = embedder.name == HASHING_NAME and settings.embedding.model not in ("hashing", HASHING_NAME)
        if not rebuild:
            try:
                # Query and chunk vectors must live in the same space: a stale index (different embedder) is rebuilt.
                store = VectorStore.load(db_dir, embedder=embedder)
                return cls(store, top_k=r.top_k, min_score=r.min_score)
            except RetrievalError as exc:
                logger.info("%s -> building from the knowledge base", exc)
            except Exception as exc:
                logger.warning("Could not load the vector store (%s); rebuilding.", exc)
        docs = load_documents(kb_dir) if kb_dir else []
        if not docs:
            logger.warning("Knowledge base '%s' is empty. Retrieval will return no evidence. Add .txt/.md/.pdf files there.", kb_dir)
        store = VectorStore(embedder)
        store.build(chunk_documents(docs, r.chunk_size, r.chunk_overlap))
        if used_fallback and save and not force_save:
            logger.info("Using the fallback embedder: the index is kept in memory and not saved, so a real-embedding index is never overwritten.")
            save = False
        if save and len(store):
            try:
                store.save(db_dir)
            except Exception as exc:  # read-only file systems etc.
                logger.warning("Could not save the vector store: %s", exc)
        return cls(store, top_k=r.top_k, min_score=r.min_score)
