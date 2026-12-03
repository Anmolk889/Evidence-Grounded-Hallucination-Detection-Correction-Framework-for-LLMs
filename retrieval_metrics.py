"""Retrieval metrics: Recall@K and Mean Reciprocal Rank at document level."""
from __future__ import annotations

from typing import Any, Dict, List, Sequence


def _doc_ranking(evidence) -> List[str]:
    seen: List[str] = []
    for e in evidence:
        if e.document not in seen:
            seen.append(e.document)
    return seen


def recall_at_k(rankings: Sequence[List[str]], relevant: Sequence[Sequence[str]], k: int) -> float:
    if not rankings:
        return float("nan")
    hits = [len(set(rank[:k]) & set(rel)) / len(set(rel)) if rel else 0.0 for rank, rel in zip(rankings, relevant)]
    return sum(hits) / len(hits)


def mean_reciprocal_rank(rankings: Sequence[List[str]], relevant: Sequence[Sequence[str]]) -> float:
    if not rankings:
        return float("nan")
    total = 0.0
    for rank, rel in zip(rankings, relevant):
        for i, doc in enumerate(rank, start=1):
            if doc in rel:
                total += 1.0 / i
                break
    return total / len(rankings)


def evaluate_retrieval(retriever, items: List[Dict[str, Any]], ks: Sequence[int] = (1, 3, 5)) -> Dict[str, Any]:
    """``items``: [{"query": str, "relevant_docs": [document names]}]."""
    if not items:
        return {"available": False, "reason": "no retrieval evaluation queries"}
    if getattr(retriever, "is_empty", False):
        return {"available": False, "reason": "the vector store is empty"}
    max_k = max(ks) * 3  # retrieve extra chunks: several chunks may come from the same document
    rankings = [_doc_ranking(retriever.retrieve(it["query"], max_k)) for it in items]
    rel = [it["relevant_docs"] for it in items]
    out: Dict[str, Any] = {"available": True, "n_queries": len(items), "mrr": mean_reciprocal_rank(rankings, rel), "embedder": getattr(retriever, "embedder_name", "unknown")}
    for k in ks:
        out[f"recall@{k}"] = recall_at_k(rankings, rel, k)
    return out
