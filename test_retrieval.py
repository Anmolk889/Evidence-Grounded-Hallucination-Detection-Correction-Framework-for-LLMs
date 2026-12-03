import numpy as np

from app.evaluation.retrieval_metrics import evaluate_retrieval, mean_reciprocal_rank, recall_at_k
from app.retrieval.chunker import chunk_documents, chunk_text
from app.retrieval.document_loader import Document, load_documents
from app.retrieval.embeddings import HashingEmbedder
from app.retrieval.vector_store import Retriever, RetrievalError, VectorStore
from tests.conftest import KB_DIR


def test_loader_reads_kb_and_parses_header():
    docs = load_documents(KB_DIR)
    names = {d.document for d in docs}
    assert {"einstein", "fleming_penicillin", "python_language"} <= names
    e = next(d for d in docs if d.document == "einstein")
    assert e.metadata["title"] == "Albert Einstein" and "Note:" not in e.text
    assert e.page == 1 and e.source.endswith("einstein.txt")


def test_loader_handles_missing_path_and_unsupported(tmp_path):
    assert load_documents(tmp_path / "nope") == []
    (tmp_path / "x.bin").write_bytes(b"\x00")
    assert load_documents(tmp_path) == []


def test_chunker_respects_size_overlap_and_ids():
    text = " ".join(f"Sentence number {i} has exactly seven words." for i in range(30))
    chunks = chunk_text(text, chunk_size=40, overlap=14)
    assert len(chunks) > 3 and all(len(c.split()) <= 48 for c in chunks)
    assert chunks[0].split(".")[-2].strip() in chunks[1]  # overlap carries the last sentence forward
    ch = chunk_documents([Document(text=text, source="s.txt", document="doc", page=3, metadata={"title": "T"})], 40, 14)
    assert ch[0].evidence_id == "doc_CHUNK0" and ch[1].chunk_id == 1 and ch[0].page == 3 and ch[0].metadata["title"] == "T"


def test_hashing_embedder_is_normalised_and_deterministic():
    emb = HashingEmbedder()
    v = emb.encode(["Albert Einstein was born in Ulm.", "Albert Einstein was born in Ulm."])
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5) and np.allclose(v[0], v[1])


def test_retrieval_returns_relevant_document_with_metadata(retriever):
    ev = retriever.retrieve("Who discovered penicillin?", 3)
    assert ev and ev[0].document == "fleming_penicillin"
    e = ev[0]
    assert e.evidence_id.startswith("fleming_penicillin_CHUNK") and e.source.endswith(".txt") and e.page == 1 and e.score > 0
    assert e.metadata["title"].startswith("Penicillin")
    assert [x.score for x in ev] == sorted((x.score for x in ev), reverse=True)


def test_store_save_and_load_roundtrip(tmp_path, retriever):
    retriever.store.save(tmp_path / "db")
    loaded = VectorStore.load(tmp_path / "db", HashingEmbedder())
    r2 = Retriever(loaded, top_k=3)
    assert r2.retrieve("Eiffel Tower height", 1)[0].document == "eiffel_tower"
    assert len(loaded) == len(retriever.store)


def test_missing_store_raises_helpful_error(tmp_path):
    try:
        VectorStore.load(tmp_path / "missing", HashingEmbedder())
    except RetrievalError as exc:
        assert "build_vector_store" in str(exc)
    else:
        raise AssertionError("expected RetrievalError")


def test_empty_store_returns_no_evidence():
    r = Retriever(VectorStore(HashingEmbedder()))
    assert r.is_empty and r.retrieve("anything") == []


def test_metrics_recall_and_mrr():
    ranks = [["a", "b"], ["c", "a"], ["d", "e"]]
    rel = [["a"], ["a"], ["z"]]
    assert recall_at_k(ranks, rel, 1) == 1 / 3 and recall_at_k(ranks, rel, 2) == 2 / 3
    assert abs(mean_reciprocal_rank(ranks, rel) - (1 + 0.5 + 0) / 3) < 1e-9


def test_evaluate_retrieval_on_demo_queries(retriever):
    from app.utils.demo_data import build_retrieval_eval

    res = evaluate_retrieval(retriever, build_retrieval_eval())
    assert res["available"] and res["recall@5"] >= 0.9 and 0 < res["mrr"] <= 1
    assert evaluate_retrieval(retriever, [])["available"] is False
