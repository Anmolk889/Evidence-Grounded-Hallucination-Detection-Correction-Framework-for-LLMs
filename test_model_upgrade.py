"""Offline regression tests for architecture-specific integrations (no model downloads)."""
import json
import sys
from types import SimpleNamespace
import numpy as np
import pytest
from app.config import Settings
from app.detection.classifier import default_target_modules
from app.generation.llm import OllamaLLM, OpenAICompatibleLLM
from app.retrieval.embeddings import SentenceTransformerEmbedder, HashingEmbedder
from app.retrieval.vector_store import VectorStore, RetrievalError


def test_model_defaults():
    cfg = Settings()
    assert cfg.llm.ollama.model == 'qwen3.5:4b'
    assert cfg.detector.base_model == 'answerdotai/ModernBERT-base'
    assert cfg.embedding.model == 'Qwen/Qwen3-Embedding-0.6B'
    assert cfg.verifier.nli_model == 'dleemiller/ModernCE-large-nli'


def test_modernbert_targets():
    model = SimpleNamespace(named_modules=lambda: [('model.layers.0.attn.Wqkv', object())])
    assert default_target_modules(model) == ['Wqkv']


def test_query_instruction_and_document_encoding(monkeypatch):
    calls = []
    class Fake:
        def __init__(self, name, **kwargs): pass
        def get_sentence_embedding_dimension(self): return 1024
        def encode(self, texts, **kwargs):
            calls.append(kwargs)
            return np.zeros((len(texts), 1024), dtype='float32')
    monkeypatch.setitem(sys.modules, 'sentence_transformers', SimpleNamespace(SentenceTransformer=Fake))
    e = SentenceTransformerEmbedder()
    assert e.encode(['doc']).shape == (1, 1024)
    assert e.encode_query(['claim']).shape == (1, 1024)
    assert calls[0]['prompt'] == '' and 'prompt_name' not in calls[0]
    assert calls[1]['prompt_name'] == 'query'


def test_search_uses_query_encoder(retriever, monkeypatch):
    called = []
    original = retriever.store.embedder.encode
    monkeypatch.setattr(retriever.store.embedder, 'encode_query', lambda texts: (called.extend(texts), original(texts))[1])
    assert retriever.store.search('Newton')
    assert called == ['Newton']


def test_old_qwen_embedding_protocol_rejected(tmp_path, retriever):
    retriever.store.save(tmp_path)
    p = tmp_path / 'meta.json'
    meta = json.loads(p.read_text())
    meta.pop('encoding_version')
    meta['embedder'] = 'Qwen/Qwen3-Embedding-0.6B'
    p.write_text(json.dumps(meta))
    e = HashingEmbedder()
    e.name = meta['embedder']
    with pytest.raises(RetrievalError, match='old encoding protocol'):
        VectorStore.load(tmp_path, e)


def test_ollama_disables_thinking_and_requires_exact_tag(monkeypatch):
    import app.generation.llm as module
    payloads = []
    response = SimpleNamespace(raise_for_status=lambda: None, json=lambda: {'models': [{'name': 'qwen3.5:9b'}], 'message': {'content': 'answer'}})
    monkeypatch.setattr(module.requests, 'get', lambda *a, **k: response)
    monkeypatch.setattr(module.requests, 'post', lambda *a, **k: (payloads.append(k['json']), response)[1])
    llm = OllamaLLM()
    assert not llm.is_available()
    assert llm.generate('test') == 'answer'
    assert payloads[0]['think'] is False and payloads[0]['options']['num_ctx'] == 8192


def test_groq_reasoning_configuration(monkeypatch):
    import app.generation.llm as module
    payloads = []
    response = SimpleNamespace(raise_for_status=lambda: None, json=lambda: {'choices': [{'message': {'content': 'answer'}}]})
    monkeypatch.setattr(module.requests, 'post', lambda *a, **k: (payloads.append(k['json']), response)[1])
    for model, effort in [('openai/gpt-oss-20b', 'low'), ('qwen/qwen3.8-27b', 'none')]:
        llm = OpenAICompatibleLLM(model, 'https://api.groq.com/openai/v1', api_key='test')
        assert llm.generate('test') == 'answer'
        assert payloads[-1]['reasoning_effort'] == effort
        assert 'max_completion_tokens' in payloads[-1]
        assert 'max_tokens' not in payloads[-1]
