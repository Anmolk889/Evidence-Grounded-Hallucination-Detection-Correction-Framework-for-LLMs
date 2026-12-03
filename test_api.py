import pytest

pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

import api.main as api_main  # noqa: E402


@pytest.fixture()
def client(pipeline, monkeypatch):
    monkeypatch.setattr(api_main, "_pipelines", {"proposed": pipeline})
    return TestClient(api_main.app)


def test_root_and_health(client):
    assert client.get("/").json()["docs"] == "/docs"
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["indexed_chunks"] > 0 and h["verifier"] == "heuristic"


def test_generate(client):
    r = client.post("/generate", json={"query": "Tell me about Isaac Newton"})
    assert r.status_code == 200 and "Newton" in r.json()["response"]


def test_detect_verify_correct(client):
    d = client.post("/detect", json={"response": "Isaac Newton died in 1750."}).json()
    assert d["results"][0]["detection"]["label"] in ("SUPPORTED", "UNSUPPORTED", "CONTRADICTED")
    v = client.post("/verify", json={"claims": ["Isaac Newton died in 1727.", "Isaac Newton died in 1750."]}).json()
    assert [x["verification"]["verdict"] for x in v["results"]] == ["SUPPORTED", "CONTRADICTED"]
    c = client.post("/correct", json={"response": "Isaac Newton died in 1750."}).json()
    assert "1727" in c["corrected_response"] and "1750" not in c["corrected_response"]


def test_pipeline_endpoint(client):
    r = client.post("/pipeline", json={"query": "Tell me about Marie Curie"})
    body = r.json()
    assert r.status_code == 200 and {"claims", "hallucination_analysis", "evidence", "corrected_response", "overall_confidence"} <= set(body)


def test_validation_errors(client):
    assert client.post("/pipeline", json={"query": ""}).status_code == 422
    assert client.post("/detect", json={}).status_code == 422
    assert client.post("/pipeline", json={"query": "x", "variant": "nonsense"}).status_code == 422
