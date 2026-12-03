from app.config import Settings
from app.schemas import Evidence
from app.verification.verifier import EvidenceVerifier
from tests.conftest import ScriptedLLM


def verify(retriever, claim, backend="heuristic", llm=None):
    v = EvidenceVerifier(backend, llm, Settings(demo_mode=True))
    return v.verify("C1", claim, retriever.retrieve(claim, 4))


def test_supported_claim(retriever):
    r = verify(retriever, "Penicillin was discovered by Alexander Fleming.")
    assert r.verdict == "SUPPORTED" and r.confidence > 0.7 and r.evidence_ids[0].startswith("fleming_penicillin")


def test_wrong_year_is_contradicted(retriever):
    r = verify(retriever, "Isaac Newton died in 1750.")
    assert r.verdict == "CONTRADICTED" and r.support_probability < 0.2 and r.evidence_ids


def test_wrong_place_is_contradicted(retriever):
    assert verify(retriever, "Albert Einstein died in Berlin in 1955.").verdict == "CONTRADICTED"


def test_negated_fact_is_contradicted(retriever):
    assert verify(retriever, "Python is named after the snake.").verdict == "CONTRADICTED"


def test_unrelated_claim_is_insufficient_not_supported(retriever):
    r = verify(retriever, "Isaac Newton wrote extensively on alchemy.")
    assert r.verdict == "INSUFFICIENT" and r.evidence_ids == []


def test_similarity_is_not_proof():
    # highly similar evidence that does NOT state the claim must not be accepted
    ev = [Evidence(evidence_id="D_CHUNK0", text="The Eiffel Tower is located in Paris and is about 330 metres tall.", score=0.95)]
    r = EvidenceVerifier("heuristic", None, Settings(demo_mode=True)).verify("C1", "The Eiffel Tower was painted red in 1950.", ev)
    assert r.verdict != "SUPPORTED"


def test_no_evidence_is_insufficient():
    r = EvidenceVerifier("heuristic", None, Settings(demo_mode=True)).verify("C1", "Anything.", [])
    assert r.verdict == "INSUFFICIENT" and "No evidence" in r.rationale


def test_output_schema(retriever):
    d = verify(retriever, "Penicillin was discovered by Alexander Fleming.").model_dump()
    assert {"claim_id", "verdict", "confidence", "evidence_ids", "support_probability", "per_evidence"} <= set(d)


def test_llm_backend_parses_json_and_validates_evidence_ids(retriever):
    llm = ScriptedLLM(['{"verdict": "CONTRADICTS", "confidence": 0.9, "evidence_ids": ["einstein_CHUNK0", "bogus"], "reason": "dates differ"}'])
    ev = retriever.retrieve("Albert Einstein was born in 1878.", 3)
    v = EvidenceVerifier("llm", llm, Settings(demo_mode=True))
    assert v.backend == "llm"
    r = v.verify("C1", "Albert Einstein was born in 1878.", ev)
    assert r.verdict == "CONTRADICTED" and "bogus" not in r.evidence_ids


def test_llm_backend_bad_json_falls_back_to_heuristic(retriever):
    llm = ScriptedLLM(["not json"])
    v = EvidenceVerifier("llm", llm, Settings(demo_mode=True))
    r = v.verify("C1", "Isaac Newton died in 1750.", retriever.retrieve("Isaac Newton died in 1750.", 3))
    assert r.verdict == "CONTRADICTED" and r.backend == "heuristic"


def test_nli_aggregation_with_fake_model(retriever):
    class FakeNLI:
        name = "fake"

        def predict(self, premises, hypotheses):
            return [{"entail": 0.05, "contradict": 0.9, "neutral": 0.05} for _ in premises]

    v = EvidenceVerifier("heuristic", None, Settings(demo_mode=True))
    v._nli, v.backend = FakeNLI(), "nli"
    r = v.verify("C1", "Albert Einstein was born in 1880.", retriever.retrieve("Albert Einstein born", 2))
    assert r.verdict == "CONTRADICTED" and r.backend == "nli" and r.confidence >= 0.9


def test_unavailable_nli_model_degrades_gracefully():
    s = Settings(demo_mode=False)
    s.verifier.nli_model = "this/model-does-not-exist"
    v = EvidenceVerifier("nli", None, s)
    assert v.backend == "heuristic" and v.warnings
