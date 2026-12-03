import pytest

from app.detection.classifier import SklearnDetector
from app.detection.inference import HallucinationDetector
from app.evaluation.detection_metrics import compute_detection_metrics, evaluate_detector
from app.evaluation.end_to_end import compare_systems, evaluate_end_to_end
from app.generation.llm import FallbackLLM, build_llm
from app.utils.demo_data import build_demo_records, build_e2e_examples, split_by_fact
from app.workflow.graph import ABLATIONS, HallucinationPipeline, build_variant, run_hallucination_pipeline
from tests.conftest import KB_DIR
from app.utils.helpers import split_sentences

REQUIRED_KEYS = {"query", "original_response", "claims", "hallucination_analysis", "evidence", "corrected_response", "overall_confidence"}


def test_pipeline_result_structure_and_correction(pipeline):
    res = pipeline.run("Tell me about Albert Einstein", response="Albert Einstein was born in Ulm in 1878. He published the special theory of relativity in 1905.")
    assert REQUIRED_KEYS <= set(res)
    by_claim = {a["claim"]: a for a in res["hallucination_analysis"]}
    wrong = next(a for c, a in by_claim.items() if "1878" in c)
    assert wrong["status"] == "CONTRADICTED" and wrong["needs_correction"] and wrong["evidence"]
    assert "1878" not in res["corrected_response"] and "1879" in res["corrected_response"]
    assert "special theory of relativity in 1905" in res["corrected_response"]
    assert 0.0 <= res["overall_confidence"] <= 1.0 and res["hallucination_detected"]
    for a in res["hallucination_analysis"]:
        assert set(a) >= {"claim_id", "claim", "status", "evidence", "confidence"} and 0 <= a["confidence"] <= 1
    assert res["backends"]["verifier"] == "heuristic" and "verify_evidence" in res["timings"]


def test_generation_path_uses_the_llm(pipeline):
    res = pipeline.run("Who discovered penicillin?")
    assert "Fleming" in res["original_response"]
    assert any(a["status"] != "SUPPORTED" for a in res["hallucination_analysis"])  # canned demo answer contains an error


def test_run_hallucination_pipeline_api_and_validation(pipeline):
    assert REQUIRED_KEYS <= set(run_hallucination_pipeline("Tell me about Apollo 11", pipeline=pipeline))
    with pytest.raises(ValueError):
        run_hallucination_pipeline("   ", pipeline=pipeline)


def test_sequential_runner_matches_langgraph(pipeline):
    a = pipeline.run("q", response="Isaac Newton died in 1750.")
    graph = pipeline.graph
    pipeline.graph = None  # force the no-LangGraph fallback
    try:
        b = pipeline.run("q", response="Isaac Newton died in 1750.")
    finally:
        pipeline.graph = graph
    assert a["corrected_response"] == b["corrected_response"] and a["overall_confidence"] == b["overall_confidence"]


def test_langgraph_is_used_when_installed(pipeline):
    pytest.importorskip("langgraph")
    assert pipeline.graph is not None


def test_failing_node_does_not_crash_pipeline(pipeline, monkeypatch):
    monkeypatch.setattr(pipeline.verifier, "verify_claims", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    res = pipeline.run("q", response="Isaac Newton died in 1750.")
    assert any("verify_evidence" in w and "boom" in w for w in res["warnings"])
    assert res["corrected_response"]


def test_empty_response_and_empty_knowledge_base(pipeline):
    res = pipeline.run("q", response="")
    assert res["claims"] == [] and res["overall_confidence"] == 0.0

    class Empty:
        is_empty, embedder_name = True, "none"

        def retrieve(self, *a, **k):
            return []

    p = HallucinationPipeline(settings=pipeline.settings, llm=pipeline.llm, retriever=Empty(), extractor=pipeline.extractor, detector=pipeline.detector, verifier=pipeline.verifier)
    res = p.run("q", response="Isaac Newton died in 1750.")
    assert res["hallucination_analysis"][0]["status"] == "UNSUPPORTED"
    assert "could not be verified" in res["corrected_response"]
    assert any("No evidence" in w for w in res["warnings"])


def test_unavailable_ollama_falls_back_to_offline_mock(settings):
    settings.llm.provider = "ollama"
    settings.llm.ollama.base_url = "http://127.0.0.1:9"  # nothing listens here
    llm = build_llm(settings)
    assert isinstance(llm, FallbackLLM) and llm.using_fallback and not llm.is_real
    assert "Einstein" in llm.generate("[TASK:GENERATE]\nQuestion: Tell me about Einstein")


def test_missing_api_key_is_handled(settings):
    settings.llm.provider = "openai_compatible"
    settings.llm.openai_compatible.api_key = ""
    assert build_llm(settings).using_fallback


def test_all_variants_run(retriever, settings):
    for name in ["baseline"] + ABLATIONS:
        p = build_variant(name, settings=settings, retriever=retriever)
        res = p.run("Tell me about Isaac Newton", response="Isaac Newton died in 1750.")
        assert REQUIRED_KEYS <= set(res) and res["pipeline"] == name


def test_no_rag_variant_has_no_evidence(retriever, settings):
    res = build_variant("no_rag", settings=settings, retriever=retriever).run("q", response="Isaac Newton died in 1750.")
    assert res["evidence"] == []


# ---------------------------------------------------------------- detector + evaluation
def test_sklearn_detector_trains_and_beats_chance():
    sp = split_by_fact(build_demo_records())
    det = SklearnDetector().fit(sp["train"])
    m = evaluate_detector(det, sp["test"])
    assert m["accuracy"] > 0.6 and m["confusion_matrix"]["labels"] == ["SUPPORTED", "UNSUPPORTED", "CONTRADICTED"]


def test_sklearn_detector_roundtrip_and_unified_detector(tmp_path, settings):
    sp = split_by_fact(build_demo_records())
    SklearnDetector().fit(sp["train"]).save(tmp_path / "d.joblib")
    settings.detector.sklearn_path = str(tmp_path / "d.joblib")
    settings.detector.adapter_path = ""
    det = HallucinationDetector("auto", settings)
    assert det.backend == "sklearn"
    d = det.detect("C1", "Albert Einstein was born in Munich in 1879.", "Albert Einstein was a theoretical physicist. He was born on 14 March 1879 in Ulm.")
    assert d.label in ("SUPPORTED", "UNSUPPORTED", "CONTRADICTED") and abs(sum(d.probabilities.values()) - 1) < 1e-3


def test_missing_lora_adapter_falls_back(settings):
    settings.detector.adapter_path = "models/does-not-exist"
    settings.detector.sklearn_path = "models/nope.joblib"
    det = HallucinationDetector("lora", settings)
    assert det.backend == "baseline" and det.warnings


def test_detection_metrics_known_values():
    m = compute_detection_metrics(["SUPPORTED", "SUPPORTED", "UNSUPPORTED", "CONTRADICTED"], ["SUPPORTED", "UNSUPPORTED", "UNSUPPORTED", "CONTRADICTED"])
    assert m["accuracy"] == 0.75 and m["confusion_matrix"]["matrix"][0] == [1, 1, 0]
    assert abs(m["per_class"]["SUPPORTED"]["recall"] - 0.5) < 1e-9
    assert compute_detection_metrics([], [])["available"] is False


def test_end_to_end_evaluation_runs_and_improves_factuality(retriever, settings):
    system = build_variant("proposed", settings=settings, retriever=retriever)
    res = evaluate_end_to_end(system, build_e2e_examples()[:8])
    assert res["available"] and 0 <= res["hallucination_rate_before"] <= 1
    assert res["hallucination_rate_after"] <= res["hallucination_rate_before"]
    assert 0 <= res["calibration"]["brier"] <= 1 and "ece" in res["calibration"]
    assert evaluate_end_to_end(system, [])["available"] is False


def test_compare_systems_reports_baseline_and_proposed(retriever, settings):
    comp = compare_systems(build_e2e_examples()[:4], names=["baseline", "proposed"], settings=settings, retriever=retriever)
    assert set(comp["systems"]) == {"baseline", "proposed"}


def test_demo_dataset_is_marked_synthetic_and_grounded_in_kb():
    recs = build_demo_records()
    assert recs and all(r["synthetic"] for r in recs) and {r["label"] for r in recs} == {"SUPPORTED", "UNSUPPORTED", "CONTRADICTED"}
    kb_text = " ".join(p.read_text(encoding="utf-8") for p in KB_DIR.glob("*.txt"))
    for r in recs[:30]:
        assert all(s in kb_text for s in split_sentences(r["context"]))


def test_sklearn_detector_handles_empty_context(retriever, settings):
    sp = split_by_fact(build_demo_records())
    det = SklearnDetector().fit(sp["train"])
    assert det.predict_proba(["Albert Einstein was born in Ulm."], [""]).shape == (1, 3)
    res = build_variant("no_rag", settings=settings, retriever=retriever, detector=None).run("q", response="Albert Einstein was born in Ulm in 1878.")
    assert res["claims"]
