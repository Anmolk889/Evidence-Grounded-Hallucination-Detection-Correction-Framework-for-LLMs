from app.claims.extractor import ClaimExtractor, rule_based_claims
from tests.conftest import ScriptedLLM

EINSTEIN = "Albert Einstein was born in Germany in 1879 and won the Nobel Prize in Physics in 1921."


def test_einstein_example_splits_into_four_atomic_claims():
    claims = ClaimExtractor(mode="rules").extract(EINSTEIN)
    assert [c.claim for c in claims] == [
        "Albert Einstein was born in Germany.",
        "Albert Einstein was born in 1879.",
        "Albert Einstein won the Nobel Prize in Physics.",
        "Albert Einstein won the Nobel Prize in 1921.",
    ]
    assert [c.claim_id for c in claims] == ["C1", "C2", "C3", "C4"]
    assert all(c.source_sentence == EINSTEIN for c in claims)
    assert claims[1].claim_type == "temporal" and claims[0].claim_type == "factual"


def test_structured_output_fields():
    c = ClaimExtractor(mode="rules").extract(EINSTEIN)[0].model_dump()
    assert set(c) == {"claim_id", "claim", "source_sentence", "sentence_index", "claim_type"}


def test_pronoun_resolution_and_sentence_index():
    claims = ClaimExtractor(mode="rules").extract("Marie Curie was born in Warsaw. She won two Nobel Prizes.")
    assert claims[1].claim.startswith("Marie Curie won")
    assert claims[1].sentence_index == 1


def test_non_factual_sentences_are_skipped():
    claims = ClaimExtractor(mode="rules").extract("I think it is beautiful. Is it tall? The Eiffel Tower is in Paris.")
    assert [c.claim for c in claims] == ["The Eiffel Tower is in Paris."]


def test_sentence_level_mode_keeps_whole_sentences():
    claims = ClaimExtractor(mode="rules").extract(EINSTEIN, atomic=False)
    assert len(claims) == 1 and claims[0].claim == EINSTEIN


def test_llm_json_extraction_is_used_and_validated():
    llm = ScriptedLLM(['[{"sentence_index": 0, "claim": "Penicillin was discovered by Alexander Fleming."}, {"sentence_index": 0, "claim": "x"}]'])
    claims = ClaimExtractor(llm, mode="llm").extract("Penicillin was discovered by Alexander Fleming in 1928.")
    assert [c.claim for c in claims] == ["Penicillin was discovered by Alexander Fleming."]  # too-short "x" dropped


def test_llm_garbage_falls_back_to_rules():
    llm = ScriptedLLM(["sorry, I cannot do that"])
    claims = ClaimExtractor(llm, mode="llm").extract(EINSTEIN)
    assert len(claims) == 4


def test_empty_input():
    assert ClaimExtractor(mode="rules").extract("") == []
    assert rule_based_claims("")[0] == []
