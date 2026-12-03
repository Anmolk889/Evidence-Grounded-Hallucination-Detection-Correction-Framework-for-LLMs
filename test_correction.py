from app.claims.extractor import ClaimExtractor
from app.config import Settings
from app.correction.corrector import ResponseCorrector, is_disclaimer, strip_citations
from app.utils.helpers import split_sentences
from app.verification.verifier import EvidenceVerifier
from tests.conftest import ScriptedLLM


def analyse(retriever, response):
    claims = ClaimExtractor(mode="rules").extract(response)
    ev = {c.claim_id: retriever.retrieve(c.claim, 4) for c in claims}
    ver = EvidenceVerifier("heuristic", None, Settings(demo_mode=True)).verify_claims(claims, ev)
    return claims, ver, ev


def test_contradicted_claim_is_replaced_with_evidence_and_supported_part_kept(retriever):
    response = "Isaac Newton died in 1750. Isaac Newton published the Principia in 1687."
    claims, ver, ev = analyse(retriever, response)
    res = ResponseCorrector().correct(response, claims, ver, ev)
    assert "1750" not in res.corrected_response
    assert "1727" in res.corrected_response and "[isaac_newton_CHUNK" in res.corrected_response
    assert "Isaac Newton published the Principia in 1687" in res.corrected_response  # correct part preserved
    assert {a.action for a in res.actions} == {"REPLACED", "KEPT"} and res.changed


def test_replacement_text_comes_verbatim_from_evidence(retriever):
    response = "Albert Einstein died in Berlin in 1955."
    claims, ver, ev = analyse(retriever, response)
    res = ResponseCorrector().correct(response, claims, ver, ev)
    action = next(a for a in res.actions if a.action == "REPLACED")
    evidence_text = " ".join(e.text for items in ev.values() for e in items)
    tail = action.replacement.split(" ", 2)[2]  # drop the (possibly pronoun-substituted) subject
    assert tail in evidence_text


def test_unverifiable_claim_is_flagged_not_invented(retriever):
    response = "Isaac Newton wrote extensively on alchemy."
    claims, ver, ev = analyse(retriever, response)
    res = ResponseCorrector().correct(response, claims, ver, ev)
    assert is_disclaimer(res.corrected_response) and "alchemy" in res.corrected_response
    assert res.actions[0].action == "FLAGGED_UNVERIFIED"


def test_fully_supported_response_only_gains_citations(retriever):
    response = "Penicillin was discovered by Alexander Fleming."
    claims, ver, ev = analyse(retriever, response)
    res = ResponseCorrector().correct(response, claims, ver, ev)
    assert strip_citations(res.corrected_response) == response and "_CHUNK" in res.corrected_response and not res.changed


def test_llm_correction_used_only_with_evidence_references(retriever):
    response = "Isaac Newton died in 1750."
    claims, ver, ev = analyse(retriever, response)
    llm = ScriptedLLM(["Isaac Newton died on 20 March 1727 [isaac_newton_CHUNK0]."])
    assert ResponseCorrector(llm).correct(response, claims, ver, ev).method == "llm"
    llm2 = ScriptedLLM(["Isaac Newton died in 1727."])  # no evidence reference -> rejected
    assert ResponseCorrector(llm2).correct(response, claims, ver, ev).method == "extractive"


def test_non_claim_sentences_untouched(retriever):
    response = "Is it tall? Isaac Newton died in 1750."
    claims, ver, ev = analyse(retriever, response)
    res = ResponseCorrector().correct(response, claims, ver, ev)
    assert res.corrected_response.startswith("Is it tall?")
    assert len(split_sentences(res.corrected_response)) >= 2
