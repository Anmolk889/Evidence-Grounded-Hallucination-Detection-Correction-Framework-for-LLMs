"""Regression coverage for submission repair; no model downloads."""
import json
import pytest
from app.config import Settings, load_settings
from app.correction.corrector import ResponseCorrector
from app.evaluation.retrieval_metrics import recall_at_k
from app.evaluation.correction_metrics import summarise_correction
from app.retrieval.embeddings import HashingEmbedder
from app.retrieval.vector_store import VectorStore, RetrievalError
from app.schemas import Evidence, Verification
from app.utils.helpers import write_json
from app.utils.ragtruth import _label_for
from app.verification.verifier import EvidenceVerifier
from tests.test_correction import analyse
from tests.conftest import ScriptedLLM


def test_fake_citation_rejected(retriever):
    response = 'Isaac Newton died in 1750.'
    claims, ver, evidence = analyse(retriever, response)
    result = ResponseCorrector(ScriptedLLM(['Newton died in 1727 [fabricated_CHUNK0].'])).correct(response, claims, ver, evidence)
    assert result.method == 'extractive'
    assert 'fabricated' not in result.corrected_response


def test_low_relevance_is_insufficient():
    ev = [Evidence(evidence_id='a', text='Newton died in 1727.', score=0.01)]
    assert EvidenceVerifier('heuristic', settings=Settings()).verify('C1', 'Newton died in 1727.', ev).verdict == 'INSUFFICIENT'


def test_final_verification_and_abstention(pipeline):
    result = pipeline.run('q', response='Isaac Newton died in 1750.')
    assert '1727' in result['corrected_response']
    assert result['final_claim_checks'][0]['verdict'] == 'SUPPORTED'
    assert result['confidence_is_calibrated'] is False
    unknown = pipeline.run('q', response='Isaac Newton wrote extensively on alchemy.')
    assert unknown['final_claim_checks'][0]['verdict'] == 'ABSTAINED'
    assert unknown['overall_confidence'] == 0


def test_replacement_failing_reverification_is_flagged(retriever):
    response = 'Isaac Newton died in 1750.'
    claims, ver, evidence = analyse(retriever, response)
    class Reject:
        def verify(self, claim_id, claim, evidence):
            return Verification(claim_id=claim_id, verdict='INSUFFICIENT', confidence=0.9, support_probability=0)
    result = ResponseCorrector(mode='extractive', verifier=Reject()).correct(response, claims, ver, evidence)
    assert result.actions[0].action == 'FLAGGED_UNVERIFIED'
    assert 'could not be verified' in result.corrected_response


def test_missing_verification_is_not_silent(retriever):
    response = 'Isaac Newton died in 1750.'
    claims, _, evidence = analyse(retriever, response)
    result = ResponseCorrector().correct(response, claims, [], evidence)
    assert result.actions[0].action == 'FLAGGED_UNVERIFIED'


def test_missing_index_matrix_rejected(tmp_path, retriever):
    retriever.store.save(tmp_path)
    (tmp_path / 'embeddings.npy').unlink()
    with pytest.raises(RetrievalError):
        VectorStore.load(tmp_path, HashingEmbedder())


def test_multi_relevant_recall():
    assert recall_at_k([['a']], [['a', 'b']], 1) == 0.5


def test_invalid_yaml_not_ignored(tmp_path):
    p = tmp_path / 'config.yaml'
    p.write_text('retrieval: [')
    with pytest.raises(Exception):
        load_settings(p)


def test_json_undefined_metric_is_null(tmp_path):
    p = write_json({'x': float('nan')}, tmp_path / 'test.json')
    assert json.loads(p.read_text()) == {'x': None}


def test_ragtruth_implicit_true_not_false():
    assert _label_for(0, 12, [{'start': 0, 'end': 10, 'label_type': 'Evident Conflict', 'implicit_true': True}]) == 'UNSUPPORTED'


def test_ragtruth_failure_not_replaced_with_demo(monkeypatch):
    import app.utils.ragtruth as rt
    from scripts.train_detector import load_splits
    def fail(**kwargs):
        raise RuntimeError('network unavailable')
    monkeypatch.setattr(rt, 'load_ragtruth', fail)
    with pytest.raises(RuntimeError, match='RAGTruth is required'):
        load_splits('ragtruth', 10)
