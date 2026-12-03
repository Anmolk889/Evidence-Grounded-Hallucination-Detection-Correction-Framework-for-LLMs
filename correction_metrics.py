"""Correction metrics.

Automatic metrics re-analyse the corrected text with an independent *judge* pipeline (claim extraction -> retrieval ->
verification). Gold metrics use the known injected error (`wrong_value`) / truth (`correct_value`) of the synthetic
examples. Disclaimer sentences ("... could not be verified ...") are not counted as factual assertions.
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional

from app.correction.corrector import is_disclaimer, strip_citations
from app.utils.helpers import content_tokens, split_sentences


def _nan_mean(values: List[float]) -> float:
    vals = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return sum(vals) / len(vals) if vals else float("nan")


def assertive_text(response: str) -> str:
    """Response text without citations and without 'could not be verified' disclaimer sentences."""
    return " ".join(s for s in split_sentences(strip_citations(response)) if not is_disclaimer(s))


def measure_response_factuality(judge, response: str, query: str = "") -> Dict[str, Any]:
    """Claim-level factuality of ``response`` as judged by ``judge`` (a HallucinationPipeline)."""
    text = assertive_text(response)
    if not text.strip():
        return {"n_claims": 0, "n_supported": 0, "n_contradicted": 0, "n_unsupported": 0, "factuality": float("nan")}
    claims = judge.extractor.extract(text, atomic=True)
    ev = {c.claim_id: judge.retriever.retrieve(c.claim, judge.settings.retrieval.top_k) for c in claims}
    ver = judge.verifier.verify_claims(claims, ev)
    n_s = sum(v.verdict == "SUPPORTED" for v in ver)
    n_c = sum(v.verdict == "CONTRADICTED" for v in ver)
    n_u = sum(v.verdict == "INSUFFICIENT" for v in ver)
    return {"n_claims": len(ver), "n_supported": n_s, "n_contradicted": n_c, "n_unsupported": n_u, "factuality": (n_s / len(ver)) if ver else float("nan")}


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", strip_citations(s).lower())


def gold_check(example: Dict[str, Any], corrected: str) -> Dict[str, Optional[bool]]:
    text = _norm(assertive_text(corrected))
    wrong, right = example.get("wrong_value", ""), example.get("correct_value", "")
    sup_tokens = set(content_tokens(example.get("supported_claim", "")))
    cor_tokens = set(content_tokens(text))
    return {
        "error_removed": (wrong.lower() not in text) if wrong else None,
        "truth_inserted": (right.lower() in text) if right else None,
        "supported_preserved": (len(sup_tokens & cor_tokens) / len(sup_tokens) >= 0.75) if sup_tokens else None,
    }


def summarise_correction(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate per-example rows produced by :func:`app.evaluation.end_to_end.evaluate_end_to_end`."""
    if not rows:
        return {"available": False, "reason": "no examples"}
    bad_before = sum(r["before"]["n_contradicted"] + r["before"]["n_unsupported"] for r in rows)
    bad_after = sum(r["after"]["n_contradicted"] + r["after"]["n_unsupported"] for r in rows)
    with_issue = [r for r in rows if r["before"]["n_contradicted"] + r["before"]["n_unsupported"] > 0]
    fixed = [r for r in with_issue if r["after"]["n_supported"] > 0 and r["after"]["n_contradicted"] + r["after"]["n_unsupported"] == 0 and r["gold"].get("truth_inserted") is not False and r["gold"].get("supported_preserved") is not False]
    gold = {k: [r["gold"][k] for r in rows if r["gold"].get(k) is not None] for k in ("error_removed", "truth_inserted", "supported_preserved")}
    return {
        "available": True,
        "n_examples": len(rows),
        "factuality_before": _nan_mean([r["before"]["factuality"] for r in rows]),
        "factuality_after": _nan_mean([r["after"]["factuality"] for r in rows]),
        "unsupported_claims_before": bad_before,
        "unsupported_claims_after": bad_after,
        "unsupported_claim_reduction": ((bad_before - bad_after) / bad_before) if bad_before else float("nan"),
        "correction_success_rate": (len(fixed) / len(with_issue)) if with_issue else float("nan"),
        "gold_error_removed_rate": _nan_mean([float(x) for x in gold["error_removed"]]),
        "gold_truth_inserted_rate": _nan_mean([float(x) for x in gold["truth_inserted"]]),
        "gold_supported_preserved_rate": _nan_mean([float(x) for x in gold["supported_preserved"]]),
    }
