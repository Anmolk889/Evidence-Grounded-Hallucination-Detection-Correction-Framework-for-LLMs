"""End-to-end evaluation, baseline-vs-proposed comparison and ablation study.

Nothing here contains pre-computed numbers: every metric is computed from the data passed in. When no data is
available the functions return ``{"available": False, "reason": ...}``.
"""
from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence

from app.confidence.estimator import brier_score, expected_calibration_error
from app.evaluation.correction_metrics import gold_check, measure_response_factuality, summarise_correction
from app.utils.helpers import content_tokens
from app.workflow.graph import ABLATIONS, HallucinationPipeline, build_variant


def gold_label_for_claim(claim: str, example: Dict[str, Any]) -> Optional[int]:
    """1 = the claim is correct, 0 = it contains the injected error, None = cannot be attributed."""
    wrong = example.get("wrong_value", "")
    if wrong and wrong.lower() in claim.lower():
        return 0
    sup = set(content_tokens(example.get("supported_claim", "")))
    toks = set(content_tokens(claim))
    if sup and toks and len(sup & toks) / len(toks) >= 0.6:
        return 1
    return None


def evaluate_end_to_end(system: HallucinationPipeline, examples: List[Dict[str, Any]], judge: Optional[HallucinationPipeline] = None, max_examples: Optional[int] = None) -> Dict[str, Any]:
    """Run ``system`` on examples ``{question, response, supported_claim, wrong_claim, wrong_value, correct_value}``.
    The pre-written response is analysed (generation is bypassed) so results do not depend on LLM sampling."""
    if not examples:
        return {"available": False, "reason": "no evaluation examples"}
    judge = judge or system
    rows: List[Dict[str, Any]] = []
    conf_probs: List[float] = []
    conf_labels: List[int] = []
    latency: List[float] = []
    for ex in examples[:max_examples]:
        t0 = time.perf_counter()
        res = system.run(ex["question"], response=ex["response"])
        latency.append(time.perf_counter() - t0)
        before = measure_response_factuality(judge, ex["response"])
        after = measure_response_factuality(judge, res["corrected_response"])
        cited = "_CHUNK" in res["corrected_response"]
        rows.append({"id": ex.get("id"), "before": before, "after": after, "gold": gold_check(ex, res["corrected_response"]), "cited": cited, "overall_confidence": res["overall_confidence"]})
        for a in res["hallucination_analysis"]:
            g = gold_label_for_claim(a["claim"], ex)
            if g is not None:
                conf_probs.append(a["confidence"])
                conf_labels.append(g)
    summary = summarise_correction(rows)
    n = len(rows)
    halluc_before = [r["before"]["n_contradicted"] + r["before"]["n_unsupported"] for r in rows]
    tot_before = sum(r["before"]["n_claims"] for r in rows)
    tot_after = sum(r["after"]["n_claims"] for r in rows)
    bad_after = sum(r["after"]["n_contradicted"] + r["after"]["n_unsupported"] for r in rows)
    ece, bins = expected_calibration_error(conf_probs, conf_labels)
    return {
        "available": True,
        "system": system.options.name,
        "n_examples": n,
        "hallucination_rate_before": (sum(halluc_before) / tot_before) if tot_before else float("nan"),
        "hallucination_rate_after": (bad_after / tot_after) if tot_after else float("nan"),
        "responses_with_hallucination_before": sum(1 for h in halluc_before if h > 0) / n,
        "evidence_supported_response_rate": sum(1 for r in rows if r["after"]["n_claims"] > 0 and r["after"]["n_supported"] == r["after"]["n_claims"] and r["cited"]) / n,
        "mean_overall_confidence": sum(r["overall_confidence"] for r in rows) / n,
        "mean_latency_sec": sum(latency) / n,
        "correction": summary,
        "calibration": {"n_claims": len(conf_probs), "brier": brier_score(conf_probs, conf_labels), "ece": ece, "bins": bins},
        "judge": {"verifier": judge.verifier.name, "embedder": getattr(judge.retriever, "embedder_name", "unknown"), "shared_with_system": judge is system},
        "evaluation_notice": "Automatic evidence-based proxy metrics; shared judge is not independent human factuality evaluation.",
        "assertive_claim_coverage": (tot_after / tot_before) if tot_before else 0.0,
        "rows": rows,
    }


def compare_systems(examples: List[Dict[str, Any]], names: Sequence[str] = ("baseline", "proposed"), judge: Optional[HallucinationPipeline] = None, max_examples: Optional[int] = None, **variant_kwargs: Any) -> Dict[str, Any]:
    """Evaluate several pipeline variants on the same examples with one shared judge, LLM and retriever."""
    if not examples:
        return {"available": False, "reason": "no evaluation examples"}
    shared = build_variant("proposed", **variant_kwargs)
    judge = judge or shared
    kw = dict(variant_kwargs)
    kw.setdefault("llm", shared.llm)
    kw.setdefault("retriever", shared.retriever)
    out: Dict[str, Any] = {"available": True, "systems": {}}
    for name in names:
        system = shared if name in ("proposed", "full") else build_variant(name, **kw)
        result = evaluate_end_to_end(system, examples, judge=judge, max_examples=max_examples)
        result.pop("rows", None)
        out["systems"][name] = result
    return out


def run_ablation(examples: List[Dict[str, Any]], names: Sequence[str] = tuple(ABLATIONS), **kwargs: Any) -> Dict[str, Any]:
    return compare_systems(examples, names=names, **kwargs)


def flatten_comparison(comp: Dict[str, Any]) -> List[Dict[str, Any]]:
    """One table row per system (for pandas / plotting)."""
    rows = []
    for name, r in comp.get("systems", {}).items():
        if not r.get("available"):
            continue
        c = r["correction"]
        rows.append(
            {
                "system": name,
                "hallucination_rate_before": r["hallucination_rate_before"],
                "hallucination_rate_after": r["hallucination_rate_after"],
                "factuality_after": c["factuality_after"],
                "correction_success_rate": c["correction_success_rate"],
                "gold_error_removed": c["gold_error_removed_rate"],
                "evidence_supported_response_rate": r["evidence_supported_response_rate"],
                "brier": r["calibration"]["brier"],
                "ece": r["calibration"]["ece"],
                "mean_overall_confidence": r["mean_overall_confidence"],
            }
        )
    return rows
