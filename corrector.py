"""Evidence-grounded automatic correction.

Rules enforced by both strategies:
1. only UNSUPPORTED / CONTRADICTED claims are touched,
2. replacements come verbatim from retrieved evidence (nothing is invented),
3. supported parts of the original response are preserved,
4. claims the evidence cannot settle are explicitly marked as not verifiable,
5. evidence references such as [einstein_CHUNK0] are kept next to every grounded statement.

``extractive`` (default offline strategy) rebuilds the response sentence by sentence. ``llm`` asks the configured LLM to
rewrite under the same rules and falls back to ``extractive`` when the output is unusable.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence

from pydantic import BaseModel, Field

from app.generation.llm import TASK_CORRECT, BaseLLM, LLMError
from app.schemas import Claim, Evidence, Verification
from app.utils.helpers import content_tokens, get_logger, split_sentences
from app.utils.lexical import lexical_stance

logger = get_logger(__name__)
UNVERIFIED_MARKER = "could not be verified"
_PRONOUNS = {"he", "she", "it", "they", "his", "her", "its", "their"}


class CorrectionAction(BaseModel):
    claim_id: str
    action: str  # KEPT | REPLACED | FLAGGED_UNVERIFIED
    original: str
    replacement: str = ""
    evidence_ids: List[str] = Field(default_factory=list)


class CorrectionResult(BaseModel):
    corrected_response: str
    actions: List[CorrectionAction] = Field(default_factory=list)
    method: str = "extractive"
    changed: bool = False


def leading_subject(claim: str) -> str:
    words = claim.rstrip(".").split()
    run: List[str] = []
    for w in words:
        if w[0].isupper() or w.isdigit() or w.lower() in {"of", "van", "von", "de"}:
            run.append(w)
        else:
            break
    return " ".join(run)


def _cite(ids: Sequence[str]) -> str:
    uniq = list(dict.fromkeys(ids))
    return " " + " ".join(f"[{i}]" for i in uniq) if uniq else ""


def strip_citations(text: str) -> str:
    return re.sub(r"\s*\[[A-Za-z0-9_\-]+_CHUNK\d+\]", "", text).strip()


def is_disclaimer(sentence: str) -> bool:
    return UNVERIFIED_MARKER in sentence.lower()


class ResponseCorrector:
    def __init__(self, llm: Optional[BaseLLM] = None, mode: str = "auto", verifier=None):
        self.llm = llm
        self.mode = mode.lower()
        self.verifier = verifier

    def correct(self, response: str, claims: Sequence[Claim], verifications: Sequence[Verification], evidence_map: Dict[str, List[Evidence]]) -> CorrectionResult:
        ver = {v.claim_id: v for v in verifications}
        needs = [c for c in claims if ver.get(c.claim_id) and ver[c.claim_id].verdict != "SUPPORTED"]
        if not needs:
            return self._extractive(response, claims, ver, evidence_map)  # only adds citations
        use_llm = self.mode == "llm" or (self.mode == "auto" and self.llm is not None and getattr(self.llm, "is_real", False))
        if use_llm:
            result = self._llm_correct(response, claims, ver, evidence_map)
            if result is not None:
                return result
        return self._extractive(response, claims, ver, evidence_map)

    # -- extractive -----------------------------------------------------------------------------------
    def _replacement_sentence(self, claim: Claim, v: Verification, evidence_map: Dict[str, List[Evidence]]) -> tuple[str, List[str]]:
        pool = [e for e in evidence_map.get(claim.claim_id, []) if e.evidence_id in v.evidence_ids]
        best, best_ev, best_key = "", None, (-1.0,)
        for e in pool:
            st = lexical_stance(claim.claim, e.text, hint=str(e.metadata.get("title", "")))
            key = (st.overlap,)
            if st.sentence and key > best_key:
                best, best_ev, best_key = st.sentence, e, key
        if not best or best_ev is None:
            return "", []
        words = best.split()
        if words and words[0].lower() in _PRONOUNS:
            subj = leading_subject(claim.claim)
            if subj:
                words = subj.split() + words[1:] if words[0].lower() in {"he", "she", "it", "they"} else [subj + "'s"] + words[1:]
                best = " ".join(words)
        # Re-check the replacement against its cited passage, not the original claim.
        if self.verifier is not None:
            check = self.verifier.verify(claim.claim_id, best.strip(), [best_ev])
            if check.verdict != "SUPPORTED" or best_ev.evidence_id not in check.evidence_ids:
                return "", []
        return best.strip(), [best_ev.evidence_id]

    def _extractive(self, response: str, claims: Sequence[Claim], ver: Dict[str, Verification], evidence_map: Dict[str, List[Evidence]]) -> CorrectionResult:
        sentences = split_sentences(response)
        by_sentence: Dict[int, List[Claim]] = {}
        for c in claims:
            by_sentence.setdefault(c.sentence_index, []).append(c)
        actions: List[CorrectionAction] = []
        out: List[str] = []
        emitted_tokens: List[set] = []
        changed = False
        for idx, sent in enumerate(sentences):
            group = by_sentence.get(idx)
            if not group:
                from app.claims.extractor import is_check_worthy
                if is_check_worthy(sent):
                    out.append(f'The statement "{sent.rstrip(".")}" {UNVERIFIED_MARKER} from the available evidence.')
                    changed = True
                else:
                    out.append(sent)
                continue
            if any(c.claim_id not in ver for c in group):
                out.append(f'The statement "{sent.rstrip(".")}" {UNVERIFIED_MARKER} from the available evidence.')
                actions.extend(CorrectionAction(claim_id=c.claim_id, action="FLAGGED_UNVERIFIED", original=c.claim) for c in group)
                changed = True
                continue
            if all(ver[c.claim_id].verdict == "SUPPORTED" for c in group):
                ids = [i for c in group for i in ver[c.claim_id].evidence_ids]
                out.append(sent + _cite(ids))
                actions += [CorrectionAction(claim_id=c.claim_id, action="KEPT", original=c.claim, evidence_ids=ver[c.claim_id].evidence_ids) for c in group]
                continue
            changed = True
            segments: List[str] = []
            for c in group:
                v = ver[c.claim_id]
                if v.verdict == "SUPPORTED":
                    toks = set(content_tokens(c.claim))
                    dup = any(toks and len(toks & e) / len(toks) >= 0.9 for e in emitted_tokens)
                    if not dup:
                        segments.append(c.claim.rstrip() + _cite(v.evidence_ids))
                        emitted_tokens.append(toks)
                    actions.append(CorrectionAction(claim_id=c.claim_id, action="KEPT", original=c.claim, evidence_ids=v.evidence_ids))
                elif v.verdict == "CONTRADICTED":
                    rep, ids = self._replacement_sentence(c, v, evidence_map)
                    toks = set(content_tokens(rep))
                    if rep and not any(toks and toks == e for e in emitted_tokens):
                        segments.append(rep.rstrip() + _cite(ids))
                        emitted_tokens.append(toks)
                        actions.append(CorrectionAction(claim_id=c.claim_id, action="REPLACED", original=c.claim, replacement=rep, evidence_ids=ids))
                    elif rep:
                        actions.append(CorrectionAction(claim_id=c.claim_id, action="REPLACED", original=c.claim, replacement=rep, evidence_ids=ids))
                    else:
                        segments.append(f'The statement "{c.claim.rstrip(".")}" {UNVERIFIED_MARKER} from the available evidence.')
                        actions.append(CorrectionAction(claim_id=c.claim_id, action="FLAGGED_UNVERIFIED", original=c.claim))
                else:  # INSUFFICIENT
                    segments.append(f'The statement "{c.claim.rstrip(".")}" {UNVERIFIED_MARKER} from the available evidence.')
                    actions.append(CorrectionAction(claim_id=c.claim_id, action="FLAGGED_UNVERIFIED", original=c.claim))
            out.append(" ".join(segments))
        return CorrectionResult(corrected_response=" ".join(s for s in out if s).strip(), actions=actions, method="extractive", changed=changed)

    # -- LLM ------------------------------------------------------------------------------------------
    def _llm_correct(self, response: str, claims: Sequence[Claim], ver: Dict[str, Verification], evidence_map: Dict[str, List[Evidence]]) -> Optional[CorrectionResult]:
        lines, used = [], {}
        for c in claims:
            v = ver.get(c.claim_id)
            if v is None:
                continue
            lines.append(f"- {c.claim_id}: \"{c.claim}\" -> {v.verdict}")
            for e in evidence_map.get(c.claim_id, [])[:3]:
                used[e.evidence_id] = e.text
        ev_block = "\n".join(f"[{k}] {t}" for k, t in used.items())
        prompt = (
            f"{TASK_CORRECT}\nRewrite the ORIGINAL RESPONSE so that it is faithful to the EVIDENCE.\n"
            "Rules: (1) change only claims marked CONTRADICTED or INSUFFICIENT; (2) use only facts stated in the evidence, never invent facts; "
            "(3) keep all SUPPORTED content; (4) for INSUFFICIENT claims write that the claim could not be verified; "
            "(5) append the evidence id in square brackets, e.g. [einstein_CHUNK0], after each grounded statement.\n"
            f"ORIGINAL RESPONSE:\n{response}\n\nCLAIM VERDICTS:\n" + "\n".join(lines) + f"\n\nEVIDENCE:\n{ev_block}\n\nCorrected response:"
        )
        try:
            text = self.llm.generate(prompt, temperature=0.0, max_tokens=400).strip()
        except LLMError as exc:
            logger.warning("LLM correction failed (%s); using extractive correction", exc)
            return None
        cited = re.findall(r"\[([^\]]+_CHUNK\d+)\]", text)
        if len(text) < 15 or not cited or not set(cited).issubset(used):
            logger.info("LLM correction lacked evidence references; using extractive correction")
            return None
        actions = [CorrectionAction(claim_id=c.claim_id, action="KEPT" if ver[c.claim_id].verdict == "SUPPORTED" else "REPLACED", original=c.claim, evidence_ids=ver[c.claim_id].evidence_ids) for c in claims if c.claim_id in ver]
        return CorrectionResult(corrected_response=text, actions=actions, method="llm", changed=True)
