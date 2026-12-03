"""Evidence verification: does the retrieved evidence SUPPORT, CONTRADICT or fail to establish (INSUFFICIENT) a claim?

Semantic similarity alone is never treated as proof. Backends:
* ``nli``       - a cross-encoder NLI model (premise = evidence sentence window, hypothesis = claim)
* ``llm``       - the configured LLM as an entailment judge (JSON verdict)
* ``heuristic`` - offline lexical check with number / entity / negation conflict detection (fallback)
``auto`` picks nli (full mode) -> llm (if a real LLM is configured) -> heuristic.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.config import Settings, get_settings
from app.generation.llm import TASK_VERIFY, BaseLLM, LLMError
from app.schemas import Claim, Evidence, Verification
from app.utils.helpers import content_tokens, extract_json, get_logger, split_sentences
from app.utils.lexical import lexical_stance

logger = get_logger(__name__)
_STANCE_NAMES = {"SUPPORTS": "SUPPORTS", "CONTRADICTS": "CONTRADICTS", "NEUTRAL": "INSUFFICIENT"}


class NLIModel:
    """Thin wrapper around a Hugging Face NLI cross-encoder."""

    def __init__(self, model_name: str):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.device = "cpu"  # reserve GPU memory for generation and LoRA training
        self.model.to(self.device).eval()
        id2label = {int(k): str(v).lower() for k, v in self.model.config.id2label.items()}
        self.idx = {}
        for i, lab in id2label.items():
            for key in ("entail", "contradict", "neutral"):
                if key in lab:
                    self.idx[key] = i
        if len(self.idx) != 3 and model_name == "dleemiller/ModernCE-large-nli" and id2label == {0: "label_0", 1: "label_1", 2: "label_2"}:
            # The model card documents this exact order for generic label names.
            self.idx = {"contradict": 0, "entail": 1, "neutral": 2}
        if len(self.idx) != 3:
            raise ValueError(f"'{model_name}' does not expose entailment/contradiction/neutral labels: {id2label}")

    def predict(self, premises: List[str], hypotheses: List[str]) -> List[Dict[str, float]]:
        torch = self.torch
        enc = self.tokenizer(premises, hypotheses, truncation=True, max_length=384, padding=True, return_tensors="pt").to(self.device)
        with torch.no_grad():
            probs = torch.softmax(self.model(**enc).logits.float(), dim=-1).cpu().numpy()
        return [{k: float(p[i]) for k, i in self.idx.items()} for p in probs]


def _best_windows(claim: str, text: str, n: int = 2) -> List[str]:
    """Most claim-relevant sentence windows of an evidence chunk (keeps NLI premises short and focused)."""
    sents = split_sentences(text) or [text]
    if len(text.split()) <= 90:
        return [text]
    ct = set(content_tokens(claim))
    scored = []
    for i, s in enumerate(sents):
        window = (sents[i - 1] + " " + s) if i > 0 else s
        scored.append((len(ct & set(content_tokens(window))), window))
    scored.sort(key=lambda x: -x[0])
    return [w for _, w in scored[:n]]


class EvidenceVerifier:
    def __init__(self, backend: Optional[str] = None, llm: Optional[BaseLLM] = None, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self.llm = llm
        self.requested = (backend or self.settings.verifier.backend).lower()
        self.backend = "heuristic"
        self._nli: Optional[NLIModel] = None
        self.warnings: List[str] = []
        self._resolve()

    # -- setup --------------------------------------------------------------------------------------
    def _resolve(self) -> None:
        req = self.requested
        want_nli = req == "nli" or (req == "auto" and not self.settings.demo_mode)
        if want_nli:
            try:
                self._nli = NLIModel(self.settings.verifier.nli_model)
                self.backend = "nli"
                return
            except Exception as exc:
                msg = f"NLI model '{self.settings.verifier.nli_model}' unavailable ({str(exc)[:140]}); falling back."
                self.warnings.append(msg)
                logger.warning(msg)
        if req in ("llm", "auto", "nli") and self.llm is not None and getattr(self.llm, "is_real", False):
            self.backend = "llm"
            return
        if req == "llm":
            self.warnings.append("LLM verification requested but no real LLM is available; using the heuristic verifier.")
        self.backend = "heuristic"

    @property
    def name(self) -> str:
        return self.backend

    # -- public -------------------------------------------------------------------------------------
    def verify(self, claim_id: str, claim: str, evidence: List[Evidence]) -> Verification:
        cfg = self.settings.verifier
        if not evidence:
            return Verification(claim_id=claim_id, verdict="INSUFFICIENT", confidence=0.9, support_probability=0.0, evidence_ids=[], rationale="No evidence was retrieved for this claim.", backend=self.backend)
        relevant = [e for e in evidence if e.score >= cfg.min_relevance]
        if not relevant:
            return Verification(claim_id=claim_id, verdict="INSUFFICIENT", confidence=0.9, support_probability=0.0, rationale="No retrieved evidence passed the relevance threshold.", backend=self.backend)
        if self.backend == "llm":
            v = self._verify_llm(claim_id, claim, relevant)
            if v is not None:
                return v
        try:
            per = self._per_evidence_nli(claim, relevant) if self.backend == "nli" else self._per_evidence_lexical(claim, relevant)
            backend = self.backend if self.backend != "llm" else "heuristic"
        except Exception as exc:
            logger.warning("Verifier backend '%s' failed (%s); using heuristic.", self.backend, exc)
            per = self._per_evidence_lexical(claim, relevant)
            backend = "heuristic"
        return self._aggregate(claim_id, per, backend)

    def verify_claims(self, claims: Sequence[Claim], evidence_map: Dict[str, List[Evidence]]) -> List[Verification]:
        return [self.verify(c.claim_id, c.claim, evidence_map.get(c.claim_id, [])) for c in claims]

    # -- backends -----------------------------------------------------------------------------------
    def _per_evidence_lexical(self, claim: str, evidence: List[Evidence]) -> List[Dict[str, Any]]:
        out = []
        for e in evidence:
            st = lexical_stance(claim, e.text, hint=str(e.metadata.get("title", "")))
            out.append({"evidence_id": e.evidence_id, "verdict": _STANCE_NAMES[st.label], "entail": st.probs["entail"], "contradict": st.probs["contradict"], "neutral": st.probs["neutral"], "sentence": st.sentence, "reason": st.reason})
        return out

    def _per_evidence_nli(self, claim: str, evidence: List[Evidence]) -> List[Dict[str, Any]]:
        out = []
        for e in evidence:
            windows = _best_windows(claim, e.text)
            preds = self._nli.predict(windows, [claim] * len(windows))
            ent = max(p["entail"] for p in preds)
            con = max(p["contradict"] for p in preds)
            neu = max(0.0, 1.0 - max(ent, con))
            best = max(range(len(preds)), key=lambda i: preds[i]["entail"] + preds[i]["contradict"])
            verdict = "SUPPORTS" if ent >= con and ent >= 0.5 else "CONTRADICTS" if con > ent and con >= 0.5 else "INSUFFICIENT"
            out.append({"evidence_id": e.evidence_id, "verdict": verdict, "entail": ent, "contradict": con, "neutral": neu, "sentence": windows[best], "reason": f"NLI ({self._nli.name})"})
        return out

    def _verify_llm(self, claim_id: str, claim: str, evidence: List[Evidence]) -> Optional[Verification]:
        top = evidence[:4]
        ev_block = "\n".join(f"[{e.evidence_id}] {e.text}" for e in top)
        prompt = (
            f"{TASK_VERIFY}\nDecide whether the EVIDENCE supports the CLAIM. Do not use outside knowledge.\n"
            "SUPPORTS = the evidence states the claim. CONTRADICTS = the evidence states something incompatible. "
            "INSUFFICIENT = the evidence does not settle it.\n"
            f"CLAIM: {claim}\nEVIDENCE:\n{ev_block}\n"
            'Reply ONLY with JSON: {"verdict": "SUPPORTS|CONTRADICTS|INSUFFICIENT", "confidence": <0..1>, "evidence_ids": ["..."], "reason": "..."}'
        )
        try:
            data = extract_json(self.llm.generate(prompt, temperature=0.0, max_tokens=200))
        except LLMError:
            return None
        if not isinstance(data, dict):
            return None
        raw = str(data.get("verdict", "")).upper()
        verdict = {"SUPPORTS": "SUPPORTED", "SUPPORTED": "SUPPORTED", "CONTRADICTS": "CONTRADICTED", "CONTRADICTED": "CONTRADICTED", "INSUFFICIENT": "INSUFFICIENT"}.get(raw)
        if verdict is None:
            return None
        try:
            conf = min(1.0, max(0.0, float(data.get("confidence", 0.7))))
        except (TypeError, ValueError):
            conf = 0.7
        valid = {e.evidence_id for e in top}
        raw_ids = data.get("evidence_ids")
        ids = [i for i in raw_ids if isinstance(i, str) and i in valid] if isinstance(raw_ids, list) else []
        if verdict != "INSUFFICIENT" and not ids:
            return None  # Never invent a citation for a model verdict.
        if verdict == "INSUFFICIENT":
            ids = []
        support_p = conf if verdict == "SUPPORTED" else (1 - conf) * 0.3 if verdict == "CONTRADICTED" else 0.5 * (1 - conf)
        per = [{"evidence_id": e.evidence_id, "verdict": {"SUPPORTED": "SUPPORTS", "CONTRADICTED": "CONTRADICTS"}.get(verdict, "INSUFFICIENT") if e.evidence_id in ids or verdict == "INSUFFICIENT" else "INSUFFICIENT"} for e in top]
        return Verification(claim_id=claim_id, verdict=verdict, confidence=round(conf, 4), support_probability=round(support_p, 4), evidence_ids=ids, rationale=str(data.get("reason", ""))[:300], per_evidence=per, backend="llm")

    # -- aggregation --------------------------------------------------------------------------------
    def _aggregate(self, claim_id: str, per: List[Dict[str, Any]], backend: str) -> Verification:
        cfg = self.settings.verifier
        best_e = max(per, key=lambda p: p["entail"])
        best_c = max(per, key=lambda p: p["contradict"])
        if best_e["entail"] >= cfg.support_threshold and best_e["entail"] >= best_c["contradict"]:
            ids = [p["evidence_id"] for p in sorted(per, key=lambda p: -p["entail"]) if p["entail"] >= cfg.support_threshold]
            verdict, conf, why = "SUPPORTED", best_e["entail"], best_e
        elif best_c["contradict"] >= cfg.contradict_threshold:
            ids = [p["evidence_id"] for p in sorted(per, key=lambda p: -p["contradict"]) if p["contradict"] >= cfg.contradict_threshold]
            verdict, conf, why = "CONTRADICTED", best_c["contradict"], best_c
        else:
            ids = []
            verdict, conf, why = "INSUFFICIENT", max(p["neutral"] for p in per), max(per, key=lambda p: p["neutral"])
        rationale = f"{why.get('reason', '')}. Closest evidence sentence: \"{why.get('sentence', '')[:220]}\""
        return Verification(
            claim_id=claim_id,
            verdict=verdict,
            confidence=round(float(conf), 4),
            support_probability=round(float(best_e["entail"]), 4),
            evidence_ids=ids,
            rationale=rationale,
            per_evidence=[{k: (round(v, 4) if isinstance(v, float) else v) for k, v in p.items()} for p in per],
            backend=backend,
        )
