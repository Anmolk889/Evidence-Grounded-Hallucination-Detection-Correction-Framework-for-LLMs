"""Offline lexical claim-vs-evidence analysis.

This is the *fallback* verification/detection signal used when no NLI model or LLM is available. It is a transparent
heuristic (token overlap + number/entity/negation conflicts), NOT a replacement for an NLI model, and it is used to
build the features of the CPU-friendly sklearn detector as well.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple

from app.utils.helpers import STOPWORDS, content_tokens, extract_digit_numbers, extract_numbers, extract_word_numbers, has_negation, split_sentences, stem, tokenize

SUPPORT_OVERLAP = 0.8
CONTRADICT_CORE_OVERLAP = 0.7


@dataclass
class Stance:
    label: str  # SUPPORTS | CONTRADICTS | NEUTRAL
    probs: Dict[str, float]  # entail / contradict / neutral
    overlap: float
    core_overlap: float
    sentence: str
    reason: str
    features: Dict[str, float] = field(default_factory=dict)


def capitalized_stems(text: str) -> Set[str]:
    out: Set[str] = set()
    for tok in re.findall(r"[A-Za-z][A-Za-z'\-]*", text):
        if tok[0].isupper() and tok.lower() not in STOPWORDS:
            out.add(stem(tok))
    return out


def _candidates(text: str) -> List[Tuple[str, Set[str], Set[str]]]:
    """Candidate evidence units: (sentence, content-token set, capitalised-entity set).
    Each sentence is also offered together with the capitalised entities of its predecessor, so that a sentence with a
    pronoun/implicit subject ("He was born ...") can still match a claim that names the subject."""
    sents = split_sentences(text) or [text]
    out: List[Tuple[str, Set[str], Set[str]]] = []
    for i, sent in enumerate(sents):
        toks = set(content_tokens(sent))
        ents = capitalized_stems(sent)
        out.append((sent, toks, ents))
        if i > 0:
            prev_ents = capitalized_stems(sents[i - 1])
            out.append((sent, toks | prev_ents, ents | prev_ents))
    return out


def _leading_entities(claim: str) -> Set[str]:
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9'\-]*", claim)
    run: Set[str] = set()
    started = False
    for w in words:
        if w.lower() in {"the", "a", "an"} and not started:
            continue
        if w[0].isupper() or w.isdigit() or (started and w.lower() in {"van", "von", "de", "der", "da"}):
            run.add(stem(w))
            started = True
        else:
            break
    return run


def _negated_tokens(text: str) -> Set[str]:
    out: Set[str] = set()
    for m in re.finditer(r"\bnot\s+(?:after\s+|by\s+|in\s+|at\s+)?([^.;,]+)", text, flags=re.I):
        out |= set(content_tokens(m.group(1)))
    return out


_SLOT_PREPS = {"in", "at", "by", "with", "from", "to", "on", "as", "than", "for", "after", "before"}


def _entity_slot_conflict(claim: str, window: str, missing_ents: Set[str], claim_ents: Set[str]) -> bool:
    """True when a claimed entity that is absent from the evidence sits in the same prepositional slot as a different
    entity of the evidence, e.g. claim 'born in Munich' vs evidence 'born ... in Ulm'."""
    words = re.findall(r"[A-Za-z][A-Za-z'\-]*", claim)
    for i, w in enumerate(words):
        if not w[0].isupper() or stem(w) not in missing_ents or i == 0:
            continue
        j = i - 1
        while j >= 0 and (words[j][0].isupper() or words[j].lower() in {"the", "a", "an"}):
            j -= 1
        if j < 0 or words[j].lower() not in _SLOT_PREPS:
            continue
        prep = words[j].lower()
        for m in re.finditer(rf"\b{prep}\b((?:\s+[A-Za-z][\w'\-]*){{0,3}}?)\s+([A-Z][\w'\-]*)", window):
            if stem(m.group(2)) not in claim_ents:
                return True
    return False


def lexical_stance(claim: str, evidence: str, hint: str = "") -> Stance:
    """``hint`` (e.g. the document title) names the subject of the evidence when a chunk starts mid-document."""
    claim_toks = set(content_tokens(claim))
    if not claim_toks or not evidence.strip():
        return Stance("NEUTRAL", {"entail": 0.0, "contradict": 0.0, "neutral": 1.0}, 0.0, 0.0, "", "empty claim or evidence")

    chunk_all = {stem(t) for t in tokenize(evidence + " " + hint)}
    leading = _leading_entities(claim)
    lead_cov = leading & chunk_all  # the subject may be named in an earlier sentence of the same chunk
    best = None
    for sent, toks, ents in _candidates(evidence):
        toks = toks | lead_cov
        overlap = len(claim_toks & toks) / len(claim_toks)
        key = (overlap, -len(sent))
        if best is None or key > best[0]:
            best = (key, sent, toks, ents)
    _, sent, win_toks, win_ents = best
    overlap = len(claim_toks & win_toks) / len(claim_toks)

    win_nums = extract_numbers(sent)
    # spelled-out numbers only conflict when the evidence sentence itself uses spelled-out numbers
    missing_nums = extract_digit_numbers(claim) - extract_digit_numbers(sent)
    if extract_word_numbers(sent):
        missing_nums |= extract_word_numbers(claim) - extract_word_numbers(sent)
    missing_nums = {n for n in missing_nums if n not in lead_cov}
    claim_ents = capitalized_stems(claim)
    missing_ents = {e for e in claim_ents if e not in win_ents and e not in {stem(t) for t in tokenize(sent)} and not (e in leading and e in chunk_all)}
    extra_ents = win_ents - claim_ents
    missing_tokens = {n for n in claim_toks if n in missing_nums} | missing_ents
    core_claim = claim_toks - missing_tokens
    core_overlap = (len(core_claim & win_toks) / len(core_claim)) if core_claim else 0.0
    claim_neg, win_neg = has_negation(claim), has_negation(sent)
    negated = _negated_tokens(sent)
    neg_hit = bool((claim_toks & negated) - (claim_toks & (win_toks - negated))) and not claim_neg
    competing = bool((missing_nums and win_nums) or (missing_ents and extra_ents and _entity_slot_conflict(claim, sent, missing_ents, claim_ents)))

    feats = {
        "overlap": overlap,
        "core_overlap": core_overlap,
        "missing_nums": float(len(missing_nums)),
        "missing_ents": float(len(missing_ents)),
        "competing": float(competing),
        "neg_mismatch": float(claim_neg != win_neg),
        "neg_hit": float(neg_hit),
        "n_claim_tokens": float(len(claim_toks)),
        "matched_tokens": float(len(claim_toks & win_toks)),
    }

    if neg_hit:
        return Stance("CONTRADICTS", {"entail": 0.05, "contradict": 0.85, "neutral": 0.10}, overlap, core_overlap, sent, "evidence explicitly negates the claimed value", feats)
    if competing and core_overlap >= CONTRADICT_CORE_OVERLAP and len(core_claim & win_toks) >= 2:
        detail = f"claim value(s) {sorted(missing_tokens)} not found in evidence while the rest of the claim matches"
        p_c = min(0.92, 0.6 + 0.3 * core_overlap)
        return Stance("CONTRADICTS", {"entail": 0.03, "contradict": p_c, "neutral": 1 - p_c - 0.03}, overlap, core_overlap, sent, detail, feats)
    if claim_neg and not win_neg and overlap >= 0.6:
        return Stance("CONTRADICTS", {"entail": 0.05, "contradict": 0.7, "neutral": 0.25}, overlap, core_overlap, sent, "negation mismatch between claim and evidence", feats)
    if overlap >= SUPPORT_OVERLAP and not missing_nums and not missing_ents:
        p_e = min(0.95, 0.55 + 0.4 * overlap)
        return Stance("SUPPORTS", {"entail": p_e, "contradict": 0.02, "neutral": 1 - p_e - 0.02}, overlap, core_overlap, sent, "claim tokens, numbers and entities are all found in the evidence", feats)
    p_n = min(0.9, 0.55 + 0.35 * (1 - overlap))
    p_e = max(0.02, (1 - p_n) * overlap)
    return Stance("NEUTRAL", {"entail": p_e, "contradict": max(0.0, 1 - p_n - p_e), "neutral": p_n}, overlap, core_overlap, sent, "evidence does not state the claim", feats)


def feature_vector(claim: str, context: str) -> List[float]:
    st = lexical_stance(claim, context) if context.strip() else None
    if st is None:
        return [0.0] * len(FEATURE_NAMES_FULL)
    f = st.features
    return [f[k] for k in FEATURE_NAMES] + [st.probs["entail"], st.probs["contradict"], st.probs["neutral"]]


FEATURE_NAMES = ["overlap", "core_overlap", "missing_nums", "missing_ents", "competing", "neg_mismatch", "neg_hit", "n_claim_tokens", "matched_tokens"]
FEATURE_NAMES_FULL = FEATURE_NAMES + ["rule_entail", "rule_contradict", "rule_neutral"]
