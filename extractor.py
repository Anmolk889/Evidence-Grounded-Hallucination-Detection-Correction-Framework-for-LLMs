"""Atomic claim extraction.

Two strategies share one interface:
* ``llm``   - the configured LLM is asked for atomic claims as JSON (best quality)
* ``rules`` - a deterministic, offline rule-based splitter (subject propagation, coordinated predicates,
              "in <place> in <year>" splitting, pronoun resolution). Used as the fallback and in tests.
"""
from __future__ import annotations

import re
from typing import List, Optional, Tuple

from app.config import get_settings
from app.generation.llm import TASK_EXTRACT, BaseLLM, LLMError
from app.schemas import Claim
from app.utils.helpers import extract_json, get_logger, split_sentences

logger = get_logger(__name__)

AUX = {"is", "are", "was", "were", "has", "have", "had", "will", "would", "can", "could", "may", "might", "must", "does", "did", "became", "remains", "remained"}
IRREGULAR = {
    "won", "wrote", "made", "began", "took", "gave", "found", "led", "built", "held", "left", "sent", "saw", "ran", "grew", "came", "went",
    "lost", "taught", "died", "lived", "developed", "founded", "discovered", "invented", "published", "received", "moved", "worked", "studied",
    "landed", "launched", "stood", "spoke", "fell", "rose", "drew", "chose", "knew", "thought", "told", "put", "set", "got", "sold", "bought",
}
PREPOSITIONS = {"in", "at", "by", "on", "to", "from", "for", "with", "into"}
ADVERBS = {"first", "later", "also", "then", "subsequently", "eventually", "originally", "initially", "soon"}
PRONOUNS = {"he", "she", "it", "they"}
NON_FACTUAL_PATTERNS = [
    r"^(i|we)\b.*\b(think|believe|feel|hope|guess)\b",
    r"^(as an ai|i am an ai|i'm an ai|i cannot|i can't|i do not have|i don't have|sorry|sure|certainly|here is|here's|let me know)",
    r"\?$",
    r"^(please|note that|in summary|in conclusion|overall)\b",
]
YEAR = r"(?:1[0-9]{3}|20[0-9]{2})"


def _is_verb_token(tok: str, idx: int) -> bool:
    low = tok.lower()
    if low in AUX or low in IRREGULAR:
        return True
    return low.endswith("ed") and len(low) > 3 and not tok[0].isupper()


def _find_predicate_start(tokens: List[str]) -> Optional[int]:
    for i in range(1, min(len(tokens), 14)):
        if _is_verb_token(tokens[i], i):
            return i
    return None


def _split_predicates(pred: str) -> List[str]:
    """Split coordinated predicates: 'was born in X and won Y' -> ['was born in X', 'won Y']."""
    tokens = pred.split()
    pieces: List[str] = []
    current: List[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        bare = tok.strip(",;").lower()
        nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
        nxt_is_verb = bool(nxt) and (_is_verb_token(nxt, i + 1) or (nxt.lower() in ADVERBS and i + 2 < len(tokens) and _is_verb_token(tokens[i + 2], i + 2)))
        if bare in {"and", "but"} and current and nxt_is_verb and len(current) >= 2:
            pieces.append(" ".join(current))
            current = []
            i += 1
            continue
        if tok.endswith((",", ";")) and current and nxt.lower() in {"and", "but"}:
            current.append(tok.rstrip(",;"))
            i += 1
            continue
        current.append(tok)
        i += 1
    if current:
        pieces.append(" ".join(current))
    # Inherit an auxiliary for passive continuations: "was born in X and raised in Y".
    fixed = [pieces[0]] if pieces else []
    for p in pieces[1:]:
        first_aux = fixed[0].split()[0].lower() if fixed else ""
        words = p.split()
        k = 0
        while k < len(words) and words[k].lower() in ADVERBS:
            k += 1
        if (
            first_aux in {"was", "were", "is", "are", "has", "have", "had"}
            and k + 1 < len(words)
            and words[k].lower().endswith("ed")
            and words[k].lower() not in AUX
            and words[k + 1].lower() in PREPOSITIONS
        ):
            p = f"{first_aux} {p}"
        fixed.append(p)
    return [p.strip(" ,;") for p in fixed if p.strip(" ,;")]


def _split_modifiers(pred: str) -> List[str]:
    """'won the Nobel Prize in Physics in 1921' -> two claims sharing the head."""
    pred = pred.rstrip(". ")
    m = re.match(rf"^(?P<head>.+?)\s+in\s+(?P<place>[^,]+?)\s+in\s+(?P<year>{YEAR})$", pred)
    if m and len(m.group("head").split()) >= 2:
        head = m.group("head")
        return [f"{head} in {m.group('place')}", f"{head} in {m.group('year')}"]
    return [pred]


def _claim_type(text: str) -> str:
    if re.search(rf"\b{YEAR}\b", text):
        return "temporal"
    if re.search(r"\d", text):
        return "numerical"
    return "factual"


def is_check_worthy(sentence: str) -> bool:
    low = sentence.strip().lower()
    if len(low.split()) < 3:
        return False
    return not any(re.search(p, low) for p in NON_FACTUAL_PATTERNS)


def _is_person_name(subject: str) -> bool:
    toks = subject.split()
    if not 2 <= len(toks) <= 4 or toks[0].lower() in {"the", "a", "an"}:
        return False
    return all(t.isalpha() and (t[0].isupper() or t.lower() in {"van", "von", "de", "der", "da", "bin", "al"}) for t in toks)


def _split_clauses(tokens: List[str]) -> List[List[str]]:
    """Split 'X did A, and Y was B' into two clauses when the second has its own subject."""
    for j in range(2, len(tokens) - 2):
        if tokens[j].strip(",").lower() not in {"and", "but"}:
            continue
        nxt = tokens[j + 1]
        starts_subject = nxt[0].isupper() or nxt.lower() in {"the", "a", "an", "his", "her", "its", "their"}
        if not starts_subject or _is_verb_token(nxt, j + 1):
            continue
        if not any(_is_verb_token(t, k) for k, t in enumerate(tokens[1:j], start=1)):
            continue
        if any(_is_verb_token(t, k) for k, t in enumerate(tokens[j + 2 : j + 6], start=j + 2)):
            return [tokens[:j]] + _split_clauses(tokens[j + 1 :])
    return [tokens]


def rule_based_claims(sentence: str, last_subject: Optional[str] = None) -> Tuple[List[str], Optional[str]]:
    """Split one sentence into atomic claims. Returns (claims, subject_for_pronoun_resolution)."""
    sentence = sentence.strip()
    tokens = sentence.rstrip(".!").split()
    if not tokens:
        return [], last_subject
    all_claims: List[str] = []
    for clause in _split_clauses(tokens):
        clause = [t for t in clause]
        if clause:
            clause[-1] = clause[-1].rstrip(",;")
        first = clause[0].lower()
        if first in {"he", "she"} and last_subject and _is_person_name(last_subject):
            clause = last_subject.split() + clause[1:]
        elif first in {"it", "they"} and last_subject:
            clause = last_subject.split() + clause[1:]
        idx = _find_predicate_start(clause)
        if idx is None:
            all_claims.append(" ".join(clause).rstrip(".") + ".")
            continue
        subject = " ".join(clause[:idx])
        predicate = " ".join(clause[idx:])
        for piece in _split_predicates(predicate):
            for sub in _split_modifiers(piece):
                all_claims.append(f"{subject} {sub}".strip().rstrip(".") + ".")
        if subject.lower() not in PRONOUNS and not subject.lower().startswith("in "):
            last_subject = subject
    return all_claims, last_subject


class ClaimExtractor:
    """Extract atomic claims from a response. ``mode``: auto | llm | rules."""

    def __init__(self, llm: Optional[BaseLLM] = None, mode: Optional[str] = None, max_claims: Optional[int] = None):
        settings = get_settings()
        self.llm = llm
        self.mode = (mode or settings.pipeline.claim_extraction_mode).lower()
        self.max_claims = max_claims or settings.pipeline.max_claims

    # -- public API ---------------------------------------------------------------------------------
    def extract(self, response: str, atomic: bool = True) -> List[Claim]:
        """Return structured claims. With ``atomic=False`` every check-worthy sentence is one claim."""
        sentences = split_sentences(response)
        if not sentences:
            return []
        claims: Optional[List[Claim]] = None
        if atomic and self._use_llm():
            claims = self._llm_extract(sentences)
        if not claims:
            claims = self._rule_extract(sentences, atomic=atomic)
        claims = claims[: self.max_claims]
        for i, c in enumerate(claims, start=1):
            c.claim_id = f"C{i}"
        return claims

    # -- internals ----------------------------------------------------------------------------------
    def _use_llm(self) -> bool:
        if self.mode == "rules" or self.llm is None:
            return False
        if self.mode == "llm":
            return True
        return bool(getattr(self.llm, "is_real", False))

    def _rule_extract(self, sentences: List[str], atomic: bool) -> List[Claim]:
        out: List[Claim] = []
        last_subject: Optional[str] = None
        for s_idx, sent in enumerate(sentences):
            if not is_check_worthy(sent):
                continue
            if atomic:
                texts, last_subject = rule_based_claims(sent, last_subject)
            else:
                texts = [sent]
            for t in texts:
                out.append(Claim(claim_id="", claim=t, source_sentence=sent, sentence_index=s_idx, claim_type=_claim_type(t)))
        return out

    def _llm_extract(self, sentences: List[str]) -> Optional[List[Claim]]:
        numbered = "\n".join(f"{i}: {s}" for i, s in enumerate(sentences))
        prompt = (
            f"{TASK_EXTRACT}\nDecompose each sentence below into short, atomic, self-contained factual claims. "
            "Resolve pronouns, keep every claim to one fact, and skip opinions or non-factual sentences.\n"
            'Reply with ONLY a JSON list: [{"sentence_index": 0, "claim": "..."}].\n\n'
            f"Sentences:\n{numbered}"
        )
        try:
            data = extract_json(self.llm.generate(prompt, temperature=0.0))
        except LLMError as exc:
            logger.warning("LLM claim extraction failed (%s); using rules", exc)
            return None
        if not isinstance(data, list) or not data:
            logger.info("LLM claim extraction returned no valid JSON; using rules")
            return None
        out: List[Claim] = []
        seen = set()
        for item in data:
            if not isinstance(item, dict):
                continue
            text = str(item.get("claim", "")).strip()
            try:
                idx = int(item.get("sentence_index", 0))
            except (TypeError, ValueError):
                idx = 0
            idx = idx if 0 <= idx < len(sentences) else 0
            if len(text.split()) < 3 or len(text.split()) > 45 or text.lower() in seen:
                continue
            seen.add(text.lower())
            out.append(Claim(claim_id="", claim=text, source_sentence=sentences[idx], sentence_index=idx, claim_type=_claim_type(text)))
        return out or None
