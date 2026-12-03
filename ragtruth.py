"""RAGTruth loader (https://github.com/ParticleMedia/RAGTruth).

RAGTruth annotates hallucinated *spans* in LLM responses to RAG-style prompts (QA, summarisation, data-to-text).
We convert each response sentence into a (claim, evidence, label) record:

* CONTRADICTED - the sentence overlaps a span typed "Evident/Subtle Conflict"
* UNSUPPORTED  - it overlaps a span typed "Evident/Subtle Baseless Info" (and no conflict span)
* SUPPORTED    - it overlaps no annotated span

The evidence is the most claim-relevant window of the source passages. This is sentence-level, not atomic-claim-level,
supervision. If the files cannot be downloaded (offline / blocked), ``load_ragtruth`` raises ``RuntimeError`` and callers
must explicitly select the synthetic demo dataset if desired.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import requests

from app.utils.helpers import PROJECT_ROOT, content_tokens, get_logger, read_jsonl, split_sentences

logger = get_logger(__name__)
BASE = "https://raw.githubusercontent.com/ParticleMedia/RAGTruth/main/dataset"
FILES = {"response.jsonl": f"{BASE}/response.jsonl", "source_info.jsonl": f"{BASE}/source_info.jsonl"}


def download_ragtruth(cache_dir: str | Path = PROJECT_ROOT / "data" / "raw" / "ragtruth", timeout: int = 60) -> Path:
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        target = cache / name
        if target.exists() and target.stat().st_size > 1000:
            continue
        try:
            r = requests.get(url, timeout=timeout)
            r.raise_for_status()
            target.write_bytes(r.content)
        except Exception as exc:
            raise RuntimeError(f"Could not download RAGTruth file {url}: {exc}") from exc
    return cache


def _source_text(info: Dict[str, Any]) -> tuple[str, str]:
    si = info.get("source_info")
    if isinstance(si, str):
        return "", si
    if isinstance(si, dict):
        if "passages" in si:
            return str(si.get("question", "")), str(si["passages"])
        return "", json.dumps(si, ensure_ascii=False)
    return "", str(si)


def _windows(text: str, size: int = 110, stride: int = 55) -> List[str]:
    words = text.split()
    if len(words) <= size:
        return [text]
    return [" ".join(words[i : i + size]) for i in range(0, max(1, len(words) - size + stride), stride)]


def best_context(sentence: str, source: str, max_words: int = 110) -> str:
    toks = set(content_tokens(sentence))
    if not toks:
        return " ".join(source.split()[:max_words])
    best, best_score = "", -1
    for w in _windows(source, max_words, max_words // 2):
        score = len(toks & set(content_tokens(w)))
        if score > best_score:
            best, best_score = w, score
    return best


def _sentence_spans(response: str) -> List[tuple[str, int, int]]:
    out, cursor = [], 0
    for s in split_sentences(response):
        pos = response.find(s, cursor)
        if pos < 0:
            # Sentence normalization can alter whitespace; recover offsets from the raw text.
            import re
            pattern = r"\s+".join(re.escape(w) for w in s.split())
            match = re.search(pattern, response[cursor:])
            if not match:
                continue
            pos = cursor + match.start()
            out.append((s, pos, cursor + match.end()))
            cursor += match.end()
            continue
        out.append((s, pos, pos + len(s)))
        cursor = pos + len(s)
    return out


def _label_for(start: int, end: int, spans: Sequence[Dict[str, Any]]) -> str:
    label = "SUPPORTED"
    for sp in spans:
        if sp["end"] <= start or sp["start"] >= end:
            continue
        kind = str(sp.get("label_type", "")).lower()
        # True but not grounded in the supplied context is unsupported, not false.
        if sp.get("implicit_true") is True or str(sp.get("implicit_true", "")).lower() == "true":
            label = "UNSUPPORTED"
            continue
        if "conflict" in kind:
            return "CONTRADICTED"
        if "baseless" in kind:
            label = "UNSUPPORTED"
    return label


def convert_ragtruth(cache_dir: str | Path, tasks: Sequence[str] = ("QA", "Summary", "Data2txt"), max_per_label: Optional[int] = 2000, seed: int = 42, max_words: int = 110) -> Dict[str, List[Dict[str, Any]]]:
    cache = Path(cache_dir)
    responses = read_jsonl(cache / "response.jsonl")
    sources = {s["source_id"]: s for s in read_jsonl(cache / "source_info.jsonl")}
    rng = random.Random(seed)
    rng.shuffle(responses)
    buckets: Dict[str, Dict[str, List[Dict[str, Any]]]] = {"train": {}, "test": {}}
    counts: Dict[tuple, int] = {}
    test_sources = {r["source_id"] for r in responses if r.get("split") == "test"}
    for r in responses:
        info = sources.get(r["source_id"])
        if info is None or info.get("task_type") not in tasks or r.get("quality") != "good":
            continue
        # Preserve the official test set; discard overlapping training sources.
        split = "test" if r.get("split") == "test" else "train"
        if split == "train" and r["source_id"] in test_sources:
            continue
        question, source = _source_text(info)
        for sent, s, e in _sentence_spans(r["response"]):
            if len(sent.split()) < 4:
                continue
            label = _label_for(s, e, r.get("labels", []))
            key = (split, label)
            if max_per_label and counts.get(key, 0) >= max_per_label:
                continue
            counts[key] = counts.get(key, 0) + 1
            buckets[split].setdefault(label, []).append(
                {
                    "id": f"rt-{r['id']}-{s}",
                    "source_id": r["source_id"],
                    "question": question or info.get("task_type", ""),
                    "context": best_context(sent, source, max_words),
                    "response": r["response"],
                    "claim": sent,
                    "label": label,
                    "task_type": info.get("task_type"),
                    "model": r.get("model"),
                    "synthetic": False,
                    "dataset": "RAGTruth (sentence-level conversion)",
                }
            )
    train_all = [x for lab in buckets["train"].values() for x in lab]
    test = [x for lab in buckets["test"].values() for x in lab]
    rng.shuffle(train_all)
    # group validation by source_id so responses to the same source never straddle train/validation
    sids = sorted({x["source_id"] for x in train_all})
    rng.shuffle(sids)
    val_ids = set(sids[: max(1, len(sids) // 10)])
    splits = {
        "train": [x for x in train_all if x["source_id"] not in val_ids],
        "validation": [x for x in train_all if x["source_id"] in val_ids],
        "test": test,
    }
    if any(not rows for rows in splits.values()):
        raise ValueError("RAGTruth conversion produced an empty split; check dataset schema and sample limits.")
    if set(x["label"] for x in splits["train"]) != {"SUPPORTED", "UNSUPPORTED", "CONTRADICTED"}:
        raise ValueError("RAGTruth training split does not contain all three classes.")
    return splits


def load_ragtruth(cache_dir: str | Path = PROJECT_ROOT / "data" / "raw" / "ragtruth", **kwargs: Any) -> Dict[str, List[Dict[str, Any]]]:
    """Download (if needed) and convert RAGTruth. Raises RuntimeError when the data cannot be obtained."""
    download_ragtruth(cache_dir)
    return convert_ragtruth(cache_dir, **kwargs)
