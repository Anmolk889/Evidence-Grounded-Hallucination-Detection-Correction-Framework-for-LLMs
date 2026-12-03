"""Small, dependency-light helpers used across the project."""
from __future__ import annotations

import json
import logging
import os
import random
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set

PROJECT_ROOT = Path(__file__).resolve().parents[2]

_ABBREV = ["Dr", "Mr", "Mrs", "Ms", "Prof", "St", "Jr", "Sr", "vs", "etc", "e.g", "i.e", "No", "Fig", "approx", "c", "ca", "Inc", "Ltd", "U.S", "U.K"]
_ABBREV_RE = re.compile(r"\b(" + "|".join(re.escape(a) for a in _ABBREV) + r")\.", re.IGNORECASE)

STOPWORDS: Set[str] = set(
    """a an the and or but if then of in on at to for from by with without into onto over under about as is are was were be been being
    has have had do does did will would can could may might must shall should this that these those it its he she they them his her their
    which who whom whose what when where why how also than so such not no nor only very more most other some any each both there here
    after before during between through while up down out off again further once one two""".split()
)
NEGATIONS = {"not", "never", "no", "none", "neither", "nor", "cannot", "n't", "without"}


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logging.getLogger().handlers:
        logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    return logger


def resolve_path(path: str | os.PathLike | None) -> Optional[Path]:
    """Resolve a path relative to the project root when it is not absolute."""
    if path is None or str(path).strip() == "":
        return None
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:  # pragma: no cover
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def clean_text(text: str) -> str:
    """Normalise whitespace and strip control characters."""
    text = text.replace("\u00a0", " ").replace("\r", "\n")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_sentences(text: str) -> List[str]:
    """Rule-based sentence splitter that protects common abbreviations and decimals."""
    text = clean_text(text)
    if not text:
        return []
    protected = _ABBREV_RE.sub(lambda m: m.group(1) + "<DOT>", text)
    protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", protected)
    parts: List[str] = []
    for block in re.split(r"\n+", protected):
        block = block.strip()
        if not block:
            continue
        block = re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s+", "", block)
        parts.extend(re.split(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[]?[A-Z0-9])", block))
    return [p.replace("<DOT>", ".").strip() for p in parts if p.strip()]


def tokenize(text: str) -> List[str]:
    return re.findall(r"[A-Za-z0-9]+(?:[.,'][0-9]+)*", text.lower())


def stem(token: str) -> str:
    """Very light normaliser so 'Germany'/'German' and 'discovered'/'discovery' compare equal."""
    token = token.lower().replace(",", "")
    if token.isdigit():
        return token
    return token[:5] if len(token) > 5 else token


def content_tokens(text: str) -> List[str]:
    return [stem(t) for t in tokenize(text) if t not in STOPWORDS]


NUMBER_WORDS = {"two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10", "twelve": "12", "hundred": "100", "thousand": "1000", "million": "1000000"}


def extract_digit_numbers(text: str) -> Set[str]:
    found = re.findall(r"\d[\d,]*(?:\.\d+)?", text)
    return {n.replace(",", "").rstrip(".") for n in found if n.strip(",")}


def extract_word_numbers(text: str) -> Set[str]:
    """Spelled-out numbers; capitalised words such as "Seven Summits" are names, not quantities."""
    return {NUMBER_WORDS[w] for w in re.findall(r"\b[a-z]+\b", text) if w in NUMBER_WORDS}


def extract_numbers(text: str) -> Set[str]:
    """Numbers (years, quantities, spelled-out numbers) found in the text, with thousands separators removed."""
    return extract_digit_numbers(text) | extract_word_numbers(text)


def has_negation(text: str) -> bool:
    toks = set(re.findall(r"[a-z']+", text.lower()))
    return bool(toks & NEGATIONS) or "n't" in text.lower()


def extract_json(text: str) -> Any:
    """Best-effort extraction of a JSON object/array from an LLM reply. Returns None on failure."""
    if not text:
        return None
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.MULTILINE).strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    for opener, closer in (("[", "]"), ("{", "}")):
        start, end = text.find(opener), text.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except Exception:
                continue
    return None


def read_json(path: str | os.PathLike) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(obj: Any, path: str | os.PathLike, indent: int = 2) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    import math

    def finite(value):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        if isinstance(value, dict):
            return {k: finite(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [finite(v) for v in value]
        return value

    with open(p, "w", encoding="utf-8") as f:
        json.dump(finite(obj), f, indent=indent, ensure_ascii=False, default=_json_default, allow_nan=False)
    return p


def read_jsonl(path: str | os.PathLike) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(rows: Iterable[Dict[str, Any]], path: str | os.PathLike) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, default=_json_default) + "\n")
    return p


def _json_default(o: Any) -> Any:
    try:
        import numpy as np

        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    except Exception:  # pragma: no cover
        pass
    if hasattr(o, "model_dump"):
        return o.model_dump()
    return str(o)


def ensure_dirs(*paths: str | os.PathLike) -> None:
    for p in paths:
        resolved = resolve_path(p)
        if resolved:
            resolved.mkdir(parents=True, exist_ok=True)


def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(x)))


def softmax(values: Sequence[float]) -> List[float]:
    import math

    m = max(values)
    exps = [math.exp(v - m) for v in values]
    s = sum(exps)
    return [e / s for e in exps]
