"""Load and clean documents (txt, md, pdf) for the RAG index."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List

from app.utils.helpers import PROJECT_ROOT, clean_text, get_logger

logger = get_logger(__name__)
SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}
_HEADER_KEYS = ("title", "note", "source", "license", "url")


@dataclass
class Document:
    text: str
    source: str  # file path (relative to the project when possible)
    document: str  # document name / stem, used in evidence ids
    page: int = 1
    metadata: Dict[str, Any] = field(default_factory=dict)


def _relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def _split_header(raw: str) -> tuple[Dict[str, str], str]:
    """Parse optional leading 'Key: value' lines (Title/Note/Source/...) separated from the body by a blank line."""
    meta: Dict[str, str] = {}
    lines = raw.splitlines()
    i = 0
    while i < len(lines) and lines[i].strip():
        m = re.match(r"^([A-Za-z]+):\s*(.*)$", lines[i])
        if not m or m.group(1).lower() not in _HEADER_KEYS:
            return {}, raw
        meta[m.group(1).lower()] = m.group(2).strip()
        i += 1
    return meta, "\n".join(lines[i:]).strip()


def load_text_file(path: Path) -> List[Document]:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    meta, body = _split_header(raw)
    body = clean_text(body)
    if not body:
        return []
    return [Document(text=body, source=_relative(path), document=path.stem, page=1, metadata=meta)]


def load_pdf_file(path: Path) -> List[Document]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("pypdf is required to read PDF files: pip install pypdf") from exc
    docs: List[Document] = []
    reader = PdfReader(str(path))
    for page_no, page in enumerate(reader.pages, start=1):
        try:
            text = clean_text(page.extract_text() or "")
        except Exception as exc:  # corrupt page
            logger.warning("Could not read page %s of %s: %s", page_no, path.name, exc)
            continue
        if text:
            docs.append(Document(text=text, source=_relative(path), document=path.stem, page=page_no, metadata={}))
    return docs


def load_document(path: str | Path) -> List[Document]:
    path = Path(path)
    ext = path.suffix.lower()
    if ext in {".txt", ".md"}:
        return load_text_file(path)
    if ext == ".pdf":
        return load_pdf_file(path)
    raise ValueError(f"Unsupported file type: {path.suffix} (supported: {sorted(SUPPORTED_EXTENSIONS)})")


def iter_files(directory: str | Path) -> Iterable[Path]:
    directory = Path(directory)
    for p in sorted(directory.rglob("*")):
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS and p.name.lower() != "readme.md":
            yield p


def load_documents(path: str | Path) -> List[Document]:
    """Load one file or every supported file in a directory. Unreadable files are skipped with a warning."""
    path = Path(path)
    if not path.exists():
        logger.warning("Document path does not exist: %s", path)
        return []
    files = [path] if path.is_file() else list(iter_files(path))
    docs: List[Document] = []
    for f in files:
        try:
            docs.extend(load_document(f))
        except Exception as exc:
            logger.warning("Skipping %s: %s", f, exc)
    return docs
