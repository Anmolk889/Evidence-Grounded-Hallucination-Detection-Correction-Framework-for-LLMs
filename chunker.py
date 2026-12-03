"""Sentence-aware chunking with word-based size and overlap. Every chunk keeps its provenance metadata."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

from app.retrieval.document_loader import Document
from app.utils.helpers import split_sentences


@dataclass
class Chunk:
    evidence_id: str
    text: str
    source: str
    document: str
    page: int
    chunk_id: int
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            "text": self.text,
            "source": self.source,
            "document": self.document,
            "page": self.page,
            "chunk_id": self.chunk_id,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Chunk":
        return cls(**d)


def chunk_text(text: str, chunk_size: int = 120, overlap: int = 30) -> List[str]:
    """Group sentences into chunks of about ``chunk_size`` words, carrying ~``overlap`` words into the next chunk."""
    chunk_size = max(10, chunk_size)
    overlap = max(0, min(overlap, chunk_size // 2))
    sentences = split_sentences(text)
    chunks: List[str] = []
    current: List[str] = []
    count = 0
    for sent in sentences:
        n = len(sent.split())
        if current and count + n > chunk_size:
            chunks.append(" ".join(current))
            carry: List[str] = []
            carried = 0
            for prev in reversed(current):
                w = len(prev.split())
                if carried + w > overlap:
                    break
                carry.insert(0, prev)
                carried += w
            current, count = carry, carried
        current.append(sent)
        count += n
    if current:
        chunks.append(" ".join(current))
    return chunks


def chunk_documents(docs: List[Document], chunk_size: int = 120, overlap: int = 30) -> List[Chunk]:
    out: List[Chunk] = []
    counters: Dict[str, int] = {}
    for doc in docs:
        for text in chunk_text(doc.text, chunk_size, overlap):
            n = counters.get(doc.document, 0)
            counters[doc.document] = n + 1
            out.append(
                Chunk(
                    evidence_id=f"{doc.document}_CHUNK{n}",
                    text=text,
                    source=doc.source,
                    document=doc.document,
                    page=doc.page,
                    chunk_id=n,
                    metadata=dict(doc.metadata),
                )
            )
    return out
