"""Load, clean and chunk documents; writes data/processed/chunks.jsonl and optionally copies files into the knowledge base.

    python scripts/ingest_documents.py --path my_docs/ --copy
"""
import argparse
import shutil
from pathlib import Path

try:
    import _bootstrap  # noqa: F401  (adds the project root to sys.path when run as a script)
except ImportError:  # imported as a package module
    pass
from app.config import get_settings
from app.retrieval.chunker import chunk_documents
from app.retrieval.document_loader import SUPPORTED_EXTENSIONS, load_documents
from app.utils.helpers import PROJECT_ROOT, resolve_path, write_jsonl


def main() -> None:
    s = get_settings().retrieval
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--path", default=s.kb_dir, help="file or directory to ingest")
    ap.add_argument("--copy", action="store_true", help="copy the files into data/knowledge_base")
    ap.add_argument("--chunk-size", type=int, default=s.chunk_size)
    ap.add_argument("--chunk-overlap", type=int, default=s.chunk_overlap)
    args = ap.parse_args()

    src = resolve_path(args.path)
    if args.copy and src and src.exists():
        dest = PROJECT_ROOT / s.kb_dir
        dest.mkdir(parents=True, exist_ok=True)
        files = [src] if src.is_file() else [f for f in src.rglob("*") if f.suffix.lower() in SUPPORTED_EXTENSIONS]
        for f in files:
            shutil.copy(f, dest / f.name)
        print(f"copied {len(files)} file(s) to {dest}")
        src = dest
    docs = load_documents(src)
    if not docs:
        print(f"No supported documents found in {src} (supported: {sorted(SUPPORTED_EXTENSIONS)}).")
        return
    chunks = chunk_documents(docs, args.chunk_size, args.chunk_overlap)
    out = write_jsonl([c.to_dict() for c in chunks], PROJECT_ROOT / "data" / "processed" / "chunks.jsonl")
    print(f"{len(docs)} document page(s) -> {len(chunks)} chunks -> {out}")
    print("Next: python scripts/build_vector_store.py --rebuild")


if __name__ == "__main__":
    main()
