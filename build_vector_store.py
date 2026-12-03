"""Build (or rebuild) the FAISS vector store from data/knowledge_base.

    python scripts/build_vector_store.py --rebuild
"""
import argparse

try:
    import _bootstrap  # noqa: F401  (adds the project root to sys.path when run as a script)
except ImportError:  # imported as a package module
    pass
from app.config import get_settings
from app.retrieval.vector_store import Retriever


def build(rebuild: bool = True, kb_dir: str = "") -> Retriever:
    settings = get_settings()
    if kb_dir:
        settings.retrieval.kb_dir = kb_dir
    retriever = Retriever.from_settings(settings, rebuild=rebuild, save=True, force_save=True)
    n = len(retriever.store)
    if n == 0:
        print(f"The knowledge base '{settings.retrieval.kb_dir}' is empty - add .txt/.md/.pdf files and re-run.")
    else:
        print(f"Indexed {n} chunks with embedder '{retriever.embedder_name}' -> {settings.retrieval.vector_db_dir}/")
    return retriever


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rebuild", action="store_true", help="ignore an existing index")
    ap.add_argument("--kb-dir", default="", help="override the knowledge base directory")
    a = ap.parse_args()
    build(rebuild=a.rebuild or True, kb_dir=a.kb_dir)
