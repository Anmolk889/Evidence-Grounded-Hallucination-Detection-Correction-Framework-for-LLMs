"""One-shot setup: directories, .env, synthetic demo data, sklearn detector, vector index.

    python scripts/setup_project.py
"""
import argparse
import shutil

try:
    import _bootstrap  # noqa: F401  (adds the project root to sys.path when run as a script)
except ImportError:  # imported as a package module
    pass
from app.utils.helpers import PROJECT_ROOT, ensure_dirs

DIRS = ["data/raw", "data/processed", "data/knowledge_base", "models", "vector_db", "results/figures", "results/metrics", "results/examples"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-index", action="store_true", help="do not build the vector index")
    ap.add_argument("--skip-detector", action="store_true", help="do not train the sklearn demo detector")
    args = ap.parse_args()

    ensure_dirs(*DIRS)
    env, example = PROJECT_ROOT / ".env", PROJECT_ROOT / ".env.example"
    if not env.exists() and example.exists():
        shutil.copy(example, env)
        print("created .env from .env.example (edit it to choose your LLM provider)")

    from app.utils.demo_data import write_demo_files

    paths = write_demo_files()
    print("wrote synthetic DEMO datasets:", ", ".join(p.name for p in paths.values()))

    if not args.skip_detector:
        from scripts.train_detector import train_sklearn

        train_sklearn(quiet=True)
        print("trained the CPU demo detector -> models/sklearn_detector.joblib")

    if not args.skip_index:
        from scripts.build_vector_store import build

        build(rebuild=True)

    print("\nSetup complete. Next:\n  streamlit run frontend/streamlit_app.py\n  uvicorn api.main:app --reload --port 8000")


if __name__ == "__main__":
    main()
