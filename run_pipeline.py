"""Run the full hallucination pipeline from the command line.

    python scripts/run_pipeline.py --query "Who discovered penicillin?"
    python scripts/run_pipeline.py --query "Tell me about Einstein" --response "Einstein was born in Berlin in 1880." --json
"""
import argparse
import json

try:
    import _bootstrap  # noqa: F401  (adds the project root to sys.path when run as a script)
except ImportError:  # imported as a package module
    pass
from app.workflow.graph import build_variant, run_hallucination_pipeline


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--query", required=True)
    ap.add_argument("--response", default=None, help="analyse this answer instead of generating one")
    ap.add_argument("--variant", default="proposed")
    ap.add_argument("--json", action="store_true", help="print the raw JSON result")
    a = ap.parse_args()
    result = run_hallucination_pipeline(a.query, response=a.response, pipeline=build_variant(a.variant))
    if a.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return
    print(f"\nQUERY: {result['query']}\nBACKENDS: {result['backends']}\n")
    print("ORIGINAL RESPONSE:\n ", result["original_response"])
    print("\nCLAIMS:")
    for c in result["hallucination_analysis"]:
        print(f"  {c['claim_id']} [{c['status']:<12}] conf={c['confidence']:.2f}  {c['claim']}")
    print("\nCORRECTED RESPONSE:\n ", result["corrected_response"])
    print(f"\nOVERALL CONFIDENCE: {result['overall_confidence']:.2f}")
    for w in result["warnings"]:
        print("WARNING:", w)


if __name__ == "__main__":
    main()
