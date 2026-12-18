"""Retrieval check from the command line.

    python scripts/search.py "what is the refund policy?" -k 5
    python scripts/search.py "what is the refund policy?" --no-rerank
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ragdocs.retrieve import retrieve  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--no-rerank", action="store_true", help="embedding search only")
    args = ap.parse_args()
    for r in retrieve(args.query, k=args.k, rerank=not args.no_rerank):
        rs = f"  rerank={r['rerank_score']:.2f}" if "rerank_score" in r else ""
        print(f"[{r['source']}, p. {r['page']}]  cos={r['score']:.3f}{rs}\n  {r['text'][:200]}...\n")


if __name__ == "__main__":
    main()
