"""Quick retrieval check from the command line.

    python scripts/search.py "what is the refund policy?" -k 5
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ragdocs.pipeline import search  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("-k", type=int, default=5)
    args = ap.parse_args()
    for r in search(args.query, k=args.k):
        print(f"[{r['source']}, p. {r['page']}]  score={r['score']:.3f}\n  {r['text'][:200]}...\n")


if __name__ == "__main__":
    main()
