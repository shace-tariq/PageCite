"""Ask a question from the command line (needs ANTHROPIC_API_KEY, see .env.example).

    python scripts/ask.py "How many days of annual leave do I get?"
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ragdocs.env import load_env  # noqa: E402

load_env()
from ragdocs.answer import answer_question  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    args = ap.parse_args()
    a = answer_question(args.question)
    print(a.text)
    if a.citations:
        print("\nCited pages:", ", ".join(f"{f} p. {p}" for f, p in a.citations))
    if a.invalid_citations:
        print("Dropped (not in retrieved sources):", a.invalid_citations)
    print(f"\n[{a.model}, {a.input_tokens} in / {a.output_tokens} out tokens]")


if __name__ == "__main__":
    main()
