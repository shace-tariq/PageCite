"""Ingest PDFs into the vector store.

    python scripts/ingest.py data/pdfs            # every PDF in a folder
    python scripts/ingest.py report.pdf notes.pdf # specific files
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ragdocs.env import load_env  # noqa: E402
load_env()
from ragdocs.pipeline import ingest_pdfs  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", type=Path)
    args = ap.parse_args()
    pdfs = []
    for p in args.paths:
        pdfs += sorted(p.glob("*.pdf")) if p.is_dir() else [p]
    if not pdfs:
        sys.exit("No PDFs found.")
    for name, n in ingest_pdfs(pdfs).items():
        print(f"{name}: {n} chunks")


if __name__ == "__main__":
    main()
