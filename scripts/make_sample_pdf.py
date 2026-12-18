"""Build data/sample/northwind_handbook.pdf (10 pages) for trying the app and the retrieval eval.

    python scripts/make_sample_pdf.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ragdocs.sample import build_sample_pdf  # noqa: E402


def main(out: Path = Path("data/sample/northwind_handbook.pdf")) -> Path:
    out = build_sample_pdf(out)
    print(f"wrote {out}")
    return out


if __name__ == "__main__":
    main()
