"""Measure retrieval: is the expected page in the top k?

Ingests the sample PDF into a separate collection, runs every question in
eval/retrieval_questions.jsonl with and without the reranker, and prints
hit@1, hit@k and MRR, plus each miss.

    python scripts/eval_retrieval.py              # sample handbook, k=5
    python scripts/eval_retrieval.py -k 3 --questions my_questions.jsonl --pdfs data/pdfs
"""
import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ragdocs.config import settings  # noqa: E402
from ragdocs.pipeline import ingest_pdfs  # noqa: E402
from ragdocs.retrieve import retrieve  # noqa: E402


def load_questions(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def evaluate(questions, k, rerank, cfg, embedder=None, reranker=None) -> dict:
    hits1 = hitsk = 0
    rr = 0.0
    misses = []
    for q in questions:
        results = retrieve(q["question"], k=k, rerank=rerank, cfg=cfg, embedder=embedder, reranker=reranker)
        pages = [(r["source"], r["page"]) for r in results]
        target = (q["source"], q["page"])
        if target in pages:
            rank = pages.index(target) + 1
            hitsk += 1
            hits1 += rank == 1
            rr += 1 / rank
        else:
            misses.append((q["id"], q["question"], q["page"], [p for _, p in pages]))
    n = len(questions)
    return {"hit@1": hits1 / n, f"hit@{k}": hitsk / n, "mrr": rr / n, "hits": hitsk, "n": n, "misses": misses}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--questions", type=Path, default=ROOT / "eval/retrieval_questions.jsonl")
    ap.add_argument("--pdfs", type=Path, default=None, help="folder of PDFs (default: build the sample handbook)")
    args = ap.parse_args()

    cfg = replace(settings, chroma_dir=ROOT / "data/chroma_eval", collection="eval")
    if args.pdfs:
        pdfs = sorted(args.pdfs.glob("*.pdf"))
    else:
        from make_sample_pdf import main as make_sample
        pdfs = [make_sample(ROOT / "data/sample/northwind_handbook.pdf")]
    ingest_pdfs(pdfs, cfg)
    questions = load_questions(args.questions)

    print(f"\n{len(questions)} questions, k={args.k}, chunks={cfg.chunk_words}w/{cfg.chunk_overlap} overlap, "
          f"candidates={cfg.candidates}\n")
    print(f"{'mode':<22}{'hit@1':>8}{f'hit@{args.k}':>8}{'MRR':>8}")
    for name, rerank in [("embedding only", False), ("embedding + rerank", True)]:
        r = evaluate(questions, args.k, rerank, cfg)
        print(f"{name:<22}{r['hit@1']:>8.0%}{r[f'hit@{args.k}']:>8.0%}{r['mrr']:>8.2f}")
        for qid, text, want, got in r["misses"]:
            print(f"    miss {qid}: wanted p.{want}, got {got}  ({text})")
    print("\nTarget from the roadmap: right page in the top 5 for at least 8 of 10 questions.")


if __name__ == "__main__":
    main()
