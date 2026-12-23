"""End-to-end check: retrieval + answer + citations, against eval/questions.jsonl.

Needs ANTHROPIC_API_KEY or GEMINI_API_KEY. Costs a few cents with Haiku (25 questions, ~1.5k input tokens each; Gemini's free tier costs nothing but is rate limited).

    python scripts/eval_answers.py                 # sample handbook, Haiku
    python scripts/eval_answers.py --model claude-sonnet-5-5

Per answerable question it checks: the expected page is cited (citation hit), every keyword of the
expected answer appears (keyword hit), and no citation points outside the retrieved pages. Per
unanswerable question it checks that the answer is the refusal. Project 3 replaces the keyword
check with a proper judge; this is the quick sanity version.
"""
import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ragdocs.env import load_env  # noqa: E402

load_env()
from ragdocs.answer import answer_question  # noqa: E402
from ragdocs.config import settings  # noqa: E402
from ragdocs.llm import answer_model_name, pick_provider  # noqa: E402
from ragdocs.pipeline import ingest_pdfs  # noqa: E402
from ragdocs.sample import build_sample_pdf  # noqa: E402


def score(q: dict, a) -> dict:
    """Pure scoring of one Answer against one question row."""
    if not q["answerable"]:
        return {"ok": a.refused, "cite": None, "kw": None, "refused": a.refused}
    cite = (q["source"], q["page"]) in a.citations
    kw = all(k.lower() in a.text.lower() for k in q["keywords"])
    return {"ok": cite and kw and not a.refused, "cite": cite, "kw": kw, "refused": a.refused}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", type=Path, default=ROOT / "eval/questions.jsonl")
    ap.add_argument("--provider", choices=["auto", "anthropic", "gemini"], default=settings.provider)
    ap.add_argument("--model", default=None, help="model name for the chosen provider (default: from settings)")
    ap.add_argument("--pdfs", type=Path, default=None, help="folder of PDFs (default: the sample handbook)")
    args = ap.parse_args()

    cfg = replace(settings, chroma_dir=ROOT / "data/chroma_eval", collection="eval", provider=args.provider)
    if args.model:
        cfg = replace(cfg, gemini_model=args.model) if pick_provider(cfg) == "gemini" else replace(cfg, answer_model=args.model)
    pdfs = sorted(args.pdfs.glob("*.pdf")) if args.pdfs else [build_sample_pdf(ROOT / "data/sample/northwind_handbook.pdf")]
    ingest_pdfs(pdfs, cfg)
    rows = [json.loads(l) for l in args.questions.read_text(encoding="utf-8").splitlines() if l.strip()]

    n_ans = n_ok = n_cite = n_kw = n_unans = n_refused = tokens_in = tokens_out = bad_cites = n_cut = n_unsup = 0
    for q in rows:
        a = answer_question(q["question"], cfg=cfg)
        s = score(q, a)
        tokens_in += a.input_tokens
        tokens_out += a.output_tokens
        bad_cites += len(a.invalid_citations)
        n_cut += a.truncated
        n_unsup += len(a.unsupported_citations)
        if q["answerable"]:
            n_ans += 1
            n_ok += s["ok"]
            n_cite += s["cite"]
            n_kw += s["kw"]
        else:
            n_unans += 1
            n_refused += s["ok"]
        if not s["ok"]:
            print(f"FAIL {q['id']} {q['question']}\n     got: {a.text}\n     cited: {a.citations}  wanted p.{q['page']}")
    print(f"\nprovider={pick_provider(cfg)}  model={answer_model_name(cfg)}  questions={len(rows)}")
    print(f"answerable: {n_ok}/{n_ans} fully correct | right page cited {n_cite}/{n_ans} | keywords {n_kw}/{n_ans}")
    print(f"unanswerable: refused {n_refused}/{n_unans}")
    print(f"citations pointing outside retrieved pages: {bad_cites}")
    print(f"citations to a retrieved page that does not back the claim: {n_unsup}")
    print(f"answers cut off by max_tokens: {n_cut}")
    print(f"tokens: {tokens_in} in / {tokens_out} out")


if __name__ == "__main__":
    main()
