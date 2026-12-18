# Chat with your documents (RAG)

Upload PDFs, ask questions, get answers that cite the exact page: `[handbook.pdf, p. 12]`.

> Status: **Phase 2 of 5 done** (ingestion + two-stage retrieval). Cited answers, UI and deploy come next.

## How it works (so far)

```
INGEST   PDF ──PyMuPDF──▶ pages (1-based) ──split per page──▶ chunks {text, source, page}
                                                                 │ bge-small embeddings
                                                                 ▼
                                                       Chroma (on disk, cosine)
                                                                 │
SEARCH   question ──embed──▶ top 20 by cosine ──bge-reranker──▶ top 5, best first
```

**Why two stages:** the embedder scores the question and each chunk separately, which is fast
enough to search everything but loose. The cross-encoder reranker reads question and chunk
together, which is much more accurate but too slow for the whole store, so it only re-sorts
the 20 best candidates.

Chunks never cross a page boundary, so every chunk carries exactly one page number and
citations are always correct. Chunk IDs are deterministic, and re-ingesting a file first
removes its old chunks, so you can re-run ingestion safely.

## Setup (Windows)

```powershell
cd "C:\Users\shace\OneDrive\Desktop\ai projects\rag-chat-docs"
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Use

```powershell
# put PDFs in data\pdfs, then:
python scripts\ingest.py data\pdfs
python scripts\search.py "what does the warranty cover?" -k 5
python scripts\search.py "what does the warranty cover?" --no-rerank   # compare
```

The first run downloads the embedding model (~130 MB) and the reranker (~1.1 GB) from Hugging Face.
For a smaller reranker set `RAG_RERANK_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2` (~90 MB).

## Retrieval eval

```powershell
python scripts\eval_retrieval.py                     # sample handbook + 10 questions
python scripts\eval_retrieval.py --pdfs data\pdfs --questions my_questions.jsonl
```

It builds a 10-page sample handbook (`scripts/make_sample_pdf.py`), asks the 10 paraphrased
questions in `eval/retrieval_questions.jsonl`, and prints hit@1, hit@5 and MRR with and
without the reranker, plus every miss. Target: right page in the top 5 for 8 of 10.

Results on the sample handbook (bge-small-en-v1.5, bge-reranker-base, 200-word chunks, 20 candidates):

| Mode | hit@1 | hit@5 | MRR |
|---|---|---|---|
| Embedding only | 80% | 90% | 0.85 |
| Embedding + rerank | **100%** | **100%** | **1.00** |

The one embedding-only miss was *"Who do I go to with questions in my first week if I don't want
to ask my boss?"*: the answer page says "buddy" and "manager", never "boss" or "questions in my
first week", and the embedder missed it entirely; the reranker put it first. Caveat: each sample
page fits in one chunk, so this is an easy test; a larger set from real PDFs comes in Phase 5.

## Tests

```powershell
pytest
```

Tests use a tiny fake embedder and generated PDFs, so they run offline in about a second.

## Roadmap

| Phase | What | Status |
|---|---|---|
| 1. Ingest | PDF → page-tagged chunks → embeddings → Chroma | ✅ |
| 2. Retrieve | top-k + `bge-reranker`, 10-question hit-rate check | ✅ |
| 3. Answer | Claude answers citing `[file, p. N]`, refuses without context | next |
| 4. UI + deploy | upload, chat, click a citation to see the page | |
| 5. Polish | GIF, diagram, 20-question `eval/questions.jsonl` | |
