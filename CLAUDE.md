# rag-chat-docs

RAG "chat with your PDFs" app; every answer cites `[file, p. N]`. Portfolio project 1 of 5.

## Layout
- `ragdocs/ingest.py` – PDF → `Chunk(text, source, page, chunk_index)`; chunks never cross pages
- `ragdocs/embed.py` – sentence-transformers wrapper (BGE query prefix)
- `ragdocs/store.py` – Chroma persistent store (`data/chroma/`), cosine
- `ragdocs/pipeline.py` – `ingest_pdfs()`, `search()`; both accept an `embedder` for tests
- `ragdocs/config.py` – settings via `RAG_*` env vars
- `scripts/ingest.py`, `scripts/search.py` – CLIs
- `tests/` – offline tests with `FakeEmbedder`

## Commands
- `pip install -r requirements.txt`
- `pytest`
- `python scripts/ingest.py data/pdfs`
- `python scripts/search.py "question" -k 5`

## Rules
- Keep page numbers 1-based and exact; never merge text across pages.
- In-app answers: Haiku 5.5 at low effort by default (cost), Sonnet 5.5 if weak.
- Phase 5 test set goes in `eval/questions.jsonl` (reused by project 3).
