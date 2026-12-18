# Chat with your documents (RAG)

Upload PDFs, ask questions, get answers that cite the exact page: `[handbook.pdf, p. 12]`.

> Status: **Phase 1 of 5 done** (ingestion). Retrieval tuning, cited answers, UI and deploy come next.

## How it works (so far)

```
PDF ──PyMuPDF──▶ pages (1-based) ──split per page──▶ chunks {text, source, page}
                                                        │
                                   bge-small embeddings ▼
                                              Chroma (on disk, cosine)
```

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
```

The first run downloads the embedding model (~130 MB) from Hugging Face.

## Tests

```powershell
pytest
```

Tests use a tiny fake embedder and generated PDFs, so they run offline in about a second.

## Roadmap

| Phase | What | Status |
|---|---|---|
| 1. Ingest | PDF → page-tagged chunks → embeddings → Chroma | ✅ |
| 2. Retrieve | top-k + `bge-reranker`, 10-question hit-rate check | next |
| 3. Answer | Claude answers citing `[file, p. N]`, refuses without context | |
| 4. UI + deploy | upload, chat, click a citation to see the page | |
| 5. Polish | GIF, diagram, 20-question `eval/questions.jsonl` | |
