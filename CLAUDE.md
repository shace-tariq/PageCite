# rag-chat-docs

RAG "chat with your PDFs" app; every answer cites `[file, p. N]`. Portfolio project 1 of 5.

## Layout
- `ragdocs/ingest.py` – PDF → `Chunk(text, source, page, chunk_index)`; chunks never cross pages
- `ragdocs/embed.py` – fastembed (ONNX, no PyTorch) wrapper, BGE query prefix
- `ragdocs/store.py` – Chroma persistent store (`data/chroma/`), cosine
- `ragdocs/pipeline.py` – `ingest_pdfs()`, `search()`; both accept an `embedder` for tests
- `ragdocs/rerank.py` – fastembed cross-encoder `Reranker` (default MiniLM-L-6, optional bge-reranker-base)
- `ragdocs/retrieve.py` – `retrieve()`: top `candidates` by cosine → rerank → top `top_k`; use this, not `search()`
- `eval/retrieval_questions.jsonl` + `scripts/eval_retrieval.py` – hit@k/MRR on the sample handbook
- `ragdocs/llm.py` – answer model behind one interface: Claude (`AnthropicLLM`) or Gemini free tier (`GeminiLLM`, plain HTTPS); `RAG_PROVIDER`
- `ragdocs/answer.py` – `answer_question()`: prompt, model call, citation validation, refusal fallback
- `ragdocs/support.py` – `claim_supported()`: does the cited page contain the sentence's numbers, names and most words
- `ragdocs/viewer.py` – `render_page()` PDF page → PNG; `ragdocs/sample.py` – demo handbook; `ragdocs/env.py` – .env loader
- `app.py` – Streamlit UI (`streamlit run app.py`); `Dockerfile` + `DEPLOY.md` for hosting
- `eval/questions.jsonl` (25 Qs) + `scripts/eval_answers.py` – end-to-end check, needs API key
- `ragdocs/config.py` – settings via `RAG_*` env vars
- `scripts/ingest.py`, `scripts/search.py` – CLIs
- `tests/` – offline tests with `FakeEmbedder` / `FakeReranker`

## Commands
- `pip install -r requirements-dev.txt` (runtime deps are in `requirements.txt`; keep it free of PyTorch, the free host cannot install it in time)
- `pytest`
- `python scripts/ingest.py data/pdfs`
- `python scripts/search.py "question" -k 5`
- `python scripts/eval_retrieval.py` / `python scripts/eval_answers.py`
- `streamlit run app.py`

## Rules
- Keep page numbers 1-based and exact; never merge text across pages.
- In-app answers: Haiku 5.5 at low effort by default (cost), Sonnet 5.5 if weak.
- `eval/questions.jsonl` is reused by project 3 (eval dashboard); keep its schema: id, question, expected_answer, source, page, keywords, answerable.
- Gemini and Claude must go through the same prompt and citation checks; never add a provider path that skips them.
- Answer requests to Claude must keep `output_config={"effort": "low"}` and max_tokens 4000: Haiku 5.5 thinking counts toward max_tokens.
- Never commit `.env` or API keys. Answers must be grounded: don't loosen the citation check in `answer.py`.
