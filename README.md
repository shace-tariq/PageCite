# Chat with your documents (RAG)

> Repo: https://github.com/shace-tariq/PageCite

Upload PDFs, ask questions, get answers that cite the exact page: `[handbook.pdf, p. 12]`.

> Ask a question, get an answer with `[file.pdf, p. 4]` citations you can click to see the page.
> If the documents don't say, the app says so instead of guessing.

## How it works

```mermaid
flowchart LR
  PDF[PDF upload] --> P[PyMuPDF<br/>page by page]
  P --> C[chunks ~200 words<br/>never cross a page]
  C --> E[bge-small<br/>embeddings ONNX]
  E --> DB[(Chroma on disk)]
  Q[Question] --> QE[embed query]
  QE --> DB
  DB -->|top 20| R[cross-encoder<br/>reranker]
  R -->|top 5 chunks| L[Gemini (free) or Claude<br/>answer only from sources]
  L --> V{citation check}
  V -->|valid file+page| A[Answer + clickable pages]
  V -->|none valid| X[I can't find that in the documents.]
```

**Why two search stages:** the embedder scores the question and each chunk separately, which is fast
enough to search everything but loose. The reranker reads the question and a chunk together, which is
far more accurate but too slow for the whole store, so it only re-sorts the 20 best candidates.

**Why citations can be trusted:** chunks never cross a page boundary, so each has exactly one page.
The prompt forces `[file, p. N]` after every claim, then the code checks each citation against the
chunks the model was actually shown. Made-up pages are dropped. A second check (`ragdocs/support.py`)
confirms the cited page really contains what the sentence says: every number and name in the sentence
must appear on that page, and at least half of its other content words. That catches the right fact
attached to the wrong page. An answer with no valid citation is replaced by the refusal. Chunk IDs are deterministic and re-ingesting a file first removes its old
chunks, so ingestion is safe to repeat.

## Setup

```powershell
cd "C:\Users\shace\OneDrive\Desktop\ai projects\rag-chat-docs"
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
copy .env.example .env      # then add GEMINI_API_KEY (free) or ANTHROPIC_API_KEY
```

The first run downloads the embedding model (~130 MB) and the reranker (~80 MB) from Hugging Face.
Models run on ONNX Runtime through `fastembed`, so there is no PyTorch install. Memory peaks around 0.5 GB with the defaults. For a more
accurate but much larger reranker set `RAG_RERANK_MODEL=BAAI/bge-reranker-base` (~1 GB download, about
2.2 GB of RAM in my test, so not for small hosts).

## Choosing the answer model

Retrieval runs locally and is free. Only the final answer needs a language model, and there are two options:

| Provider | Key | Cost | Default model |
|---|---|---|---|
| **Gemini** (Google) | `GEMINI_API_KEY`, free at [aistudio.google.com/apikey](https://aistudio.google.com/apikey) | free tier, rate limited | `gemini-3.5-flash-lite` |
| **Claude** (Anthropic) | `ANTHROPIC_API_KEY` | paid, a small fraction of a cent per question | `claude-haiku-5-5` |

`RAG_PROVIDER=auto` (default) uses Claude if its key is set, otherwise Gemini. Force one with
`RAG_PROVIDER=gemini` or `anthropic`. Both go through the same prompt and the same citation checks, so
a made-up or wrong-page citation is dropped whichever model wrote it. Gemini model names change; if you
get a "model not found" error, set `RAG_GEMINI_MODEL` to a current Flash model. On Gemini's free tier,
Google may use prompts to improve its products, so don't upload private documents.

## Use

```powershell
streamlit run app.py                                    # the chat UI: upload PDFs or load the sample
python scripts\ingest.py data\pdfs                      # or index from the command line
python scripts\ask.py "How many days of annual leave do I get?"
python scripts\search.py "annual leave" --no-rerank      # retrieval only, to compare
```

## Tests and evaluation

```powershell
pytest                                # 46 offline tests, about a second, no API key or models needed
python scripts\eval_retrieval.py      # retrieval: is the right page in the top 5? (no API key)
python scripts\eval_answers.py        # end to end on eval\questions.jsonl (needs a Gemini or Claude key)
```

`eval/questions.jsonl` holds 25 questions about the sample handbook: 20 with the expected answer,
key facts and page, and 5 the handbook cannot answer (the app must refuse). The evaluation dashboard
project reuses it.

### Retrieval results

Results on the sample handbook (bge-small-en-v1.5; bge-reranker-base and ms-marco-MiniLM-L-6 both scored 100%, 200-word chunks, 20 candidates):

| Mode | hit@1 | hit@5 | MRR |
|---|---|---|---|
| Embedding only | 80% | 90% | 0.85 |
| Embedding + rerank | **100%** | **100%** | **1.00** |

The one embedding-only miss was *"Who do I go to with questions in my first week if I don't want
to ask my boss?"*: the answer page says "buddy" and "manager", never "boss" or "questions in my
first week", and the embedder missed it entirely; the reranker put it first. Caveat: each sample
page fits in one chunk, so this is an easy test; try it on your own PDFs with `--pdfs`.

## Tests

```powershell
pytest
```

Tests use a tiny fake embedder and generated PDFs, so they run offline in about a second.

### Answer results

Not yet recorded here: `scripts/eval_answers.py` needs a live API key and has only been tested with a
stand-in model. Run it once and paste the summary lines below.

### Design notes

- A rerank-score cutoff to skip the LLM on off-topic questions does not work here: reworded
  in-document questions scored as low as 0.01 and off-topic ones as high as 0.03. The prompt's
  refusal rule does that job. `RAG_MIN_RERANK_SCORE` exists but is off by default.
- Claude: Haiku 5.5 thinks by default and thinking tokens count toward `max_tokens`, so requests use `effort: low`
  and a 4000-token cap (`RAG_ANSWER_EFFORT`, `RAG_ANSWER_MAX_TOKENS`). A cut-off answer is reported as such, never as a refusal.
- The support check is a cheap word-overlap heuristic, not a proof. On the sample handbook it accepted
  the right page for 20 of 20 expected answers and rejected the wrong page for 179 of 180 pairs (the one
  miss is a fact genuinely present on two pages). A heavily paraphrased answer can fail it; tune with
  `RAG_CITATION_SUPPORT` (default 0.5, 0 turns it off).
- Citation file names are matched loosely (case, a missing `.pdf`, spaces vs underscores), because small
  models often change the spelling; the page must still match a retrieved chunk of that file.
- Words, not tokens, size the chunks (200 words, 40 overlap): simple and model-agnostic.
- Scanned PDFs (images only) have no text layer and are skipped. OCR would be a future step.

## Deploy

See [DEPLOY.md](DEPLOY.md): Streamlit Community Cloud (free), or the Dockerfile on Render/Fly/Cloud Run, with a per-session question cap.

## Roadmap

| Phase | What | Status |
|---|---|---|
| 1. Ingest | PDF → page-tagged chunks → embeddings → Chroma | ✅ |
| 2. Retrieve | top 20 + `bge-reranker`, 10-question hit-rate check | ✅ |
| 3. Answer | Claude cites `[file, p. N]`, refuses without context, citations verified | ✅ |
| 4. UI | Streamlit chat, upload, click a citation to see the page | ✅ |
| 5. Polish | 25-question set, diagram, deploy docs | ✅ (demo GIF and live link pending) |
