# Deploying the demo

The app is one Streamlit process plus an on-disk Chroma folder, so any host that runs a Docker
container works. Two tested-on-paper options below. The Dockerfile has not been built on the
author's machine yet; if a step fails, the log line will say which package, and the fix is usually
a pin in `requirements.txt`.

You need an Anthropic API key. **Never commit it.** Put it in the host's secret settings.

## Option A: Hugging Face Spaces (free CPU)

1. Create a Space: SDK **Docker**, hardware *CPU basic*.
2. In the Space's *Settings → Variables and secrets* add the secret `ANTHROPIC_API_KEY`, and the
   variable `RAG_MAX_QUESTIONS=15` so a public demo can't run up your bill.
3. The Space repo needs this block at the very top of its `README.md` (keep your GitHub README
   without it):
   ```yaml
   ---
   title: Chat with your documents
   emoji: 📄
   sdk: docker
   app_port: 7860
   ---
   ```
4. Push this repo to the Space (`git remote add space https://huggingface.co/spaces/<you>/<name>`).
5. First build takes ~10 minutes because it bakes in the models.

Spaces' disk is wiped on restart, which is fine for a demo: visitors click **Load sample handbook**
or upload their own PDF.

## Option B: Render

New *Web Service* from the GitHub repo, runtime **Docker**, add `ANTHROPIC_API_KEY` and
`RAG_MAX_QUESTIONS` as environment variables. The free tier has 512 MB RAM, which is too small for
the reranker (~1.1 GB). Use a paid instance, or set `RAG_RERANK_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2`
(~90 MB) and remove the reranker download line from the Dockerfile.

## Cost

Answers use Claude Haiku 5.5: roughly 1.5k input tokens and 150 output tokens per question, which
is a small fraction of a cent. Embedding and reranking run locally and cost nothing per query.
