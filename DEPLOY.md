# Deploying the demo

The app is one Streamlit process plus an on-disk Chroma folder. **Free route: Streamlit Community
Cloud.** Anything that runs Docker also works with the included `Dockerfile`.

You need an answer-model key: a **free Gemini key** from [aistudio.google.com/apikey](https://aistudio.google.com/apikey)
(sign in with a Google account, tap **Create API key**), or an Anthropic key if you prefer Claude. **Never commit it.** Put it in the host's secret settings.

## Option A (free): Streamlit Community Cloud

1. Push the repo to GitHub (a public or private repo works; private needs extra GitHub permissions
   that Streamlit asks for).
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub, choose **Create app**,
   pick the repo, branch `main`, main file `app.py`.
3. In **Advanced settings → Secrets** paste (TOML):
   ```toml
   GEMINI_API_KEY = "paste-your-gemini-key-here"
   RAG_MAX_QUESTIONS = "15"
   ```
   Top-level secrets are also exposed to the app as environment variables, which is how `ragdocs`
   reads them. `RAG_MAX_QUESTIONS` stops a public demo from running up your bill.
4. Deploy. The first start installs the requirements and downloads the models, so allow several
   minutes.

Things to know (not tested on a live deployment yet):
- **Memory is limited on the free tier.** I haven't confirmed the exact figure; the sidebar **Diagnostics**
  box shows the real limit once the app opens. The app runs on ONNX Runtime (no PyTorch) with small
  models: in my test, peak memory was about 0.5 GB (after loading the models and asking a question). The
  larger `BAAI/bge-reranker-base` needed about 2.2 GB, so don't use it on the free tier.
- **The index is not kept.** The disk is wiped on restart and the app sleeps after a period of
  inactivity, so visitors click **Load sample handbook** or upload their own PDF each time.
- Dependencies are deliberately light (`requirements.txt` has no PyTorch). An earlier version used
  `sentence-transformers`, whose PyTorch download made the first build take 12+ minutes and stall.
- Python version is chosen under **Advanced settings**; use 3.11 or 3.12.

### If the page shows repeated WebSocket errors

`WebSocket connection to 'wss://....streamlit.app/~/+/_stcore/stream' failed` means the browser cannot
reach a running app. It is not an error in the page's code, which would show as a red message in the page.
Check, in this order:

1. **Still building or restarting.** Open the app's dashboard at share.streamlit.io; wait until the status
   is *Running*. The first build installs the requirements and downloads two small models; allow a few minutes.
2. **The browser or network.** Try a private window with extensions off, another browser, and another network
   (not a VPN or a school/work network). Some of these block WebSockets.
3. **A crash.** In the app, tap **Manage app** (bottom right) to read the logs. Look for `Killed`, `MemoryError`,
   `ModuleNotFoundError`, or an install error near the top. Then **Reboot app** from the same menu.
4. When the page does open, the sidebar **Diagnostics** box shows the Python version, the host's memory limit,
   and whether the API key is set.

## Option B: Docker on any host (Render, Fly.io, Google Cloud Run, a VPS)

The `Dockerfile` installs the requirements, bakes the models into the image, and listens on `$PORT`
(default 7860). Set `GEMINI_API_KEY` (or `ANTHROPIC_API_KEY`) and `RAG_MAX_QUESTIONS` as environment variables on the host.
It has not been built yet on the author's machine; if a step fails, the log line says which package.

On Render, free web services have 512 MB RAM. The app should be close to that limit with the default small
models; if it is killed, use a paid instance.

## Hugging Face Spaces

Not recommended as the free route right now. Community reports from October 2026 say new free
accounts could not create CPU Basic Spaces or pick the Docker and Gradio SDKs without a paid plan
([forum thread](https://discuss.huggingface.co/t/new-free-accounts-cannot-create-cpu-basic-gradio-spaces-only-zerogpu-available/177629)).
That may have changed, so check when you create one. If it works, use the Docker SDK with the
`Dockerfile`, and put this at the very top of the Space's `README.md`:

```yaml
---
title: Chat with your documents
emoji: 📄
sdk: docker
app_port: 7860
---
```

## Cost

With Gemini's free tier, answers cost nothing but are rate limited (Google does not publish fixed limits;
they are shown in AI Studio), and Google may use free-tier prompts to improve its products. With Claude
Haiku 5.5 at low effort, a question uses roughly 1.5k input tokens and a few hundred output tokens, a small
fraction of a cent. Embedding and reranking run locally and cost nothing per query.

## Fast web front end (FastAPI + static page)

`web/` is a plain HTML/CSS/JS page (about 100 KB, no build step) that talks to `api/main.py`. It opens in well
under a second from a CDN even while a free API host is asleep; only the first question waits for the server.

- Run both locally: `pip install -r requirements-api.txt && uvicorn api.main:app` and open http://localhost:8000
- One host: `Dockerfile.api` serves the API and the page together (needs about 1 GB RAM, see below).
- Two hosts: put `web/` on Vercel/Netlify and set `window.PAGECITE_API` in `web/config.js` to the API's URL; set
  `PAGECITE_CORS_ORIGINS` on the API to the page's origin.
- Secrets on the API host: `GEMINI_API_KEY`, `RAG_MAX_QUESTIONS` (per IP per day, default 15). Optional:
  `PAGECITE_ALLOW_UPLOADS=0` to switch uploads off, `PAGECITE_MAX_UPLOAD_MB`, `PAGECITE_MAX_DOCS` (PDFs per visitor, 3),
  `PAGECITE_SESSION_TTL_HOURS` (visitors' PDFs are deleted after this long unused, default 2).
- Privacy: the sample handbook is shared; a visitor's own PDFs are tied to a random id kept in their browser tab and
  are searchable and viewable only with it. Nothing a visitor uploads enters the shared store.
- Memory: with `RAG_STORE=numpy` (set in `Dockerfile.api`, no Chroma) the API idles near 90 MB and peaks near
  440 MB with both search models loaded, the same retrieval results as Chroma (hit@5 100% on the sample). That fits
  a 512 MB host with little headroom: keep uploads small there (`PAGECITE_MAX_UPLOAD_MB=3`) or switch them off. With
  Chroma the peak is about 530 MB.

### Step by step: API on Render (free), page on Vercel (free)

Do the API first, because the page needs its URL.

**1. API on Render**
1. render.com, **New**, **Web Service**, connect the `shace-tariq/PageCite` repo.
2. Branch `main`. **Language: Docker**. **Dockerfile path: `./Dockerfile.api`**. Instance type **Free**.
3. **Environment variables**: `GEMINI_API_KEY` (your key from aistudio.google.com/apikey), `RAG_MAX_QUESTIONS=15`,
   `PAGECITE_MAX_UPLOAD_MB=3`. Leave `PAGECITE_CORS_ORIGINS` unset for now.
4. Deploy. The first build takes several minutes. Open `https://<name>.onrender.com/api/health`: it should show `{"ok":true}`.
   The same URL's `/` already serves the full page, so this alone is a working demo.
5. Free instances sleep after about 15 minutes idle; the first request after that takes up to a minute.

**2. Page on Vercel (optional, for the fastest first paint)**
1. In `web/config.js` set `window.PAGECITE_API = "https://<name>.onrender.com";` and commit it.
2. vercel.com, **Add New**, **Project**, import the repo. **Root Directory: `web`**. Framework preset **Other**,
   leave build and output settings empty. Deploy.
3. Back on Render, set `PAGECITE_CORS_ORIGINS` to the Vercel URL (for example `https://pagecite.vercel.app`) and redeploy.

**3. Check:** open the Vercel URL, click **Load the sample handbook**, click the first suggested question. You
should get "27 days" with a page 3 citation, and the pet-insurance question should refuse.

**If Render kills the instance for memory** (log says "Out of memory"): set `PAGECITE_ALLOW_UPLOADS=0`, or move to
the Starter instance (1 GB RAM, about $7 a month).
