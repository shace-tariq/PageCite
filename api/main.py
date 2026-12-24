"""JSON API for the PageCite web front end (`web/`).

    uvicorn api.main:app --port 8000

Reuses the same retrieval, prompt and citation checks as the Streamlit app. The sample handbook is
indexed on first use. Uploads are optional (PAGECITE_ALLOW_UPLOADS=0 turns them off for a small host).
"""
from __future__ import annotations

import os
import sys
import threading
import time
from collections import defaultdict
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, File, HTTPException, Request, UploadFile  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import Response  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from ragdocs.env import load_env  # noqa: E402

load_env()

from ragdocs.answer import answer_question  # noqa: E402
from ragdocs.config import settings  # noqa: E402
from ragdocs.llm import pick_provider  # noqa: E402
from ragdocs.pipeline import ingest_pdfs  # noqa: E402
from ragdocs.sample import build_sample_pdf  # noqa: E402
from ragdocs.store import VectorStore  # noqa: E402
from ragdocs.viewer import render_page  # noqa: E402

UPLOADS = ROOT / "data" / "uploads"
SAMPLE = "northwind_handbook.pdf"
ALLOW_UPLOADS = os.getenv("PAGECITE_ALLOW_UPLOADS", "1") != "0"
MAX_UPLOAD_MB = int(os.getenv("PAGECITE_MAX_UPLOAD_MB", "10"))
MAX_PER_IP = int(os.getenv("RAG_MAX_QUESTIONS", "15"))  # per IP per day; 0 = unlimited
HISTORY_TURNS = 4

def _warm_up() -> None:
    """Load both models and index the sample before the first visitor asks, so no request pays for it."""
    try:
        from ragdocs.embed import get_embedder
        from ragdocs.rerank import get_reranker
        _ensure_sample()
        get_embedder(settings.embed_model).embed_query("warm up")
        get_reranker(settings.rerank_model).score("warm up", ["warm up"])
    except Exception as e:  # never block startup; the first request will surface a real problem
        print(f"warm-up skipped: {type(e).__name__}: {e}", flush=True)


@asynccontextmanager
async def lifespan(_app):
    threading.Thread(target=_warm_up, daemon=True).start()
    yield


app = FastAPI(title="PageCite API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.getenv("PAGECITE_CORS_ORIGINS", "*").split(",")],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)
_lock = threading.Lock()  # one ingest at a time; Chroma + a small host do not like parallel writes
_asked: dict[str, tuple[float, int]] = defaultdict(lambda: (0.0, 0))


def _sources() -> list[str]:
    return VectorStore(settings.chroma_dir, settings.collection).sources()


def _ensure_sample() -> None:
    with _lock:
        if SAMPLE not in _sources():
            ingest_pdfs([build_sample_pdf(UPLOADS / SAMPLE)])


def _quota(ip: str) -> int:
    """Questions left today for this IP (counts this one)."""
    if not MAX_PER_IP:
        return 999
    start, n = _asked[ip]
    if time.time() - start > 86400:
        start, n = time.time(), 0
    _asked[ip] = (start, n + 1)
    return MAX_PER_IP - n


class Turn(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(max_length=4000)


class AskBody(BaseModel):
    question: str = Field(min_length=2, max_length=1000)
    history: list[Turn] = []
    model: str | None = None


@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/status")
def status():
    try:
        provider = pick_provider(settings)
        error = None
    except RuntimeError as e:
        provider, error = None, str(e)
    return {"sources": _sources(), "provider": provider, "error": error,
            "uploads": ALLOW_UPLOADS, "max_upload_mb": MAX_UPLOAD_MB, "limit": MAX_PER_IP}


@app.post("/api/sample")
def load_sample():
    _ensure_sample()
    return {"sources": _sources()}


@app.post("/api/upload")
async def upload(files: list[UploadFile] = File(...)):
    if not ALLOW_UPLOADS:
        raise HTTPException(403, "Uploads are turned off on this demo. Use the sample handbook.")
    saved = []
    UPLOADS.mkdir(parents=True, exist_ok=True)
    for f in files:
        name = Path(f.filename or "upload.pdf").name
        if not name.lower().endswith(".pdf"):
            raise HTTPException(400, f"{name} is not a PDF.")
        data = await f.read()
        if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
            raise HTTPException(413, f"{name} is over {MAX_UPLOAD_MB} MB.")
        if not data.startswith(b"%PDF"):
            raise HTTPException(400, f"{name} does not look like a PDF.")
        p = UPLOADS / name
        p.write_bytes(data)
        saved.append(p)
    with _lock:
        counts = ingest_pdfs(saved)
    return {"indexed": counts, "sources": _sources()}


@app.post("/api/ask")
def ask(body: AskBody, request: Request):
    ip = (request.headers.get("x-forwarded-for") or (request.client.host if request.client else "?")).split(",")[0].strip()
    if _quota(ip) <= 0:
        raise HTTPException(429, f"Demo limit reached ({MAX_PER_IP} questions per day). Try again tomorrow.")
    if not _sources():
        _ensure_sample()
    cfg = settings
    if body.model and pick_provider(settings) == "gemini":
        cfg = replace(settings, gemini_model=body.model)
    history = [t.model_dump() for t in body.history[-HISTORY_TURNS:]]
    try:
        ans = answer_question(body.question, cfg=cfg, history=history)
    except RuntimeError as e:
        raise HTTPException(503, str(e)) from e
    return {
        "text": ans.text,
        "refused": ans.refused,
        "truncated": ans.truncated,
        "citations": [{"source": s, "page": p} for s, p in ans.citations],
        "ignored_citations": len(ans.invalid_citations) + len(ans.unsupported_citations),
        "evidence": [{"source": h["source"], "page": h["page"], "text": h["text"],
                      "score": round(h.get("rerank_score", 0.0), 2)} for h in ans.sources],
        "model": ans.model,
    }


@app.get("/api/page")
def page(source: str, page: int):
    path = UPLOADS / Path(source).name
    if not path.exists():
        raise HTTPException(404, "The original PDF is not on this server.")
    try:
        png = render_page(path, page, zoom=1.4)
    except ValueError as e:
        raise HTTPException(404, str(e)) from e
    return Response(png, media_type="image/png", headers={"Cache-Control": "public, max-age=86400"})


# The static front end. Mounted last so /api/* keeps priority. On Vercel/Netlify this is served by their CDN instead.
from fastapi.staticfiles import StaticFiles  # noqa: E402

app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")
