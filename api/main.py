"""JSON API for the PageCite web front end (`web/`).

    uvicorn api.main:app --port 8000

Reuses the same retrieval, prompt and citation checks as the Streamlit app. The sample handbook is shared and
public. A visitor's own PDFs are private to their browser session (header X-Session) and are deleted after
PAGECITE_SESSION_TTL_HOURS of inactivity. Uploads are optional (PAGECITE_ALLOW_UPLOADS=0 turns them off).
"""
from __future__ import annotations

import os
import re
import shutil
import sys
import threading
import time
from collections import defaultdict
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, File, Header, HTTPException, Request, UploadFile  # noqa: E402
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
from ragdocs.store import NumpyStore  # noqa: E402
from ragdocs.viewer import render_page  # noqa: E402

UPLOADS = ROOT / "data" / "uploads"
SAMPLE = "northwind_handbook.pdf"
ALLOW_UPLOADS = os.getenv("PAGECITE_ALLOW_UPLOADS", "1") != "0"
MAX_UPLOAD_MB = int(os.getenv("PAGECITE_MAX_UPLOAD_MB", "10"))
MAX_DOCS_PER_SESSION = int(os.getenv("PAGECITE_MAX_DOCS", "3"))
SESSION_TTL_H = float(os.getenv("PAGECITE_SESSION_TTL_HOURS", "2"))
MAX_PER_IP = int(os.getenv("RAG_MAX_QUESTIONS", "15"))  # per IP per day; 0 = unlimited
HISTORY_TURNS = 4
SID_RE = re.compile(r"^[A-Za-z0-9-]{16,64}$")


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


def _sweeper() -> None:
    while True:
        time.sleep(600)
        _sweep()


@asynccontextmanager
async def lifespan(_app):
    _purge_shared()
    threading.Thread(target=_warm_up, daemon=True).start()
    threading.Thread(target=_sweeper, daemon=True).start()
    yield


app = FastAPI(title="PageCite API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.getenv("PAGECITE_CORS_ORIGINS", "*").split(",")],
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)
_lock = threading.Lock()  # one ingest at a time; a small host does not like parallel embedding
_asked: dict[str, tuple[float, int]] = defaultdict(lambda: (0.0, 0))


def _shared_store() -> NumpyStore:
    return NumpyStore(settings.chroma_dir, settings.collection)


def _session_store(sid: str) -> NumpyStore:
    return NumpyStore(Path(settings.chroma_dir) / "sessions" / sid, "docs")


def _session_dir(sid: str) -> Path:
    return UPLOADS / "sessions" / sid


def _sid(value: str | None) -> str:
    if not value or not SID_RE.match(value):
        raise HTTPException(400, "Missing or invalid session id.")
    return value


def _touch(sid: str) -> None:
    for d in (_session_dir(sid), Path(settings.chroma_dir) / "sessions" / sid):
        if d.exists():
            os.utime(d)


def _mine(sid: str) -> list[str]:
    return _session_store(sid).sources()


def _ensure_sample() -> None:
    with _lock:
        store = _shared_store()
        if SAMPLE not in store.sources():
            ingest_pdfs([build_sample_pdf(UPLOADS / SAMPLE)], store=store)


def _purge_shared() -> None:
    """Older versions let visitors add files to the shared store. Drop anything that is not the sample."""
    try:
        store = _shared_store()
        for src in store.sources():
            if src != SAMPLE:
                store.delete_source(src)
        if UPLOADS.exists():
            for f in UPLOADS.iterdir():
                if f.is_file() and f.name != SAMPLE:
                    f.unlink()
    except Exception as e:
        print(f"purge skipped: {type(e).__name__}: {e}", flush=True)


def _sweep() -> None:
    """Delete the documents of sessions idle for longer than the TTL."""
    cutoff = time.time() - SESSION_TTL_H * 3600
    for root in (UPLOADS / "sessions", Path(settings.chroma_dir) / "sessions"):
        if root.exists():
            for d in root.iterdir():
                if d.is_dir() and d.stat().st_mtime < cutoff:
                    shutil.rmtree(d, ignore_errors=True)


class _Merged:
    """Search several stores as one (the shared sample and a visitor's own PDFs)."""

    def __init__(self, stores):
        self.stores = stores

    def count(self) -> int:
        return sum(s.count() for s in self.stores)

    def search(self, query_embedding, k: int = 5):
        hits = [h for s in self.stores for h in s.search(query_embedding, k=k)]
        return sorted(hits, key=lambda h: h["score"], reverse=True)[:k]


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
    use_sample: bool = True
    model: str | None = None


@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/status")
def status(x_session: str | None = Header(default=None)):
    try:
        provider = pick_provider(settings)
        error = None
    except RuntimeError as e:
        provider, error = None, str(e)
    sid = x_session if x_session and SID_RE.match(x_session) else None
    return {"sample": SAMPLE, "mine": _mine(sid) if sid else [], "provider": provider, "error": error,
            "uploads": ALLOW_UPLOADS, "max_upload_mb": MAX_UPLOAD_MB, "max_docs": MAX_DOCS_PER_SESSION,
            "ttl_hours": SESSION_TTL_H, "limit": MAX_PER_IP}


@app.post("/api/upload")
async def upload(files: list[UploadFile] = File(...), x_session: str | None = Header(default=None)):
    sid = _sid(x_session)
    if not ALLOW_UPLOADS:
        raise HTTPException(403, "Uploads are turned off on this demo. Use the sample handbook.")
    if len(_mine(sid)) + len(files) > MAX_DOCS_PER_SESSION:
        raise HTTPException(400, f"You can add up to {MAX_DOCS_PER_SESSION} PDFs. Remove yours first to add others.")
    folder = _session_dir(sid)
    folder.mkdir(parents=True, exist_ok=True)
    saved = []
    for f in files:
        name = Path(f.filename or "upload.pdf").name
        if not name.lower().endswith(".pdf"):
            raise HTTPException(400, f"{name} is not a PDF.")
        data = await f.read()
        if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
            raise HTTPException(413, f"{name} is over {MAX_UPLOAD_MB} MB.")
        if not data.startswith(b"%PDF"):
            raise HTTPException(400, f"{name} does not look like a PDF.")
        if name == SAMPLE:
            name = "my-" + name  # never collide with the shared sample
        p = folder / name
        p.write_bytes(data)
        saved.append(p)
    with _lock:
        counts = ingest_pdfs(saved, store=_session_store(sid))
    return {"indexed": counts, "mine": _mine(sid)}


@app.delete("/api/mine")
def delete_mine(x_session: str | None = Header(default=None)):
    sid = _sid(x_session)
    shutil.rmtree(_session_dir(sid), ignore_errors=True)
    shutil.rmtree(Path(settings.chroma_dir) / "sessions" / sid, ignore_errors=True)
    return {"mine": []}


@app.post("/api/ask")
def ask(body: AskBody, request: Request, x_session: str | None = Header(default=None)):
    sid = _sid(x_session)
    mine = _mine(sid)
    if not mine and not body.use_sample:
        raise HTTPException(400, "Add a PDF or use the sample handbook first.")
    ip = (request.headers.get("x-forwarded-for") or (request.client.host if request.client else "?")).split(",")[0].strip()
    if _quota(ip) <= 0:
        raise HTTPException(429, f"Demo limit reached ({MAX_PER_IP} questions per day). Try again tomorrow.")
    stores = []
    if body.use_sample or not mine:
        _ensure_sample()
        stores.append(_shared_store())
    if mine:
        stores.append(_session_store(sid))
    _touch(sid)
    cfg = settings
    if body.model and pick_provider(settings) == "gemini":
        cfg = replace(settings, gemini_model=body.model)
    history = [t.model_dump() for t in body.history[-HISTORY_TURNS:]]
    try:
        ans = answer_question(body.question, cfg=cfg, history=history, store=_Merged(stores))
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
def page(source: str, page: int, sid: str | None = None):
    name = Path(source).name
    path = None
    if sid and SID_RE.match(sid) and (_session_dir(sid) / name).exists():
        path = _session_dir(sid) / name  # a visitor's own file wins over the sample's name
    elif name == SAMPLE and (UPLOADS / SAMPLE).exists():
        path = UPLOADS / SAMPLE
    if path is None:
        raise HTTPException(404, "That PDF is not available.")
    try:
        png = render_page(path, page, zoom=1.4)
    except ValueError as e:
        raise HTTPException(404, str(e)) from e
    return Response(png, media_type="image/png", headers={"Cache-Control": "private, max-age=3600"})


# The static front end. Mounted last so /api/* keeps priority. On Vercel/Netlify this is served by their CDN instead.
from fastapi.staticfiles import StaticFiles  # noqa: E402

app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")
