"""Glue: ingest PDFs into the store, and run a plain top-k search.

For the full two-stage search (embedding + reranker) use `ragdocs.retrieve.retrieve`.
"""
from __future__ import annotations

from pathlib import Path

from .config import Settings, settings as default_settings
from .embed import get_embedder
from .ingest import chunk_pdf
from .store import VectorStore


def ingest_pdfs(paths: list[Path], cfg: Settings = default_settings, embedder=None, store=None) -> dict[str, int]:
    embedder = embedder or get_embedder(cfg.embed_model)
    store = store or VectorStore(cfg.chroma_dir, cfg.collection)
    counts = {}
    for path in paths:
        chunks = chunk_pdf(path, cfg.chunk_words, cfg.chunk_overlap)
        store.delete_source(path.name)
        if chunks:
            store.add(chunks, embedder.embed_documents([c.text for c in chunks]))
        counts[path.name] = len(chunks)
    return counts


def search(query: str, k: int = 5, cfg: Settings = default_settings, embedder=None) -> list[dict]:
    embedder = embedder or get_embedder(cfg.embed_model)
    store = VectorStore(cfg.chroma_dir, cfg.collection)
    return store.search(embedder.embed_query(query), k=k)
