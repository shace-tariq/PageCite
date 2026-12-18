"""Two-stage retrieval: dense top-N from Chroma, then cross-encoder rerank to top-k."""
from __future__ import annotations

from .config import Settings, settings as default_settings
from .embed import get_embedder
from .rerank import get_reranker
from .store import VectorStore


def retrieve(query: str, k: int | None = None, *, rerank: bool = True,
             cfg: Settings = default_settings, embedder=None, reranker=None,
             store: VectorStore | None = None) -> list[dict]:
    """Return the k best chunks for `query`, best first.

    Each hit has text, source, page, chunk_index, `score` (embedding cosine) and,
    when reranked, `rerank_score`.
    """
    k = k or cfg.top_k
    embedder = embedder or get_embedder(cfg.embed_model)
    store = store or VectorStore(cfg.chroma_dir, cfg.collection)
    n = max(cfg.candidates, k) if rerank else k
    hits = store.search(embedder.embed_query(query), k=min(n, max(store.count(), 1)))
    if not rerank or not hits:
        return hits[:k]
    reranker = reranker or get_reranker(cfg.rerank_model)
    for h, s in zip(hits, reranker.score(query, [h["text"] for h in hits])):
        h["rerank_score"] = s
    hits.sort(key=lambda h: h["rerank_score"], reverse=True)
    return hits[:k]
