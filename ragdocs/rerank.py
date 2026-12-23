"""Cross-encoder reranker (fastembed / ONNX Runtime, no PyTorch).

A bi-encoder (the embedder) scores query and chunk separately, which is fast but
loose. A cross-encoder reads query and chunk together, which is far more precise
but too slow to run over the whole store, so we run it only on the top candidates.
Scores are raw model outputs: only their order matters, not their scale.
"""
from __future__ import annotations

from functools import lru_cache


class Reranker:
    def __init__(self, model_name: str):
        from fastembed.rerank.cross_encoder import TextCrossEncoder  # heavy import, keep lazy
        self.model_name = model_name
        self.model = TextCrossEncoder(model_name=model_name)

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        return [float(s) for s in self.model.rerank(query, texts)]


@lru_cache(maxsize=2)
def get_reranker(model_name: str) -> Reranker:
    return Reranker(model_name)
