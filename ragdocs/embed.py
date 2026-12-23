"""Embedding model wrapper (fastembed: ONNX Runtime, runs locally, no API key, no PyTorch).

fastembed keeps the install small (tens of MB instead of PyTorch's gigabytes) and memory low, which is
what makes the app fit on a free host. The model is the same BGE model as before, exported to ONNX.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

# BGE models expect this prefix on queries (not on passages) for best retrieval.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def _unit(vectors) -> list[list[float]]:
    arr = np.asarray(list(vectors), dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return (arr / np.where(norms == 0, 1, norms)).tolist()


class Embedder:
    def __init__(self, model_name: str):
        from fastembed import TextEmbedding  # heavy import, keep lazy
        self.model_name = model_name
        self.model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return _unit(self.model.embed(texts, batch_size=32))

    def embed_query(self, text: str) -> list[float]:
        prefix = BGE_QUERY_PREFIX if "bge" in self.model_name.lower() else ""
        return _unit(self.model.embed([prefix + text]))[0]


@lru_cache(maxsize=2)
def get_embedder(model_name: str) -> Embedder:
    return Embedder(model_name)
