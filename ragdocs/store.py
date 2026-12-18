"""Chroma vector store: persistent on disk, cosine distance."""
from __future__ import annotations

from pathlib import Path

import chromadb

from .ingest import Chunk


class VectorStore:
    def __init__(self, path: str | Path, collection: str = "docs"):
        self.client = chromadb.PersistentClient(path=str(path))
        self.col = self.client.get_or_create_collection(collection, metadata={"hnsw:space": "cosine"})

    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        self.col.upsert(
            ids=[c.id for c in chunks],
            documents=[c.text for c in chunks],
            metadatas=[c.metadata() for c in chunks],
            embeddings=embeddings,
        )

    def delete_source(self, source: str) -> None:
        """Drop all chunks of one file, so a re-ingest of an edited PDF leaves no stale pages."""
        self.col.delete(where={"source": source})

    def search(self, query_embedding: list[float], k: int = 5) -> list[dict]:
        res = self.col.query(query_embeddings=[query_embedding], n_results=k)
        return [
            {"id": i, "text": d, "score": 1 - dist, **m}
            for i, d, m, dist in zip(res["ids"][0], res["documents"][0],
                                     res["metadatas"][0], res["distances"][0])
        ]

    def sources(self) -> list[str]:
        metas = self.col.get(include=["metadatas"])["metadatas"]
        return sorted({m["source"] for m in metas})

    def count(self) -> int:
        return self.col.count()
