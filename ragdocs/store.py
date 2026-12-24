"""Vector stores: Chroma (default) or a tiny NumPy one (RAG_STORE=numpy) for hosts with little RAM.

Both are persistent on disk, rank by cosine similarity and have the same methods. Chroma costs about
80 MB of RAM just to import and open; the NumPy store is exact brute force, fine for a few thousand chunks.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from .ingest import Chunk


class ChromaStore:
    def __init__(self, path: str | Path, collection: str = "docs"):
        import chromadb  # heavy import, keep lazy so the NumPy store never loads it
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


class NumpyStore:
    def __init__(self, path: str | Path, collection: str = "docs"):
        self.dir = Path(path)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.meta_path = self.dir / f"{collection}.json"
        self.vec_path = self.dir / f"{collection}.npy"
        self.rows: list[dict] = []
        self.vecs = np.zeros((0, 0), dtype=np.float32)
        if self.meta_path.exists() and self.vec_path.exists():
            self.rows = json.loads(self.meta_path.read_text(encoding="utf-8"))
            self.vecs = np.load(self.vec_path)

    def _save(self) -> None:
        tmp = self.meta_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.rows), encoding="utf-8")
        np.save(self.vec_path, self.vecs)
        tmp.replace(self.meta_path)

    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        ids = {c.id for c in chunks}
        keep = [i for i, r in enumerate(self.rows) if r["id"] not in ids]
        self.rows = [self.rows[i] for i in keep]
        old = self.vecs[keep] if len(self.vecs) else np.zeros((0, len(embeddings[0])), dtype=np.float32)
        self.rows += [{"id": c.id, "text": c.text, **c.metadata()} for c in chunks]
        self.vecs = np.vstack([old, np.asarray(embeddings, dtype=np.float32)])
        self._save()

    def delete_source(self, source: str) -> None:
        keep = [i for i, r in enumerate(self.rows) if r["source"] != source]
        if len(keep) != len(self.rows):
            self.rows = [self.rows[i] for i in keep]
            self.vecs = self.vecs[keep]
            self._save()

    def search(self, query_embedding: list[float], k: int = 5) -> list[dict]:
        if not self.rows:
            return []
        sims = self.vecs @ np.asarray(query_embedding, dtype=np.float32)  # vectors are unit length
        top = np.argsort(-sims)[:k]
        return [{**self.rows[i], "score": float(sims[i])} for i in top]

    def sources(self) -> list[str]:
        return sorted({r["source"] for r in self.rows})

    def count(self) -> int:
        return len(self.rows)


VectorStore = NumpyStore if os.getenv("RAG_STORE", "chroma").lower() == "numpy" else ChromaStore
