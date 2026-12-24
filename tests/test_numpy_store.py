from ragdocs.ingest import Chunk
from ragdocs.store import NumpyStore


def _chunks():
    return [Chunk("a1", "alpha beta", "a.pdf", 1, 0), Chunk("a2", "gamma delta", "a.pdf", 2, 0), Chunk("b1", "zeta", "b.pdf", 1, 0)]


def test_search_ranks_by_cosine_and_returns_chroma_shaped_hits(tmp_path):
    s = NumpyStore(tmp_path)
    s.add(_chunks(), [[1, 0], [0, 1], [0.6, 0.8]])
    hits = s.search([0, 1], k=2)
    assert [(h["source"], h["page"]) for h in hits] == [("a.pdf", 2), ("b.pdf", 1)]
    assert set(hits[0]) >= {"id", "text", "score", "source", "page", "chunk_index"}
    assert hits[0]["score"] > hits[1]["score"]


def test_persists_deletes_and_replaces(tmp_path):
    s = NumpyStore(tmp_path)
    s.add(_chunks(), [[1, 0], [0, 1], [1, 0]])
    s2 = NumpyStore(tmp_path)  # reopened from disk
    assert s2.sources() == ["a.pdf", "b.pdf"] and s2.count() == 3
    s2.delete_source("a.pdf")
    assert NumpyStore(tmp_path).sources() == ["b.pdf"]
    s2.add([Chunk("b1", "new zeta", "b.pdf", 1, 0)], [[0, 1]])  # same id: replaced, not duplicated
    assert NumpyStore(tmp_path).count() == 1
    assert NumpyStore(tmp_path / "empty").search([1, 0]) == []
