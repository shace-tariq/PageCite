import hashlib
from pathlib import Path

import pymupdf
import pytest

from ragdocs.config import Settings
from ragdocs.ingest import chunk_pdf, extract_pages, split_words
from ragdocs.pipeline import ingest_pdfs, search


class FakeEmbedder:
    """Bag-of-words hash embedder so tests run offline without downloading a model."""
    dim = 64

    def _vec(self, text):
        v = [0.0] * self.dim
        for w in text.lower().split():
            v[int(hashlib.md5(w.strip(".,").encode()).hexdigest(), 16) % self.dim] += 1
        n = sum(x * x for x in v) ** 0.5 or 1
        return [x / n for x in v]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


def make_pdf(path: Path, pages: list[str]) -> Path:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 550, 800), text, fontsize=9)
    doc.save(path)
    return path


def test_split_words_overlap():
    words = [f"w{i}" for i in range(25)]
    out = split_words(" ".join(words), size=10, overlap=3)
    assert out[0].split()[-3:] == out[1].split()[:3]
    assert out[-1].split()[-1] == "w24"
    assert split_words("", 10, 3) == []
    with pytest.raises(ValueError):
        split_words("a b", 3, 3)


def test_page_numbers_are_kept(tmp_path):
    pdf = make_pdf(tmp_path / "doc.pdf", ["alpha " * 50, "", "gamma " * 50])
    pages = extract_pages(pdf)
    assert [p for p, _ in pages] == [1, 3]  # blank page 2 skipped, numbering not shifted
    chunks = chunk_pdf(pdf, size=20, overlap=5)
    assert {c.page for c in chunks} == {1, 3}
    assert all(c.source == "doc.pdf" for c in chunks)
    assert all("gamma" in c.text for c in chunks if c.page == 3)


def test_ingest_and_search_end_to_end(tmp_path):
    cfg = Settings(chroma_dir=tmp_path / "chroma", chunk_words=30, chunk_overlap=5)
    pdf = make_pdf(tmp_path / "manual.pdf", [
        "Installation guide. Plug the router into power and wait for the green light.",
        "Refund policy. Customers may return the product within thirty days for a full refund.",
    ])
    emb = FakeEmbedder()
    assert ingest_pdfs([pdf], cfg, emb) == {"manual.pdf": 2}
    # Re-ingesting must not duplicate chunks.
    ingest_pdfs([pdf], cfg, emb)
    hits = search("refund policy return product", k=1, cfg=cfg, embedder=emb)
    assert hits[0]["source"] == "manual.pdf" and hits[0]["page"] == 2
