"""PDF -> page-tagged chunks.

Chunks never cross a page boundary, so every chunk has exactly one page number
and citations like [file.pdf, p. 4] are always correct.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, asdict
from pathlib import Path

import pymupdf


@dataclass
class Chunk:
    id: str
    text: str
    source: str   # file name, e.g. "handbook.pdf"
    page: int     # 1-based page number, as a human reads it
    chunk_index: int  # position of this chunk within its page

    def metadata(self) -> dict:
        d = asdict(self)
        d.pop("id")
        d.pop("text")
        return d


def _clean(text: str) -> str:
    text = text.replace("\u00ad", "")              # soft hyphens
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)   # re-join words hyphenated across lines
    return re.sub(r"\s+", " ", text).strip()


def extract_pages(pdf_path: str | Path) -> list[tuple[int, str]]:
    """Return [(page_number, text), ...] with 1-based page numbers. Empty pages are skipped."""
    pages = []
    with pymupdf.open(pdf_path) as doc:
        for i, page in enumerate(doc, start=1):
            text = _clean(page.get_text("text"))
            if text:
                pages.append((i, text))
    return pages


def split_words(text: str, size: int, overlap: int) -> list[str]:
    """Split text into windows of `size` words, each overlapping the previous by `overlap`."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    words = text.split()
    if len(words) <= size:
        return [" ".join(words)] if words else []
    step = size - overlap
    out = []
    for start in range(0, len(words), step):
        out.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return out


def _chunk_id(source: str, page: int, idx: int, text: str) -> str:
    # Deterministic: re-ingesting the same file overwrites instead of duplicating.
    h = hashlib.sha1(f"{source}|{page}|{idx}|{text}".encode()).hexdigest()[:16]
    return f"{source}:p{page}:c{idx}:{h}"


def chunk_pdf(pdf_path: str | Path, size: int, overlap: int) -> list[Chunk]:
    source = Path(pdf_path).name
    chunks = []
    for page, text in extract_pages(pdf_path):
        for idx, piece in enumerate(split_words(text, size, overlap)):
            chunks.append(Chunk(_chunk_id(source, page, idx, piece), piece, source, page, idx))
    return chunks
