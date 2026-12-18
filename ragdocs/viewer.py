"""Render one PDF page to PNG bytes, for 'click a citation to see the page'."""
from __future__ import annotations

from pathlib import Path

import pymupdf


def render_page(pdf_path: str | Path, page: int, zoom: float = 1.5) -> bytes:
    """`page` is 1-based, matching the citations."""
    with pymupdf.open(pdf_path) as doc:
        if not 1 <= page <= len(doc):
            raise ValueError(f"page {page} out of range 1..{len(doc)}")
        return doc[page - 1].get_pixmap(matrix=pymupdf.Matrix(zoom, zoom)).tobytes("png")
