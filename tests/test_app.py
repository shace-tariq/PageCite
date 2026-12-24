from pathlib import Path

import pymupdf

from ragdocs.sample import PAGES, build_sample_pdf
from ragdocs.viewer import render_page


def test_sample_pdf_has_ten_pages(tmp_path):
    pdf = build_sample_pdf(tmp_path / "s.pdf")
    with pymupdf.open(pdf) as d:
        assert len(d) == len(PAGES) == 10


def test_render_page_is_png_and_bounds_checked(tmp_path):
    pdf = build_sample_pdf(tmp_path / "s.pdf")
    assert render_page(pdf, 3)[:8] == b"\x89PNG\r\n\x1a\n"
    for bad in (0, 11):
        try:
            render_page(pdf, bad)
        except ValueError:
            continue
        raise AssertionError("expected ValueError")


def test_app_renders_without_error(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("RAG_CHROMA_DIR", str(tmp_path / "chroma"))
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30).run()
    assert not at.exception
    assert at.title[0].value == "PageCite"
    assert any("one click" in s.value for s in at.subheader)
    assert any("sample handbook" in b.label for b in at.button)
