import io

import pytest
from fastapi.testclient import TestClient

from ragdocs.answer import Answer


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_CHROMA_DIR", str(tmp_path / "chroma"))
    import importlib

    import ragdocs.config as config
    importlib.reload(config)
    import api.main as main
    importlib.reload(main)
    monkeypatch.setattr(main, "UPLOADS", tmp_path / "uploads")
    return main, TestClient(main.app)


def test_health_and_static_front_end(client):
    _, c = client
    assert c.get("/api/health").json() == {"ok": True}
    page = c.get("/")
    assert page.status_code == 200 and "PageCite" in page.text


def test_upload_rejects_non_pdf_and_oversize(client):
    main, c = client
    r = c.post("/api/upload", files=[("files", ("a.txt", io.BytesIO(b"hi"), "text/plain"))])
    assert r.status_code == 400
    r = c.post("/api/upload", files=[("files", ("a.pdf", io.BytesIO(b"not a pdf"), "application/pdf"))])
    assert r.status_code == 400
    main.MAX_UPLOAD_MB = 0
    r = c.post("/api/upload", files=[("files", ("a.pdf", io.BytesIO(b"%PDF-1.4"), "application/pdf"))])
    assert r.status_code == 413


def test_ask_shape_quota_and_page(client, monkeypatch):
    main, c = client
    monkeypatch.setattr(main, "_sources", lambda: ["s.pdf"])
    seen = {}

    def fake(q, cfg=None, history=None, **k):
        seen["history"] = history
        return Answer(q, "27 days [s.pdf, p. 3].", False, citations=[("s.pdf", 3)],
                      sources=[{"source": "s.pdf", "page": 3, "text": "t", "rerank_score": 1.234}])

    monkeypatch.setattr(main, "answer_question", fake)
    main.MAX_PER_IP = 2
    body = {"question": "How many days?", "history": [{"role": "user", "content": "hi"}]}
    r = c.post("/api/ask", json=body).json()
    assert r["citations"] == [{"source": "s.pdf", "page": 3}] and r["evidence"][0]["score"] == 1.23
    assert seen["history"] == [{"role": "user", "content": "hi"}]
    assert c.post("/api/ask", json=body).status_code == 200
    assert c.post("/api/ask", json=body).status_code == 429
    assert c.post("/api/ask", json={"question": "x"}).status_code == 422  # too short
    assert c.get("/api/page?source=missing.pdf&page=1").status_code == 404
