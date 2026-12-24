import io
import os
import time

import pytest
from fastapi.testclient import TestClient

from ragdocs.answer import Answer
from ragdocs.ingest import Chunk
from ragdocs.sample import build_sample_pdf

A = "a" * 20
B = "b" * 20


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_CHROMA_DIR", str(tmp_path / "chroma"))
    import importlib

    import ragdocs.config as config
    importlib.reload(config)
    import api.main as main
    importlib.reload(main)
    monkeypatch.setattr(main, "UPLOADS", tmp_path / "uploads")

    def fake_ingest(paths, cfg=None, embedder=None, store=None):  # no embedding model in unit tests
        for p in paths:
            store.delete_source(p.name)
            store.add([Chunk(f"{p.name}-1", f"text of {p.name}", p.name, 1, 0)], [[1.0, 0.0]])
        return {p.name: 1 for p in paths}

    monkeypatch.setattr(main, "ingest_pdfs", fake_ingest)
    monkeypatch.setattr(main, "build_sample_pdf", lambda p: build_sample_pdf(p))
    return main, TestClient(main.app), tmp_path


def pdf(tmp_path, name="mine.pdf"):
    return ("files", (name, io.BytesIO(build_sample_pdf(tmp_path / "x.pdf").read_bytes()), "application/pdf"))


def test_health_and_static_front_end(client):
    _, c, _ = client
    assert c.get("/api/health").json() == {"ok": True}
    page = c.get("/")
    assert page.status_code == 200 and "PageCite" in page.text


def test_session_id_is_required_and_validated(client):
    _, c, tmp = client
    assert c.post("/api/upload", files=[pdf(tmp)]).status_code == 400
    assert c.post("/api/upload", files=[pdf(tmp)], headers={"X-Session": "../../etc"}).status_code == 400
    assert c.get("/api/status").json()["mine"] == []


def test_upload_validation(client):
    main, c, tmp = client
    h = {"X-Session": A}
    r = c.post("/api/upload", files=[("files", ("a.txt", io.BytesIO(b"hi"), "text/plain"))], headers=h)
    assert r.status_code == 400
    r = c.post("/api/upload", files=[("files", ("a.pdf", io.BytesIO(b"not a pdf"), "application/pdf"))], headers=h)
    assert r.status_code == 400
    main.MAX_UPLOAD_MB = 0
    r = c.post("/api/upload", files=[("files", ("a.pdf", io.BytesIO(b"%PDF-1.4"), "application/pdf"))], headers=h)
    assert r.status_code == 413


def test_uploads_are_private_per_session(client):
    main, c, tmp = client
    ha, hb = {"X-Session": A}, {"X-Session": B}
    assert c.post("/api/upload", files=[pdf(tmp, "secret.pdf")], headers=ha).json()["mine"] == ["secret.pdf"]
    assert c.get("/api/status", headers=ha).json()["mine"] == ["secret.pdf"]
    assert c.get("/api/status", headers=hb).json()["mine"] == []  # B never sees A's file
    assert c.get(f"/api/page?source=secret.pdf&page=1&sid={A}").status_code == 200
    assert c.get(f"/api/page?source=secret.pdf&page=1&sid={B}").status_code == 404
    assert c.get("/api/page?source=secret.pdf&page=1").status_code == 404
    assert main._shared_store().sources() == []  # nothing leaked into the shared store


def test_same_file_name_in_two_sessions_does_not_collide_and_sample_name_is_reserved(client):
    main, c, tmp = client
    c.post("/api/upload", files=[pdf(tmp, "notes.pdf")], headers={"X-Session": A})
    c.post("/api/upload", files=[pdf(tmp, "notes.pdf")], headers={"X-Session": B})
    assert (main._session_dir(A) / "notes.pdf").exists() and (main._session_dir(B) / "notes.pdf").exists()
    r = c.post("/api/upload", files=[pdf(tmp, main.SAMPLE)], headers={"X-Session": A}).json()
    assert "my-" + main.SAMPLE in r["mine"]


def test_limit_on_documents_and_delete_mine(client):
    main, c, tmp = client
    h = {"X-Session": A}
    main.MAX_DOCS_PER_SESSION = 1
    assert c.post("/api/upload", files=[pdf(tmp, "one.pdf")], headers=h).status_code == 200
    assert c.post("/api/upload", files=[pdf(tmp, "two.pdf")], headers=h).status_code == 400
    assert c.delete("/api/mine", headers=h).json() == {"mine": []}
    assert c.get("/api/status", headers=h).json()["mine"] == []
    assert not main._session_dir(A).exists()


def test_old_sessions_are_swept_and_fresh_ones_kept(client):
    main, c, tmp = client
    c.post("/api/upload", files=[pdf(tmp, "old.pdf")], headers={"X-Session": A})
    c.post("/api/upload", files=[pdf(tmp, "new.pdf")], headers={"X-Session": B})
    long_ago = time.time() - 3 * 3600
    for d in (main._session_dir(A), main.Path(main.settings.chroma_dir) / "sessions" / A):
        os.utime(d, (long_ago, long_ago))
    main._sweep()
    assert c.get("/api/status", headers={"X-Session": A}).json()["mine"] == []
    assert c.get("/api/status", headers={"X-Session": B}).json()["mine"] == ["new.pdf"]


def test_startup_purges_non_sample_files_from_the_shared_store(client):
    main, c, tmp = client
    from ragdocs.ingest import Chunk
    store = main._shared_store()
    store.add([Chunk("x-1", "leaked", "leaked.pdf", 1, 0)], [[1.0, 0.0]])
    (main.UPLOADS).mkdir(parents=True, exist_ok=True)
    (main.UPLOADS / "leaked.pdf").write_bytes(b"%PDF-1.4")
    main._purge_shared()
    assert main._shared_store().sources() == [] and not (main.UPLOADS / "leaked.pdf").exists()


def test_ask_searches_only_own_docs_plus_sample_if_asked(client, monkeypatch):
    main, c, tmp = client
    seen = {}

    def fake(q, cfg=None, history=None, store=None, **k):
        seen["sources"] = sorted({s for st in store.stores for s in st.sources()})
        return Answer(q, "27 days [s.pdf, p. 3].", False, citations=[("s.pdf", 3)],
                      sources=[{"source": "s.pdf", "page": 3, "text": "t", "rerank_score": 1.234}])

    monkeypatch.setattr(main, "answer_question", fake)
    monkeypatch.setattr(main, "_ensure_sample", lambda: main._shared_store().add(
        [Chunk("s-1", "s", main.SAMPLE, 1, 0)], [[1.0, 0.0]]))
    ha = {"X-Session": A}
    body = {"question": "How many days?", "history": [{"role": "user", "content": "hi"}], "use_sample": True}
    r = c.post("/api/ask", json=body, headers=ha).json()
    assert r["citations"] == [{"source": "s.pdf", "page": 3}] and r["evidence"][0]["score"] == 1.23
    assert seen["sources"] == [main.SAMPLE]
    c.post("/api/upload", files=[pdf(tmp, "mine.pdf")], headers=ha)
    c.post("/api/ask", json={**body, "use_sample": False}, headers=ha)
    assert seen["sources"] == ["mine.pdf"]  # the sample is left out when not asked for
    c.post("/api/ask", json=body, headers=ha)
    assert seen["sources"] == ["mine.pdf", main.SAMPLE]
    c.post("/api/ask", json=body, headers={"X-Session": B})
    assert seen["sources"] == [main.SAMPLE]  # B cannot reach A's file
    # no documents and no sample: refuse to run
    assert c.post("/api/ask", json={**body, "use_sample": False}, headers={"X-Session": B}).status_code == 400


def test_ask_quota_and_short_question(client, monkeypatch):
    main, c, _ = client
    monkeypatch.setattr(main, "_ensure_sample", lambda: None)
    monkeypatch.setattr(main, "answer_question", lambda q, **k: Answer(q, "ok", False))
    main.MAX_PER_IP = 1
    h = {"X-Session": A}
    assert c.post("/api/ask", json={"question": "How many days?"}, headers=h).status_code == 200
    assert c.post("/api/ask", json={"question": "How many days?"}, headers=h).status_code == 429
    assert c.post("/api/ask", json={"question": "x"}, headers=h).status_code == 422
