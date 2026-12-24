"""Chat with your documents: upload PDFs, ask questions, get answers with clickable page citations.

    streamlit run app.py
"""
import os
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from ragdocs.env import load_env  # noqa: E402

load_env()

from ragdocs.answer import REFUSAL, answer_question  # noqa: E402
from ragdocs.config import settings  # noqa: E402
from ragdocs.diagnostics import diagnostics  # noqa: E402
from ragdocs.llm import pick_provider  # noqa: E402
from ragdocs.pipeline import ingest_pdfs  # noqa: E402
from ragdocs.sample import build_sample_pdf  # noqa: E402
from ragdocs.store import VectorStore  # noqa: E402
from ragdocs.viewer import render_page  # noqa: E402

UPLOADS = ROOT / "data" / "uploads"
CLAUDE_MODELS = {"Haiku 5.5 (cheapest)": "claude-haiku-5-5", "Sonnet 5.5 (stronger)": "claude-sonnet-5-5"}
GEMINI_MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]  # free-tier Flash models; names change over time
MAX_QUESTIONS = int(os.getenv("RAG_MAX_QUESTIONS", "0"))  # per browser session; 0 = unlimited (set on a public demo)
HISTORY_TURNS = 4  # earlier messages sent to the model; keeps token cost flat in long chats

st.set_page_config(page_title="PageCite: chat with your PDFs", page_icon="📄", layout="wide")

SAMPLE_QUESTIONS = [
    "How many days of paid annual leave do full-time employees get?",
    "Within how many days must an expense claim be submitted?",
    "What is the minimum length of a password?",
    "Does the company pay for a pet insurance plan?",  # not in the handbook: shows the refusal
]
FEATURES = [
    ("📌", "Every claim cited", "Answers end with [file, p. N] you can click to see the page."),
    ("🛡️", "Says when it doesn't know", "Citations are checked against the retrieved pages. No source, no answer."),
    ("🔎", "Two-stage search", "Vector search finds candidates, a cross-encoder reranks them."),
]

st.markdown(
    """
<style>
.block-container {max-width: 58rem; padding-top: 2.5rem;}
.pc-tag {font-size: 1.15rem; color: #5b6472; margin: -0.6rem 0 1.4rem;}
.pc-card {border: 1px solid rgba(128,128,128,.25); border-radius: 12px; padding: .9rem 1rem; min-height: 8.6rem;}
.pc-card b {display:block; margin: .2rem 0 .2rem;}
.pc-card span {font-size: .9rem; color: #6b7280;}
.pc-foot {text-align:center; font-size:.8rem; color:#8a919c; margin-top:2.5rem;}
</style>
""",
    unsafe_allow_html=True,
)


def indexed_sources() -> list[str]:
    try:
        return VectorStore(settings.chroma_dir, settings.collection).sources()
    except Exception as e:  # a broken index must not take the whole page down
        st.error(f"Could not open the document index: {type(e).__name__}: {e}")
        return []


def ingest(paths: list[Path]) -> None:
    with st.spinner("Reading, chunking and embedding (the first run downloads the models)..."):
        counts = ingest_pdfs(paths)
    st.success("Indexed: " + ", ".join(f"{n} ({c} chunks)" for n, c in counts.items()))


def load_sample() -> None:
    ingest([build_sample_pdf(UPLOADS / "northwind_handbook.pdf")])


def ask(q: str) -> None:
    st.session_state["pending"] = q


def show_citations(citations, key: str) -> None:
    """One popover per cited page; clicking shows the rendered page."""
    if not citations:
        return
    cols = st.columns(min(len(citations), 4))
    for i, (src, page) in enumerate(citations):
        with cols[i % len(cols)].popover(f"📄 {src} p. {page}", use_container_width=True):
            path = UPLOADS / src
            if path.exists():
                st.image(render_page(path, page), caption=f"{src}, page {page}", use_container_width=True)
            else:
                st.info("The original PDF is not on this machine, so the page can't be shown.")


with st.sidebar:
    st.header("Documents")
    files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
    if st.button("Add to index", disabled=not files, use_container_width=True):
        UPLOADS.mkdir(parents=True, exist_ok=True)
        saved = []
        for f in files:
            p = UPLOADS / Path(f.name).name  # drop any directory part of the client's file name
            p.write_bytes(f.getbuffer())
            saved.append(p)
        ingest(saved)
    if st.button("Load sample handbook", use_container_width=True):
        load_sample()
    srcs = indexed_sources()
    st.caption("Indexed: " + (", ".join(srcs) if srcs else "nothing yet"))
    st.divider()
    try:
        provider = pick_provider(settings)
    except RuntimeError as e:
        provider = None
        st.error(str(e))
    cfg = settings
    if provider == "gemini":
        options = list(dict.fromkeys([settings.gemini_model, *GEMINI_MODELS]))
        cfg = replace(settings, gemini_model=st.selectbox("Answer model (Gemini, free tier)", options))
        st.caption("Free-tier prompts may be used by Google to improve its products: don't upload private documents.")
    elif provider == "anthropic":
        label = st.selectbox("Answer model (Claude)", list(CLAUDE_MODELS))
        cfg = replace(settings, answer_model=CLAUDE_MODELS[label])
        st.caption("Switch to Sonnet only if Haiku's answers are weak.")
    with st.expander("Under the hood"):
        st.json(diagnostics())
    if st.button("Clear chat", use_container_width=True):
        st.session_state.pop("messages", None)
        st.rerun()

st.title("PageCite")
st.markdown('<div class="pc-tag">Chat with your PDFs. Every answer cites the page it came from.</div>', unsafe_allow_html=True)

messages = st.session_state.setdefault("messages", [])
if not messages:
    for col, (icon, head, body) in zip(st.columns(len(FEATURES)), FEATURES):
        col.markdown(f'<div class="pc-card">{icon}<b>{head}</b><span>{body}</span></div>', unsafe_allow_html=True)
    st.write("")
    if not srcs:
        st.subheader("Try it in one click")
        st.caption("Loads a made-up 10-page employee handbook. Or upload your own PDFs in the sidebar.")
        if st.button("📄 Load the sample handbook", type="primary"):
            load_sample()
            st.rerun()
    else:
        st.subheader("Try a question")
        for q in SAMPLE_QUESTIONS:
            st.button(q, on_click=ask, args=(q,), use_container_width=True)
        st.caption("The last one isn't in the handbook: watch it refuse instead of guessing.")
for i, m in enumerate(messages):
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        show_citations(m.get("citations"), key=f"h{i}")

asked = sum(m["role"] == "user" for m in messages)
limit_hit = bool(MAX_QUESTIONS) and asked >= MAX_QUESTIONS
if limit_hit:
    st.info(f"Demo limit reached ({MAX_QUESTIONS} questions per session). Clear the chat to start again.")
typed = st.chat_input("Ask about your documents", disabled=not srcs or limit_hit or provider is None)
if question := (typed or st.session_state.pop("pending", None)):
    messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            history = [{"role": m["role"], "content": m["content"]} for m in messages[:-1][-HISTORY_TURNS:]]
            with st.spinner("Searching and reading..."):
                ans = answer_question(question, cfg=cfg, history=history)
            st.markdown(ans.text)
            show_citations(ans.citations, key="new")
            dropped = len(ans.invalid_citations) + len(ans.unsupported_citations)
            if dropped:
                st.caption(f"Ignored {dropped} citation(s) that pointed to pages not retrieved or that don't contain the claim.")
            with st.expander(f"Evidence: {len(ans.sources)} passages the answer was based on"):
                for h in ans.sources:
                    st.markdown(f"**{h['source']}, p. {h['page']}** · rerank {h.get('rerank_score', 0):.2f}")
                    st.caption(h["text"])
            messages.append({"role": "assistant", "content": ans.text, "citations": ans.citations})
        except RuntimeError as e:  # e.g. missing API key: show it, don't crash the page
            st.error(str(e))
            messages.pop()
if not srcs and messages:
    st.info("Upload a PDF in the sidebar, or click **Load sample handbook**, to start.")
st.markdown(
    '<div class="pc-foot">Built with PyMuPDF, fastembed, Chroma and Streamlit · '
    '<a href="https://github.com/shace-tariq/PageCite">source on GitHub</a></div>',
    unsafe_allow_html=True,
)
