"""Settings, read from environment variables with sensible defaults."""
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    embed_model: str = os.getenv("RAG_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
    chroma_dir: Path = Path(os.getenv("RAG_CHROMA_DIR", "data/chroma"))
    collection: str = os.getenv("RAG_COLLECTION", "docs")
    # Chunk size and overlap are in words, not tokens: simple and model-agnostic.
    # ~200 words is about 260 tokens, well under bge-small's 512-token limit.
    chunk_words: int = int(os.getenv("RAG_CHUNK_WORDS", "200"))
    chunk_overlap: int = int(os.getenv("RAG_CHUNK_OVERLAP", "40"))
    # Retrieval: pull `candidates` chunks by embedding, rerank them with a
    # cross-encoder, keep the best `top_k`.
    rerank_model: str = os.getenv("RAG_RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
    candidates: int = int(os.getenv("RAG_CANDIDATES", "12"))
    top_k: int = int(os.getenv("RAG_TOP_K", "5"))
    # Which model writes answers: "auto" uses Anthropic if ANTHROPIC_API_KEY is set, else Gemini if
    # GEMINI_API_KEY is set. See ragdocs/llm.py.
    provider: str = os.getenv("RAG_PROVIDER", "auto")
    # Gemini has a free tier. Names change over time: if you get a 404, set this to a current Flash model.
    gemini_model: str = os.getenv("RAG_GEMINI_MODEL", "gemini-3.5-flash-lite")
    # Answering (Claude). Haiku at low cost is plenty for grounded Q&A; switch to Sonnet if answers are weak.
    answer_model: str = os.getenv("RAG_ANSWER_MODEL", "claude-haiku-5-5")
    # Haiku 5.5 thinks by default and thinking tokens count toward max_tokens, so a small cap can be
    # eaten by thinking and leave no visible answer. Low effort keeps thinking short; 4000 leaves room.
    # (`effort` is supported by Haiku 5.5 and Sonnet 5.x; an older model such as Haiku 4.5 rejects it.)
    answer_effort: str = os.getenv("RAG_ANSWER_EFFORT", "low")
    answer_max_tokens: int = int(os.getenv("RAG_ANSWER_MAX_TOKENS", "4000"))
    # A cited page must back the sentence it is attached to: all numbers in the sentence, and at least this
    # fraction of its content words, must appear on that page. 0 turns the check off. See ragdocs/support.py.
    citation_support: float = float(os.getenv("RAG_CITATION_SUPPORT", "0.5"))
    # Optional pre-filter: skip the LLM call when the best rerank score is below this.
    # Off by default (0.0): on the sample handbook, reworded in-document questions scored as low as
    # 0.01 while off-topic ones scored up to 0.03, so a score cutoff cannot separate them. The
    # prompt's refusal rule does that job instead.
    min_rerank_score: float = float(os.getenv("RAG_MIN_RERANK_SCORE", "0.0"))


settings = Settings()
