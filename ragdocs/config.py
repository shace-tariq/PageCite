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


settings = Settings()
