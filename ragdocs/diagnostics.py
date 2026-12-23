"""Facts about the running host, shown in the app's sidebar so deployment problems can be diagnosed.

Never includes secret values: the API key is reported only as set / not set.
"""
from __future__ import annotations

import os
import platform
import sqlite3
import sys
from importlib import metadata
from pathlib import Path


def _read(path: str) -> str | None:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def rss_mb() -> float | None:
    """Current resident memory of this process in MB (Linux only)."""
    status = _read("/proc/self/status")
    if status:
        for line in status.splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    return None


def memory_limit_mb() -> float | None:
    """The container's memory limit in MB, from cgroup v2 or v1, or None when unlimited/unknown."""
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        raw = _read(path)
        if raw and raw.isdigit() and int(raw) < 1 << 50:
            return int(raw) / 1024 / 1024
    return None


def _version(pkg: str) -> str:
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return "not installed"


def diagnostics() -> dict[str, str]:
    rss, limit = rss_mb(), memory_limit_mb()
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "sqlite": sqlite3.sqlite_version,
        "streamlit": _version("streamlit"),
        "chromadb": _version("chromadb"),
        "sentence-transformers": _version("sentence-transformers"),
        "torch": _version("torch"),
        "memory now": f"{rss:.0f} MB" if rss is not None else "unknown",
        "memory limit": f"{limit:.0f} MB" if limit is not None else "unknown/none",
        "ANTHROPIC_API_KEY": "set" if os.getenv("ANTHROPIC_API_KEY") else "NOT SET",
        "rerank model": os.getenv("RAG_RERANK_MODEL", "(default bge-reranker-base)"),
    }
