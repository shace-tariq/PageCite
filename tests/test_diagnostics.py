import os

from ragdocs.diagnostics import diagnostics, memory_limit_mb, rss_mb


def test_diagnostics_reports_facts_without_leaking_the_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-secret-value")
    d = diagnostics()
    assert d["ANTHROPIC_API_KEY"] == "set"
    assert "sk-ant-secret-value" not in " ".join(d.values())
    assert d["python"] and d["sqlite"]
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-secret-gemini")
    d = diagnostics()
    assert d["GEMINI_API_KEY"] == "set" and d["answer provider"] == "anthropic"
    assert "AIza-secret-gemini" not in " ".join(d.values())
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    d = diagnostics()
    assert d["ANTHROPIC_API_KEY"] == "NOT SET" and d["answer provider"] == "gemini"


def test_memory_helpers_are_numbers_or_none():
    for v in (rss_mb(), memory_limit_mb()):
        assert v is None or v > 0
    if os.path.exists("/proc/self/status"):
        assert rss_mb() > 1
