"""The language model that writes the answer: Claude (Anthropic) or Gemini (Google, has a free tier).

Both sit behind one small interface, `complete(system, messages, cfg) -> LLMResult`, so the rest of the
app (prompt, citation checks, UI) does not care which one is used. Pick one with RAG_PROVIDER:

* "anthropic": needs ANTHROPIC_API_KEY (paid)
* "gemini":    needs GEMINI_API_KEY (or GOOGLE_API_KEY); the free tier is enough for a demo
* "auto" (default): Anthropic if its key is set, otherwise Gemini if its key is set

Gemini is called over plain HTTPS with `requests`, so it adds no dependency. The key goes in a header,
never in the URL, and never in an error message.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Protocol

from .config import Settings

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
NO_KEY = ("No answer-model key is set. Add GEMINI_API_KEY (free, from https://aistudio.google.com/apikey) "
          "or ANTHROPIC_API_KEY to the app's secrets or your .env file.")


@dataclass
class LLMResult:
    text: str
    stop_reason: str  # "end_turn" | "max_tokens" | "refusal" | provider-specific
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""


class LLM(Protocol):
    def complete(self, system: str, messages: list[dict], cfg: Settings) -> LLMResult: ...


def gemini_key() -> str | None:
    return os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or None


def pick_provider(cfg: Settings) -> str:
    choice = cfg.provider.lower().strip()
    if choice in ("anthropic", "gemini"):
        return choice
    if choice != "auto":
        raise RuntimeError(f"RAG_PROVIDER must be auto, anthropic or gemini, not {cfg.provider!r}.")
    if os.getenv("ANTHROPIC_API_KEY"):
        return "anthropic"
    if gemini_key():
        return "gemini"
    raise RuntimeError(NO_KEY)


def answer_model_name(cfg: Settings, provider: str | None = None) -> str:
    return cfg.gemini_model if (provider or pick_provider(cfg)) == "gemini" else cfg.answer_model


class AnthropicLLM:
    def __init__(self, client=None):
        self._client = client

    @property
    def client(self):
        if self._client is None:
            import anthropic  # lazy: tests and ingestion don't need it
            if not os.getenv("ANTHROPIC_API_KEY"):
                raise RuntimeError("ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key.")
            self._client = anthropic.Anthropic()
        return self._client

    def complete(self, system: str, messages: list[dict], cfg: Settings) -> LLMResult:
        resp = self.client.messages.create(model=cfg.answer_model, max_tokens=cfg.answer_max_tokens,
                                           output_config={"effort": cfg.answer_effort},
                                           system=system, messages=messages)
        text = "".join(b.text for b in resp.content if getattr(b, "type", "text") == "text").strip()
        usage = getattr(resp, "usage", None)
        return LLMResult(text, getattr(resp, "stop_reason", None) or "end_turn",
                         getattr(usage, "input_tokens", 0), getattr(usage, "output_tokens", 0), cfg.answer_model)


class GeminiLLM:
    RETRY_STATUS = (429, 500, 503)

    def __init__(self, api_key: str | None = None, session=None, sleep=time.sleep):
        self.api_key = api_key
        self._session = session
        self._sleep = sleep

    def _post(self, url: str, body: dict, key: str):
        if self._session is None:
            import requests  # already installed with streamlit and fastembed
            self._session = requests
        resp = None
        for attempt in range(3):
            resp = self._session.post(url, json=body, headers={"x-goog-api-key": key}, timeout=60)
            if resp.status_code not in self.RETRY_STATUS or attempt == 2:
                break
            self._sleep(2 * (attempt + 1))
        return resp

    def complete(self, system: str, messages: list[dict], cfg: Settings) -> LLMResult:
        key = self.api_key or gemini_key()
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set. Get a free key at https://aistudio.google.com/apikey.")
        model = cfg.gemini_model
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "model" if m["role"] == "assistant" else "user",
                          "parts": [{"text": m["content"]}]} for m in messages],
            "generationConfig": {"maxOutputTokens": cfg.answer_max_tokens, "temperature": 0.2},
        }
        resp = self._post(GEMINI_URL.format(model=model), body, key)
        if resp.status_code != 200:
            raise RuntimeError(_gemini_error(resp, model))
        data = resp.json()
        usage = data.get("usageMetadata", {})
        tokens = (usage.get("promptTokenCount", 0),
                  usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0))
        block = (data.get("promptFeedback") or {}).get("blockReason")
        cands = data.get("candidates") or []
        if block or not cands:
            return LLMResult("", "refusal", *tokens, model)
        cand = cands[0]
        text = "".join(p.get("text", "") for p in (cand.get("content") or {}).get("parts", [])
                       if not p.get("thought")).strip()
        reason = cand.get("finishReason", "STOP")
        stop = {"STOP": "end_turn", "MAX_TOKENS": "max_tokens"}.get(reason, "refusal" if reason in (
            "SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII") else reason.lower())
        return LLMResult(text, stop, *tokens, model)


def _gemini_error(resp, model: str) -> str:
    try:
        detail = resp.json().get("error", {}).get("message", "")
    except ValueError:
        detail = ""
    hint = {
        400: "The request was rejected; check GEMINI_API_KEY is a valid key.",
        403: "The key was rejected or is not allowed to use this model. Check GEMINI_API_KEY.",
        404: f"Model '{model}' was not found. Set RAG_GEMINI_MODEL to a current Gemini Flash model name.",
        429: "Free-tier rate limit reached. Wait a minute and ask again, or set RAG_GEMINI_MODEL to another Flash model.",
    }.get(resp.status_code, "Gemini returned an error; try again in a moment.")
    return f"Gemini error {resp.status_code}: {hint} {detail}".strip()


def make_llm(cfg: Settings) -> LLM:
    return GeminiLLM() if pick_provider(cfg) == "gemini" else AnthropicLLM()
