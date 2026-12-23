import json
from types import SimpleNamespace

import pytest

from ragdocs.answer import CUT_OFF, REFUSAL, answer_question
from ragdocs.config import Settings
from ragdocs.llm import GeminiLLM, NO_KEY, pick_provider

HITS = [{"id": "a", "text": "Full-time employees receive 27 days of paid annual leave.", "source": "hb.pdf", "page": 3}]
SYSTEM = "rules"
MSGS = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}, {"role": "user", "content": "q"}]


class FakeResponse:
    def __init__(self, status=200, payload=None):
        self.status_code, self._payload = status, payload if payload is not None else {}

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class FakeSession:
    def __init__(self, *responses):
        self.responses, self.calls = list(responses), []

    def post(self, url, json=None, headers=None, timeout=None):
        self.calls.append({"url": url, "json": json, "headers": headers})
        return self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]


def ok(text, finish="STOP", usage=None):
    return FakeResponse(200, {"candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": finish}],
                              "usageMetadata": usage or {"promptTokenCount": 11, "candidatesTokenCount": 5}})


def gemini(*responses, key="g-key"):
    sess = FakeSession(*responses)
    return GeminiLLM(api_key=key, session=sess, sleep=lambda s: None), sess


def test_request_shape_roles_and_key_in_header_not_url():
    llm, sess = gemini(ok("fine"))
    res = llm.complete(SYSTEM, MSGS, Settings(gemini_model="gemini-x", answer_max_tokens=1234))
    call = sess.calls[0]
    assert call["url"].endswith("/models/gemini-x:generateContent") and "g-key" not in call["url"]
    assert call["headers"] == {"x-goog-api-key": "g-key"}
    body = call["json"]
    assert body["systemInstruction"]["parts"][0]["text"] == SYSTEM
    assert [c["role"] for c in body["contents"]] == ["user", "model", "user"]
    assert body["generationConfig"]["maxOutputTokens"] == 1234
    assert (res.text, res.stop_reason, res.input_tokens, res.output_tokens, res.model) == ("fine", "end_turn", 11, 5, "gemini-x")


def test_thought_parts_are_not_part_of_the_answer_and_thinking_tokens_are_counted():
    payload = {"candidates": [{"content": {"parts": [{"text": "secret reasoning", "thought": True}, {"text": "27 days."}]},
                               "finishReason": "STOP"}],
               "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 4, "thoughtsTokenCount": 90}}
    res, _ = gemini(FakeResponse(200, payload))[0].complete(SYSTEM, MSGS, Settings()), None
    assert res.text == "27 days." and res.output_tokens == 94


def test_finish_reasons_map_to_stop_reasons():
    for finish, want in (("MAX_TOKENS", "max_tokens"), ("SAFETY", "refusal"), ("STOP", "end_turn")):
        assert gemini(ok("x", finish))[0].complete(SYSTEM, MSGS, Settings()).stop_reason == want
    blocked = FakeResponse(200, {"promptFeedback": {"blockReason": "SAFETY"}})
    assert gemini(blocked)[0].complete(SYSTEM, MSGS, Settings()).stop_reason == "refusal"


def test_rate_limit_is_retried_then_succeeds():
    llm, sess = gemini(FakeResponse(429, {"error": {"message": "slow down"}}), ok("fine"))
    assert llm.complete(SYSTEM, MSGS, Settings()).text == "fine" and len(sess.calls) == 2


def test_persistent_errors_raise_a_helpful_error_without_the_key():
    llm, _ = gemini(FakeResponse(429, {"error": {"message": "quota"}}))
    with pytest.raises(RuntimeError) as e:
        llm.complete(SYSTEM, MSGS, Settings())
    assert "rate limit" in str(e.value).lower() and "g-key" not in str(e.value)
    llm, _ = gemini(FakeResponse(404, ValueError("not json")))
    with pytest.raises(RuntimeError) as e:
        llm.complete(SYSTEM, MSGS, Settings(gemini_model="gemini-old"))
    assert "RAG_GEMINI_MODEL" in str(e.value) and "gemini-old" in str(e.value)


def test_missing_key_is_a_clear_error(monkeypatch):
    for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        GeminiLLM(session=FakeSession(ok("x"))).complete(SYSTEM, MSGS, Settings())


def test_provider_selection(monkeypatch):
    for k in ("ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(RuntimeError) as e:
        pick_provider(Settings())
    assert str(e.value) == NO_KEY
    monkeypatch.setenv("GOOGLE_API_KEY", "x")
    assert pick_provider(Settings()) == "gemini"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "y")
    assert pick_provider(Settings()) == "anthropic"           # Claude wins in auto when both are set
    assert pick_provider(Settings(provider="gemini")) == "gemini"
    with pytest.raises(RuntimeError, match="RAG_PROVIDER"):
        pick_provider(Settings(provider="openai"))


def test_gemini_answers_go_through_the_same_citation_checks():
    cfg = Settings(provider="gemini")
    good, _ = gemini(ok("You get 27 days of paid leave [hb.pdf, p. 3]."))
    a = answer_question("q", hits=HITS, llm=good, cfg=cfg)
    assert not a.refused and a.citations == [("hb.pdf", 3)] and a.model == cfg.gemini_model

    made_up, _ = gemini(ok("You get 30 days [hb.pdf, p. 8]."))
    assert answer_question("q", hits=HITS, llm=made_up, cfg=cfg).text == REFUSAL

    uncited, _ = gemini(ok("You get 27 days."))
    assert answer_question("q", hits=HITS, llm=uncited, cfg=cfg).refused

    cut, _ = gemini(FakeResponse(200, {"candidates": [{"content": {"parts": []}, "finishReason": "MAX_TOKENS"}]}))
    a = answer_question("q", hits=HITS, llm=cut, cfg=cfg)
    assert a.truncated and a.text == CUT_OFF

    blocked, _ = gemini(FakeResponse(200, {"promptFeedback": {"blockReason": "SAFETY"}}))
    assert answer_question("q", hits=HITS, llm=blocked, cfg=cfg).refused


def test_anthropic_client_argument_still_works():
    msg = SimpleNamespace(content=[SimpleNamespace(type="text", text="27 days [hb.pdf, p. 3].")],
                          stop_reason="end_turn", usage=SimpleNamespace(input_tokens=1, output_tokens=1))
    client = SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: msg))
    a = answer_question("q", hits=HITS, client=client, cfg=Settings())
    assert a.citations == [("hb.pdf", 3)] and a.model == Settings().answer_model
