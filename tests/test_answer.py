from types import SimpleNamespace

from ragdocs.answer import CUT_OFF, REFUSAL, answer_question, format_sources, parse_citations
from ragdocs.config import Settings

HITS = [
    {"id": "a", "text": "Full-time employees receive 27 days of paid annual leave.", "source": "hb.pdf", "page": 3},
    {"id": "b", "text": "Claims must be filed within 60 days.", "source": "hb.pdf", "page": 4},
]


class FakeClient:
    def __init__(self, reply, stop_reason="end_turn"):
        self.reply, self.stop_reason, self.calls = reply, stop_reason, []
        self.messages = self

    def create(self, **kw):
        self.calls.append(kw)
        content = [SimpleNamespace(type="thinking", thinking="")]
        if self.reply:
            content.append(SimpleNamespace(type="text", text=self.reply))
        return SimpleNamespace(content=content, stop_reason=self.stop_reason,
                               usage=SimpleNamespace(input_tokens=100, output_tokens=20))


def ask(reply, **kw):
    client = FakeClient(reply)
    return answer_question("how much leave?", hits=HITS, client=client, cfg=Settings(), **kw), client


def test_valid_citation_kept():
    a, c = ask("You get 27 days [hb.pdf, p. 3].")
    assert not a.refused and a.citations == [("hb.pdf", 3)] and a.invalid_citations == []
    assert a.input_tokens == 100
    sent = c.calls[0]
    assert "Source 1 [hb.pdf, p. 3]" in sent["messages"][-1]["content"]
    assert "ONLY the numbered sources" in sent["system"]


def test_made_up_page_is_flagged_and_dropped():
    a, _ = ask("27 days [hb.pdf, p. 3]. Also 99 bonus days [hb.pdf, p. 8].")
    assert a.citations == [("hb.pdf", 3)] and a.invalid_citations == [("hb.pdf", 8)]
    assert not a.refused


def test_answer_without_valid_citation_becomes_refusal():
    for reply in ("You get 27 days.", "27 days [hb.pdf, p. 9]."):
        a, _ = ask(reply)
        assert a.refused and a.text == REFUSAL and a.citations == []


def test_model_refusal_passes_through():
    a, _ = ask(REFUSAL)
    assert a.refused and a.text == REFUSAL


def test_no_hits_refuses_without_calling_the_model():
    client = FakeClient("x")
    a = answer_question("q", hits=[], client=client, cfg=Settings())
    assert a.refused and client.calls == []


def test_min_score_gate_skips_model():
    client = FakeClient("x")
    hits = [{**HITS[0], "rerank_score": 0.01}]
    a = answer_question("q", hits=hits, client=client, cfg=Settings(min_rerank_score=0.5))
    assert a.refused and client.calls == []


def test_history_is_passed_before_the_new_question():
    client = FakeClient("27 days [hb.pdf, p. 3].")
    hist = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    answer_question("q", hits=HITS, client=client, cfg=Settings(), history=hist)
    msgs = client.calls[0]["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]


def test_parse_citations_dedupes_and_handles_spacing():
    allowed = {("a b.pdf", 2)}
    valid, invalid, _ = parse_citations("x [a b.pdf,p.2] y [a b.pdf, p. 2] z [zz.pdf, p. 1]", allowed)
    assert valid == [("a b.pdf", 2)] and invalid == [("zz.pdf", 1)]
    assert format_sources(HITS[:1]).startswith("Source 1 [hb.pdf, p. 3]:")


def test_eval_scoring():
    import sys
    sys.path.insert(0, "scripts")
    from eval_answers import score
    from ragdocs.answer import Answer

    q = {"answerable": True, "source": "hb.pdf", "page": 3, "keywords": ["27"]}
    good = Answer("q", "27 days [hb.pdf, p. 3].", False, [("hb.pdf", 3)])
    wrong_page = Answer("q", "27 days [hb.pdf, p. 4].", False, [("hb.pdf", 4)])
    assert score(q, good)["ok"] and not score(q, wrong_page)["ok"]
    refusal = Answer("q", REFUSAL, True)
    assert not score(q, refusal)["ok"]
    assert score({"answerable": False}, refusal)["ok"] and not score({"answerable": False}, good)["ok"]


def test_request_uses_low_effort_and_roomy_token_cap():
    _, c = ask("27 days [hb.pdf, p. 3].")
    kw = c.calls[0]
    assert kw["output_config"] == {"effort": "low"}
    assert kw["max_tokens"] == 4000


def test_file_name_spelling_variants_still_count():
    # A different capitalisation, a missing .pdf, a path or spaces instead of underscores are the same file.
    allowed = {("Northwind_Handbook.pdf", 3)}
    for name in ("northwind_handbook.pdf", "NORTHWIND_HANDBOOK.PDF", "northwind_handbook",
                 "data/uploads/northwind_handbook.pdf", "northwind handbook.pdf", "`northwind_handbook.pdf`"):
        valid, invalid, _ = parse_citations(f"x [{name}, p. 3]", allowed)
        assert valid == [("Northwind_Handbook.pdf", 3)] and invalid == [], name
    # The page still has to be right, and other files stay invalid.
    assert parse_citations("[northwind_handbook.pdf, p. 4]", allowed)[0] == []
    assert parse_citations("[other.pdf, p. 3]", allowed)[0] == []


def test_page_wording_variants():
    allowed = {("a.pdf", 7)}
    for cite in ("[a.pdf, p. 7]", "[a.pdf, p.7]", "[a.pdf, page 7]", "[a.pdf, P. 7]", "[a.pdf, pp. 7]"):
        assert parse_citations(cite, allowed)[0] == [("a.pdf", 7)], cite


def test_answer_with_wrong_case_file_is_not_turned_into_a_refusal():
    hits = [{"id": "a", "text": "27 days.", "source": "Northwind_Handbook.pdf", "page": 3}]
    client = FakeClient("You get 27 days [northwind_handbook.pdf, p. 3].")
    a = answer_question("q", hits=hits, client=client, cfg=Settings())
    assert not a.refused and a.citations == [("Northwind_Handbook.pdf", 3)]


def test_ambiguous_spellings_are_not_guessed():
    allowed = {("A.pdf", 1), ("a.pdf", 1)}
    valid, invalid, _ = parse_citations("[a.pdf, p. 1] [A.PDF, p. 1]", allowed)
    assert valid == [("a.pdf", 1)] and invalid == [("A.PDF", 1)]


def test_thinking_ate_the_budget_is_reported_not_called_a_refusal():
    client = FakeClient("", stop_reason="max_tokens")
    a = answer_question("q", hits=HITS, client=client, cfg=Settings())
    assert a.truncated and not a.refused and a.text == CUT_OFF


def test_partial_text_when_cut_off_with_citation_is_kept():
    client = FakeClient("27 days [hb.pdf, p. 3]. Also", stop_reason="max_tokens")
    a = answer_question("q", hits=HITS, client=client, cfg=Settings())
    assert a.truncated and not a.refused and a.citations == [("hb.pdf", 3)]
