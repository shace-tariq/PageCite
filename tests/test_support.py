from types import SimpleNamespace

from ragdocs.answer import REFUSAL, answer_question, parse_citations
from ragdocs.config import Settings
from ragdocs.support import claim_before, claim_supported

LEAVE = "Full-time employees receive 27 days of paid annual leave plus public holidays. Carry up to five days over."
EXPENSES = "Claims must be filed in the Expensify app within 60 days. Claims under 250 pounds need your manager."
TRAVEL = "Book all business travel through TravelPerk. Economy class is the default."

HITS = [
    {"id": "1", "text": LEAVE, "source": "hb.pdf", "page": 3},
    {"id": "2", "text": EXPENSES, "source": "hb.pdf", "page": 4},
    {"id": "3", "text": TRAVEL, "source": "hb.pdf", "page": 9},
]


def fake_client(reply):
    msg = SimpleNamespace(content=[SimpleNamespace(type="text", text=reply)], stop_reason="end_turn",
                          usage=SimpleNamespace(input_tokens=1, output_tokens=1))
    return SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: msg))


def ask(reply, **cfg):
    return answer_question("q", hits=HITS, client=fake_client(reply), cfg=Settings(**cfg))


def test_right_fact_on_the_right_page_is_supported():
    assert claim_supported("You get 27 days of paid annual leave.", LEAVE)
    assert claim_supported("Claims are due within 60 days, filed in Expensify.", EXPENSES)
    assert claim_supported("Use TravelPerk to book trips.", TRAVEL)


def test_right_fact_on_the_wrong_page_is_not_supported():
    assert not claim_supported("You get 27 days of paid annual leave.", EXPENSES)   # number missing
    assert not claim_supported("Claims are due within 60 days.", LEAVE)
    assert not claim_supported("Book travel through TravelPerk.", LEAVE)           # name missing
    assert not claim_supported("Book travel through TravelPerk.", EXPENSES)


def test_number_words_and_digits_match_each_other():
    assert claim_supported("You can carry over 5 days.", LEAVE)           # page says "five"
    assert claim_supported("Claims need sign-off under two hundred.", "Claims under 250 pounds.", 0.0)  # check off
    assert not claim_supported("You can carry over five days.", EXPENSES)


def test_uncheckable_claim_passes_and_zero_disables():
    assert claim_supported("It is so.", LEAVE)
    assert claim_supported("27 days.", EXPENSES, min_support=0)


def test_claim_before_stops_at_sentence_and_previous_citation():
    text = "Leave is 27 days [a.pdf, p. 3]. Claims close in 60 days [a.pdf, p. 4]"
    assert claim_before(text, text.index("[a.pdf, p. 3]"), 0) == "Leave is 27 days"
    first_end = text.index("]") + 1
    assert claim_before(text, text.index("[a.pdf, p. 4]"), first_end) == "Claims close in 60 days"


def test_wrong_page_citation_is_dropped_even_though_the_page_was_retrieved():
    # Page 4 was retrieved, but it is about expenses, not leave.
    a = ask("You get 27 days of leave [hb.pdf, p. 4].")
    assert a.refused and a.text == REFUSAL
    assert a.unsupported_citations == [("hb.pdf", 4)] and a.citations == [] and a.invalid_citations == []


def test_mixed_answer_keeps_the_supported_citation_and_flags_the_other():
    a = ask("You get 27 days of leave [hb.pdf, p. 3]. Claims are due within 60 days [hb.pdf, p. 3].")
    assert not a.refused and a.citations == [("hb.pdf", 3)]
    assert a.unsupported_citations == []  # p. 3 is valid for one claim, so it is not flagged; see parse docstring
    b = ask("You get 27 days of leave [hb.pdf, p. 3]. Claims are due within 60 days [hb.pdf, p. 9].")
    assert b.citations == [("hb.pdf", 3)] and b.unsupported_citations == [("hb.pdf", 9)]


def test_two_citations_after_one_sentence_share_the_claim():
    a = ask("Leave is 27 days plus holidays [hb.pdf, p. 3] [hb.pdf, p. 4].")
    assert a.citations == [("hb.pdf", 3)] and a.unsupported_citations == [("hb.pdf", 4)]


def test_check_can_be_turned_off():
    a = ask("You get 27 days of leave [hb.pdf, p. 4].", citation_support=0.0)
    assert not a.refused and a.citations == [("hb.pdf", 4)]


def test_two_chunks_from_one_page_are_combined():
    hits = [{"id": "1", "text": "Leave is 27 days.", "source": "hb.pdf", "page": 3},
            {"id": "2", "text": "Carry over five days.", "source": "hb.pdf", "page": 3}]
    a = answer_question("q", hits=hits, client=fake_client("27 days of leave; carry over five [hb.pdf, p. 3]."),
                        cfg=Settings())
    assert a.citations == [("hb.pdf", 3)]


def test_parse_citations_without_page_texts_checks_retrieval_only():
    valid, invalid, unsupported = parse_citations("27 days [hb.pdf, p. 4]", {("hb.pdf", 4)})
    assert valid == [("hb.pdf", 4)] and invalid == [] and unsupported == []
