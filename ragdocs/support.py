"""Does the cited page actually say what the sentence claims?

Checking that a cited page was *retrieved* is not enough: with 5 chunks in play, a model can attach the
right fact to the wrong page ("27 days of leave [handbook.pdf, p. 4]" when page 4 is about expenses) and
that page is still in the allowed set. This module adds a cheap, offline, deterministic check:

* every number in the claim must appear on the cited page (digits, or the matching number word),
* every name in the claim (a capitalised word that is not the first word, or any CamelCase/ACRONYM
  word such as TravelPerk or HR) must appear on the cited page, and
* at least `min_support` of the claim's content words must appear on the cited page.

It is a heuristic guard, not a proof: it catches wrong-page citations, not subtle misreadings, and a
heavily paraphrased answer can fail it. Tune with RAG_CITATION_SUPPORT (0 turns it off).
"""
from __future__ import annotations

import re

_TOKEN = re.compile(r"\d+(?:[.,:]\d+)*|[^\W\d_]+")
_STOP = frozenset("""
a about above after again all also an and any are as at be because been before being below between both but by
can cannot could did do does doing down during each few for from further had has have having he her here hers
him his how i if in into is it its itself just me more most my no nor not of off on once only or other our
out over own per same she should so some such than that the their them then there these they this those through
to too under until up very was we were what when where which while who whom why will with within would you your
yours employees employee people staff must may need get gets according states say says stated document
""".split())
_NUM_WORDS = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six",
              "7": "seven", "8": "eight", "9": "nine", "10": "ten", "11": "eleven", "12": "twelve",
              "13": "thirteen", "14": "fourteen", "15": "fifteen", "16": "sixteen", "17": "seventeen",
              "18": "eighteen", "19": "nineteen", "20": "twenty"}
_WORD_NUMS = {w: n for n, w in _NUM_WORDS.items()}


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.casefold())


def _is_number(tok: str) -> bool:
    return tok[0].isdigit()


def _stem(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


_WORD = re.compile(r"[A-Za-z][A-Za-z0-9]*")


def _names(claim: str) -> list[str]:
    """Proper-noun-like words: capitalised and not sentence-initial, or with 2+ capitals anywhere."""
    out = []
    for i, w in enumerate(_WORD.findall(claim)):
        caps = sum(c.isupper() for c in w)
        if (w[0].isupper() and i > 0) or caps >= 2:
            out.append(w.casefold())
    return out


def _has_number(page_tokens: set[str], num: str) -> bool:
    if num in page_tokens:
        return True
    word = _NUM_WORDS.get(num)
    return bool(word and word in page_tokens)


def claim_supported(claim: str, page_text: str, min_support: float = 0.5) -> bool:
    """True when `page_text` backs `claim`. A claim with nothing checkable (no numbers or content words) passes."""
    if min_support <= 0:
        return True
    page = set(_tokens(page_text))
    page_stems = {_stem(t) for t in page}
    claim_tokens = _tokens(claim)
    numbers = [t for t in claim_tokens if _is_number(t)]
    # A spelled-out number in the claim ("five") must appear as the word or its digits on the page.
    for t in claim_tokens:
        if t in _WORD_NUMS and not (t in page or _WORD_NUMS[t] in page):
            return False
    if any(not _has_number(page, n) for n in numbers):
        return False
    if any(n not in page for n in _names(claim)):
        return False
    words = [_stem(t) for t in claim_tokens if not _is_number(t) and t not in _STOP and t not in _WORD_NUMS
             and len(t) > 2]
    if not words:
        return True
    return sum(w in page_stems for w in words) / len(words) >= min_support


_BOUNDARY = re.compile(r"(?<=[.!?:;])\s+|\n+|(?:^|\s)[-*\u2022]\s+")


def claim_before(text: str, start: int, prev_end: int) -> str:
    """The sentence (or clause) that a citation starting at `start` closes, not crossing the previous citation."""
    segment = text[prev_end:start]
    parts = [p for p in _BOUNDARY.split(segment) if p and p.strip()]
    return parts[-1].strip() if parts else ""
