"""Card answers said out loud: "Six twenty seven, yes.", "A for five o two", "B for five sixty".

The owner answers Deck cards by voice (7 Dec 2026): card numbers are said digit by digit or
in pairs ("six two seven", "six twenty seven", "six oh five", "five forty eight") and
the answer comes after the number ("627 A", "620 seen", "677 no") or before it ("A for
five o two, five o three", "yes to six twenty-two", "B for five sixty"). The speech-to-
text writes the words, never digits, so the digit-only rules missed them (the sorter
audit: "Six twenty seven, yes." became a which-project card).

Libraries checked first (build-researcher, 7 Dec): text2num gives "6 27" for "six twenty
seven", word2number gives 26, numerizer turns the answer letter "A" into 1. None reads
a card number said in groups, so this module keeps a 30-word table and reads the groups
itself.

Pure functions, no Deck and no model. Guards against everyday talk:

- A card number is exactly 3 digits when said in words (their cards are q100 and up),
  never "hundred"/"thousand" (that is money: "five hundred for Dana"). The whole run
  of number words must be the number: a longer run ("one two three four yes") is no
  answer, never the card its last three digits name.
- The number and its answer sit in one clause: only a comma may come between them
  ("Okay, five ten. No, no practice run." is not an answer).
- Inside a longer message, the letter "a" only counts written as a capital "A" and
  only when nothing but a pause, "and" or another number follows it ("six hundred a
  month" is never "600 A").
- "no" (skip it for now) only counts at the end of a clause.

What a found answer means on the Deck (a pick, a skip) is the fixed rules' job
(:mod:`ultraplan_rules`), which also checks that the card exists and offers the letter.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

#: The answer a "yes" stands for until the card's pick is looked up.
YES = "YES"
#: "620 seen": he read it; closes an info card ("Got it"), never answers a decision.
SEEN = "SEEN"
#: "677 no": skip it for now (the card is deferred, not answered "no").
DEFER = "DEFER"

_UNITS = {
    "zero": 0,
    "oh": 0,
    "o": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
}
_TEENS = {
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}
_TENS = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fourty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
_NUMBER_WORDS = frozenset(_UNITS) | frozenset(_TEENS) | frozenset(_TENS)
_YES_WORDS = frozenset({"yes", "yeah", "yep", "yup", "ok", "okay"})
_LINKS = frozenset({"for", "to"})
#: Words that may sit between "for"/"to" and the number ("yes to question five five five").
_NOUNS = frozenset({"card", "question", "number", "q"})
#: What may follow a letter answer inside a longer message.
_AFTER_LETTER = frozenset({"and", "then", "also", "plus", "or"})
#: Left over around answers in a message that is nothing but answers.
_FILLER = (
    frozenset({"and", "then", "also", "plus", "okay", "ok", "so", "um", "uh", "the", "for"})
    | frozenset({"to", "card", "question", "number", "q", "it", "i've", "ive", "i", "have"})
    | frozenset({"all", "right", "alright"})
)
#: Longest message read as nothing but answers.
MAX_ONLY_CHARS = 400

_TOKEN = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?|\d+")


@dataclass(frozen=True)
class Token:
    word: str  #: lower case
    raw: str
    start: int
    end: int
    #: The punctuation between this word and the next ("" = only spaces).
    gap: str


@dataclass(frozen=True)
class Spoken:
    """One card answer found in their words."""

    card: str  #: ``q627``
    options: tuple[str, ...]  #: ``("A",)``, ``(YES,)``, ``(SEEN,)`` or ``(DEFER,)``
    start: int
    end: int
    said: str  #: their words for it, as written ("Six twenty seven, yes")


def tokens(text: str) -> list[Token]:
    found = list(_TOKEN.finditer(text))
    out: list[Token] = []
    for i, m in enumerate(found):
        upto = found[i + 1].start() if i + 1 < len(found) else len(text)
        gap = re.sub(r"[\s\-–—'’\"“”]", "", text[m.end() : upto])
        raw = m.group(0)
        out.append(Token(raw.lower().replace("’", "'"), raw, m.start(), m.end(), gap))
    return out


def digits_of(words: list[str]) -> str | None:
    """Number words read the way he says card numbers: each unit is one digit, each
    teen or "twenty seven" two ("six twenty seven" = 627, "six oh five" = 605)."""
    out = ""
    i = 0
    while i < len(words):
        w = words[i]
        if w.isdigit():
            out += w
        elif w in _TENS:
            nxt = words[i + 1] if i + 1 < len(words) else ""
            if _UNITS.get(nxt, 0) > 0:
                out += str(_TENS[w] + _UNITS[nxt])
                i += 1
            else:
                out += str(_TENS[w])
        elif w in _TEENS:
            out += str(_TEENS[w])
        elif w in _UNITS:
            out += str(_UNITS[w])
        else:
            return None
        i += 1
    return out or None


def _is_number(token: Token) -> bool:
    return token.word in _NUMBER_WORDS or token.word.isdigit()


def _card_digits(run: list[Token]) -> str | None:
    """The card number a run of number words next to an answer says: the WHOLE run,
    read as exactly 3 digits (one written number of 3+ digits counts as is).

    A longer or mixed run is never cut down to a card inside it: "one two three four
    yes" is not card 234, and "six twenty seven six twenty nine yes" is not card 629
    (Astra's check F5, 7 Dec). Such a run is no answer at all; the words stay for the
    chat to ask about."""
    if len(run) == 1 and run[0].word.isdigit():
        return run[0].word if len(run[0].word) >= 3 else None
    if any(t.word.isdigit() for t in run):
        return None
    digits = digits_of([t.word for t in run])
    return digits if digits is not None and len(digits) == 3 else None


def _letter(token: Token, *, strict: bool) -> str | None:
    if len(token.word) != 1 or token.word not in "abcdefgh":
        return None
    if strict and token.word == "a" and token.raw != "A":
        return None
    return token.word.upper()


def _clause_ends(toks: list[Token], i: int) -> bool:
    """Nothing but a pause (or the end) after token ``i``."""
    return i >= len(toks) - 1 or bool(toks[i].gap)


def _answer_after(toks: list[Token], i: int, *, strict: bool) -> tuple[str, int] | None:
    """The answer starting at token ``i`` (right after a number): (option, last token)."""
    if i >= len(toks):
        return None
    tok = toks[i]
    letter = _letter(tok, strict=strict)
    if letter is not None:
        after = toks[i + 1] if i + 1 < len(toks) else None
        if (
            not strict
            or _clause_ends(toks, i)
            or (after is not None and (after.word in _AFTER_LETTER or _is_number(after)))
        ):
            return letter, i
        return None
    if tok.word in _YES_WORDS:
        # "six forty one yes F": the letter after the yes is the answer.
        if not tok.gap and i + 1 < len(toks):
            picked = _answer_after(toks, i + 1, strict=strict)
            if picked is not None and picked[0] not in (YES, SEEN, DEFER):
                return picked
        return YES, i
    if tok.word == "seen":
        return SEEN, i
    if tok.word in ("i've", "ive") and i + 1 < len(toks) and toks[i + 1].word == "seen":
        end = i + 1
        if end + 1 < len(toks) and toks[end + 1].word == "it" and not toks[end].gap:
            end += 1
        return SEEN, end
    if tok.word == "no" and _clause_ends(toks, i):
        return DEFER, i
    return None


def _runs(toks: list[Token]) -> list[tuple[int, int]]:
    """(first, last) of each run of number words; a pause ends a run."""
    out: list[tuple[int, int]] = []
    i = 0
    while i < len(toks):
        if not _is_number(toks[i]):
            i += 1
            continue
        j = i
        while j + 1 < len(toks) and not toks[j].gap and _is_number(toks[j + 1]):
            j += 1
        out.append((i, j))
        i = j + 1
    return out


def find(text: str, *, strict: bool = True) -> list[Spoken]:
    """Every card answer said in ``text``, in order (a card said twice: the later wins).

    ``strict`` is for answers inside a longer message (see the module notes); a message
    that is nothing but answers is read with ``strict=False`` ("six two seven a")."""
    toks = tokens(text)
    runs = _runs(toks)
    by_start = {first: (first, last) for first, last in runs}
    found: dict[int, tuple[Spoken, bool]] = {}  # number's first token -> (answer, after?)

    def keep(first: int, digits: str, option: str, lo: int, hi: int, *, after: bool) -> None:
        old = found.get(first)
        if old is not None and old[1] and not after:
            return  # "five forty eight D" beats the "yeah, for" before it
        spoken = Spoken(
            card=f"q{int(digits)}",
            options=(option,),
            start=toks[lo].start,
            end=toks[hi].end,
            said=text[toks[lo].start : toks[hi].end],
        )
        found[first] = (spoken, after)

    # "<number> <answer>": "Six twenty seven, yes", "four nine four A", "677 no".
    for first, last in runs:
        if toks[last].gap not in ("", ","):
            continue
        picked = _answer_after(toks, last + 1, strict=strict)
        if picked is None:
            continue
        digits = _card_digits(toks[first : last + 1])
        if digits is None:
            continue
        keep(first, digits, picked[0], first, picked[1], after=True)

    # "<answer> for/to <number>[, <number>]": "A for five o two, five o three".
    for i, tok in enumerate(toks):
        option = _letter(tok, strict=strict)
        if option is None and tok.word in _YES_WORDS:
            option = YES
        if option is None or tok.gap not in ("", ","):
            continue
        j = i + 1
        if j >= len(toks) or toks[j].word not in _LINKS or toks[j].gap:
            continue
        j += 1
        while j < len(toks) and toks[j].word in _NOUNS and not toks[j].gap:
            j += 1
        run = by_start.get(j)
        while run is not None:
            first, last = run
            digits = _card_digits(toks[first : last + 1])
            if digits is None:
                break
            keep(first, digits, option, i, last, after=False)
            if toks[last].gap != ",":
                break
            run = by_start.get(last + 1)
    ordered = sorted((s for s, _ in found.values()), key=lambda s: s.start)
    latest: dict[str, Spoken] = {}
    for spoken in ordered:
        latest.pop(spoken.card, None)
        latest[spoken.card] = spoken
    return list(latest.values())


def only_answers(text: str) -> list[Spoken] | None:
    """The answers when a short message is nothing but spoken card answers
    ("Six twenty seven, yes.", "yes to six twenty-two and B for five sixty")."""
    if not text.strip() or len(text) > MAX_ONLY_CHARS:
        return None
    answers = find(text, strict=False)
    if not answers:
        return None
    covered = [(a.start, a.end) for a in answers]
    for tok in tokens(text):
        if any(lo <= tok.start < hi for lo, hi in covered):
            continue
        if tok.word not in _FILLER:
            return None
    return answers


def mentions(text: str) -> list[str]:
    """Cards he names without an answer word ("By the way, so six oh five. Well, I said
    five hundred for Dana"): a number said in two or more words that reads as exactly
    3 digits and ends its clause, or a written number after "card"/"question". Used
    only to tell which project an unclear piece is about, never to answer a card."""
    toks = tokens(text)
    out = [s.card for s in find(text, strict=False)]
    for first, last in _runs(toks):
        run = toks[first : last + 1]
        if len(run) >= 2 and not any(t.word.isdigit() for t in run) and _clause_ends(toks, last):
            digits = digits_of([t.word for t in run])
            if digits is not None and len(digits) == 3:
                out.append(f"q{int(digits)}")
        elif len(run) == 1 and run[0].word.isdigit() and len(run[0].word) >= 3:
            before = toks[first - 1].word if first else ""
            if before in _NOUNS:
                out.append(f"q{int(run[0].word)}")
    return list(dict.fromkeys(out))
