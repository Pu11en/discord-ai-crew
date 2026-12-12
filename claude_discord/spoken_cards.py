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

Pure functions, no Deck and no model.

**When an answer is saved (7 Dec 2026).** Three checks by a second AI each found new
phrases that saved an answer he never gave: first times and prices ("For dinner, nine
thirty, yes", "$ 640, yes"), then, with a rule that read "question six forty, yes"
inside talk, sentences like "I did not say question six forty yes." Free speech is
open-ended and no rule over it is ever complete. So an answer is saved in one case only:

**the whole message is nothing but card answers** (:func:`only_answers`): every word is
a number, its answer, or a filler ("and", "for", "question", "card", "okay"), and the
only punctuation is plain pauses. A "$", a quote mark, a "?" or a number written with a
comma or point in it ("1,234") means it is not. Neither is a message that gives one
card two different answers ("six forty A, six forty B").

Inside any longer message nothing is saved: the words go on to the sorter untouched,
and the chat that reads the whole message (Atlas, or the card's project) deals with
them. :func:`in_talk` finds such answers only to tell the sorter's safety net where
they belong; what it finds is never written on a card. :func:`named` is wider still: any
number that names a card on the Deck, whatever punctuation is around it ("Question one
zero three two. A."), with the words said after it. It holds no answer at all.

**Reading the number.** A card number is exactly 3 digits when said in words (their cards
are q100 and up), never a bare "hundred"/"thousand" (that is money: "five hundred for
Mark"); "six hundred thirty one" is card 631. The WHOLE run of number words is the
number: a longer run ("one two three four yes") is never the card its last three digits
name (Astra's check F5). Cards went past 1000 on 7 Dec ("one zero eight one A", "ten
eighty one A"): a run that reads as 4 digits is a card only when the caller can check
the Deck (``exists``) and that card is there. A run that could be two cards that are
both there ("six twenty seven": 627, or 6207 said six, twenty, seven) is no answer.

**Reading the answer.** It sits in the number's clause: only a comma may come between
them ("Okay, five ten. No, no practice run." is not an answer).

- A letter always beats a yes: "yes, a", "yes A", "yeah, B", "A for six forty, yes"
  are that letter. A plain "yes" / "yeah" / "sure" / "okay" is the card's pick. When
  nobody can tell which he meant ("yes. A."), nothing is saved.
- "yeah, no" and "yes or no" are no answer. An answer word that starts the next answer
  ("six forty yes to six fifty") belongs to neither.
- "seen" closes an info card. "no" at the end of its clause is skip for now.
- Two different answers for one number ("A for six forty B") are no answer.

**Short answer words (9 Dec 2026, their cards q647-q652; only when the caller asks for
them, ``CCDB_SPOKEN_ANSWER_WORDS``).**

- Every choice on a card starts with one bold word (``**Quiet** only at night``). That
  word said after the number picks it: "six two seven, quiet" is 627 A. The caller
  gives each card's words (``choices``, from :func:`choice_words`); a word no choice
  of that card starts with is no answer, so the message is not one of answers.
  Matched exactly (case and punctuation aside), plus the voice mix-up list
  (``voice_labels.heard_as``: "Rigil" is Rigel).
- Before a number (``verbs``): "skip six two seven" (skip for now), "your call (on)
  six two seven" (the pick), "explain six two seven" and "show me six two seven"
  (requests: nothing is saved, the card's chat is asked).
- "yes except six two seven and six three oh" (:func:`yes_except`): the pick on every
  other open card of that tab. Only the card numbers are read here; which cards that
  is (and which stay open) is the fixed rules' job.

**Trying and doubt (9 Dec 2026, q653 A and q651 B; only when the caller asks,
``CCDB_TRYING_READBACK``).**

- "six two seven A, trying" (or "let's try (it)") right after an answer marks it tried
  (``Spoken.trying``): the card comes back in a few days (:mod:`trying_cards`). Only a
  pick can be tried; "six two seven no, trying" is no answer.
- A choice word matched only through the voice mix-up list ("Rigil" for **Rigel**) is
  an answer the bot is not sure about (``Spoken.doubt``): the reply names it. A number
  is never guessed (a run that reads as two cards on the Deck saves nothing), so there
  is no unsure number.

What a found answer means on the Deck (a pick, a skip) is the fixed rules' job
(:mod:`ultraplan_rules`), which also checks that the card exists and offers the letter.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from .voice_labels import heard_as

#: The answer a "yes" stands for until the card's pick is looked up.
YES = "YES"
#: "620 seen": he read it; closes an info card ("Got it"), never answers a decision.
SEEN = "SEEN"
#: "677 no": skip it for now (the card is deferred, not answered "no").
DEFER = "DEFER"
#: "explain 627": rewrite the card simpler (a request to its chat; nothing is saved).
EXPLAIN = "EXPLAIN"
#: "show me 627": a small picture of the card (a request to its chat; nothing is saved).
SHOW_ME = "SHOW_ME"
#: "your call 627" while it is read: the pick, like a yes, but a letter never beats it.
_YOUR_CALL = "YOUR_CALL"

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
#: A yes only when it comes right after the number ("Nine nine six sure, bro.").
_YES_AFTER = _YES_WORDS | frozenset({"sure"})
_LINKS = frozenset({"for", "to"})
#: Words that may sit between "for"/"to" and the number ("yes to question five five five").
_NOUNS = frozenset({"card", "question", "number", "q"})
#: The answer starts within this many words after the number.
_WINDOW = 3
#: All that may come before the answer in those words.
_HESITATION = frozenset({"um", "uh"})
#: Right after a yes these take it back ("yeah, no").
_NOT_YES = frozenset({"no", "nope", "nah", "not"})
#: Left over around answers in a message that is nothing but answers.
_FILLER = frozenset(
    {"and", "then", "also", "plus", "okay", "ok", "so", "um", "uh", "the", "for"}
) | frozenset({"to", "card", "question", "number", "q", "all", "right", "alright"})
#: The only punctuation a message that is nothing but answers may hold: plain pauses.
_PLAIN = re.compile(r"[\s,.!;:\-–—]*")
#: A written number that is part of a bigger one: "1,234", "6.40", "6:40", "3/4".
_INSIDE_A_NUMBER = re.compile(r"\d[,.:/]\d")
#: Longest message read as nothing but answers.
MAX_ONLY_CHARS = 400
#: How many words after a number :func:`named` keeps with it (to the sentence's end).
NAMED_WORDS = 8
#: "Is this card (``q1081``) on the Deck?" Lets a spoken 4-digit number be a card.
Exists = Callable[[str], bool]
#: A card's choice words: ``q627`` -> ``{"quiet": "A", "loud": "B"}`` (:func:`choice_words`).
Choices = Callable[[str], Mapping[str, str]]
#: The one bold word a choice starts with: "**Quiet** ..." or "**Loud:** ...".
_BOLD_FIRST = re.compile(r"\s*\*\*\s*([A-Za-z]+(?:['’][A-Za-z]+)?)\s*[.,:;!]?\s*\*\*")
#: Words before a number: "skip six two seven", "explain card six two seven".
_VERBS = {("skip",): DEFER, ("explain",): EXPLAIN, ("show", "me"): SHOW_ME}
#: "yes except ...": words that may come before the yes, and between it and "except".
_EXCEPT_LEAD = frozenset({"okay", "ok", "so", "um", "uh", "alright", "and", "then"})
_EXCEPT_ALL = frozenset({"to", "all", "the", "rest", "everything", "others", "of", "them"})
#: "trying" / "let's try" right after an answer: he is trying it (q653 A).
_TRYING = (("trying",), ("let's", "try"), ("lets", "try"))
_TRYING_TAIL = frozenset({"it", "that"})
#: What can be tried: a pick, never a skip, a "seen" or a request.
_NOT_TRIED = frozenset({SEEN, DEFER, EXPLAIN, SHOW_ME})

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
    #: "six two seven A, trying": the card comes back in a few days (``trying_cards``).
    trying: bool = False
    #: Why the bot is not sure ('"Rigil" as Rigel'); ``""`` when it is.
    doubt: str = ""


@dataclass(frozen=True)
class Named:
    """A number in their words that names a card on the Deck, and the words after it.
    No answer: this only marks words a chat should read, it can never be saved."""

    cards: tuple[str, ...]  #: every card the number reads as that is on the Deck
    start: int  #: the number
    end: int
    after: int  #: the words said after it (``after == upto`` when nothing follows)
    upto: int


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
    teen or "twenty seven" two ("six twenty seven" = 627, "six oh five" = 605).
    "six hundred thirty one" is 631; a bare "six hundred" is money, not a number here."""
    if "hundred" in words:
        return _hundreds(words)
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


def _hundreds(words: list[str]) -> str | None:
    """ "six hundred thirty one" = 631: one unit, "hundred", then 1 to 99. Nothing else
    ("six hundred", "fifteen hundred", "six hundred oh five") is a card number."""
    if len(words) not in (3, 4) or words[1] != "hundred" or _UNITS.get(words[0], 0) == 0:
        return None
    tail = words[2:]
    if len(tail) == 2:
        if tail[0] not in _TENS or _UNITS.get(tail[1], 0) == 0:
            return None
        rest = _TENS[tail[0]] + _UNITS[tail[1]]
    else:
        rest = _TEENS.get(tail[0]) or _TENS.get(tail[0]) or _UNITS.get(tail[0]) or 0
    return f"{_UNITS[words[0]]}{rest:02d}" if rest else None


def _is_number(token: Token) -> bool:
    return token.word in _NUMBER_WORDS or token.word.isdigit()


def _readings(words: list[str]) -> set[str]:
    """Every way the number words read as digits: a tens word before a unit is a pair
    ("twenty seven" = 27, how :func:`digits_of` reads it) or stands alone (20, then 7)."""
    if not words:
        return {""}
    first = words[0]
    value = _UNITS.get(first, _TEENS.get(first, _TENS.get(first)))
    out = {f"{value}{rest}" for rest in _readings(words[1:])}
    if first in _TENS and len(words) > 1 and _UNITS.get(words[1], 0) > 0:
        pair = _TENS[first] + _UNITS[words[1]]
        out |= {f"{pair}{rest}" for rest in _readings(words[2:])}
    return out


def _card_sized(digits: str) -> bool:
    return len(digits) == 3 or (len(digits) == 4 and digits[0] != "0")


def _card_digits(run: list[Token], exists: Exists | None = None) -> str | None:
    """The card number a run of number words next to an answer says: the WHOLE run,
    read as exactly 3 digits (one written number of 3+ digits counts as is), or as 4
    digits when ``exists`` says that card is on the Deck ("ten eighty one" = 1081).

    A longer or mixed run is never cut down to a card inside it: "one two three four
    yes" is not card 234, and "six twenty seven six twenty nine yes" is not card 629
    (Astra's check F5, 7 Dec). Such a run is no answer at all; the words stay for the
    chat to ask about. The same goes for a run that reads as two cards that are both
    on the Deck. The other reading only ever blocks: it never answers a card itself."""
    if len(run) == 1 and run[0].word.isdigit():
        return run[0].word if len(run[0].word) >= 3 else None
    if any(t.word.isdigit() for t in run):
        return None
    words = [t.word for t in run]
    digits = digits_of(words)
    if digits is None:
        return None
    if "hundred" in words:
        return digits  # one reading only, always 3 digits
    if exists is None:
        return digits if len(digits) == 3 else None
    if len(words) > 4 or not _card_sized(digits):  # every word is at least one digit
        return None

    def real(number: str) -> bool:
        return exists(f"q{int(number)}")

    there = real(digits)
    others = _readings(words) - {digits}
    if there and any(_card_sized(other) and real(other) for other in others):
        return None
    # A 3-digit number with no such card stays an answer, as before: the fixed rules
    # then say the card isn't on the Deck. A 4-digit one must be there.
    return digits if there or len(digits) == 3 else None


def _letter(toks: list[Token], i: int) -> str | None:
    """The letter answer at token ``i`` (any lone letter a-h), or ``None``. A letter
    that starts the next answer ("B for five sixty") is not this number's."""
    tok = toks[i]
    if len(tok.word) != 1 or tok.word not in "abcdefgh":
        return None
    after = toks[i + 1] if i + 1 < len(toks) else None
    if after is not None and not tok.gap and after.word in _LINKS:
        return None
    return tok.word.upper()


def _clause_ends(toks: list[Token], i: int) -> bool:
    """Nothing but a pause (or the end) after token ``i``."""
    return i >= len(toks) - 1 or bool(toks[i].gap)


def _same_clause(toks: list[Token], i: int) -> bool:
    """Token ``i`` and the next one sit in one clause: at most a comma between them."""
    return i + 1 < len(toks) and toks[i].gap in ("", ",")


def _answer_after(toks: list[Token], i: int) -> tuple[str, int] | None:
    """The answer said from token ``i`` on (right after a number): (option, last token).
    It starts within :data:`_WINDOW` words, with nothing before it but "um" / "uh"."""
    j = i
    while j < i + _WINDOW - 1 and j < len(toks) and toks[j].word in _HESITATION:
        if not _same_clause(toks, j):
            return None
        j += 1
    if j >= len(toks):
        return None
    tok = toks[j]
    letter = _letter(toks, j)
    if letter is not None:
        return letter, _more_yes(toks, j)  # "six forty C, yeah"
    if tok.word in _YES_AFTER:
        return _yes(toks, j)
    if tok.word == "seen":
        end = j
    elif tok.word in ("i've", "ive") and j + 1 < len(toks) and toks[j + 1].word == "seen":
        end = j + 1
    elif tok.word == "i" and [t.word for t in toks[j + 1 : j + 3]] == ["have", "seen"]:
        end = j + 2
    elif tok.word == "no" and _clause_ends(toks, j):
        return DEFER, j
    else:
        return None
    if end + 1 < len(toks) and toks[end + 1].word == "it" and not toks[end].gap:
        end += 1  # "I've seen it"
    return SEEN, end


def _more_yes(toks: list[Token], i: int) -> int:
    """The last of the yes words that follow token ``i`` in its clause ("yes, yeah",
    "C, okay"). One that starts the next answer ("okay for six fifty") is left alone."""
    while _same_clause(toks, i) and toks[i + 1].word in _YES_AFTER | _HESITATION:
        if not toks[i + 1].gap and i + 2 < len(toks) and toks[i + 2].word in _LINKS:
            break
        i += 1
    return i


def _yes(toks: list[Token], i: int) -> tuple[str, int] | None:
    """A yes at token ``i``: the card's pick, the letter said right after it ("yes, a",
    "yeah, B": a letter always beats the yes), or ``None`` when nobody can tell."""
    if not toks[i].gap and i + 1 < len(toks) and toks[i + 1].word in _LINKS:
        return None  # "six forty yes to six fifty": whose yes?
    last = _more_yes(toks, i)
    if last + 1 >= len(toks):
        return YES, last
    nxt = toks[last + 1]
    same = _same_clause(toks, last)
    if same and nxt.word in _NOT_YES:
        return None  # "yeah, no"
    if len(nxt.word) != 1 or nxt.word not in "abcdefgh":
        return YES, last
    if not nxt.gap and last + 2 < len(toks) and toks[last + 2].word in _LINKS:
        return YES, last  # "six forty yes B for five sixty": the B is the next answer's
    if same:
        return nxt.word.upper(), last + 1
    return None  # "yes. A.": the pick, or that letter?


def _or_follows(toks: list[Token], i: int) -> bool:
    """ "six forty yes or no", "six twenty seven A or B": he has not picked."""
    return i + 1 < len(toks) and toks[i + 1].word == "or" and toks[i].gap in ("", ",")


def _runs(toks: list[Token]) -> list[tuple[int, int]]:
    """(first, last) of each run of number words; a pause ends a run."""
    out: list[tuple[int, int]] = []
    i = 0
    while i < len(toks):
        if not _is_number(toks[i]):
            i += 1
            continue
        j = i
        while j + 1 < len(toks) and not toks[j].gap:
            # "six hundred thirty one": "hundred" joins right after one unit, nowhere else.
            hundred = j == i and toks[j + 1].word == "hundred" and _UNITS.get(toks[i].word, 0) > 0
            if not hundred and not _is_number(toks[j + 1]):
                break
            j += 1
        out.append((i, j))
        i = j + 1
    return out


def _one_answer(options: list[str]) -> tuple[str, ...]:
    """What the answers said around one number come to: the one answer, the letter when
    the other is a yes ("Yeah, for five forty eight D"), or all of them when they are
    really different ("A for six forty B": nobody can tell, so never saved)."""
    said = tuple(dict.fromkeys(options))
    if len(said) == 2 and YES in said:
        other = said[0] if said[1] == YES else said[1]
        if other not in (SEEN, DEFER, EXPLAIN, SHOW_ME, _YOUR_CALL):
            return (other,)
    if said == (_YOUR_CALL,):
        return (YES,)
    return said


def choice_words(options: Sequence[object]) -> dict[str, str]:
    """A card's choice words from its Deck options: the one bold word each choice starts
    with (``{"k": "A", "text": "**Quiet** only at night"}`` -> ``{"quiet": "A"}``). A
    word two choices start with belongs to neither (never guessed)."""
    out: dict[str, str] = {}
    twice: set[str] = set()
    for option in options:
        if not isinstance(option, Mapping):
            continue
        letter, text = option.get("k"), option.get("text")
        if not isinstance(letter, str) or not isinstance(text, str):
            continue
        found = _BOLD_FIRST.match(text)
        if found is None:
            continue
        word = _word_key(found.group(1))
        if word in out:
            twice.add(word)
        out[word] = letter
    return {w: k for w, k in out.items() if w not in twice}


def _word_key(word: str) -> str:
    """How a choice word is compared: letters only, lower case, a crew name's listed
    mishearing as the name ("Rigil" is Rigel, ``voice_labels``)."""
    plain = "".join(ch for ch in word.lower() if ch.isalpha())
    return heard_as(plain) or plain


def _verb_at(toks: list[Token], i: int) -> tuple[str, int] | None:
    """(answer, last token) when "skip" / "explain" / "show me" / "your call (on)"
    starts at token ``i`` and runs straight on (no pause inside it)."""
    for words, option in (*_VERBS.items(), (("your", "call"), _YOUR_CALL)):
        end = i + len(words) - 1
        if end >= len(toks) or tuple(t.word for t in toks[i : end + 1]) != words:
            continue
        if any(t.gap for t in toks[i:end]):
            continue
        on = end + 1 < len(toks) and toks[end + 1].word == "on" and not toks[end].gap
        if option == _YOUR_CALL and on:
            end += 1  # "your call on six two seven"
        return option, end
    return None


def _trying_at(toks: list[Token], i: int) -> int | None:
    """The last token of "trying" / "let's try (it)" starting at token ``i``, or ``None``."""
    for words in _TRYING:
        end = i + len(words) - 1
        if end >= len(toks) or tuple(t.word for t in toks[i : end + 1]) != words:
            continue
        if any(t.gap for t in toks[i:end]):
            continue
        if end + 1 < len(toks) and toks[end + 1].word in _TRYING_TAIL and not toks[end].gap:
            end += 1
        return end
    return None


def _read(
    text: str,
    toks: list[Token],
    exists: Exists | None,
    choices: Choices | None = None,
    verbs: bool = False,
    trying: bool = False,
) -> list[Spoken]:
    """Every number in ``toks`` with an answer said next to it, in order: the answer
    after it ("Six twenty seven, yes", "question four nine four A", "677 no") or before
    it with "for" / "to" ("A for five o two, five o three"). Whether that is an answer
    he gave is not judged here (:func:`only_answers` does). A number with two different
    answers around it comes back with both."""
    runs = _runs(toks)
    by_start = {first: (first, last) for first, last in runs}
    found: dict[int, list[tuple[str, int, int, str]]] = {}  # first token -> answers
    digits_at: dict[int, str] = {}

    def keep(first: int, last: int, option: str, lo: int, hi: int, doubt: str = "") -> bool:
        if first not in digits_at:
            digits = _card_digits(toks[first : last + 1], exists)
            if digits is None:
                return False
            digits_at[first] = digits
        found.setdefault(first, []).append((option, lo, hi, doubt))
        return True

    for first, last in runs:
        if toks[last].gap not in ("", ","):
            continue
        picked = _answer_after(toks, last + 1)
        doubt = ""
        if picked is None and choices is not None and last + 1 < len(toks):
            digits = _card_digits(toks[first : last + 1], exists)
            word = toks[last + 1]
            key = _word_key(word.word)
            letter = None
            if digits is not None:
                letter = choices(f"q{int(digits)}").get(key)
            if letter is not None:
                picked = letter, last + 1  # "six two seven, quiet"
                if key != "".join(ch for ch in word.word if ch.isalpha()):
                    doubt = f"\u201c{word.raw}\u201d as {key.capitalize()}"  # mix-up list
        if picked is not None and not _or_follows(toks, picked[1]):
            keep(first, last, picked[0], first, picked[1], doubt)

    for i in range(len(toks) if verbs else 0):
        verb = _verb_at(toks, i)
        if verb is None or toks[verb[1]].gap not in ("", ","):
            continue
        option, j = verb[0], verb[1] + 1
        while j < len(toks) and toks[j].word in _NOUNS and not toks[j].gap:
            j += 1
        run = by_start.get(j)
        while run is not None:  # "skip six two seven and six three oh"
            first, last = run
            if not keep(first, last, option, i, last):
                break
            after = last + 1
            if toks[last].gap not in ("", ",") or after >= len(toks):
                break
            if toks[after].word == "and" and not toks[after].gap:
                after += 1
            elif toks[last].gap != ",":
                break
            run = by_start.get(after)

    for i, tok in enumerate(toks):
        option = YES if tok.word in _YES_WORDS else None
        if option is None and len(tok.word) == 1 and tok.word in "abcdefgh":
            option = tok.word.upper()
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
            if not keep(first, last, option, i, last):
                break
            if toks[last].gap != ",":
                break
            run = by_start.get(last + 1)

    out: list[Spoken] = []
    for first, answers in found.items():
        lo = min(a[1] for a in answers)
        hi = max(a[2] for a in answers)
        end = _trying_at(toks, hi + 1) if trying else None
        tried = end is not None
        if end is not None:
            hi = end  # "six two seven A, trying"
        out.append(
            Spoken(
                card=f"q{int(digits_at[first])}",
                options=_one_answer([a[0] for a in answers]),
                start=toks[lo].start,
                end=toks[hi].end,
                said=text[toks[lo].start : toks[hi].end],
                trying=tried,
                doubt=next((a[3] for a in answers if a[3]), ""),
            )
        )
    return sorted(out, key=lambda s: s.start)


def only_answers(
    text: str,
    *,
    exists: Exists | None = None,
    choices: Choices | None = None,
    verbs: bool = False,
    trying: bool = False,
) -> list[Spoken] | None:
    """The answers when a short message is nothing but spoken card answers
    ("Six twenty seven, yes.", "yes to six twenty-two and B for five sixty"): every
    word is a number, its answer or a filler, every number has its answer, and the only
    punctuation is plain pauses (no "$", quote mark, "?" or "1,234"). ``None`` for
    anything else, and when one card is given two different answers ("six forty A, six
    forty B"): then nothing in the message is saved.

    ``exists`` tells whether a card is on the Deck; with it a spoken 4-digit number
    answers its card ("ten eighty one A"), without it only 3 digits count. ``choices``
    (a card's bold choice words) lets "six two seven, quiet" answer; ``verbs`` reads
    "skip / your call / explain / show me six two seven" (EXPLAIN and SHOW_ME are
    requests, never saved); ``trying`` reads "six two seven A, trying" (only a pick can
    be tried)."""
    toks = tokens(text)
    if not _plain_message(text, toks):
        return None
    answers = _read(text, toks, exists, choices, verbs, trying)
    if not answers:
        return None
    covered = [(a.start, a.end) for a in answers]
    for tok in toks:
        if any(lo <= tok.start < hi for lo, hi in covered):
            continue
        if tok.word not in _FILLER:
            return None
    picked: dict[str, Spoken] = {}
    for answer in answers:
        earlier = picked.setdefault(answer.card, answer)
        if len(answer.options) != 1 or earlier.options != answer.options:
            return None
        if answer.trying and answer.options[0] in _NOT_TRIED:
            return None  # "six two seven no, trying": nothing to try
        if earlier.trying != answer.trying:
            return None
    return list(picked.values())


def find(
    text: str,
    *,
    exists: Exists | None = None,
    choices: Choices | None = None,
    verbs: bool = False,
    trying: bool = False,
) -> list[Spoken]:
    """The card answers the fixed rule saves from ``text``: those of a message that is
    nothing but answers (:func:`only_answers`), and none from any other message."""
    return only_answers(text, exists=exists, choices=choices, verbs=verbs, trying=trying) or []


def _plain_message(text: str, toks: list[Token]) -> bool:
    """Short, and nothing but words and plain pauses (no "$", quote, "?" or "1,234")."""
    if not text.strip() or len(text) > MAX_ONLY_CHARS or _INSIDE_A_NUMBER.search(text):
        return False
    at = 0
    for tok in toks:
        if not _PLAIN.fullmatch(text, at, tok.start):
            return False
        at = tok.end
    return bool(_PLAIN.fullmatch(text, at))


def yes_except(text: str, *, exists: Exists | None = None) -> tuple[str, ...] | None:
    """The cards he leaves open when the whole message is "yes except <numbers>"
    ("Yes, except six two seven and six three oh.", "yes to all except 627, 630", "yes
    to the rest except six twenty seven"). ``None`` for anything else: a word that is
    not part of that ("yes except six two seven is wrong"), a number that is no card
    ("yes except for dinner"), punctuation that is not a pause."""
    toks = tokens(text)
    if not _plain_message(text, toks):
        return None
    i = 0
    while i < len(toks) and toks[i].word in _EXCEPT_LEAD:
        i += 1
    if i < len(toks) and toks[i].word in _YES_AFTER:
        i += 1
    elif i >= len(toks) or toks[i].word != "everything":
        return None
    while i < len(toks) and toks[i].word in _EXCEPT_ALL:
        i += 1
    if i >= len(toks) or toks[i].word not in ("except", "but"):
        return None
    i += 1
    if i < len(toks) and toks[i].word == "for":
        i += 1
    by_start = {first: last for first, last in _runs(toks)}
    cards: list[str] = []
    while True:
        while i < len(toks) and toks[i].word in _NOUNS:
            i += 1
        last = by_start.get(i)
        if last is None:
            return None
        digits = _card_digits(toks[i : last + 1], exists)
        if digits is None:
            return None
        cards.append(f"q{int(digits)}")
        i = last + 1
        if i >= len(toks):
            return tuple(dict.fromkeys(cards))
        if toks[i].word == "and":
            i += 1
        elif toks[last].gap != ",":
            return None


def in_talk(text: str, *, exists: Exists | None = None) -> list[Spoken]:
    """Every number in ``text`` with an answer said next to it, wherever it sits in their
    talk ("... the bigger headline. Six twenty seven, yes. And then ..."). Only for
    telling where their words belong (the sorter's safety net): a time or a price reads
    the same, so what this finds is NEVER written on a card."""
    return _read(text, tokens(text), exists)


def _cards_of(run: list[Token]) -> list[str]:
    """Every card one run of number words might name: each way it reads as 3 or 4 digits
    ("six twenty seven": 627 and 6207). A written number counts as it stands, unless
    another sits right beside it."""
    words = [t.word for t in run]
    if len(run) == 1 and run[0].word.isdigit():
        read = {run[0].word}
    elif any(w.isdigit() for w in words) or len(words) > 4:
        return []
    elif "hundred" in words:
        read = {digits_of(words) or ""}
    else:
        read = _readings(words)
    return [f"q{n}" for n in sorted(int(d) for d in read if d and _card_sized(d))]


def numbers(text: str) -> list[str]:
    """Every card a run of number words in ``text`` might name ("ten eighty one":
    ``q1081``), so a caller can look them up before asking :func:`in_talk` or
    :func:`named`."""
    toks = tokens(text)
    out: list[str] = []
    for first, last in _runs(toks):
        out.extend(_cards_of(toks[first : last + 1]))
    return list(dict.fromkeys(out))


def named(text: str, *, exists: Exists) -> list[Named]:
    """Every number in ``text`` that reads as a card on the Deck, said or written, with
    any punctuation around it, and the words after it: up to :data:`NAMED_WORDS`, to the
    end of the sentence they are in ("Question one zero three two. A. And then ..." is
    card 1032 and "A"). A written number inside a bigger one ("$1,640") is none.

    For the sorter's safety net only: it tells which of their words may be a card answer,
    so that a chat reads them. It reads no answer and saves nothing."""
    toks = tokens(text)
    out: list[Named] = []
    for first, last in _runs(toks):
        cards = tuple(c for c in _cards_of(toks[first : last + 1]) if exists(c))
        around = text[max(toks[first].start - 2, 0) : toks[last].end + 2]
        if not cards or (toks[first].word.isdigit() and _INSIDE_A_NUMBER.search(around)):
            continue  # no such card, or part of a bigger written number ("1,640", "6.640")
        j = last
        while j + 1 < len(toks) and j - last < NAMED_WORDS:
            j += 1
            if any(mark in toks[j].gap for mark in ".!?…"):
                break
        after = toks[last + 1].start if j > last else toks[last].end
        out.append(Named(cards, toks[first].start, toks[last].end, after, toks[j].end))
    return out


@dataclass(frozen=True)
class Clause:
    """Their words about one card number (q1693 A, 12 Dec 2026), copied exactly from their
    text (``text[start:end]``). From the number, or from the start of its sentence when
    that is a few words before it ("Yes, your recommendation for two zero six four."),
    or an answer said just before it ("A for six forty"); to the end of :class:`Named`'s
    words, never into the next card's: a run-on sentence is cut at the next card's
    number, else at the last sentence end before it. Only where their words go; nothing is
    saved from it."""

    cards: tuple[str, ...]  #: every card the number reads as that is on the Deck
    start: int
    end: int
    #: Surely a card: said in words as one 4-digit card (their cards passed q1000 on 7 Dec),
    #: or a shorter / written one with an answer read next to it or "card"/"question"
    #: just before it. A bare 3-digit or written number is often a price or a count.
    sure: bool


def _card_noun(text: str, start: int) -> int | None:
    """ "card six forty", "Question 1032": where the card noun right before the number
    starts (only spaces between them), else ``None``."""
    before = tokens(text[:start])
    if not before or before[-1].word not in _NOUNS or before[-1].gap:
        return None
    return before[-1].start


#: A sentence end in their words, with the spaces after it.
_SENTENCE_GAP = re.compile(r"[.!?…]+[\"')\]”’]*\s+")


def _last_sentence_start(text: str, lo: int, hi: int) -> int | None:
    """Where the last sentence that starts in ``text[lo:hi]`` starts, else ``None``."""
    found = None
    for m in _SENTENCE_GAP.finditer(text, lo, hi):
        found = m.end()
    return found


def clauses(text: str, *, exists: Exists) -> list[Clause]:
    """Every number in ``text`` that names a card on the Deck (:func:`named`), each with
    their words about it, cut before the next card's words. For routing only: the sorter
    sends each sure clause to the chat that owns the card, and the route check lets a
    clause pass even when cut from the middle of a run-on sentence."""
    names = named(text, exists=exists)
    answers = [s for s in in_talk(text, exists=exists) if exists(s.card)]
    spans: list[tuple[int, int, bool]] = []
    for k, name in enumerate(names):
        noun = _card_noun(text, name.start)
        start, end, answered = name.start if noun is None else noun, name.upto, False
        floor = names[k - 1].end if k else 0
        for said in answers:
            if said.start <= name.start < said.end:
                end, answered = max(end, said.end), True
                if said.start >= floor:  # "Yes to 2057, 2058": the "yes" is 2057's
                    start = min(start, said.start)
        lead = _last_sentence_start(text, floor, start)
        if lead is None and not k:
            lead = 0
        if lead is not None and len(tokens(text[lead:start])) <= NAMED_WORDS:
            start = min(start, lead)  # "Yes, your recommendation for two zero six four."
        spans.append((start, end, answered))
    out: list[Clause] = []
    for i, (name, (start, end, answered)) in enumerate(zip(names, spans, strict=True)):
        if out:
            start = max(start, names[i - 1].end)
        if i + 1 < len(names):
            end = min(end, spans[i + 1][0], names[i + 1].start)
            stop = _last_sentence_start(text, name.end, names[i + 1].start)
            if stop is not None:
                end = min(end, stop)
        words = text[start:end]
        trimmed = words.rstrip()
        while trimmed and trimmed[-1] in ",;:-–—":  # a pause before the next card's words
            trimmed = trimmed[:-1].rstrip()
        lead = len(trimmed) - len(trimmed.lstrip(" \t\n,;:-–—"))
        start += lead  # a pause after the card before it
        end = start + len(trimmed) - lead
        while end < len(text) and text[end] in ".!?…" and trimmed == words.rstrip():
            end += 1  # their full stop after the answer ("Two zero zero one A.")
        spoken = not any(ch.isdigit() for ch in text[name.start : name.end])
        four = len(name.cards) == 1 and int(name.cards[0][1:]) >= 1000
        sure = (spoken and four) or answered or _card_noun(text, name.start) is not None
        out.append(Clause(name.cards, start, end, sure))
    return out
