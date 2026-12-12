"""The owner's card answers in a voice message, saved on their cards right away (12 Dec 2026).

The owner, 12 Dec 05:02: "I've already answered these, but one of the sessions was still
working on that, so that's why the cards didn't go away." Their answers inside a voice
message went to the chat owning each card (card-routing, q1693 A) and waited until that
chat got to them; meanwhile the card looked unanswered and he said it twice. (9 Dec: an
answer said once is final, saved as said.)

Now each card he talks about is saved the moment the message is read, before any piece
is sent, the way Atlas saved them by hand that day. Their words about a card are the
card's clause (``spoken_cards.clauses``, found by :func:`ultraplan_sorters.card_owners`):

- a clear single letter (A-H) right after the card number, one the card offers: that
  option ("two one nine five A", "I like two zero five five. C.");
- "yes" right after the number (or as their whole next sentence), a yes said to it ("yes to
  two zero five seven") or "your recommendation": the card's marked pick, one letter or
  several (The owner, 9 Dec: a plain yes = the marked pick); a letter after the yes beats it;
- anything else he said about it: a text answer, their exact words, to the end of their
  sentence. "Okay for two zero three seven" is how he starts on a card, not a yes, and
  "but", "or", "not", "maybe" ... make a pick their words instead.

Only a card still waiting on them is written (open, reopened or deferred): an answered
card is never overwritten. A number with nothing said about it, a card number that reads
as two cards, a card on two tabs, "no" / "seen" right after the number and a question
about the card ("explain two one nine five", "two one nine five, what does that mean?")
save nothing here (the chat owning the card reads their words, as before).

Written through the Deck's own ``server.mjs patch`` (:class:`deck_cards.DeckWriter`, the
same call as the plan-mode skill's ``deck.py patch``; the Deck validates it). A save
that fails is logged and changes nothing else: the piece still goes to the chat.

On whenever the fixed rules have a Deck to write to; ``CCDB_CARD_ANSWERS_SAVED_NOW=off``
turns it off.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import spoken_cards, ultraplan_rules

if TYPE_CHECKING:
    from .ultraplan_sorters import CardOwner

logger = logging.getLogger(__name__)

ENV = "CCDB_CARD_ANSWERS_SAVED_NOW"
_OFF = frozenset({"0", "off", "false", "no"})

OPTION = "option"  #: the letter he said
PICK = "pick"  #: "yes" / "your recommendation": the card's marked pick
TEXT = "text"  #: their exact words

#: The note on the card beside the answer.
NOTE = "Saved right away from your voice message in Ultraplan: “{words}”"
TEXT_NOTE = "Saved right away from your voice message in Ultraplan, in your words."

_LETTERS = "abcdefgh"
_HESITATION = frozenset({"um", "uh"})
#: "card" / "question" before the number: no words about the card.
_NOUNS = frozenset({"card", "question", "number", "q"})
#: A yes right after the number takes the pick ("okay" / "sure" are often filler: no).
_YES = frozenset({"yes", "yeah", "yep", "yup"})
#: Words that make a pick more than a plain pick: their words are saved instead.
_UNSURE = frozenset(
    {
        "no",
        "not",
        "nope",
        "nah",
        "don't",
        "dont",
        "but",
        "except",
        "instead",
        "or",
        "wait",
        "maybe",
        "unless",
        "rather",
        "actually",
    }
)
_YOUR_PICK = re.compile(
    r"\byour\s+(?:recommendation|recommendations|rec|recs|pick|call)\b"
    r"|\bwhat\s+you\s+recommend\b",
    re.IGNORECASE,
)
#: A text answer goes on to the end of their sentence, at most this many words further.
MORE_WORDS = 30
_SENTENCE_END = re.compile(r"[.!?\u2026]+")
#: Words before the number that ask about the card instead of answering it ("explain
#: two one nine five", "show me ...", "skip ...", "what is ..."): nothing is saved.
_ASKS = frozenset(
    {
        "explain",
        "show",
        "skip",
        "what",
        "what's",
        "whats",
        "why",
        "how",
        "tell",
        "remind",
        "which",
        "repeat",
    }
)
#: What spoken_cards reads right after a number that is no answer to save here.
_NOT_SAVED = frozenset(
    {spoken_cards.DEFER, spoken_cards.SEEN, spoken_cards.EXPLAIN, spoken_cards.SHOW_ME}
)


def enabled() -> bool:
    return os.environ.get(ENV, "").strip().lower() not in _OFF


@dataclass(frozen=True)
class Saved:
    """One card answer written on the Deck."""

    card: str  #: ``q2195``
    folder: str  #: the tab's project folder
    kind: str  #: :data:`OPTION`, :data:`PICK` or :data:`TEXT`
    option: str  #: the letter(s) saved ("A", "A+C"; ``""`` for a text answer)
    words: str  #: their words about the card, exactly as said


@dataclass(frozen=True)
class _Read:
    kind: str
    options: tuple[str, ...] = ()


def read(
    text: str,
    owner: CardOwner,
    hit: ultraplan_rules.CardHit,
    known: frozenset[str] = frozenset(),
    pick: tuple[str, ...] | None = None,
) -> _Read | None:
    """What he said about card ``hit`` in ``text[owner.start:owner.end]``: an option, the
    pick, their words, or ``None`` when he said nothing about it, asked about it, or said
    "no" / "seen" (the chat owning the card reads those).
    ``known``: every card named in ``text`` ("yes to 2194, 2196" reads across them);
    ``pick``: the card's marked pick (default: ``hit.rec``)."""
    on_deck = known | set(owner.cards)
    if pick is None:
        pick = (hit.rec,) if hit.rec else ()
    words = text[owner.start : owner.end]
    names = [
        n
        for n in spoken_cards.named(text, exists=on_deck.__contains__)
        if owner.start <= n.start < owner.end and set(n.cards) & set(owner.cards)
    ]
    if not names:
        return None
    number = names[0]
    stop = _SENTENCE_END.search(text, number.end, owner.end)
    own_end = stop.end() if stop is not None else owner.end
    lead = [t for t in _toks(text, owner.start, number.start) if t.word not in _NOUNS]
    own = _toks(text, number.end, own_end)  # the rest of the number's own sentence
    after = _toks(text, number.end, owner.end)  # to the end of their words about the card
    talk = [
        s
        for s in spoken_cards.in_talk(text, exists=on_deck.__contains__)
        if s.start <= number.start < s.end and s.card == hit.card
    ]
    if any(set(s.options) & _NOT_SAVED for s in talk if s.start >= number.start):
        return None  # "two one nine five no": skip for now
    if "?" in text[number.end : own_end] or any(t.word in _ASKS for t in lead):
        return None  # "explain two one nine five", "... two one nine five, what is it?"
    # A yes or a letter said to it before, its sentence ending there ("Yes to 2057, 2058",
    # "B for 2027."). "Okay for 2037" is how he starts talking about a card: not a yes.
    linked = {
        s.options
        for s in talk
        if s.start < number.start
        and len(s.options) == 1
        and (s.options != (spoken_cards.YES,) or _first_word(s.said) in _YES)
    }
    unsure = any(t.word in _UNSURE for t in (*lead, *after))
    if not own and len(linked) == 1 and not unsure:
        return _of(next(iter(linked))[0], hit, pick)
    if "?" in words:
        return None  # a question about it said next: the chat's to read
    if not lead and not after:
        return None  # only the number
    at = _pick_at(after)
    if at is not None:
        if unsure or _other_letter(after[at + 1 :]):
            return _Read(TEXT)
        return _of(after[at].word.upper(), hit, pick)
    if unsure or _other_letter(after):
        return _Read(TEXT)
    if _yes_at_start(text, number.end, after) or _YOUR_PICK.search(words):
        return _of(spoken_cards.YES, hit, pick)
    return _Read(TEXT)


def _toks(text: str, lo: int, hi: int) -> list[spoken_cards.Token]:
    """Their words in ``text[lo:hi]`` without "um" / "uh" (positions from ``lo``)."""
    return [t for t in spoken_cards.tokens(text[lo:hi]) if t.word not in _HESITATION]


def _first_word(words: str) -> str:
    toks = spoken_cards.tokens(words)
    return toks[0].word if toks else ""


def _of(option: str, hit: ultraplan_rules.CardHit, pick: tuple[str, ...]) -> _Read:
    """A letter or yes read for ``hit``: saved as such when the card has it, else their words."""
    if option == spoken_cards.YES:
        return _Read(PICK, pick) if pick else _Read(TEXT)
    if option in hit.options:
        return _Read(OPTION, (option,))
    return _Read(TEXT)


def _right_after(text: str, lo: int, tok: spoken_cards.Token) -> bool:
    """Nothing but spaces or a comma between ``lo`` (the number's end) and ``tok``."""
    return text[lo : lo + tok.start].strip() in ("", ",")


def _clear_letter(toks: list[spoken_cards.Token], i: int) -> bool:
    """``toks[i]`` is one clear pick: "A", "C, go ahead", "B is fine", "a yeah". An "a"
    with a word right after it is the word "a" ("a bit bigger", "A bit more")."""
    if i >= len(toks) or len(toks[i].word) != 1 or toks[i].word not in _LETTERS:
        return False
    tok = toks[i]
    nxt = toks[i + 1] if i + 1 < len(toks) else None
    if tok.word == "a" and not (nxt is None or tok.gap or nxt.word in _YES):
        return False
    # "A and C", "A or B", "A for ...", "A plus C": not one clear pick.
    return nxt is None or bool(tok.gap) or nxt.word not in ("and", "or", "to", "for", "plus")


def _pick_at(after: list[spoken_cards.Token]) -> int | None:
    """Where in ``after`` their clear letter is: right after the number ("two one nine five
    A", "I like 2055. C."), or right after a yes ("yes, A", "2215. Yes, A.": a letter
    beats the yes)."""
    if _clear_letter(after, 0):
        return 0
    if (
        len(after) > 1
        and after[0].word in _YES
        and after[0].gap in ("", ",")
        and _clear_letter(after, 1)
    ):
        return 1
    return None


def _yes_at_start(text: str, lo: int, after: list[spoken_cards.Token]) -> bool:
    """A yes right after the number ("two one nine four yes go ahead", "2073, yeah"), or a
    yes that is their whole next sentence ("Two one three one. Yes.")."""
    if not after or after[0].word not in _YES:
        return False
    if _right_after(text, lo, after[0]):
        return True
    return len(after) == 1 or any(mark in after[0].gap for mark in ".!?\u2026")


def _other_letter(toks: list[spoken_cards.Token]) -> bool:
    """Another pick said in these words ("B for now, then C", "D for A.")."""
    for k, tok in enumerate(toks):
        if len(tok.word) != 1 or tok.word not in _LETTERS:
            continue
        if tok.word != "a" or (tok.raw == "A" and (tok.gap or k == len(toks) - 1)):
            return True
    return False


def _cards_from_rules() -> Any:
    rules = ultraplan_rules.current()
    return None if rules is None else rules.cards


def save(text: str, owners: Sequence[CardOwner], cards: Any) -> list[Saved]:
    """Save every card answer in ``text`` (``owners``: its card clauses) on its card.

    ``cards``: the Deck (``find_card``, ``answer_card``, ``patch_card``), ``None`` = none.
    Never raises; returns what was written."""
    if cards is None or not owners or not enabled():
        return []
    by_card: dict[str, list[CardOwner]] = {}
    for owner in owners:
        if len(owner.cards) == 1 and owner.end > owner.start:
            by_card.setdefault(owner.cards[0], []).append(owner)
    out: list[Saved] = []
    for card, said in by_card.items():
        try:
            done = _save_one(text, card, said, cards, owners)
        except Exception:
            logger.warning("Card answer for %s not saved", card, exc_info=True)
            continue
        if done is not None:
            out.append(done)
    if out:
        logger.info(
            "Card answers saved right away: %s",
            ", ".join(f"{s.card} {s.option or 'their words'}" for s in out),
        )
    return out


def _sentence_end(text: str, owner: CardOwner, owners: Sequence[CardOwner]) -> int:
    """Where their words about the card end for a text answer: the clause, carried on to
    the end of their sentence when it was cut short ("... free shipping this weekend only,
    in big letters."), never into the next card's words nor past :data:`MORE_WORDS`."""
    end = owner.end
    if text[owner.start : end].rstrip().endswith((".", "!", "?", "\u2026")):
        return end
    upto = min((o.start for o in owners if o.start >= end), default=len(text))
    stop = _SENTENCE_END.search(text, end, upto)
    cut = stop.end() if stop is not None else upto
    if len(spoken_cards.tokens(text[end:cut])) > MORE_WORDS:
        return end
    return end + len(text[end:cut].rstrip())


def _pick_of(cards: Any, hit: ultraplan_rules.CardHit) -> tuple[str, ...]:
    """The card's marked pick: one letter, or several ("rec": {"options": ["A", "C"]})."""
    if hit.rec:
        return (hit.rec,)
    get = getattr(cards, "card", None)
    found = get(hit.card) if get is not None else None
    rec = found[1].get("rec") if found else None
    letters = rec.get("options") if isinstance(rec, dict) else None
    if not isinstance(letters, list) or not letters:
        return ()
    if not all(isinstance(k, str) and k in hit.options for k in letters):
        return ()
    return tuple(dict.fromkeys(letters))


def _save_one(
    text: str, card: str, said: list[CardOwner], cards: Any, owners: Sequence[CardOwner]
) -> Saved | None:
    hits = cards.find_card(card)
    if len({h.folder for h in hits}) != 1:
        return None  # not on the Deck, or on two tabs: nobody can tell which
    hit = hits[0]
    if hit.status not in ultraplan_rules.WAITING:
        return None  # answered already: never overwritten
    known = frozenset(c for o in owners for c in o.cards)
    pick = _pick_of(cards, hit)
    reads = [(o, r) for o in said if (r := read(text, o, hit, known, pick)) is not None]
    if not reads:
        return None
    # Said twice with two different answers: both, in their words.
    words = " … ".join(text[o.start : o.end].strip() for o, _ in reads)
    answer = reads[0][1] if len({r for _, r in reads}) == 1 else _Read(TEXT)
    if answer.kind == TEXT:
        words = " \u2026 ".join(
            text[o.start : _sentence_end(text, o, owners)].strip() for o, _ in reads
        )
        cards.patch_card(
            Path(hit.session),
            {
                "id": hit.card,
                "status": "answered",
                "answer": {"kind": "text", "text": words},
                "thread": [{"who": "agent", "text": TEXT_NOTE}],
            },
        )
    else:
        cards.answer_card(hit, answer.options, NOTE.format(words=words))
    return Saved(hit.card, hit.folder, answer.kind, "+".join(answer.options), words)


async def save_now(text: str, owners: Sequence[CardOwner], cards: Any = None) -> list[Saved]:
    """:func:`save` off the event loop, with the live fixed rules' Deck by default.
    Never raises: a failed save leaves the card as it was and the piece still goes."""
    try:
        deck = cards if cards is not None else _cards_from_rules()
        if deck is None or not owners:
            return []
        return await asyncio.to_thread(save, text, list(owners), deck)
    except Exception:
        logger.warning("Card answers not saved", exc_info=True)
        return []
