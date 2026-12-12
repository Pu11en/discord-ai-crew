"""Answers he is trying: "six two seven A, trying" brings the card back in 3 days.

The owner (9 Dec 2026, q653 A): "Answered A, marked trying; the card comes back after a few
days of real use." The word "trying" (or "let's try") after a spoken answer
(:mod:`spoken_cards`) saves the answer as usual and marks the card ``trying: true`` with
a ``come_back`` date 3 days later (:func:`mark_fields`, written by the fixed rules).

The comeback check (:func:`reopen_due`) runs with the day's first Ultraplan message, the
same moment the morning card is given (``morning_card.greet``), so a card only comes
back while he is using the bot. A due card is reopened the plan-mode way (status
``reopened``, answer removed) with one thread line: "You were trying A: keep it?". The
tried letter becomes the card's pick, so "six two seven, yes" keeps it (yes is always
the pick). The trying mark goes with it, so it comes back once; saying "trying" again
starts 3 more days.

Cards are only changed through the Deck's own ``patch`` (``DeckWriter.patch_card``).
Off unless ``CCDB_TRYING_READBACK=on`` (the same setting turns on the short read-back
after a spoken round in :mod:`ultraplan_rules`).
"""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
import os
from collections.abc import Mapping
from typing import Any

logger = logging.getLogger(__name__)

ENV = "CCDB_TRYING_READBACK"
#: How long a tried answer stands before its card comes back.
DAYS = 3
_ON = frozenset({"1", "on", "true", "yes"})


def enabled(env: Mapping[str, str] | None = None) -> bool:
    return (env if env is not None else os.environ).get(ENV, "").strip().lower() in _ON


def today() -> dt.date:
    return dt.date.today()


def come_back(day: dt.date) -> dt.date:
    """The day a card tried on *day* comes back."""
    return day + dt.timedelta(days=DAYS)


def when(day: dt.date) -> str:
    """``Sat 12 Dec``."""
    return f"{day:%a} {day.day} {day:%b}"


def saved_note(letters: str, back: dt.date) -> str:
    """The card's thread line when a tried answer is saved."""
    return (
        f"From your message in Ultraplan: {letters}, marked trying; this card comes back "
        f"{when(back)}, after a few days of real use."
    )


def mark_fields(card: str, back: dt.date) -> dict[str, object]:
    """The patch that marks *card* as tried until *back*."""
    return {"id": card, "trying": True, "come_back": back.isoformat()}


#: The pick's reason on a tried card that came back ("yes" keeps what he tried).
KEEP_WHY = "What you were trying; yes keeps it."


def _letters(card: Mapping[str, object]) -> list[str]:
    """The letters of the card's answer (``["A"]``, ``["A", "C"]``); none for a text one."""
    answer = card.get("answer")
    if not isinstance(answer, Mapping):
        return []
    many = answer.get("options")
    if isinstance(many, list):
        return [o for o in many if isinstance(o, str) and o]
    one = answer.get("option")
    return [one] if isinstance(one, str) and one else []


def tried(card: Mapping[str, object]) -> str:
    """What he was trying, from the card's answer (``A``, ``A and C``)."""
    letters = _letters(card)
    if letters:
        return letters[0] if len(letters) == 1 else f"{', '.join(letters[:-1])} and {letters[-1]}"
    answer = card.get("answer")
    text = answer.get("text") if isinstance(answer, Mapping) else None
    return text.strip() if isinstance(text, str) and text.strip() else "this"


def is_due(card: Mapping[str, object], day: dt.date) -> bool:
    """An answered card marked trying whose day to come back has come."""
    if card.get("trying") is not True or card.get("status") != "answered":
        return False
    back = card.get("come_back")
    try:
        return isinstance(back, str) and dt.date.fromisoformat(back) <= day
    except ValueError:
        return False


def reopen_fields(card: Mapping[str, object]) -> dict[str, object]:
    """The patch that brings a tried card back (plan-mode reopen: answer removed); the
    tried letters become the pick, so a yes keeps them."""
    fields: dict[str, object] = {
        "id": card.get("id"),
        "status": "reopened",
        "answer": None,
        "trying": None,
        "come_back": None,
        "thread": [{"who": "agent", "text": f"You were trying {tried(card)}: keep it?"}],
    }
    letters = _letters(card)
    if len(letters) == 1:
        fields["rec"] = {"option": letters[0], "why": KEEP_WHY}
    elif letters:
        fields["rec"] = {"options": letters, "why": KEEP_WHY}
    return fields


def reopen_due(deck: Any, day: dt.date) -> list[str]:
    """Reopen every card on every tab whose tried answer is due on *day*; their ids.

    *deck* is the Deck writer (``DeckWriter``): its tab reader and its ``patch_card``.
    A card the Deck refuses is logged and left as it is (it is tried again next day)."""
    reopened: list[str] = []
    seen: set[str] = set()
    for session, state in deck._all_sessions():
        questions = state.get("questions")
        for card in questions if isinstance(questions, list) else []:
            if not isinstance(card, dict) or not is_due(card, day):
                continue
            card_id = str(card.get("id") or "")
            if not card_id or card_id in seen:
                continue
            seen.add(card_id)
            try:
                deck.patch_card(session, reopen_fields(card))
            except Exception:
                logger.warning("Trying cards: %s not reopened", card_id, exc_info=True)
                continue
            reopened.append(card_id)
    return reopened


def writer_from_env() -> Any:
    from .deck_cards import writer_from_env as make

    return make()


async def reopen_due_now(day: dt.date) -> list[str]:
    """The day's comeback check (with the morning card). Never raises; off by default."""
    if not enabled():
        return []
    try:
        deck = writer_from_env()
        if deck is None:
            return []
        reopened = await asyncio.to_thread(reopen_due, deck, day)
    except Exception:
        logger.warning("Trying cards: comeback check skipped", exc_info=True)
        return []
    if reopened:
        logger.info("Trying cards: reopened %s", ", ".join(reopened))
    return reopened
