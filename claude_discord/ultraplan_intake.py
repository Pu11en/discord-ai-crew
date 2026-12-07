"""Ultraplan's small door: a quick ✅, catch-up after a restart, one door for other sources.

Off unless ``CCDB_ULTRAPLAN_INTAKE=on`` (and Ultraplan is on). The owner, 5 Dec 2026:
"why we need to save messages?" Discord already keeps every message, so nothing
is saved here (design/plan-mode-20261203/research/intake-door-simple-note.txt):

1. Tick: each new Ultraplan message from the owner gets a ✅ within a second, before any
   model call.
2. Catch-up (V2): the last 50 Ultraplan messages are read, oldest first, and every
   one whose id is not on the handled list (ids only, in the settings table) is
   handed on; on start, every 60 s and when the AI is back. One lane: a new
   message waits behind older unhandled ones.
3. ``POST /api/ultraplan/intake`` posts the text into the Ultraplan chat as a
   labelled bot message ("From voice: ...", their exact words), which then goes
   the same way as a typed message (same category rule).
4. AI away: the ✅ plus one reply "got it, will sort when the AI is back"; catch-up
   hands it on once the AI is back.

The "intake id" the sorters part keys on is the Discord message id of their message
(or of the labelled door message).
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Mapping
from typing import Any

from . import ultraplan

ENV = "CCDB_ULTRAPLAN_INTAKE"
#: Settings key: any non-empty value means "the AI is away" (nothing is handled).
AI_AWAY_KEY = "ultraplan_intake_ai_away"
TICK = "✅"
AWAY_LINE = "got it, will sort when the AI is back"
#: How far back catch-up looks.
HISTORY_LIMIT = 50
#: Sources the HTTP door accepts; the label names them ("From voice: ...").
DOOR_SOURCES = frozenset({"voice", "dot", "chatgpt", "deck", "api"})
#: One Discord message holds the label and the words (2000 characters in all).
MAX_DOOR_CHARS = 1900
_DOOR = re.compile(r"\AFrom (" + "|".join(sorted(DOOR_SOURCES)) + r"): ", re.ASCII)


def enabled(env: Mapping[str, str] | None = None) -> bool:
    values = os.environ if env is None else env
    on = values.get(ENV, "").strip().lower() in {"1", "on", "true", "yes"}
    return on and ultraplan.thread_id() is not None


def door_text(source: str, words: str) -> str:
    return f"From {source}: {words}"


def door_words(message: Any, bot_id: int | None) -> str | None:
    """Their exact words in a labelled door message the bot posted, else ``None``."""
    author = getattr(message, "author", None)
    if bot_id is None or getattr(author, "id", None) != bot_id:
        return None
    match = _DOOR.match(getattr(message, "content", "") or "")
    return message.content[match.end() :] if match else None


def is_his(message: Any, bot_id: int | None) -> bool:
    """A message catch-up and the tick are about: a person's, or a door message."""
    author = getattr(message, "author", None)
    if getattr(author, "bot", False) is not True:
        return True
    return door_words(message, bot_id) is not None


def ticked(message: Any) -> bool:
    """The bot's own ✅ is on it (Discord's ``me`` flag on the reaction)."""
    for reaction in getattr(message, "reactions", None) or []:
        if str(getattr(reaction, "emoji", "")) == TICK and getattr(reaction, "me", False):
            return True
    return False


def _replied_to(message: Any) -> int | None:
    return getattr(getattr(message, "reference", None), "message_id", None)


def already_handled(history_newest_first: Iterable[Any], bot_id: int | None) -> list[int]:
    """Seed for the handled list on the door's very first run (no list yet).

    Their messages that already look handled: older than the bot's last real reply
    (away lines and door messages are not replies), or ticked by the bot without an
    away line answering them (a ticked message with an away line still waits for the
    AI). Without this, turning the door on would hand on their last 50 messages again.
    """
    history = list(history_newest_first)
    waiting_for_ai = {
        _replied_to(m)
        for m in history
        if getattr(getattr(m, "author", None), "id", None) == bot_id
        and (getattr(m, "content", "") or "") == AWAY_LINE
    }
    seeded: list[int] = []
    answered = False
    for message in history:  # newest first
        author = getattr(message, "author", None)
        mine = bot_id is not None and getattr(author, "id", None) == bot_id
        if mine and door_words(message, bot_id) is None:
            if (getattr(message, "content", "") or "") != AWAY_LINE:
                answered = True
            continue
        if not is_his(message, bot_id):
            continue
        if answered or (ticked(message) and message.id not in waiting_for_ai):
            seeded.append(message.id)
    return sorted(seeded)
