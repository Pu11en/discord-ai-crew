"""The bot's own "cards waiting" cue, carried in the Jog card after a finished reply.

The owner (4 Dec 2026): the bold line ``**🟡 N cards waiting on the Deck**`` is their cue to
go answer the Deck, and the bot may add it itself, in Jog or a footer. So the Jog
card the bot already posts after every finished reply ends with that line while
cards wait on them on that chat's own project tab (q281 B; counted by
``deck_status.count_open_cards``: "Got it" info cards and answered cards never
count), and has no such line when none wait or when the reply already ends with it.

The reply text itself is never touched. Behind ``CCDB_CARDS_WAITING_LINE`` (off by
default) and only where Jog is on; a missing or unreadable Deck adds nothing.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from pathlib import Path

from .deck_net import _CARDS_WAITING
from .deck_status import count_open_cards

ENV_FLAG = "CCDB_CARDS_WAITING_LINE"
_TRUE = {"1", "true", "yes", "on"}
#: The count in front of the Deck net's own "cards waiting" words, whole line only.
_COUNT = re.compile(r"^\W*\d+\s+")


def enabled(env: Mapping[str, str] | None = None) -> bool:
    values = os.environ if env is None else env
    return values.get(ENV_FLAG, "").strip().lower() in _TRUE


def line(count: int) -> str:
    noun = "card" if count == 1 else "cards"
    return f"**🟡 {count} {noun} waiting on the Deck**"


def ends_with_line(text: str | None) -> bool:
    """Does *text*'s last non-empty line already say how many cards wait?"""
    lines = [ln for ln in (text or "").splitlines() if ln.strip()]
    if not lines:
        return False
    count = _COUNT.match(lines[-1])
    rest = lines[-1][count.end() :].strip().rstrip("*_.!").rstrip() if count else ""
    return bool(_CARDS_WAITING.fullmatch(rest))


def jog_line(home: Path | None, folder: str, reply_text: str = "") -> str:
    """The line for the end of Jog, or "" when it is off, no Deck, none wait on this
    project, or the reply already ends with it."""
    if not enabled() or home is None or ends_with_line(reply_text):
        return ""
    count = count_open_cards(home, folder)
    return line(count) if count else ""
