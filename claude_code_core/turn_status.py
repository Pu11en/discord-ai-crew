"""Say at the end of a turn whether the person needs to act.

The finished-turn notice used to read "Done" even when the reply ended by
asking the person something, so they had to read the whole reply to learn the
session was waiting on them. A reply whose last sentence is a question is
marked "Waiting on you" instead. This reads only the reply text; no model call.
"""

from __future__ import annotations

import re

from .frontend import NoticeLevel

_FENCE = "```"
# Trailing decoration that can follow a question mark: markdown emphasis, quotes,
# closing brackets, emoji and other symbols, whitespace.
_TRAILING_DECORATION = re.compile(r"[\s*_~`'\"”’)\]}>☀-➿\U0001f000-\U0001faff️]+$")
# A short parenthetical aside after the question: "Ready? (it takes a minute)".
_TRAILING_ASIDE = re.compile(r"\s*\([^()?]{0,80}\)$")


def ends_with_question(text: str) -> bool:
    """True when the reply's final sentence asks the person something."""
    body = text.rstrip()
    if not body or body.endswith(_FENCE):
        return False
    last = body.splitlines()[-1].strip()
    for _ in range(2):  # "Ready? (it takes a minute) 🙂" needs both passes
        last = _TRAILING_ASIDE.sub("", last)
        last = _TRAILING_DECORATION.sub("", last)
    return last.endswith("?")


def turn_outcome(text: str) -> tuple[NoticeLevel, str]:
    """The level and title of the finished-turn notice."""
    if ends_with_question(text):
        return NoticeLevel.WARNING, "Waiting on you"
    return NoticeLevel.SUCCESS, "Done"
