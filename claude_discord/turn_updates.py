"""Deliver changed per-turn hints to sessions that resume an existing conversation.

Claude Code records the system prompt on a conversation's first request and reuses it
verbatim on every ``--resume`` (``--system-prompt-snapshot`` defaults on), so hints the
relay appends per turn are frozen at turn 1. Hints that change during a thread (the goal
card, the helper list) are therefore also sent in front of the user's message, but only
when they changed since the bot last delivered them, so history does not fill with copies.

State is in memory: after a restart the bot no longer knows what a thread's snapshot holds,
so a resumed thread receives every changing hint once.
"""

from __future__ import annotations

from collections.abc import Mapping

__all__ = ["HEADER", "note_for", "reset"]

HEADER = (
    "[Bot update: the current state below replaces what your session instructions "
    "said about it earlier. Act on it; don't mention this note.]"
)

_delivered: dict[int, dict[str, str]] = {}


def note_for(thread_id: int, hints: Mapping[str, str], *, resuming: bool) -> str | None:
    """The update to put before this turn's message, or None.

    A new conversation gets its hints in the system prompt, so nothing is added; the
    hints are only remembered. A resumed one gets the hints that changed since last time.
    """
    current = {key: text for key, text in hints.items() if text}
    previous = _delivered.get(thread_id)
    _delivered[thread_id] = current
    if not resuming:
        return None
    changed = [
        text for key, text in current.items() if previous is None or previous.get(key) != text
    ]
    if not changed:
        return None
    return "\n\n".join([HEADER, *changed])


def reset() -> None:
    """Forget every thread (tests)."""
    _delivered.clear()
