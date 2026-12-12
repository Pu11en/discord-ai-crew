"""Deliver changed per-turn hints to sessions that resume an existing conversation.

Claude Code records the system prompt on a conversation's first request and reuses it
verbatim on every ``--resume`` (``--system-prompt-snapshot`` defaults on), so hints the
relay appends per turn are frozen at turn 1. Hints that change during a thread (the goal
card, the helper list) are therefore also sent in front of the user's message, but only
when they changed since the bot last delivered them, so history does not fill with copies.

State is in memory: after a restart the bot no longer knows what a thread's snapshot holds,
so a resumed thread receives every changing hint once.

With ``CCDB_STABLE_SYSTEM_PROMPT`` on, the lounge and the list of other sessions never go in
the system prompt at all (so it stays byte-identical across turns and Codex keeps its prompt
cache); they travel here as per-turn context, on the first turn too.
"""

from __future__ import annotations

import os
from collections.abc import Mapping

__all__ = ["ENV_STABLE_SYSTEM_PROMPT", "HEADER", "note_for", "reset", "stable_system_prompt"]

ENV_STABLE_SYSTEM_PROMPT = "CCDB_STABLE_SYSTEM_PROMPT"

HEADER = (
    "[Bot update: the current state below replaces what your session instructions "
    "said about it earlier. Act on it; don't mention this note.]"
)

_delivered: dict[int, dict[str, str]] = {}


def stable_system_prompt() -> bool:
    """Whether the lounge and session list go per turn (off unless the instance opts in)."""
    value = os.environ.get(ENV_STABLE_SYSTEM_PROMPT, "")
    return value.strip().lower() in {"1", "true", "on", "yes"}


def note_for(
    thread_id: int,
    hints: Mapping[str, str],
    *,
    resuming: bool,
    per_turn: Mapping[str, str] | None = None,
) -> str | None:
    """The update to put before this turn's message, or None.

    A new conversation gets its hints in the system prompt, so they are only remembered.
    A resumed one gets the hints that changed since last time. ``per_turn`` is context that
    is never in the system prompt: a new conversation gets all of it, a resumed one what
    changed.
    """
    current = {key: text for key, text in hints.items() if text}
    extra = {key: text for key, text in (per_turn or {}).items() if text}
    previous = _delivered.get(thread_id)
    _delivered[thread_id] = {**current, **extra}
    if not resuming:
        changed = list(extra.values())
    else:
        changed = [
            text
            for key, text in {**current, **extra}.items()
            if previous is None or previous.get(key) != text
        ]
    if not changed:
        return None
    return "\n\n".join([HEADER, *changed])


def reset() -> None:
    """Forget every thread (tests)."""
    _delivered.clear()
