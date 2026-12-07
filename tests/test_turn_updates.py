"""Changing per-turn hints reach resumed sessions.

Claude Code records the system prompt on a conversation's first request and reuses it on
every --resume (--system-prompt-snapshot defaults on, 2.1.332), so a goal card set or a
helper opened after turn 1 never reached the session through --append-system-prompt
(found 1 Dec 2026). Changed hints now ride in front of the user's message, once.
"""

from __future__ import annotations

from unittest.mock import MagicMock

from claude_discord import turn_updates
from claude_discord.cogs._run_helper import _runner_prompt


def setup_function() -> None:
    turn_updates.reset()


def test_first_turn_is_covered_by_the_system_prompt() -> None:
    assert turn_updates.note_for(1, {"goal": "no card"}, resuming=False) is None


def test_unchanged_hints_are_not_repeated() -> None:
    turn_updates.note_for(1, {"goal": "no card"}, resuming=False)
    assert turn_updates.note_for(1, {"goal": "no card"}, resuming=True) is None


def test_a_changed_hint_is_sent_once() -> None:
    turn_updates.note_for(1, {"goal": "no card", "family": "helpers: none"}, resuming=False)
    note = turn_updates.note_for(
        1, {"goal": "card: fix login", "family": "helpers: none"}, resuming=True
    )
    assert note is not None and "card: fix login" in note
    assert "helpers: none" not in note, "only what changed"
    assert (
        turn_updates.note_for(
            1, {"goal": "card: fix login", "family": "helpers: none"}, resuming=True
        )
        is None
    )


def test_after_a_restart_a_resumed_thread_gets_everything_once() -> None:
    """The snapshot is from turn 1; the bot no longer knows what it said, so say it all."""
    note = turn_updates.note_for(7, {"goal": "card: x", "family": "helpers: a"}, resuming=True)
    assert note is not None and "card: x" in note and "helpers: a" in note


def test_threads_are_independent() -> None:
    turn_updates.note_for(1, {"goal": "a"}, resuming=False)
    assert turn_updates.note_for(2, {"goal": "a"}, resuming=True) is not None


def test_runner_prompt_puts_the_note_first() -> None:
    config = MagicMock(prompt="fix the login page", turn_note="[update] card: x")
    assert _runner_prompt(config) == "[update] card: x\n\n---\n\nfix the login page"
    config.turn_note = None
    assert _runner_prompt(config) == "fix the login page"
