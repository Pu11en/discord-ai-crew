"""The standing instructions stay fixed; the lounge and other chats travel per turn.

Claude Code freezes a conversation's system prompt at turn 1, so a chat resumed hours later
still saw the lounge and session list from its first turn; Codex re-sends its developer
instructions every turn, so a changing lounge broke its prompt cache and re-read the whole
history (upstream idea d104a247, Deck q1205). With CCDB_STABLE_SYSTEM_PROMPT on, both blocks
ride in front of the turn's message as a bot update instead.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, MagicMock

import pytest

from claude_discord import turn_updates
from claude_discord.claude.types import MessageType, StreamEvent
from claude_discord.cogs._run_helper import _build_system_context, run_claude_in_thread
from claude_discord.cogs.run_config import RunConfig
from claude_discord.concurrency import SessionRegistry
from claude_discord.database.lounge_repo import LoungeRepository
from claude_discord.database.models import init_db
from claude_discord.lounge import build_lounge_prompt

THREAD = 4242

pytestmark = pytest.mark.real_system_context


@pytest.fixture(autouse=True)
def _fresh_memory() -> None:
    turn_updates.reset()


@pytest.fixture
async def lounge() -> AsyncIterator[LoungeRepository]:
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    await init_db(path)
    yield LoungeRepository(path)
    os.unlink(path)


def _runner(captured: list[tuple[str, str]]) -> MagicMock:
    """A fake CLI: each run records (system prompt, message) and finishes at once."""
    runner = MagicMock()
    runner.working_dir = None
    runner.api_port = None
    runner.append_system_prompt = None

    def clone(**kwargs: object) -> MagicMock:
        copy = MagicMock()
        copy.working_dir = None
        copy.api_port = None
        system = str(kwargs.get("append_system_prompt") or "")

        async def run(prompt: str, session_id: str | None = None):
            captured.append((system, prompt))
            yield StreamEvent(
                message_type=MessageType.RESULT, is_complete=True, text="ok", session_id="s-1"
            )

        copy.run = run
        copy.clone = clone
        return copy

    runner.clone = clone
    return runner


def _thread() -> MagicMock:
    thread = MagicMock()
    thread.id = THREAD
    thread.send = AsyncMock(return_value=MagicMock())
    return thread


async def _turn(
    runner: MagicMock,
    prompt: str,
    session_id: str | None,
    lounge: LoungeRepository,
    registry: SessionRegistry,
) -> None:
    await run_claude_in_thread(
        thread=_thread(),
        runner=runner,
        repo=None,
        prompt=prompt,
        session_id=session_id,
        registry=registry,
        lounge_repo=lounge,
    )


async def test_two_turns_get_the_same_system_prompt_and_the_news_rides_per_turn(
    monkeypatch: pytest.MonkeyPatch, lounge: LoungeRepository
) -> None:
    monkeypatch.setenv("CCDB_STABLE_SYSTEM_PROMPT", "1")
    goal = "## Goal card\nPurpose: plan Casey's gift list"
    monkeypatch.setattr(
        "claude_discord.cogs._run_helper._dynamic_hints", AsyncMock(return_value={"goal": goal})
    )
    registry = SessionRegistry()
    captured: list[tuple[str, str]] = []
    runner = _runner(captured)
    await lounge.post(message="opening note from chat A", label="chat-a", thread_id=1)

    await _turn(runner, "plan the gift list", None, lounge, registry)
    await lounge.post(message="Menkar finished the invoice page", label="menkar", thread_id=2)
    registry.register(7777, "Rigel is fixing the booking form", "/tmp/booking")
    await _turn(runner, "what next?", "s-1", lounge, registry)

    (first_system, _), (second_system, second_message) = captured
    assert first_system == second_system, "standing instructions must not change"
    assert goal in first_system, "hints stay in the system prompt"
    assert "Menkar finished the invoice page" not in second_system
    assert "Rigel is fixing the booking form" not in second_system
    update, _, message = second_message.rpartition("\n\n---\n\n")
    assert message == "what next?"
    assert update.startswith(turn_updates.HEADER)
    assert "Menkar finished the invoice page" in update
    assert "Rigel is fixing the booking form" in update
    assert goal not in update, "an unchanged hint is not repeated"


async def test_the_first_turn_sees_the_lounge_and_the_other_chats(
    monkeypatch: pytest.MonkeyPatch, lounge: LoungeRepository
) -> None:
    monkeypatch.setenv("CCDB_STABLE_SYSTEM_PROMPT", "1")
    registry = SessionRegistry()
    registry.register(7777, "Rigel is fixing the booking form", "/tmp/booking")
    await lounge.post(message="Menkar finished the invoice page", label="menkar", thread_id=2)
    captured: list[tuple[str, str]] = []

    await _turn(_runner(captured), "plan the gift list", None, lounge, registry)

    [(system, first_message)] = captured
    update, _, message = first_message.rpartition("\n\n---\n\n")
    assert message == "plan the gift list"
    assert "Menkar finished the invoice page" in update
    assert "Rigel is fixing the booking form" in update
    assert "[CONCURRENCY NOTICE" in update
    assert "Menkar finished" not in system and "[CONCURRENCY NOTICE" not in system


async def test_an_unchanged_lounge_and_session_list_are_not_repeated(
    monkeypatch: pytest.MonkeyPatch, lounge: LoungeRepository
) -> None:
    monkeypatch.setenv("CCDB_STABLE_SYSTEM_PROMPT", "1")
    registry = SessionRegistry()
    captured: list[tuple[str, str]] = []
    runner = _runner(captured)

    await _turn(runner, "plan the gift list", None, lounge, registry)
    await _turn(runner, "what next?", "s-1", lounge, registry)

    assert captured[1][1] == "what next?"


async def test_a_slash_command_is_left_alone_and_the_news_waits_for_the_next_turn(
    monkeypatch: pytest.MonkeyPatch, lounge: LoungeRepository
) -> None:
    """/compact or a skill must reach the CLI as typed, or it stops being a command."""
    monkeypatch.setenv("CCDB_STABLE_SYSTEM_PROMPT", "1")
    registry = SessionRegistry()
    captured: list[tuple[str, str]] = []
    runner = _runner(captured)

    await _turn(runner, "plan the gift list", None, lounge, registry)
    await lounge.post(message="Menkar finished the invoice page", label="menkar", thread_id=2)
    await _turn(runner, "/compact", "s-1", lounge, registry)
    await _turn(runner, "what next?", "s-1", lounge, registry)

    assert captured[1][1] == "/compact"
    assert "Menkar finished the invoice page" in captured[2][1]


async def test_a_chat_opened_with_a_command_sees_the_lounge_and_other_chats_next_turn(
    monkeypatch: pytest.MonkeyPatch, lounge: LoungeRepository
) -> None:
    """The command goes as typed with no update; the next turn's update carries both blocks.

    The system prompt never holds them, so it is the same on both turns.
    """
    monkeypatch.setenv("CCDB_STABLE_SYSTEM_PROMPT", "1")
    goal = "## Goal card\nPurpose: plan Casey's gift list"
    monkeypatch.setattr(
        "claude_discord.cogs._run_helper._dynamic_hints", AsyncMock(return_value={"goal": goal})
    )
    registry = SessionRegistry()
    registry.register(7777, "Rigel is fixing the booking form", "/tmp/booking")
    await lounge.post(message="Menkar finished the invoice page", label="menkar", thread_id=2)
    captured: list[tuple[str, str]] = []
    runner = _runner(captured)

    await _turn(runner, "/goodmorning", None, lounge, registry)
    await _turn(runner, "what next?", "s-1", lounge, registry)

    (first_system, first_message), (second_system, second_message) = captured
    assert first_message == "/goodmorning", "the command reaches the CLI as typed"
    assert first_system == second_system, "standing instructions must not change"
    assert "Menkar finished" not in first_system and "[CONCURRENCY NOTICE" not in first_system
    assert goal in first_system
    update, _, message = second_message.rpartition("\n\n---\n\n")
    assert message == "what next?"
    assert update.startswith(turn_updates.HEADER)
    assert "Menkar finished the invoice page" in update
    assert "Rigel is fixing the booking form" in update
    assert "[CONCURRENCY NOTICE" in update
    assert goal not in update, "the hint is already in the system prompt"


async def test_a_message_starting_with_a_file_path_still_gets_its_update(
    monkeypatch: pytest.MonkeyPatch, lounge: LoungeRepository
) -> None:
    monkeypatch.setenv("CCDB_STABLE_SYSTEM_PROMPT", "1")
    registry = SessionRegistry()
    await lounge.post(message="opening note from chat A", label="chat-a", thread_id=1)
    captured: list[tuple[str, str]] = []
    runner = _runner(captured)
    first = "/tmp/example contains the logs; review them"
    second = "/tmp/example/today.log has more; check it"

    await _turn(runner, first, None, lounge, registry)
    await lounge.post(message="Menkar finished the invoice page", label="menkar", thread_id=2)
    registry.register(7777, "Rigel is fixing the booking form", "/tmp/booking")
    await _turn(runner, second, "s-1", lounge, registry)

    (first_system, first_message), (second_system, second_message) = captured
    update, _, message = first_message.rpartition("\n\n---\n\n")
    assert message == first and "opening note from chat A" in update
    assert first_system == second_system
    update, _, message = second_message.rpartition("\n\n---\n\n")
    assert message == second
    assert "Menkar finished the invoice page" in update
    assert "Rigel is fixing the booking form" in update


async def test_flag_off_keeps_the_lounge_and_session_list_in_the_system_prompt(
    lounge: LoungeRepository,
) -> None:
    registry = SessionRegistry()
    registry.register(7777, "Rigel is fixing the booking form", "/tmp/booking")
    await lounge.post(message="Menkar finished the invoice page", label="menkar", thread_id=2)
    captured: list[tuple[str, str]] = []

    await _turn(_runner(captured), "plan the gift list", None, lounge, registry)

    [(system, message)] = captured
    assert message == "plan the gift list"
    recent = await lounge.get_recent(limit=10)
    lounge_block = build_lounge_prompt(recent, current_thread_id=THREAD)
    notice = registry.build_concurrency_notice(THREAD)
    assert system.startswith(f"{lounge_block}\n\n{notice}\n\n"), "both lead, as before"
    assert "Rigel is fixing the booking form" in system


async def test_flag_on_system_context_leaves_both_blocks_out_but_flag_off_has_them(
    monkeypatch: pytest.MonkeyPatch, lounge: LoungeRepository
) -> None:
    from claude_code_core.memory_surface import MemorySurface

    await lounge.post(message="Menkar finished the invoice page", label="menkar", thread_id=2)
    surface = MemorySurface()
    runner = MagicMock(working_dir="/tmp/example", api_port=None)
    config = RunConfig(
        surface=surface, runner=runner, prompt="x", registry=SessionRegistry(), lounge_repo=lounge
    )
    off = await _build_system_context(config)
    monkeypatch.setenv("CCDB_STABLE_SYSTEM_PROMPT", "1")
    on = await _build_system_context(config)

    assert off is not None and on is not None
    assert "Menkar finished" in off and "[CONCURRENCY NOTICE" in off
    assert "Menkar finished" not in on and "[CONCURRENCY NOTICE" not in on
    assert off.endswith(on), "everything else is unchanged and in the same order"


def test_a_new_conversation_gets_its_per_turn_context_even_if_the_thread_had_one() -> None:
    turn_updates.note_for(1, {"goal": "g"}, resuming=True, per_turn={"lounge": "old lounge"})
    note = turn_updates.note_for(
        1, {"goal": "g"}, resuming=False, per_turn={"lounge": "old lounge"}
    )
    assert note == f"{turn_updates.HEADER}\n\nold lounge", "hints sit in the system prompt"


def test_without_per_turn_context_nothing_changes() -> None:
    assert turn_updates.note_for(1, {"goal": "no card"}, resuming=False) is None
    assert turn_updates.note_for(1, {"goal": "no card"}, resuming=True) is None
