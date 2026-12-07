"""The end-of-turn notice says whether the person needs to act."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from claude_code_core.frontend import NoticeLevel
from claude_code_core.memory_surface import MemorySurface
from claude_code_core.turn_status import ends_with_question, turn_outcome
from claude_discord.claude.types import MessageType, StreamEvent
from claude_discord.cogs.event_processor import EventProcessor
from claude_discord.cogs.run_config import RunConfig


@pytest.mark.parametrize(
    "text",
    [
        "Fixed it. Want me to restart the bot now?",
        "Two options:\n\n1. Keep it\n2. Drop it\n\nWhich one?",
        "Should I push this? 🙂",
        "Which folder should I use?**",
        "Ready to deploy? (it takes a minute)",
        "Say which one you want: A or B?\n\n",
    ],
)
def test_question_endings_wait_on_the_person(text: str) -> None:
    assert ends_with_question(text)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Done. All 12 tests pass.",
        "Why did it fail? The cache was stale. Fixed and verified.",
        "Run this:\n\n```bash\nls -la ?\n```",
        "Say go and I'll start Stage 1.",
        "See https://example.com/page?x=1",
    ],
)
def test_statements_are_done(text: str) -> None:
    assert not ends_with_question(text)


def test_turn_outcome_levels() -> None:
    assert turn_outcome("Shall I go ahead?") == (NoticeLevel.WARNING, "Waiting on you")
    assert turn_outcome("All done.") == (NoticeLevel.SUCCESS, "Done")


def _config(surface: MemorySurface) -> RunConfig:
    runner = MagicMock()
    runner.interrupt = AsyncMock()
    runner.working_dir = surface.working_dir
    runner.model = "test-model"
    runner.describe_api.return_value = None
    return RunConfig(surface=surface, runner=runner, prompt="p")


async def _run(text: str) -> MemorySurface:
    surface = MemorySurface()
    processor = EventProcessor(_config(surface))
    await processor.process(StreamEvent(message_type=MessageType.SYSTEM, session_id="s"))
    await processor.process(
        StreamEvent(message_type=MessageType.ASSISTANT, text=text, is_partial=False)
    )
    await processor.process(
        StreamEvent(message_type=MessageType.RESULT, is_complete=True, session_id="s")
    )
    await processor.finalize()
    return surface


async def test_reply_ending_in_a_question_is_marked_waiting() -> None:
    surface = await _run("I found two fixes. Which one do you want?")
    final = surface.notices[-1]
    assert (final.level, final.title) == (NoticeLevel.WARNING, "Waiting on you")


async def test_finished_reply_is_still_done() -> None:
    surface = await _run("Fixed and verified.")
    final = surface.notices[-1]
    assert (final.level, final.title) == (NoticeLevel.SUCCESS, "Done")
