"""Scheduled runs are unattended: nothing they post may look like the person must answer.

Casey (3 Dec 2026): the nightly jobs ended with the Jog card (open Deck cards, Deck links,
next-step choices), which read as "you need to put something in". A run nobody watches
gets no goal card or Jog hints, a plain "Done" card, and a hint to decide, not ask.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import discord
import pytest

from claude_code_core.frontend import NoticeLevel
from claude_discord.cogs import _run_helper
from claude_discord.cogs.event_processor import _jog_notice
from claude_discord.cogs.run_config import RunConfig
from claude_discord.cogs.scheduler import SchedulerCog
from claude_discord.database.task_repo import TaskRepository
from claude_discord.goal_card import GoalCard


def _config(tmp_path, *, unattended: bool) -> RunConfig:
    thread = MagicMock(spec=discord.Thread)
    thread.id = 4242
    runner = MagicMock()
    runner.working_dir = str(tmp_path)
    runner.api_port = 9876
    settings = SimpleNamespace(repo=MagicMock())
    return RunConfig(
        runner=runner,
        prompt="nightly job",
        thread=thread,
        backend_settings=settings,  # type: ignore[arg-type]
        unattended=unattended,
    )


@pytest.fixture
def card(monkeypatch):
    monkeypatch.setenv("CCDB_JOG", "on")
    loaded = GoalCard("purpose", "scope", "done", about="a", now="b", next="c")
    with (
        patch("claude_discord.goal_card.load_goal_card", AsyncMock(return_value=loaded)),
        patch("claude_discord.cogs._run_helper.load_goal_card", AsyncMock(return_value=loaded)),
    ):
        yield loaded


async def test_attended_run_still_gets_jog(tmp_path, card) -> None:
    hints = await _run_helper._dynamic_hints(_config(tmp_path, unattended=False))
    assert "jog" in hints and "goal" in hints
    notice = await _jog_notice(_config(tmp_path, unattended=False), NoticeLevel.SUCCESS, ())
    assert notice is not None


async def test_unattended_run_gets_no_goal_or_jog_hints(tmp_path, card) -> None:
    hints = await _run_helper._dynamic_hints(_config(tmp_path, unattended=True))
    assert "jog" not in hints and "goal" not in hints


async def test_unattended_run_shows_plain_done_not_jog(tmp_path, card) -> None:
    notice = await _jog_notice(_config(tmp_path, unattended=True), NoticeLevel.SUCCESS, ())
    assert notice is None


@pytest.mark.real_system_context
async def test_unattended_run_is_told_not_to_ask(tmp_path) -> None:
    context = await _run_helper._build_system_context(_config(tmp_path, unattended=True))
    assert context is not None and _run_helper.UNATTENDED_HINT in context
    attended = await _run_helper._build_system_context(_config(tmp_path, unattended=False))
    assert attended is None or _run_helper.UNATTENDED_HINT not in attended


async def test_scheduler_runs_are_unattended(tmp_path) -> None:
    repo = TaskRepository(str(tmp_path / "tasks.db"))
    await repo.init_db()
    bot = MagicMock()
    runner = MagicMock()
    runner.clone = MagicMock(return_value=runner)
    cog = SchedulerCog(bot, runner, repo=repo)
    task_id = await repo.create(name="nightly", prompt="p", interval_seconds=60, channel_id=7)
    task = await repo.get(task_id)
    thread = AsyncMock(spec=discord.Thread)
    starter = AsyncMock()
    starter.create_thread = AsyncMock(return_value=thread)
    channel = AsyncMock(spec=discord.TextChannel)
    channel.send = AsyncMock(return_value=starter)
    bot.get_channel = MagicMock(return_value=channel)
    with patch(
        "claude_discord.cogs.scheduler.run_claude_with_config", new_callable=AsyncMock
    ) as run:
        await cog._run_task(task)
    run.assert_called_once()
    assert run.call_args[0][0].unattended is True


async def _run_new_thread_task(tmp_path, monkeypatch, reply: str, *, tidy: bool = True):
    if tidy:
        monkeypatch.setenv("CCDB_SCHEDULED_TIDY", "on")
    repo = TaskRepository(str(tmp_path / "tasks.db"))
    await repo.init_db()
    bot = MagicMock()
    runner = MagicMock()
    runner.clone = MagicMock(return_value=runner)
    cog = SchedulerCog(bot, runner, repo=repo)
    task_id = await repo.create(
        name="nightly-skill-maker", prompt="p", interval_seconds=60, channel_id=7
    )
    task = await repo.get(task_id)
    thread = AsyncMock(spec=discord.Thread)
    thread.id = 555
    thread.archived = False
    thread.locked = False
    starter = AsyncMock()
    starter.create_thread = AsyncMock(return_value=thread)
    channel = MagicMock(spec=discord.TextChannel)
    channel.send = AsyncMock(return_value=starter)
    channel.get_partial_message = MagicMock(return_value=starter)
    thread.parent = channel
    bot.get_channel = MagicMock(return_value=channel)

    async def fake_run(config):
        # Like the real run: the session id comes back, the text goes to the sink.
        if config.result_sink is not None:
            await config.result_sink(reply, None)
        return "85beef22-6df0-4fa2-9ede-d4a0e24b3d5c"

    with patch("claude_discord.cogs.scheduler.run_claude_with_config", side_effect=fake_run):
        await cog._run_task(task)
    return starter, thread


async def test_tidy_run_leaves_a_brief_and_puts_its_chat_away(tmp_path, monkeypatch) -> None:
    """Casey (4 Dec): scheduled chats filled their sidebar; just a brief of what changed."""
    starter, thread = await _run_new_thread_task(
        tmp_path, monkeypatch, "Made 1 skill better.\nTested 3 runs.\nUndo: restore v1."
    )
    brief = starter.edit.await_args.kwargs["content"]
    assert "nightly-skill-maker" in brief and "Made 1 skill better." in brief
    thread.edit.assert_awaited_with(archived=True)


async def test_a_run_that_asks_for_a_yes_stays_open(tmp_path, monkeypatch) -> None:
    starter, thread = await _run_new_thread_task(
        tmp_path, monkeypatch, "Three replies are ready. Send them?"
    )
    thread.edit.assert_not_awaited()


async def test_tidy_is_off_unless_the_instance_turns_it_on(tmp_path, monkeypatch) -> None:
    starter, thread = await _run_new_thread_task(tmp_path, monkeypatch, "Done.", tidy=False)
    starter.edit.assert_not_awaited()
    thread.edit.assert_not_awaited()
