"""Scheduled runs finish like any one-job chat (Casey, 7 Dec 2026; CCDB_SCHEDULED_FINISH).

Their need: a scheduled job (daily tidy, reports) never garbles a chat he is talking in,
ends with a Jog line, puts away the thread it opened for itself, and a job whose chat
is gone tells them once instead of failing quietly every morning.
"""

from __future__ import annotations

import asyncio
import logging
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import discord
import pytest

from claude_code_core.frontend import NoticeLevel
from claude_code_core.memory_surface import MemorySurface
from claude_discord.claude.types import MessageType, StreamEvent
from claude_discord.cogs.claude_chat import ClaudeChatCog
from claude_discord.cogs.event_processor import EventProcessor, _jog_notice
from claude_discord.cogs.run_config import RunConfig
from claude_discord.cogs.scheduler import SchedulerCog
from claude_discord.database.models import init_db
from claude_discord.database.settings_repo import SettingsRepository
from claude_discord.database.task_repo import TaskRepository
from claude_discord.session_lifecycle import CloseAuthorization

THREAD = 42
CHANNEL = 99
ALERTS = 777
ULTRAPLAN = 4242


@pytest.fixture
async def tasks(tmp_path) -> TaskRepository:
    repo = TaskRepository(str(tmp_path / "tasks.db"))
    await repo.init_db()
    return repo


@pytest.fixture
def finish_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CCDB_SCHEDULED_FINISH", "on")


# --- 1. One chat, one run at a time ---------------------------------------------


def _chat_cog(monkeypatch: pytest.MonkeyPatch, bot: MagicMock, record: SimpleNamespace):
    """The real chat cog, with only its model lookups and the CLI run faked."""
    import claude_discord.cogs.claude_chat as chat_mod

    repo = MagicMock()
    repo.get = AsyncMock(return_value=record)
    cog = ClaudeChatCog(bot=bot, repo=repo, runner=MagicMock())
    cog._get_dashboard = lambda: None
    cog._get_current_model = AsyncMock(return_value=None)
    cog._get_allowed_tools = AsyncMock(return_value=None)
    cog._get_current_effort = AsyncMock(return_value=None)
    cog._build_prompt_and_images = AsyncMock(side_effect=lambda msg: (msg.content, []))
    cog._build_runner_for_thread = AsyncMock(side_effect=lambda **kwargs: MagicMock())

    queued: dict[str, asyncio.Event] = defaultdict(asyncio.Event)

    class Status:
        def __init__(self, message: discord.Message, **kwargs: object) -> None:
            self.name = message.content

        async def set_queued(self) -> None:
            queued[self.name].set()

    monkeypatch.setattr(chat_mod, "StatusManager", Status)
    return cog, queued


def _thread(bot: MagicMock) -> MagicMock:
    thread = MagicMock(spec=discord.Thread)
    thread.id = THREAD
    thread.parent_id = CHANNEL
    thread.owner_id = bot.user.id
    thread.archived = False
    thread.locked = False
    thread.send = AsyncMock()
    return thread


def _message(thread: MagicMock, text: str) -> MagicMock:
    msg = MagicMock(spec=discord.Message)
    msg.channel = thread
    msg.content = text
    msg.attachments = []
    msg.author = SimpleNamespace(id=12, bot=False)
    return msg


class _Turns:
    """Every run, chat or scheduled, waits for its own release and logs its start."""

    def __init__(self) -> None:
        self.order: list[str] = []
        self.started: dict[str, asyncio.Event] = defaultdict(asyncio.Event)
        self.release: dict[str, asyncio.Event] = defaultdict(asyncio.Event)

    async def run(self, name: str) -> None:
        self.order.append(name)
        self.started[name].set()
        await self.release[name].wait()

    async def chat_run(self, config: RunConfig) -> None:
        await self.run(config.prompt)

    async def scheduled_run(self, config: RunConfig) -> None:
        await self.run("scheduled")


async def _wait(event: asyncio.Event) -> None:
    await asyncio.wait_for(event.wait(), 2)


def _main_chat(monkeypatch: pytest.MonkeyPatch):
    """A main chat (thread 42) on the real chat cog, its CLI runs held by ``_Turns``."""
    import claude_discord.cogs.claude_chat as chat_mod

    bot = MagicMock()
    bot.user.id = 7
    record = SimpleNamespace(
        session_id="abc",
        working_dir="/made-up",
        backend="claude",
        is_open=True,
        context_used=0,
        context_window=0,
    )
    chat, queued = _chat_cog(monkeypatch, bot, record)
    thread = _thread(bot)
    bot.get_channel = MagicMock(side_effect=lambda cid: thread if cid == THREAD else None)
    bot.cogs = {"ClaudeChatCog": chat}
    turns = _Turns()
    monkeypatch.setattr(chat_mod, "run_claude_with_config", turns.chat_run)
    return bot, chat, queued, thread, turns


async def test_scheduled_run_waits_for_the_live_turn_and_a_later_reply_waits_for_it(
    monkeypatch: pytest.MonkeyPatch, tasks: TaskRepository, finish_on: None
) -> None:
    bot, chat, queued, thread, turns = _main_chat(monkeypatch)

    # Who reached the admission step: the scheduled job must wait there, not skip it.
    admitted: dict[asyncio.Task, asyncio.Event] = defaultdict(asyncio.Event)
    evict = chat._evict_active_run

    async def spy(*args: object, **kwargs: object) -> None:
        task = asyncio.current_task()
        assert task is not None
        admitted[task].set()
        await evict(*args, **kwargs)  # type: ignore[arg-type]

    chat._evict_active_run = spy  # type: ignore[method-assign]

    scheduler = SchedulerCog(bot, MagicMock(), repo=tasks, session_repo=chat.repo)
    task = await tasks.get(
        await tasks.create(
            name="daily tidy",
            prompt="tidy up",
            interval_seconds=86400,
            channel_id=CHANNEL,
            thread_id=THREAD,
        )
    )
    scheduled_runner = MagicMock()

    running: list[asyncio.Task] = []
    with (
        patch(
            "claude_discord.cogs.scheduler.build_headless_runner",
            AsyncMock(return_value=scheduled_runner),
        ),
        patch("claude_discord.cogs.scheduler.run_claude_with_config", turns.scheduled_run),
    ):
        try:
            running.append(asyncio.create_task(chat._handle_thread_reply(_message(thread, "live"))))
            await _wait(turns.started["live"])
            # The live turn runs with its admission lock already released.
            assert not chat._thread_locks[THREAD].locked()

            job = asyncio.create_task(scheduler._run_task(task))
            running.append(job)
            await _wait(admitted[job])
            assert turns.order == ["live"], "the scheduled runner must not start mid-turn"

            later = asyncio.create_task(chat._handle_thread_reply(_message(thread, "later")))
            running.append(later)
            await _wait(queued["later"])
            assert turns.order == ["live"]

            turns.release["live"].set()
            await _wait(turns.started["scheduled"])
            assert turns.order == ["live", "scheduled"]
            assert chat._active_runners[THREAD] is scheduled_runner
            await _wait(admitted[later])
            assert not turns.started["later"].is_set(), "the reply waits for the scheduled run"

            turns.release["scheduled"].set()
            await _wait(turns.started["later"])
            turns.release["later"].set()
            results = await asyncio.wait_for(asyncio.gather(*running, return_exceptions=True), 2)
        finally:
            for name in ("live", "scheduled", "later"):
                turns.release[name].set()
            await asyncio.wait_for(asyncio.gather(*running, return_exceptions=True), 2)

    assert results == [None, None, None]
    assert turns.order == ["live", "scheduled", "later"]
    assert not chat._active_runners
    assert not chat._active_tasks


async def test_flag_off_the_scheduler_does_not_queue_in_the_chat(
    monkeypatch: pytest.MonkeyPatch, tasks: TaskRepository
) -> None:
    """Off by default: today's behaviour, the job starts at once and registers nothing."""
    bot, chat, _, thread, turns = _main_chat(monkeypatch)
    scheduler = SchedulerCog(bot, MagicMock(), repo=tasks, session_repo=chat.repo)
    task = await tasks.get(
        await tasks.create(
            name="daily tidy",
            prompt="p",
            interval_seconds=86400,
            channel_id=CHANNEL,
            thread_id=THREAD,
        )
    )
    live = asyncio.create_task(chat._handle_thread_reply(_message(thread, "live")))
    try:
        await _wait(turns.started["live"])
        with (
            patch("claude_discord.cogs.scheduler.build_headless_runner", AsyncMock()),
            patch("claude_discord.cogs.scheduler.run_claude_with_config", AsyncMock()) as run,
        ):
            await asyncio.wait_for(scheduler._run_task(task), 2)
        run.assert_awaited_once()
        assert list(chat._active_runners) == [THREAD]
    finally:
        turns.release["live"].set()
        await asyncio.wait_for(live, 2)


async def test_a_close_asked_for_during_the_job_lands_when_it_ends(
    monkeypatch: pytest.MonkeyPatch, tasks: TaskRepository, finish_on: None
) -> None:
    """The job holds the slot like a turn, so a close he asks for meanwhile waits
    (pending) and is finished once the job lets go, as after a chat turn."""
    bot, chat, _, _, _ = _main_chat(monkeypatch)
    still_running: list[bool] = []

    async def complete(thread_id: int) -> None:
        still_running.append(thread_id in chat._active_runners)

    chat.lifecycle = MagicMock()
    chat.lifecycle.complete_pending_close = AsyncMock(side_effect=complete)
    scheduler = SchedulerCog(bot, MagicMock(), repo=tasks, session_repo=chat.repo)
    task = await tasks.get(
        await tasks.create(
            name="daily tidy",
            prompt="p",
            interval_seconds=86400,
            channel_id=CHANNEL,
            thread_id=THREAD,
        )
    )

    async def job_run(config: RunConfig) -> None:
        assert THREAD in chat._active_runners, "the job counts as a running turn"

    with (
        patch("claude_discord.cogs.scheduler.build_headless_runner", AsyncMock()),
        patch("claude_discord.cogs.scheduler.run_claude_with_config", side_effect=job_run),
    ):
        await scheduler._run_task(task)
    chat.lifecycle.complete_pending_close.assert_awaited_once_with(THREAD)
    assert still_running == [False]


# --- 2. A Jog line at the end; the job's own thread closes itself ---------------


class _Frontend:
    """Where scheduled runs post, in memory: an existing chat, or a new thread."""

    def __init__(self, folder: str) -> None:
        self.existing: dict[int, MemorySurface] = {}
        self.opened: list[MemorySurface] = []
        self.folder = folder

    def add(self, key_name: str) -> MemorySurface:
        surface = MemorySurface(external_id=key_name, frontend="discord", working_dir=self.folder)
        self.existing[surface.thread_key] = surface
        return surface

    async def resolve_surface(self, thread_key: int) -> MemorySurface | None:
        return self.existing.get(thread_key)

    async def create_surface(self, *, parent_id: str, title: str) -> MemorySurface:
        surface = MemorySurface(
            external_id=f"new:{len(self.opened)}", frontend="discord", working_dir=self.folder
        )
        self.opened.append(surface)
        return surface


def _jog_env(monkeypatch: pytest.MonkeyPatch, tmp_path) -> str:
    folder = tmp_path / "made-up-shop"
    folder.mkdir()
    (tmp_path / "deck" / "sessions").mkdir(parents=True)
    monkeypatch.setenv("CCDB_JOG", "on")
    monkeypatch.setenv("CCDB_DECK_HOME", str(tmp_path / "deck"))
    return str(folder)


def _runner(folder: str) -> MagicMock:
    runner = MagicMock()
    runner.working_dir = folder
    runner.model = "test-model"
    runner.describe_api.return_value = None
    return runner


async def _finish_run(
    tasks: TaskRepository,
    frontend: _Frontend,
    folder: str,
    reply: str,
    *,
    store: SettingsRepository | None = None,
    **task_fields: object,
):
    """Run one scheduled task through the real end-of-turn path (EventProcessor)."""
    lifecycle = MagicMock()
    events: list[str] = []
    surfaces: list[object] = []

    async def close(thread_key: int, authorization: CloseAuthorization) -> None:
        surface = surfaces[-1]
        last = surface.notices[-1]  # type: ignore[attr-defined]
        events.append(f"close after {last.title}")

    lifecycle.close = AsyncMock(side_effect=close)
    bot = MagicMock()
    bot.cogs = {"ClaudeChatCog": SimpleNamespace(lifecycle=lifecycle)}
    scheduler = SchedulerCog(
        bot,
        MagicMock(),
        repo=tasks,
        frontend=frontend,  # type: ignore[arg-type]
        backend_settings=SimpleNamespace(repo=store) if store else None,  # type: ignore[arg-type]
    )
    task = await tasks.get(
        await tasks.create(
            name="daily report",
            prompt="report",
            interval_seconds=86400,
            channel_id=CHANNEL,
            **task_fields,  # type: ignore[arg-type]
        )
    )

    async def run(config: RunConfig) -> str:
        surfaces.append(config.surface)
        processor = EventProcessor(config)
        await processor.process(
            StreamEvent(message_type=MessageType.RESULT, is_complete=True, text=reply)
        )
        await processor.finalize()
        if config.result_sink is not None:
            await config.result_sink(reply, None)
        return "session-1"

    with (
        patch(
            "claude_discord.cogs.scheduler.build_headless_runner",
            AsyncMock(return_value=_runner(folder)),
        ),
        patch("claude_discord.cogs.scheduler.run_claude_with_config", side_effect=run),
    ):
        await scheduler._run_task(task)
    return lifecycle, events, surfaces


async def test_a_thread_the_job_opened_ends_with_jog_then_closes(
    monkeypatch: pytest.MonkeyPatch, tmp_path, tasks: TaskRepository, finish_on: None
) -> None:
    folder = _jog_env(monkeypatch, tmp_path)
    frontend = _Frontend(folder)
    await init_db(str(tmp_path / "settings.db"))
    store = SettingsRepository(str(tmp_path / "settings.db"))
    lifecycle, events, surfaces = await _finish_run(
        tasks, frontend, folder, "Tidied 3 folders. Nothing else changed.", store=store
    )
    [opened] = frontend.opened
    assert surfaces == [opened]
    jog = opened.notices[-1]
    assert jog.title == "📁 made-up-shop", "a Jog card, not the plain Done card"
    assert "Goal: Run the scheduled daily report job" in (jog.body or ""), "not 'none yet'"
    lifecycle.close.assert_awaited_once()
    key, authorization = lifecycle.close.await_args.args
    assert key == opened.thread_key
    assert authorization == CloseAuthorization.from_workflow("scheduled-task", close_on_done=True)
    assert events == ["close after 📁 made-up-shop"], "the Jog comes first, then the close"


@pytest.mark.parametrize("where", ["main chat", "ultraplan"])
async def test_a_run_into_an_existing_chat_gets_jog_and_no_close(
    monkeypatch: pytest.MonkeyPatch, tmp_path, tasks: TaskRepository, finish_on: None, where: str
) -> None:
    folder = _jog_env(monkeypatch, tmp_path)
    frontend = _Frontend(folder)
    chat = frontend.add("main-chat")
    if where == "ultraplan":
        monkeypatch.setenv("CCDB_ULTRAPLAN_THREAD_ID", str(chat.thread_key))
    lifecycle, _, surfaces = await _finish_run(
        tasks, frontend, folder, "Report posted.", thread_id=chat.thread_key
    )
    assert surfaces == [chat]
    assert not frontend.opened
    assert chat.notices[-1].title is not None and chat.notices[-1].title.startswith("📁")
    lifecycle.close.assert_not_awaited()


async def test_a_job_that_asks_for_a_yes_keeps_its_thread_open(
    monkeypatch: pytest.MonkeyPatch, tmp_path, tasks: TaskRepository, finish_on: None
) -> None:
    folder = _jog_env(monkeypatch, tmp_path)
    frontend = _Frontend(folder)
    lifecycle, _, _ = await _finish_run(tasks, frontend, folder, "James replied. Send the quote?")
    lifecycle.close.assert_not_awaited()


async def test_flag_off_no_jog_and_no_close(
    monkeypatch: pytest.MonkeyPatch, tmp_path, tasks: TaskRepository
) -> None:
    folder = _jog_env(monkeypatch, tmp_path)
    frontend = _Frontend(folder)
    lifecycle, _, _ = await _finish_run(tasks, frontend, folder, "Tidied 3 folders.")
    [opened] = frontend.opened
    assert opened.notices[-1].title == "Done"
    lifecycle.close.assert_not_awaited()


async def test_unattended_jog_follows_the_flag(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    folder = _jog_env(monkeypatch, tmp_path)
    config = RunConfig(
        surface=MemorySurface(working_dir=folder),
        runner=_runner(folder),
        prompt="nightly job",
        unattended=True,
    )
    assert await _jog_notice(config, NoticeLevel.SUCCESS, ()) is None
    monkeypatch.setenv("CCDB_SCHEDULED_FINISH", "on")
    notice = await _jog_notice(config, NoticeLevel.SUCCESS, ())
    assert notice is not None and notice.title == "📁 made-up-shop"


async def test_a_reply_waiting_in_the_jobs_own_thread_keeps_it_open(
    monkeypatch: pytest.MonkeyPatch, tasks: TaskRepository, finish_on: None
) -> None:
    """He started talking in the job's thread while it ran: it is their chat now."""
    bot, chat, queued, thread, turns = _main_chat(monkeypatch)
    chat.lifecycle = MagicMock()
    chat.lifecycle.close = AsyncMock()
    chat.lifecycle.complete_pending_close = AsyncMock()
    starter = AsyncMock()
    starter.create_thread = AsyncMock(return_value=thread)
    channel = MagicMock(spec=discord.TextChannel)
    channel.send = AsyncMock(return_value=starter)
    bot.get_channel = MagicMock(side_effect=lambda cid: {CHANNEL: channel, THREAD: thread}.get(cid))
    scheduler = SchedulerCog(bot, MagicMock(), repo=tasks, session_repo=chat.repo)
    task = await tasks.get(
        await tasks.create(
            name="daily tidy", prompt="p", interval_seconds=86400, channel_id=CHANNEL
        )
    )
    running: list[asyncio.Task] = []
    with (
        patch("claude_discord.cogs.scheduler.build_headless_runner", AsyncMock()),
        patch("claude_discord.cogs.scheduler.run_claude_with_config", turns.scheduled_run),
    ):
        try:
            running.append(asyncio.create_task(scheduler._run_task(task)))
            await _wait(turns.started["scheduled"])
            running.append(asyncio.create_task(chat._handle_thread_reply(_message(thread, "hi"))))
            await _wait(queued["hi"])
            turns.release["scheduled"].set()
            await _wait(turns.started["hi"])
            turns.release["hi"].set()
            await asyncio.wait_for(asyncio.gather(*running), 2)
        finally:
            for name in ("scheduled", "hi"):
                turns.release[name].set()
            await asyncio.wait_for(asyncio.gather(*running, return_exceptions=True), 2)
    chat.lifecycle.close.assert_not_awaited()


# --- 3. A job whose home is gone says so once -----------------------------------


def _gone_bot(alerts: MagicMock | None, *, channel: MagicMock | None = None) -> MagicMock:
    bot = MagicMock()
    bot.cogs = {}
    known = {ALERTS: alerts, CHANNEL: channel}
    bot.get_channel = MagicMock(side_effect=lambda cid: known.get(cid))
    bot.fetch_channel = AsyncMock(side_effect=discord.NotFound(MagicMock(status=404), "gone"))
    return bot


def _alerts() -> MagicMock:
    alerts = MagicMock(spec=discord.TextChannel)
    alerts.send = AsyncMock()
    return alerts


async def test_channel_and_thread_gone_sends_one_alert_naming_the_job(
    monkeypatch: pytest.MonkeyPatch,
    tasks: TaskRepository,
    finish_on: None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("CCDB_ALERTS_CHANNEL_ID", str(ALERTS))
    alerts = _alerts()
    scheduler = SchedulerCog(_gone_bot(alerts), MagicMock(), repo=tasks)
    task = await tasks.get(
        await tasks.create(
            name="daily tidy",
            prompt="p",
            interval_seconds=86400,
            channel_id=CHANNEL,
            thread_id=THREAD,
        )
    )
    with (
        caplog.at_level(logging.DEBUG),
        patch("claude_discord.cogs.scheduler.run_claude_with_config", AsyncMock()) as run,
    ):
        await scheduler._run_task(task)
    run.assert_not_awaited()
    alerts.send.assert_awaited_once()
    text = alerts.send.await_args.args[0]
    assert "daily tidy" in text
    assert not [r for r in caplog.records if r.exc_info], "no traceback, handled or not"


async def test_only_the_channel_gone_also_sends_one_alert(
    monkeypatch: pytest.MonkeyPatch, tasks: TaskRepository, finish_on: None
) -> None:
    monkeypatch.setenv("CCDB_ALERTS_CHANNEL_ID", str(ALERTS))
    alerts = _alerts()
    scheduler = SchedulerCog(_gone_bot(alerts), MagicMock(), repo=tasks)
    task = await tasks.get(
        await tasks.create(name="weekly report", prompt="p", interval_seconds=60, channel_id=1)
    )
    await scheduler._run_task(task)
    alerts.send.assert_awaited_once()
    assert "weekly report" in alerts.send.await_args.args[0]


async def test_thread_gone_but_channel_there_runs_in_a_new_thread_and_says_so(
    monkeypatch: pytest.MonkeyPatch, tasks: TaskRepository, finish_on: None
) -> None:
    monkeypatch.setenv("CCDB_ALERTS_CHANNEL_ID", str(ALERTS))
    alerts = _alerts()
    thread = MagicMock(spec=discord.Thread)
    thread.id = 4343
    starter = AsyncMock()
    starter.create_thread = AsyncMock(return_value=thread)
    channel = MagicMock(spec=discord.TextChannel)
    channel.send = AsyncMock(return_value=starter)
    scheduler = SchedulerCog(_gone_bot(alerts, channel=channel), MagicMock(), repo=tasks)
    task = await tasks.get(
        await tasks.create(
            name="daily tidy",
            prompt="p",
            interval_seconds=86400,
            channel_id=CHANNEL,
            thread_id=THREAD,
        )
    )
    with (
        patch("claude_discord.cogs.scheduler.build_headless_runner", AsyncMock()),
        patch("claude_discord.cogs.scheduler.run_claude_with_config", AsyncMock()) as run,
    ):
        await scheduler._run_task(task)
    run.assert_awaited_once()
    assert run.await_args.args[0].surface.thread_key == 4343
    alerts.send.assert_awaited_once()
    assert "daily tidy" in alerts.send.await_args.args[0]


async def test_an_alert_that_cannot_be_posted_is_logged_not_raised(
    monkeypatch: pytest.MonkeyPatch, tasks: TaskRepository, finish_on: None
) -> None:
    monkeypatch.setenv("CCDB_ALERTS_CHANNEL_ID", str(ALERTS))
    scheduler = SchedulerCog(_gone_bot(None), MagicMock(), repo=tasks)
    task = await tasks.get(
        await tasks.create(name="daily tidy", prompt="p", interval_seconds=60, channel_id=1)
    )
    await scheduler._run_task(task)  # no exception escapes


async def test_flag_off_a_gone_home_stays_a_log_line(
    monkeypatch: pytest.MonkeyPatch, tasks: TaskRepository
) -> None:
    monkeypatch.setenv("CCDB_ALERTS_CHANNEL_ID", str(ALERTS))
    alerts = _alerts()
    scheduler = SchedulerCog(_gone_bot(alerts), MagicMock(), repo=tasks)
    task = await tasks.get(
        await tasks.create(
            name="daily tidy",
            prompt="p",
            interval_seconds=86400,
            channel_id=CHANNEL,
            thread_id=THREAD,
        )
    )
    await scheduler._run_task(task)
    alerts.send.assert_not_awaited()
