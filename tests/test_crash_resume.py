"""A chat cut off mid-reply by a crash picks up again at the next start (CCDB_CRASH_RESUME).

Each turn is recorded when it starts and forgotten when it ends; a row still there at
the next start is a turn the killed process never finished, and goes through the same
resume path a planned restart uses. All tests run on scratch SQLite files.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import discord
import pytest

import claude_discord.cogs.claude_chat as chat_mod
import claude_discord.database.resume_repo as resume_mod
import claude_discord.database.settings_repo as settings_mod
from claude_code_core.session_repo import DB_BUSY_TIMEOUT_SECONDS
from claude_discord.cogs.claude_chat import ClaudeChatCog
from claude_discord.database.models import init_db
from claude_discord.database.resume_repo import InflightTurnRepository, PendingResumeRepository
from claude_discord.database.settings_repo import SettingsRepository

THREAD_ID = 555


class _StubStatus:
    _stall_hard = 300

    async def set_queued(self) -> None:
        return None

    async def set_thinking(self) -> None:
        return None


@pytest.fixture
async def db_path(tmp_path: Path) -> str:
    path = str(tmp_path / "sessions.db")
    await init_db(path)
    return path


def _rows(db_path: str, table: str) -> list[tuple[Any, ...]]:
    with contextlib.closing(sqlite3.connect(db_path)) as db:
        try:
            return db.execute(f"SELECT thread_id FROM {table}").fetchall()  # noqa: S608
        except sqlite3.OperationalError:
            return []  # the table was never created: nothing recorded


def _snapshot(src: str, dst: str) -> None:
    """What is on disk at this instant (WAL included): the state a SIGKILL leaves."""
    with (
        contextlib.closing(sqlite3.connect(src)) as s,
        contextlib.closing(sqlite3.connect(dst)) as d,
    ):
        s.backup(d)


def _running_cog(db_path: str, monkeypatch: pytest.MonkeyPatch, run: Any) -> ClaudeChatCog:
    """A chat cog whose agent run is ``run`` (everything else stubbed)."""
    bot = MagicMock()
    bot.channel_id = 999
    repo = MagicMock()
    repo.get = AsyncMock(return_value=None)
    repo.save = AsyncMock()
    cog = ClaudeChatCog(
        bot=bot, repo=repo, runner=MagicMock(), resume_repo=PendingResumeRepository(db_path)
    )
    cog._get_dashboard = lambda: None  # type: ignore[method-assign]
    cog._prepare_cross_backend_handoff = AsyncMock(return_value=(None, "work"))
    cog._get_current_model = AsyncMock(return_value=None)
    cog._get_allowed_tools = AsyncMock(return_value=None)
    cog._get_current_effort = AsyncMock(return_value=None)
    runner = MagicMock()
    runner.command = "claude"
    cog._build_runner_for_thread = AsyncMock(return_value=runner)
    monkeypatch.setattr(chat_mod, "run_claude_with_config", run)
    monkeypatch.setattr(chat_mod, "StatusManager", lambda *a, **k: _StubStatus())
    return cog


def _thread() -> MagicMock:
    thread = MagicMock(spec=discord.Thread)
    thread.id = THREAD_ID
    thread.send = AsyncMock(return_value=MagicMock())
    thread.parent = MagicMock(spec=discord.TextChannel)
    return thread


def _message() -> MagicMock:
    message = MagicMock(spec=discord.Message)
    message.author = SimpleNamespace(id=42, bot=False)
    return message


def _starting_cog(db_path: str) -> tuple[ClaudeChatCog, AsyncMock]:
    """A freshly started bot over ``db_path``; returns it and its (stubbed) agent run."""
    bot = MagicMock()
    bot.get_channel.return_value = _thread()
    repo = MagicMock()
    repo.get = AsyncMock(
        return_value=SimpleNamespace(session_id="sess-1", working_dir=None, lifecycle_state=None)
    )
    cog = ClaudeChatCog(
        bot=bot, repo=repo, runner=MagicMock(), resume_repo=PendingResumeRepository(db_path)
    )
    run = AsyncMock()
    cog._run_claude = run  # type: ignore[method-assign]
    return cog, run


async def _wait_for(check: Any) -> None:
    for _ in range(200):
        if check():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition never became true")


@pytest.mark.asyncio
async def test_killed_turn_leaves_one_row_and_next_start_resumes_it_once(
    db_path: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CCDB_CRASH_RESUME", "on")
    never = asyncio.Event()

    async def hangs(_config: Any) -> None:
        await never.wait()

    cog = _running_cog(db_path, monkeypatch, hangs)
    turn = asyncio.create_task(cog._run_claude(_message(), _thread(), "work", None, chat_only=True))
    await _wait_for(lambda: _rows(db_path, "inflight_turns"))

    killed = str(tmp_path / "after-kill.db")
    _snapshot(db_path, killed)  # the process dies here: no end hook ever runs
    turn.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await turn

    assert _rows(killed, "inflight_turns") == [(THREAD_ID,)]

    fresh, run = _starting_cog(killed)
    await fresh.on_ready()
    await asyncio.sleep(0)

    assert run.await_count == 1
    assert run.await_args.args[1].id == THREAD_ID
    assert run.await_args.kwargs["session_id"] == "sess-1"
    assert _rows(killed, "inflight_turns") == []
    assert _rows(killed, "pending_resumes") == []

    await fresh.on_ready()  # a Discord reconnect: nothing resumes twice
    await asyncio.sleep(0)
    assert run.await_count == 1


@pytest.mark.asyncio
async def test_turn_that_ends_normally_leaves_no_row_and_no_resume(
    db_path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CCDB_CRASH_RESUME", "on")
    seen: list[list[tuple[Any, ...]]] = []

    async def finishes(_config: Any) -> None:
        seen.append(_rows(db_path, "inflight_turns"))

    cog = _running_cog(db_path, monkeypatch, finishes)
    await cog._run_claude(_message(), _thread(), "work", None, chat_only=True)

    assert seen == [[(THREAD_ID,)]]  # recorded while it ran
    assert _rows(db_path, "inflight_turns") == []

    fresh, run = _starting_cog(db_path)
    await fresh.on_ready()
    await asyncio.sleep(0)
    run.assert_not_awaited()


@pytest.mark.asyncio
async def test_planned_restart_resume_is_kept_over_the_crash_row(
    db_path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A chat marked by a planned restart keeps its own prompt; still one resume."""
    monkeypatch.setenv("CCDB_CRASH_RESUME", "on")
    await InflightTurnRepository(db_path).begin(THREAD_ID)
    await PendingResumeRepository(db_path).mark(
        THREAD_ID, session_id="sess-1", reason="self_restart", resume_prompt="Finish the deploy."
    )

    fresh, run = _starting_cog(db_path)
    await fresh.on_ready()
    await asyncio.sleep(0)

    assert run.await_count == 1
    assert run.await_args.args[2] == "Finish the deploy."
    assert _rows(db_path, "inflight_turns") == []


@pytest.mark.asyncio
async def test_record_write_retries_after_database_is_locked(
    db_path: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(resume_mod, "INFLIGHT_BUSY_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(resume_mod, "INFLIGHT_RETRY_DELAYS", (0.3, 0.3, 0.3))
    repo = InflightTurnRepository(db_path)
    await repo.end(1)  # creates the table before the lock is taken

    blocker = sqlite3.connect(db_path, isolation_level=None)
    blocker.execute("BEGIN EXCLUSIVE")
    asyncio.get_running_loop().call_later(0.2, blocker.execute, "COMMIT")
    try:
        with caplog.at_level(logging.INFO, logger=resume_mod.__name__):
            await repo.begin(THREAD_ID)
    finally:
        blocker.close()

    assert any("locked" in r.getMessage() for r in caplog.records)  # first try hit the lock
    assert _rows(db_path, "inflight_turns") == [(THREAD_ID,)]  # and the retry succeeded


@pytest.mark.asyncio
async def test_settings_repository_waits_as_long_as_the_session_store(
    db_path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    timeouts: list[Any] = []
    real_connect = settings_mod.aiosqlite.connect

    def spy(path: str, **kwargs: Any) -> Any:
        timeouts.append(kwargs.get("timeout"))
        return real_connect(path, **kwargs)

    monkeypatch.setattr(settings_mod.aiosqlite, "connect", spy)
    repo = SettingsRepository(db_path)
    await repo.set("k", "v")
    assert await repo.get("k") == "v"
    assert await repo.get_all() == {"k": "v"}
    assert await repo.delete("k")

    assert DB_BUSY_TIMEOUT_SECONDS == 30.0
    assert timeouts == [30.0] * 4


@pytest.mark.asyncio
async def test_flag_off_writes_no_rows(db_path: str, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[list[tuple[Any, ...]]] = []

    async def finishes(_config: Any) -> None:
        seen.append(_rows(db_path, "inflight_turns"))

    never = asyncio.Event()

    async def hangs(_config: Any) -> None:
        await never.wait()

    cog = _running_cog(db_path, monkeypatch, finishes)
    await cog._run_claude(_message(), _thread(), "work", None, chat_only=True)
    assert seen == [[]]

    cog = _running_cog(db_path, monkeypatch, hangs)
    turn = asyncio.create_task(cog._run_claude(_message(), _thread(), "work", None, chat_only=True))
    await asyncio.sleep(0.1)
    assert _rows(db_path, "inflight_turns") == []
    turn.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await turn
