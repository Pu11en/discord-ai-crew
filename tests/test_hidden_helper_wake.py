"""A hidden helper that stops without a report wakes the chat that started it.

Casey's card (7 Dec, q1211 A): "When a hidden helper quits without finishing, wake
the main chat so it picks the job back up". With ``CCDB_HELPER_NO_REPORT_WAKE=on``
a hidden helper whose turn ends with no result starts one turn in its parent (or the
parent's newest part, when that chat moved on) carrying "your helper stopped without
a report: <helper>"; a helper that reported wakes its parent once, as before.
"""

from __future__ import annotations

import asyncio
import os
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import discord
import pytest
from aiohttp.test_utils import TestClient, TestServer

from claude_code_core.session_repo import SessionRepository
from claude_discord import hidden_helpers
from claude_discord.cogs.run_config import RunConfig
from claude_discord.database.models import init_db
from claude_discord.database.notification_repo import NotificationRepository
from claude_discord.database.settings_repo import SettingsRepository
from claude_discord.ext.api_server import ApiServer
from claude_discord.hidden_helpers import HIDDEN_ORIGIN
from claude_discord.lifecycle_adapters import ChatTurnActivity
from claude_discord.session_family import StoredWrapUpWriter, record_continuation
from claude_discord.session_lifecycle import SessionLifecycleService

PARENT = 110000000000000168
NEWER = 110000000000000266  # the parent chat's part 2
HELPER = {"role": "helper", "goal": "Check the prices", "done_when": "prices file saved"}
FLAG = "CCDB_HELPER_NO_REPORT_WAKE"


@pytest.fixture
async def db_path():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    await init_db(path)
    yield path
    os.unlink(path)


def _thread(thread_id: int, name: str) -> MagicMock:
    thread = MagicMock(spec=discord.Thread)
    thread.id = thread_id
    thread.name = name
    thread.send = AsyncMock()
    return thread


class _Fx:
    def __init__(self, client, api, cog, threads) -> None:
        self.client = client
        self.api = api
        self.cog = cog
        self.threads = threads

    async def spawn(self) -> int:
        resp = await self.client.post(
            "/api/spawn",
            json={"prompt": "Check the prices", "parent_thread_id": str(PARENT), **HELPER},
        )
        assert resp.status == 201, await resp.text()
        return int((await resp.json())["thread_id"])

    async def settle(self, key: int) -> None:
        """Wait until the helper is closed and every wake task has finished."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 15
        while True:
            record = await self.api.session_repo.get(key)
            if record is not None and record.is_closed and key not in self.cog._active_runners:
                break
            if loop.time() > deadline:
                raise AssertionError(f"helper {key} did not close: {record}")
            await asyncio.sleep(0.01)
        while self.api._wake_tasks:
            await asyncio.gather(*list(self.api._wake_tasks), return_exceptions=True)

    def wakes(self) -> list[tuple[int, str]]:
        return [
            (call.args[0].id, call.args[1])
            for call in self.cog.deliver_relayed_message.await_args_list
        ]


@pytest.fixture
async def fx(db_path: str, tmp_path: Path, monkeypatch):
    monkeypatch.setenv("CCDB_HELPERS_HIDDEN", "on")
    monkeypatch.setenv("CCDB_HELPERS_TRANSCRIPT_DIR", str(tmp_path / "transcripts"))
    notif = NotificationRepository(db_path)
    await notif.init_db()
    settings = SettingsRepository(db_path)
    sessions = SessionRepository(db_path)
    threads = {
        PARENT: _thread(PARENT, "[lyra] Discord bot"),
        NEWER: _thread(NEWER, "[lyra] Discord bot part 2"),
    }
    channel = MagicMock(spec=discord.TextChannel)
    channel.create_thread = AsyncMock(side_effect=AssertionError("no thread may be made"))

    cog = MagicMock()
    cog.spawn_session = AsyncMock(side_effect=AssertionError("no visible spawn"))
    cog.deliver_relayed_message = AsyncMock()
    cog._active_runners = {}
    cog._active_tasks = {}
    cog.repo = sessions
    cog._backend_settings = None
    cog._factory = None
    cog._registry = None
    cog.runner = MagicMock()
    cog.runner.working_dir = "/tmp/x"
    cog.runner.clone.return_value = MagicMock(working_dir=None, api_port=8080)

    bot = MagicMock()
    bot.get_channel.side_effect = lambda cid: channel if cid == 12345 else threads.get(cid)
    bot.fetch_channel = AsyncMock(side_effect=AssertionError("cached threads only"))
    bot.cogs = {"ClaudeChatCog": cog}

    api = ApiServer(repo=notif, bot=bot, default_channel_id=12345, session_repo=sessions)
    api.settings_repo = settings
    api.lifecycle = SessionLifecycleService(
        sessions, turns=ChatTurnActivity(cog), wrap_up_writer=StoredWrapUpWriter(settings)
    )
    await sessions.save(thread_id=PARENT, session_id="s-parent")
    client = TestClient(TestServer(api.app))
    await client.start_server()
    yield _Fx(client, api, cog, threads)
    await asyncio.wait_for(asyncio.gather(*api._wake_tasks, return_exceptions=True), 30)
    await client.close()


def _run_ending(reply: str, release: asyncio.Event | None = None):
    """Stands in for the agent run: records the session, maybe waits, then replies."""

    async def run(config: RunConfig) -> str | None:
        await config.repo.ensure_working_dir(
            thread_id=config.surface.thread_key, working_dir="/tmp/x", origin=HIDDEN_ORIGIN
        )
        if release is not None:
            await release.wait()
        if config.result_sink is not None:
            await config.result_sink(reply, None)
        return "s-helper"

    return run


async def test_a_helper_that_stops_without_a_report_wakes_its_parent_once(
    fx: _Fx, monkeypatch
) -> None:
    monkeypatch.setenv(FLAG, "on")
    monkeypatch.setattr(
        hidden_helpers, "run_claude_with_config", _run_ending("I could not find the price list.")
    )
    key = await fx.spawn()
    await fx.settle(key)

    wakes = fx.wakes()
    assert len(wakes) == 1
    thread_id, prompt = wakes[0]
    assert thread_id == PARENT
    assert "your helper stopped without a report" in prompt.lower()
    assert "Check the prices" in prompt  # names the helper
    assert "could not find the price list" in prompt
    assert f"<#{key}>" not in prompt
    # The wake replaces the plain notice: the chat is not told twice.
    fx.threads[PARENT].send.assert_not_awaited()


async def test_the_wake_goes_to_the_parents_newest_part(fx: _Fx, monkeypatch) -> None:
    monkeypatch.setenv(FLAG, "on")
    await fx.api.session_repo.save(thread_id=NEWER, session_id="s-newer")
    await record_continuation(fx.api.settings_repo, PARENT, NEWER)
    monkeypatch.setattr(hidden_helpers, "run_claude_with_config", _run_ending("half done"))
    key = await fx.spawn()
    await fx.settle(key)

    wakes = fx.wakes()
    assert [thread_id for thread_id, _ in wakes] == [NEWER]
    assert "Check the prices" in wakes[0][1]


async def test_a_helper_whose_run_fails_also_wakes_its_parent_once(fx: _Fx, monkeypatch) -> None:
    monkeypatch.setenv(FLAG, "on")

    async def broken(config: RunConfig) -> str | None:
        await config.repo.ensure_working_dir(
            thread_id=config.surface.thread_key, working_dir="/tmp/x", origin=HIDDEN_ORIGIN
        )
        raise RuntimeError("boom")

    monkeypatch.setattr(hidden_helpers, "run_claude_with_config", broken)
    key = await fx.spawn()
    await fx.settle(key)
    wakes = fx.wakes()
    assert len(wakes) == 1 and wakes[0][0] == PARENT
    assert "Check the prices" in wakes[0][1]


async def test_a_helper_that_reported_causes_no_extra_wake(fx: _Fx, monkeypatch) -> None:
    monkeypatch.setenv(FLAG, "on")
    release = asyncio.Event()
    monkeypatch.setattr(
        hidden_helpers, "run_claude_with_config", _run_ending("Prices saved", release)
    )
    key = await fx.spawn()
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 15
    while key not in fx.cog._active_runners or await fx.api.session_repo.get(key) is None:
        assert loop.time() < deadline
        await asyncio.sleep(0.01)
    close = await fx.client.post(
        f"/api/threads/{key}/close",
        json={"done": True, "result": "prices saved: `make test` 4 passed", "wrap_up": "Done."},
    )
    assert (await close.json())["state"] == "pending"
    release.set()
    await fx.settle(key)

    wakes = fx.wakes()
    assert len(wakes) == 1  # the result's own wake, nothing more
    assert "4 passed" in wakes[0][1]
    assert "stopped without a report" not in wakes[0][1].lower()


async def test_flag_off_keeps_the_plain_notice_and_wakes_nobody(fx: _Fx, monkeypatch) -> None:
    monkeypatch.delenv(FLAG, raising=False)
    monkeypatch.setattr(
        hidden_helpers, "run_claude_with_config", _run_ending("I could not find the price list.")
    )
    key = await fx.spawn()
    await fx.settle(key)

    fx.cog.deliver_relayed_message.assert_not_awaited()
    posted = fx.threads[PARENT].send.await_args.args[0]
    assert "stopped without a result" in posted and "could not find the price list" in posted


class TestSetting:
    def test_off_by_default(self) -> None:
        assert hidden_helpers.no_report_wake_enabled({}) is False

    @pytest.mark.parametrize("value", ["on", "1", "true", "YES"])
    def test_on(self, value: str) -> None:
        assert hidden_helpers.no_report_wake_enabled({FLAG: value}) is True
