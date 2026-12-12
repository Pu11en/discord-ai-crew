"""A relay to a deleted chat names that chat instead of a nameless error.

Casey's card (7 Dec, q1204 A): "When a message goes to a chat that was deleted, the
bot should say which chat instead of a nameless error". With
``CCDB_RELAY_GONE_NAMED=on`` the relay endpoint answers ``chat "<name>" no longer
exists`` (the id when no name is known), and the background delivery into a cached
thread that Discord already deleted logs the same line instead of leaving an
unhandled "Task exception was never retrieved".
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
from unittest.mock import AsyncMock, MagicMock

import discord
import pytest
from aiohttp.test_utils import TestClient, TestServer

from claude_code_core.session_repo import SessionRepository
from claude_discord.database.models import init_db
from claude_discord.database.notification_repo import NotificationRepository
from claude_discord.database.settings_repo import SettingsRepository
from claude_discord.ext.api_server import ApiServer

SENDER, GONE = 111, 110000000000000259
FLAG = "CCDB_RELAY_GONE_NAMED"


def _not_found() -> discord.NotFound:
    return discord.NotFound(MagicMock(status=404, reason="Not Found"), "Unknown Channel")


@pytest.fixture
async def db_path():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    await init_db(path)
    yield path
    os.unlink(path)


def _make_cog():
    from claude_discord.cogs.claude_chat import ClaudeChatCog

    repo = MagicMock()
    repo.get = AsyncMock(return_value=None)
    runner = MagicMock()
    runner.clone = MagicMock(return_value=MagicMock())
    cog = ClaudeChatCog(bot=MagicMock(), repo=repo, runner=runner)
    cog._run_claude = AsyncMock()
    return cog


def _deleted_thread(name: str = "[lyra] Price checker") -> MagicMock:
    thread = MagicMock(spec=discord.Thread)
    thread.id = GONE
    thread.name = name
    thread.parent_id = 999
    thread.send = AsyncMock(side_effect=_not_found())
    return thread


class _Api:
    def __init__(self, client: TestClient, api: ApiServer, bot: MagicMock) -> None:
        self.client = client
        self.api = api
        self.bot = bot

    async def relay(self, text: str = "the prices are in"):
        return await self.client.post(
            f"/api/threads/{GONE}/message", json={"text": text, "from_thread": SENDER}
        )


@pytest.fixture
async def api(db_path: str):
    notif = NotificationRepository(db_path)
    await notif.init_db()
    bot = MagicMock()
    bot.cogs = {"ClaudeChatCog": MagicMock(deliver_relayed_message=AsyncMock())}
    bot.get_channel.return_value = None  # not in the cache: the bot asks Discord
    bot.fetch_channel = AsyncMock(side_effect=_not_found())
    sessions = SessionRepository(db_path)
    server = ApiServer(repo=notif, bot=bot, session_repo=sessions)
    server.settings_repo = SettingsRepository(db_path)
    client = TestClient(TestServer(server.app))
    await client.start_server()
    yield _Api(client, server, bot)
    await client.close()


# -- the relay endpoint: Discord says the chat is gone ------------------------------------


async def test_relay_to_a_deleted_chat_names_it(api: _Api, monkeypatch, caplog) -> None:
    monkeypatch.setenv(FLAG, "on")
    await api.api.settings_repo.set(
        f"thread_meta:{GONE}", json.dumps({"title": "[lyra] Price checker"})
    )
    with caplog.at_level(logging.WARNING):
        resp = await api.relay()
    assert resp.status == 404
    error = (await resp.json())["error"]
    assert "[lyra] Price checker" in error and "no longer exists" in error
    assert "Unknown Channel" not in error
    assert any(
        "[lyra] Price checker" in r.getMessage() and "no longer exists" in r.getMessage()
        for r in caplog.records
    )


async def test_a_deleted_chat_with_no_title_is_named_by_its_folder(api: _Api, monkeypatch) -> None:
    monkeypatch.setenv(FLAG, "on")
    await api.api.session_repo.ensure_working_dir(
        thread_id=GONE, working_dir="/tmp/projects/price-checker"
    )
    error = (await (await api.relay()).json())["error"]
    assert "price-checker" in error and "no longer exists" in error


async def test_a_deleted_chat_nobody_knows_is_named_by_its_id(api: _Api, monkeypatch) -> None:
    monkeypatch.setenv(FLAG, "on")
    resp = await api.relay()
    assert resp.status == 404
    error = (await resp.json())["error"]
    assert str(GONE) in error and "no longer exists" in error


async def test_a_refused_relay_does_not_use_up_the_cooldown(api: _Api, monkeypatch) -> None:
    monkeypatch.setenv(FLAG, "on")
    assert (await api.relay()).status == 404
    assert (await api.relay()).status == 404  # not 429: nothing was delivered


async def test_flag_off_keeps_the_old_error(api: _Api, monkeypatch) -> None:
    monkeypatch.delenv(FLAG, raising=False)
    resp = await api.relay()
    assert resp.status == 404
    error = (await resp.json())["error"]
    assert "Unknown Channel" in error and "no longer exists" not in error


# -- the background delivery: a cached thread Discord already deleted --------------------


async def test_delivery_into_a_deleted_thread_is_logged_by_name(monkeypatch, caplog) -> None:
    monkeypatch.setenv(FLAG, "on")
    cog = _make_cog()
    thread = _deleted_thread()
    with caplog.at_level(logging.WARNING):
        result = await cog.deliver_relayed_message(thread, "relayed text", interrupt=False)
    assert result is None
    cog._run_claude.assert_not_awaited()
    assert any(
        "[lyra] Price checker" in r.getMessage() and "no longer exists" in r.getMessage()
        for r in caplog.records
    )


async def test_flag_off_delivery_still_raises(monkeypatch) -> None:
    monkeypatch.delenv(FLAG, raising=False)
    cog = _make_cog()
    with pytest.raises(discord.NotFound):
        await cog.deliver_relayed_message(_deleted_thread(), "relayed text", interrupt=False)


async def test_the_relay_endpoints_background_task_raises_nothing(
    api: _Api, monkeypatch, caplog
) -> None:
    """The endpoint answered 202 (the thread was cached); its task must end cleanly."""
    monkeypatch.setenv(FLAG, "on")
    cog = _make_cog()
    thread = _deleted_thread()
    api.bot.cogs = {"ClaudeChatCog": cog}
    api.bot.get_channel.return_value = thread
    deliveries: list[asyncio.Task] = []
    create = asyncio.BaseEventLoop.create_task

    def keep(loop, coro, **kwargs):
        task = create(loop, coro, **kwargs)
        if getattr(coro, "__qualname__", "").endswith("deliver_relayed_message"):
            deliveries.append(task)
        return task

    monkeypatch.setattr(asyncio.BaseEventLoop, "create_task", keep)
    with caplog.at_level(logging.WARNING):
        resp = await api.relay()
        assert resp.status == 202
        assert len(deliveries) == 1
        await asyncio.wait(deliveries, timeout=5)
    task = deliveries[0]
    assert task.done() and task.exception() is None
    thread.send.assert_awaited()
    cog._run_claude.assert_not_awaited()
    assert any("[lyra] Price checker" in r.getMessage() for r in caplog.records)
