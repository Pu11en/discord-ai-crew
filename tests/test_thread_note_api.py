"""POST /api/threads/{id}/note: add a line to the bot's own channel note for a thread.

The nightly harness improver's run leaves a short note in the daily-reports
channel (the message that started its thread). After a fix goes live, the
safe-publish script uses this endpoint to add "Live now" to that note.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, MagicMock

import discord
import pytest
from aiohttp.test_utils import TestClient, TestServer

from claude_discord.database.notification_repo import NotificationRepository
from claude_discord.ext.api_server import ApiServer


def _bot_with_note(content: str, *, by_bot: bool = True) -> tuple[MagicMock, MagicMock]:
    bot = MagicMock()
    me = MagicMock()
    bot.user = me
    note = MagicMock()
    note.author = me if by_bot else MagicMock()
    note.content = content
    note.edit = AsyncMock()
    parent = MagicMock(spec=discord.TextChannel)
    parent.fetch_message = AsyncMock(return_value=note)
    thread = MagicMock(spec=discord.Thread)
    thread.id = 777
    thread.parent = parent
    bot.get_channel.return_value = thread
    return bot, note


@pytest.fixture
async def repo() -> AsyncIterator[NotificationRepository]:
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    r = NotificationRepository(path)
    await r.init_db()
    yield r
    os.unlink(path)


async def _client(repo: NotificationRepository, bot: MagicMock) -> TestClient:
    api = ApiServer(repo=repo, bot=bot, default_channel_id=1, host="127.0.0.1", port=0)
    client = TestClient(TestServer(api.app))
    await client.start_server()
    return client


@pytest.mark.asyncio
async def test_appends_line_to_bots_note(repo: NotificationRepository) -> None:
    bot, note = _bot_with_note("🔄 **nightly-harness-improver**\nFixed the ping.")
    client = await _client(repo, bot)
    try:
        resp = await client.post("/api/threads/777/note", json={"append": "**Live now.**"})
        assert resp.status == 200
        assert (await resp.json())["status"] == "edited"
    finally:
        await client.close()
    note.edit.assert_awaited_once()
    content = note.edit.await_args.kwargs["content"]
    assert content == "🔄 **nightly-harness-improver**\nFixed the ping.\n**Live now.**"
    bot.get_channel.return_value.parent.fetch_message.assert_awaited_once_with(777)


@pytest.mark.asyncio
async def test_refuses_someone_elses_message(repo: NotificationRepository) -> None:
    bot, note = _bot_with_note("hello", by_bot=False)
    client = await _client(repo, bot)
    try:
        resp = await client.post("/api/threads/777/note", json={"append": "x"})
        assert resp.status == 403
    finally:
        await client.close()
    note.edit.assert_not_awaited()


@pytest.mark.asyncio
async def test_needs_text(repo: NotificationRepository) -> None:
    bot, note = _bot_with_note("hello")
    client = await _client(repo, bot)
    try:
        for body in ({}, {"append": ""}, {"append": 5}, {"append": "x" * 301}):
            resp = await client.post("/api/threads/777/note", json=body)
            assert resp.status == 400, body
        resp = await client.post("/api/threads/abc/note", json={"append": "x"})
        assert resp.status == 400
    finally:
        await client.close()
    note.edit.assert_not_awaited()


@pytest.mark.asyncio
async def test_not_a_thread(repo: NotificationRepository) -> None:
    bot, note = _bot_with_note("hello")
    bot.get_channel.return_value = MagicMock(spec=discord.TextChannel)
    client = await _client(repo, bot)
    try:
        resp = await client.post("/api/threads/777/note", json={"append": "x"})
        assert resp.status == 400
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_stays_within_discord_limit(repo: NotificationRepository) -> None:
    bot, note = _bot_with_note("a" * 1990)
    client = await _client(repo, bot)
    try:
        resp = await client.post("/api/threads/777/note", json={"append": "**Live now.**"})
        assert resp.status == 200
    finally:
        await client.close()
    content = note.edit.await_args.kwargs["content"]
    assert len(content) <= 2000
    assert content.endswith("**Live now.**")
