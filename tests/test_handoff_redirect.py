"""A message for a thread that handed off goes to its newest part, not the closed one.

Casey (3 Dec 2026): part 2 closed itself after handing off to part 3, then a helper that
still had part 2's address messaged it, which reopened part 2 and started a turn there.
"""

from __future__ import annotations

import asyncio
import os
import tempfile
from unittest.mock import AsyncMock, MagicMock

import discord
import pytest
from aiohttp.test_utils import TestClient, TestServer

from claude_discord.database.models import init_db
from claude_discord.database.notification_repo import NotificationRepository
from claude_discord.database.settings_repo import SettingsRepository
from claude_discord.ext.api_server import ApiServer
from claude_discord.session_family import latest_part, record_continuation

HELPER, PART2, PART3, PART4 = 111, 222, 333, 444


@pytest.fixture
async def store() -> SettingsRepository:
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    await init_db(path)
    yield SettingsRepository(path)
    os.unlink(path)


async def test_latest_part_follows_the_chain(store: SettingsRepository) -> None:
    assert await latest_part(store, PART2) == PART2
    await record_continuation(store, PART2, PART3)
    await record_continuation(store, PART3, PART4)
    assert await latest_part(store, PART2) == PART4
    assert await latest_part(store, PART4) == PART4


async def test_latest_part_survives_a_loop(store: SettingsRepository) -> None:
    await record_continuation(store, PART2, PART3)
    await record_continuation(store, PART3, PART2)
    assert await latest_part(store, PART2) in {PART2, PART3}


async def test_relay_to_a_handed_off_thread_reaches_the_newest_part(
    store: SettingsRepository,
) -> None:
    await record_continuation(store, PART2, PART3)
    cog = MagicMock()
    cog.deliver_relayed_message = AsyncMock()
    threads = {}
    for tid in (HELPER, PART2, PART3):
        t = MagicMock(spec=discord.Thread)
        t.id = tid
        t.name = f"thread {tid}"
        threads[tid] = t
    bot = MagicMock()
    bot.cogs = {"ClaudeChatCog": cog}
    bot.get_channel.side_effect = threads.get
    api = ApiServer(repo=NotificationRepository(store.db_path), bot=bot, port=0)
    api.settings_repo = store
    client = TestClient(TestServer(api.app))
    await client.start_server()
    try:
        resp = await client.post(
            f"/api/threads/{PART2}/message", json={"text": "done", "from_thread": HELPER}
        )
        assert resp.status == 202
        body = await resp.json()
        assert body["thread_id"] == PART3 and body["redirected_from"] == PART2
        await asyncio.sleep(0)
        assert cog.deliver_relayed_message.call_args.args[0] is threads[PART3]
    finally:
        await client.close()
