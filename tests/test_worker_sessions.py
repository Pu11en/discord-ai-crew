"""Sessions spawned without a voice tag must never take one (tag allocation integrity)."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import discord
import pytest

from claude_discord.cogs.claude_chat import ClaudeChatCog
from claude_discord.database.models import init_db
from claude_discord.database.repository import SessionRepository
from claude_discord.database.settings_repo import SettingsRepository
from claude_discord.voice_tags import VoiceTagger


@pytest.fixture
async def stores(tmp_path):
    path = str(tmp_path / "sessions.db")
    await init_db(path)
    return SessionRepository(path), SettingsRepository(path)


def thread_at(thread_id=123):
    thread = MagicMock(spec=discord.Thread)
    thread.id = thread_id
    thread.name = "worker"
    thread.archived = False
    thread.locked = False
    thread.send = AsyncMock()
    thread.edit = AsyncMock()
    return thread


async def test_worker_create_event_cannot_take_a_tag_before_registration(stores):
    repo, settings = stores
    bot = MagicMock(settings_repo=settings)
    cog = ClaudeChatCog(bot=bot, repo=repo, runner=MagicMock(), settings_repo=settings)
    thread = thread_at()
    events = []

    async def create(**kwargs):
        events.append(asyncio.create_task(cog.on_thread_create(thread)))
        await asyncio.sleep(0)  # Discord event can precede the REST response
        return thread

    channel = MagicMock(create_thread=AsyncMock(side_effect=create))
    await cog.spawn_session(channel, "work", auto_start=False, voice_addressable=False)
    await asyncio.gather(*events)
    assert await settings.get("voice_label:123") is None
    assert await VoiceTagger(bot, settings).tag_thread(thread) is None
    views = [{"thread_id": 123, "closed": False}]
    await VoiceTagger(bot, settings).apply(views)
    assert views[0]["voice_label"] is None
    thread.edit.assert_not_awaited()


async def test_excluded_worker_releases_old_tag_even_outside_page(stores):
    _, settings = stores
    await settings.set("voice_addressable:123", "false")
    await settings.set("voice_label:123", "vega")
    await settings.set("voice_label:124", "rigel")
    views = [{"thread_id": 124, "closed": False}]
    await VoiceTagger(MagicMock(), settings).apply(views)
    assert await settings.get("voice_label:123") is None
    assert views[0]["voice_label"] == "rigel"


async def test_failed_worker_exclusion_cannot_leave_a_tagged_orphan(stores):
    """Task 3.2: a storage failure while registering a worker must not free it for tagging."""
    repo, settings = stores
    bot = MagicMock(settings_repo=settings)
    cog = ClaudeChatCog(bot=bot, repo=repo, runner=MagicMock(), settings_repo=settings)
    thread = thread_at()
    events = []
    real_set = settings.set

    async def failing_set(key, value):
        if key.startswith("voice_addressable:"):
            raise OSError("settings unavailable")
        return await real_set(key, value)

    settings.set = failing_set

    async def create(**kwargs):
        events.append(asyncio.create_task(cog.on_thread_create(thread)))
        await asyncio.sleep(0)
        return thread

    channel = MagicMock(create_thread=AsyncMock(side_effect=create))
    with pytest.raises(OSError):
        await cog.spawn_session(channel, "work", auto_start=False, voice_addressable=False)
    await asyncio.gather(*events)
    assert await settings.get("voice_label:123") is None, "an internal worker took a user tag"
    thread.edit.assert_not_awaited()
