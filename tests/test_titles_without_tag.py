"""Thread titles no longer carry the spoken tag (Casey, 5 Dec 2026).

Project channels now show the folder's star word ("🎬-blue-harbor-vega"), so
"the threads shouldn't have a tag then". The tag still lives in settings and
voice routing reads it from there; titles just stop showing "[vega] ", and an
old one is taken off on the next tag pass (only when there is one to take off,
so no rename is spent on a title that is already right).
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import discord
import pytest

from claude_discord.voice_tags import VoiceTagger


class FakeSettings:
    def __init__(self, initial: dict[str, str] | None = None) -> None:
        self.store = dict(initial or {})

    async def get_all(self) -> dict[str, str]:
        return dict(self.store)

    async def get(self, key: str) -> str | None:
        return self.store.get(key)

    async def set(self, key: str, value: str) -> None:
        self.store[key] = value

    async def delete(self, key: str) -> None:
        self.store.pop(key, None)


def _thread(thread_id: int, name: str) -> MagicMock:
    t = MagicMock(spec=discord.Thread)
    t.id = thread_id
    t.name = name
    t.archived = False
    t.locked = False
    t.edit = AsyncMock()
    return t


@pytest.fixture
def bot() -> MagicMock:
    b = MagicMock()
    b.fetch_channel = AsyncMock(side_effect=AssertionError("should use the cache"))
    return b


async def test_a_new_thread_gets_a_stored_tag_but_an_untouched_title(bot) -> None:
    thread = _thread(10, "📂 the acme")
    bot.get_channel.return_value = thread
    settings = FakeSettings()

    label = await VoiceTagger(bot, settings).tag_thread(thread)

    assert label is not None
    assert settings.store["voice_label:10"] == label
    thread.edit.assert_not_awaited()


async def test_the_tag_pass_strips_an_old_tag_and_keeps_plan(bot) -> None:
    tagged = _thread(10, "[vega] [plan] eBay bot")
    plain = _thread(11, "📂 repo")
    helper = _thread(12, "helper for atlas: check the logs")
    settings = FakeSettings({"voice_label:10": "vega", "voice_label:11": "rigel"})

    await VoiceTagger(bot, settings).rebalance({10: tagged, 11: plain, 12: helper})

    tagged.edit.assert_awaited_once_with(name="[plan] eBay bot")
    plain.edit.assert_not_awaited()
    helper.edit.assert_not_awaited()
    assert settings.store["voice_label:10"] == "vega", "routing still uses the stored tag"


async def test_session_views_strip_an_old_tag_from_the_title(bot) -> None:
    thread = _thread(10, "[vega] 📂 repo")
    bot.get_channel.return_value = thread
    settings = FakeSettings({"voice_label:10": "vega"})
    views = [{"thread_id": 10, "thread_name": "[vega] 📂 repo"}]

    await VoiceTagger(bot, settings).apply(views)

    assert views[0]["voice_label"] == "vega"
    thread.edit.assert_awaited_once_with(name="📂 repo")
