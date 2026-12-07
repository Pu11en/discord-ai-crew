"""The Discord Bot's own folder is Atlas's (Casey, 5 Dec 2026).

The Ultraplan chat (``ULTRAPLAN_LABEL``) IS the Discord Bot's chat, so the bot's
folder (``CCDB_ULTRAPLAN_BOT_FOLDER``, else ``discord-ai-crew``) never takes a
pool word: its project channel reads ``🤖-discord-ai-crew-atlas``, a word stored
for it before (orion on 5 Dec) is cleared, and that word goes back to the pool.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from claude_discord import folder_labels
from claude_discord import project_channels as pc
from claude_discord.voice_labels import ULTRAPLAN_LABEL
from tests.test_project_channel_tags import _editable
from tests.test_project_channels import CATEGORY, FALLBACK, _Bot, _Category
from tests.test_voice_tags_on_create import FakeSettings

BOT = "/home/x/projects/discord-ai-crew"


@pytest.fixture
def on(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    icons = tmp_path / "icons.json"
    icons.write_text(json.dumps({"discord-ai-crew": "🤖"}))
    monkeypatch.setenv("CCDB_PROJECT_CHANNELS", "on")
    monkeypatch.setenv("CCDB_PROJECTS_CATEGORY_ID", str(CATEGORY))
    monkeypatch.setenv("CCDB_PROJECT_ICONS_FILE", str(icons))
    monkeypatch.setenv("CCDB_FOLDER_LABELS", "blue-harbor=vega")
    monkeypatch.delenv("CCDB_ULTRAPLAN_BOT_FOLDER", raising=False)


class TestBotFolder:
    def test_default_and_configured(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("CCDB_ULTRAPLAN_BOT_FOLDER", raising=False)
        assert folder_labels.bot_folder() == "discord-ai-crew"
        monkeypatch.setenv("CCDB_ULTRAPLAN_BOT_FOLDER", "/srv/My-Bot/")
        assert folder_labels.bot_folder() == "my-bot"

    async def test_a_stored_pool_word_is_cleared_and_freed(self, on: None) -> None:
        store = FakeSettings({"folder_label:discord-ai-crew": "orion"})
        words = await folder_labels.folder_words(store)
        assert "discord-ai-crew" not in words
        assert "orion" not in words.values()
        assert "folder_label:discord-ai-crew" not in store.store

    def test_the_seed_never_gives_it_a_pool_word(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("CCDB_ULTRAPLAN_BOT_FOLDER", raising=False)
        monkeypatch.setenv("CCDB_FOLDER_LABELS", "discord-ai-crew=orion,blue-harbor=vega")
        assert folder_labels.seeded() == {"blue-harbor": "vega"}


class TestChannel:
    def test_name_carries_atlas(self, on: None) -> None:
        assert pc.channel_name(BOT) == f"🤖-discord-ai-crew-{ULTRAPLAN_LABEL}"

    async def test_orion_channel_is_renamed_to_atlas_on_start(self, on: None) -> None:
        category = _Category(["🤖-discord-ai-crew-orion", "🎬-blue-harbor"])
        ids = [c.id for c in category.text_channels]
        renames = _editable(category)
        store = FakeSettings({"folder_label:discord-ai-crew": "orion"})
        done = await pc.ProjectChannels(_Bot(category), store=store).add_tags()
        assert ("🤖-discord-ai-crew-orion", "🤖-discord-ai-crew-atlas") in done
        assert [c.id for c in category.text_channels] == ids
        assert renames == done
        assert "folder_label:discord-ai-crew" not in store.store

    async def test_new_chat_finds_the_atlas_channel(self, on: None) -> None:
        category = _Category(["🤖-discord-ai-crew-atlas"])
        renames = _editable(category)
        found = await pc.ProjectChannels(_Bot(category)).channel_for(FALLBACK, BOT)
        assert found is category.text_channels[0]
        assert renames == [] and category.created == []

    async def test_configured_folder_wins(self, on: None, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CCDB_ULTRAPLAN_BOT_FOLDER", "/p/home-bot")
        category = _Category()
        chans = pc.ProjectChannels(_Bot(category))
        await chans.channel_for(FALLBACK, "/p/home-bot")
        await chans.channel_for(FALLBACK, BOT)
        assert category.created == ["📂-home-bot-atlas", "🤖-discord-ai-crew"]
