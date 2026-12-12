"""Project channels show their folder's star tag (Casey, 5 Dec 2026).

"On the channels, next to Blue Harbor it should have the tag of it because I
forget." A folder with a fixed word (``CCDB_FOLDER_LABELS`` or one stored for it)
gets ``-<word>`` after its name: ``🎬-blue-harbor-vega``. Existing project channels
are renamed once on start, keeping their ids; anything that finds a project by
its channel name still finds it with the tag on.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from claude_discord import project_channels as pc
from claude_discord.ultraplan_rules import channel_folder
from claude_discord.ultraplan_switch import channel_project
from tests.test_project_channels import BLUE_HARBOR, CATEGORY, FALLBACK, _Bot, _Category
from tests.test_voice_tags_on_create import FakeSettings

SEED = "blue-harbor=vega,sysmap=rigel,Acme-gaming=lyra"


@pytest.fixture
def on(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    icons = tmp_path / "icons.json"
    icons.write_text(json.dumps({"blue-harbor": "🎬"}))
    monkeypatch.setenv("CCDB_PROJECT_CHANNELS", "on")
    monkeypatch.setenv("CCDB_PROJECTS_CATEGORY_ID", str(CATEGORY))
    monkeypatch.setenv("CCDB_PROJECT_ICONS_FILE", str(icons))


@pytest.fixture
def tagged(on: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CCDB_FOLDER_LABELS", SEED)


def _editable(category: _Category) -> list[tuple[str, str]]:
    renames: list[tuple[str, str]] = []
    for channel in category.text_channels:

        async def edit(*, name: str, channel: Any = channel, **_: Any) -> None:
            renames.append((channel.name, name))
            channel.name = name

        channel.edit = edit
    return renames


class TestName:
    def test_a_folder_with_a_word_gets_it_after_its_name(self, tagged: None) -> None:
        assert pc.channel_name(BLUE_HARBOR) == "🎬-blue-harbor-vega"
        assert pc.channel_name("/p/Acme-gaming") == "📂-acme-gaming-lyra"
        assert pc.channel_name("/p/loose-end") == "📂-loose-end"

    def test_without_folder_words_names_stay_as_they_were(self, on: None) -> None:
        assert pc.channel_name(BLUE_HARBOR) == "🎬-blue-harbor"

    def test_words_can_be_passed_in(self, on: None) -> None:
        assert pc.channel_name("/p/brand-new", tags={"brand-new": "kaus"}) == "📂-brand-new-kaus"


class TestChannelFor:
    async def test_a_new_channel_carries_the_word(self, tagged: None) -> None:
        category = _Category()
        await pc.ProjectChannels(_Bot(category)).channel_for(FALLBACK, BLUE_HARBOR)
        assert category.created == ["🎬-blue-harbor-vega"]

    async def test_an_old_channel_is_found_and_renamed_once_keeping_its_id(
        self, tagged: None
    ) -> None:
        category = _Category(["🎬-blue-harbor"])
        old_id = category.text_channels[0].id
        renames = _editable(category)
        chans = pc.ProjectChannels(_Bot(category))
        for _ in range(2):
            found = await chans.channel_for(FALLBACK, BLUE_HARBOR)
            assert found.id == old_id and found.name == "🎬-blue-harbor-vega"
        assert renames == [("🎬-blue-harbor", "🎬-blue-harbor-vega")] and category.created == []

    async def test_a_tagged_channel_is_found_without_a_rename(self, tagged: None) -> None:
        category = _Category(["🎬-blue-harbor-vega"])
        renames = _editable(category)
        found = await pc.ProjectChannels(_Bot(category)).channel_for(FALLBACK, BLUE_HARBOR)
        assert found is category.text_channels[0]
        assert renames == [] and category.created == []

    async def test_a_shorter_folder_never_takes_a_longer_ones_channel(self, tagged: None) -> None:
        category = _Category(["🎬-blue-harbor-vega"])
        await pc.ProjectChannels(_Bot(category)).channel_for(FALLBACK, "/p/harbor")
        assert category.created == ["📂-harbor"]

    async def test_a_stored_word_counts_too(self, tagged: None) -> None:
        category = _Category()
        store = FakeSettings({"folder_label:brand-new": "kaus"})
        await pc.ProjectChannels(_Bot(category), store=store).channel_for(FALLBACK, "/p/brand-new")
        assert category.created == ["📂-brand-new-kaus"]


class TestRenameOnStart:
    async def test_project_channels_get_their_word_once(self, tagged: None) -> None:
        category = _Category(
            ["🎬-blue-harbor", "🛠-sysmap", "acme-gaming", "🎬-blue-harbor-vega-x", "general"]
        )
        ids = [c.id for c in category.text_channels]
        renames = _editable(category)
        chans = pc.ProjectChannels(_Bot(category))
        done = await chans.add_tags()
        assert done == [
            ("🎬-blue-harbor", "🎬-blue-harbor-vega"),
            ("🛠-sysmap", "🛠-sysmap-rigel"),
            ("acme-gaming", "📂-acme-gaming-lyra"),
        ]
        assert renames == done
        assert [c.id for c in category.text_channels] == ids
        assert await chans.add_tags() == []  # already right: no second rename
        assert category.created == []

    async def test_off_or_without_words_renames_nothing(
        self,
        on: None,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        category = _Category(["🎬-blue-harbor"])
        renames = _editable(category)
        assert await pc.ProjectChannels(_Bot(category)).add_tags() == []
        monkeypatch.setenv("CCDB_FOLDER_LABELS", SEED)
        monkeypatch.delenv("CCDB_PROJECT_CHANNELS")
        assert await pc.ProjectChannels(_Bot(category)).add_tags() == []
        assert renames == []

    async def test_a_failed_rename_is_skipped(self, tagged: None) -> None:
        category = _Category(["🎬-blue-harbor", "sysmap"])

        async def refuse(**_: Any) -> None:
            raise RuntimeError("rate limited")

        renames = _editable(category)
        category.text_channels[0].edit = refuse
        done = await pc.ProjectChannels(_Bot(category)).add_tags()
        assert done == [("sysmap", "📂-sysmap-rigel")] == renames


class TestFoundByName:
    def test_tagged_channel_names_still_point_at_their_folder(self, tmp_path: Path) -> None:
        folders = ["/p/blue-harbor", "/p/Acme-gaming", "/p/harbor"]
        assert channel_folder("🎬-blue-harbor-vega", folders) == "/p/blue-harbor"
        assert channel_folder("📂-acme-gaming-lyra", folders) == "/p/Acme-gaming"
        assert channel_folder("🎬-blue-harbor", folders) == "/p/blue-harbor"
        assert channel_folder("📂-harbor-vega", folders) == "/p/harbor"
        (tmp_path / "blue-harbor").mkdir()
        env = {"CCDB_PROJECT_ROOTS": str(tmp_path)}
        assert channel_project("🎬-blue-harbor-vega", env=env) == str(tmp_path / "blue-harbor")

    def test_an_exact_folder_name_wins_over_a_tag(self) -> None:
        folders = ["/p/blue-harbor", "/p/blue-harbor-vega"]
        assert channel_folder("🎬-blue-harbor-vega", folders) == "/p/blue-harbor-vega"


class TestStart:
    async def test_the_chat_cog_adds_tags_once_when_ready(
        self, tagged: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from unittest.mock import AsyncMock, MagicMock

        from claude_discord.cogs.claude_chat import ClaudeChatCog

        cog = ClaudeChatCog(bot=_Bot(_Category()), repo=MagicMock(), runner=MagicMock())
        monkeypatch.setattr(cog, "_sweep_discord_threads", AsyncMock())
        cog.ultraplan_intake = None
        add_tags = AsyncMock(return_value=[])
        monkeypatch.setattr(cog.project_channels, "add_tags", add_tags)
        await cog.on_ready()
        await cog.on_ready()
        for _ in range(3):
            await __import__("asyncio").sleep(0)
        add_tags.assert_awaited_once()


class TestWordSameAsFolder:
    """The whole-thing check (8 Dec 2026): Bellatrix's folder word is 'bellatrix',
    so its channel must stay '🏴‍☠️-bellatrix', never become '...-bellatrix-bellatrix'."""

    async def test_no_rename_when_the_word_is_the_folder_name(
        self, on: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CCDB_FOLDER_LABELS", "bellatrix=bellatrix,blue-harbor=vega")
        category = _Category(["🏴‍☠️-bellatrix", "🎬-blue-harbor"])
        renames = _editable(category)
        done = await pc.ProjectChannels(_Bot(category)).add_tags()
        assert done == [("🎬-blue-harbor", "🎬-blue-harbor-vega")] == renames

    def test_a_new_channel_name_skips_a_word_equal_to_the_folder(self) -> None:
        assert pc.channel_name("/x/bellatrix", {}, {"bellatrix": "bellatrix"}) == "📂-bellatrix"
