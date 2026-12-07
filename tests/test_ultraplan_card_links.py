"""Projects with cards waiting show links to their main chat and project channel.

Casey (5 Dec): "when there are cards then the thread and the channel folder should
come". Real data only: no link for a closed chat or a channel that doesn't exist.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from claude_discord import project_channels as pc
from claude_discord import ultraplan_status as us
from claude_discord.ext.ultraplan_status_api import UltraplanStatusRoutes
from tests.test_project_channels import BLUE_HARBOR, CATEGORY, _Bot, _Category
from tests.test_ultraplan_status_bot import _Settings


def _project(cards: int, chat: int | None = 21, channel: int | None = 77) -> us.ProjectStatus:
    p = us.ProjectStatus(name="Blue harbor", key="/p/blue-harbor", crew="Vega")
    p.cards = cards
    p.titles = ["Which channel?"] * cards
    if cards:
        p.needs.append(f"{cards} card on the Deck")
    p.chat, p.channel = chat, channel
    return p


class TestLinks:
    def test_both_links(self) -> None:
        assert us.links(21, 77) == " · <#21> · <#77>"

    def test_only_what_exists(self) -> None:
        assert us.links(None, 77) == " · <#77>"
        assert us.links(21, None) == " · <#21>"
        assert us.links(None, None) == ""


class TestJogBlock:
    def test_needs_you_line_carries_the_links_when_cards_wait(self) -> None:
        block = us.project_block(_project(1), 120)
        assert "Needs you: Which channel? (1 card) · <#21> · <#77>" in block.splitlines()

    def test_no_cards_no_links(self) -> None:
        p = _project(0)
        p.done.append("done: wrote it")
        assert "<#" not in us.project_block(p, 120)

    def test_closed_chat_or_no_channel_is_left_out(self) -> None:
        block = us.project_block(_project(1, chat=None, channel=None), 120)
        assert "Needs you: Which channel? (1 card)" in block.splitlines()
        assert "<#" not in block

    def test_one_line_form_keeps_the_links(self) -> None:
        assert us.project_block(_project(1), 0).endswith("(1 card) · <#21> · <#77>")


class TestResultLine:
    def test_links_when_cards_wait(self) -> None:
        line = us.result_line("Vega", "Blue Harbor", "Found it.", cards=2, chat=21, channel=77)
        assert line == "Blue Harbor (Vega): Found it. · 2 cards waiting · <#21> · <#77>"

    def test_no_cards_no_links(self) -> None:
        line = us.result_line("Vega", "Blue Harbor", "Found it.", cards=0, chat=21, channel=77)
        assert line == "Blue Harbor (Vega): Found it."


class TestExistingChannel:
    @pytest.fixture
    def on(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CCDB_PROJECT_CHANNELS", "on")
        monkeypatch.setenv("CCDB_PROJECTS_CATEGORY_ID", str(CATEGORY))

    async def test_finds_without_creating(self, on: None) -> None:
        category = _Category(["🎬-blue-harbor"])
        chans = pc.ProjectChannels(_Bot(category))
        assert await chans.existing(BLUE_HARBOR) is category.text_channels[0]
        assert category.created == []

    async def test_missing_channel_is_none_and_not_made(self, on: None) -> None:
        category = _Category(["📂-other"])
        chans = pc.ProjectChannels(_Bot(category))
        assert await chans.existing(BLUE_HARBOR) is None
        assert category.created == []

    async def test_channel_id_helper(self, on: None) -> None:
        category = _Category(["blue-harbor"])
        cog = SimpleNamespace(project_channels=pc.ProjectChannels(_Bot(category)))
        assert await pc.existing_channel_id(cog, BLUE_HARBOR) == category.text_channels[0].id
        assert await pc.existing_channel_id(None, BLUE_HARBOR) is None

    async def test_off_is_none(self) -> None:
        category = _Category(["blue-harbor"])
        cog = SimpleNamespace(project_channels=pc.ProjectChannels(_Bot(category)))
        assert await pc.existing_channel_id(cog, BLUE_HARBOR) is None


class TestLiveRead:
    def _server(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> MagicMock:
        deep = tmp_path / "blue-harbor"
        deep.mkdir()
        server = MagicMock()
        server.ultraplan_workers.enabled.return_value = False
        server.ultrabuild = None
        server._running_thread_ids.return_value = set()
        server._active_sessions.return_value = []
        server.settings_repo = _Settings({})
        deck = tmp_path / "deck"
        session = deck / "sessions" / "k" / "s1"
        session.mkdir(parents=True)
        questions = [{"id": "q1", "status": "open", "title": "Which channel?"}]
        (session / "state.json").write_text(
            json.dumps({"project": str(deep), "questions": questions})
        )
        monkeypatch.setenv("CCDB_DECK_HOME", str(deck))
        monkeypatch.setenv(us.ENV, "on")
        return server

    async def test_read_fills_main_chat_and_channel(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        server = self._server(tmp_path, monkeypatch)
        with (
            patch("claude_discord.ultraplan.find_main", AsyncMock(return_value=21)),
            patch(
                "claude_discord.project_channels.existing_channel_id",
                AsyncMock(return_value=77),
            ),
        ):
            snap = await UltraplanStatusRoutes(server).read()
        (p,) = snap.projects
        assert (p.chat, p.channel) == (21, 77)
        assert "· <#21> · <#77>" in us.project_blocks(snap)[0]

    async def test_no_open_main_and_no_channel_gives_no_links(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        server = self._server(tmp_path, monkeypatch)
        with (
            patch("claude_discord.ultraplan.find_main", AsyncMock(return_value=None)),
            patch(
                "claude_discord.project_channels.existing_channel_id",
                AsyncMock(return_value=None),
            ),
        ):
            snap = await UltraplanStatusRoutes(server).read()
        assert "<#" not in us.project_blocks(snap)[0]
