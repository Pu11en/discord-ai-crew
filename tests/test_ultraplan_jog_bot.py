"""Ultraplan's plain-words Jog in the bot, and crew words next to every project name.

Casey (5 Dec): "I need to know what's going on ... up to date on each project in
actual language", and "whenever you show the project folder name, the tag needs to be
right next to it".
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from claude_code_core.frontend import NoticeLevel
from claude_discord import folder_labels
from claude_discord import ultraplan_status as us
from claude_discord.cogs.event_processor import _jog_notice
from claude_discord.ext.ultraplan_status_api import UltraplanStatusRoutes
from claude_discord.goal_card import GoalCard
from claude_discord.jog import JogSettings, gather_jog_facts
from claude_discord.ultraplan_sorters import HERE, SEND, UNDO, Piece, SorterLane
from tests.test_ultraplan_status_bot import ULTRAPLAN, _config, _Settings, _snap


@pytest.fixture
def live(monkeypatch: pytest.MonkeyPatch):
    """Status on, Ultraplan set, and a live source that counts its reads."""
    monkeypatch.setenv(us.ENV, "on")
    monkeypatch.setenv("CCDB_ULTRAPLAN_THREAD_ID", str(ULTRAPLAN))
    state: dict = {"snap": _snap(), "reads": 0}

    async def source() -> us.Snapshot:
        state["reads"] += 1
        return state["snap"]

    us.register(source)
    yield state
    us.register(None)


CHANNEL = "Which garden channel did Sam see?"


class TestJogTitle:
    async def test_folder_name_carries_its_crew_word(self, tmp_path: Path) -> None:
        deep = tmp_path / "blue-harbor"
        deep.mkdir()
        settings = JogSettings(deck_home=None, deck_url=None, deck_phone_url=None)
        facts = await gather_jog_facts(
            settings,
            working_dir=str(deep),
            card=None,
            asks_question=False,
            crews={"blue-harbor": "vega"},
        )
        assert facts.folder == "blue-harbor (Vega)"

    async def test_folder_without_a_word_stays_as_it_was(self, tmp_path: Path) -> None:
        settings = JogSettings(deck_home=None, deck_url=None, deck_phone_url=None)
        facts = await gather_jog_facts(
            settings, working_dir=str(tmp_path), card=None, asks_question=False, crews={}
        )
        assert facts.folder == tmp_path.name

    async def test_project_choices_only_when_the_chat_has_none(self, tmp_path: Path) -> None:
        settings = JogSettings(deck_home=None, deck_url=None, deck_phone_url=None)
        more = ("Blue harbor (Vega): channel? (1 card)", "Pavo: practice run? (17 cards)")
        own = await gather_jog_facts(
            settings,
            working_dir=str(tmp_path),
            card=GoalCard("p", "s", "d", choices=["Plan the Deck look"]),
            asks_question=False,
            more_choices=more,
        )
        assert own.choices == ("Plan the Deck look",)
        none = await gather_jog_facts(
            settings,
            working_dir=str(tmp_path),
            card=GoalCard("p", "s", "d"),
            asks_question=False,
            more_choices=more,
        )
        assert none.choices == more


class TestUltraplanJog:
    @pytest.fixture(autouse=True)
    def jog(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("CCDB_JOG", "on")
        card = GoalCard("purpose", "scope", "done", now="sorting your rant")
        with patch("claude_discord.goal_card.load_goal_card", AsyncMock(return_value=card)):
            yield

    async def test_title_blocks_and_choices(self, live, tmp_path: Path) -> None:
        live["snap"] = _snap(
            us.ProjectStatus(
                name="Blue harbor",
                key="/p/blue-harbor",
                crew="Vega",
                needs=["1 card on the Deck"],
                cards=1,
                titles=[CHANNEL],
                last="wrote the Short notes",
                next="study that channel",
            ),
            us.ProjectStatus(
                name="Discord ai crew",
                key="/p/discord-ai-crew",
                crew="Atlas",
                needs=["17 cards on the Deck"],
                cards=17,
                titles=["What should the voice bot be called?"],
            ),
            cards=18,
        )
        notice = await _jog_notice(_config(tmp_path, ULTRAPLAN), NoticeLevel.SUCCESS, ())
        assert notice is not None
        body = notice.body or ""
        assert notice.title == "📁 Discord Bot (Atlas)"
        assert (
            "⚪ **Nothing running right now**\n\n**Busy projects:**\n"
            "🟡 **Blue harbor \\(Vega\\)**\nLast done: wrote the Short notes\n"
            f"Needs you: {CHANNEL} \\(1 card\\)\nNext: study that channel"
        ) in body
        # The Discord Bot's own story is the goal card on top, not a block.
        assert "Discord ai crew" not in body
        assert f"**Next choices:**\n• Blue harbor \\(Vega\\): {CHANNEL} \\(1 card\\)" in body
        assert "**Where we are:** sorting your rant" in body

    async def test_other_chats_have_no_blocks_but_get_their_crew(
        self, live, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(folder_labels.SEED_ENV, f"{tmp_path.name.lower()}=vega")
        notice = await _jog_notice(_config(tmp_path, 4242), NoticeLevel.SUCCESS, ())
        assert notice is not None and "Busy projects" not in (notice.body or "")
        assert notice.title == f"📁 {tmp_path.name} (Vega)"
        assert live["reads"] == 0


class TestLiveStories:
    def _server(self, tmp_path: Path) -> MagicMock:
        deep = tmp_path / "blue-harbor"
        deep.mkdir()
        server = MagicMock()
        server.ultraplan_workers.enabled.return_value = False
        server.ultrabuild = None
        server._running_thread_ids.return_value = set()
        server._active_sessions.return_value = []
        card = GoalCard("p", "s", "d", done=["wrote the notes"], next="study the channel")
        server.settings_repo = _Settings(
            {
                "folder_label:blue-harbor": "vega",
                "goal_card:21": json.dumps(dataclasses.asdict(card)),
            }
        )
        deck = tmp_path / "deck"
        session = deck / "sessions" / "k" / "s1"
        session.mkdir(parents=True)
        questions = [{"id": "q1", "status": "open", "title": CHANNEL}]
        (session / "state.json").write_text(
            json.dumps({"project": str(deep), "questions": questions})
        )
        return server

    async def test_read_tells_each_project_from_its_main_chat(
        self, live, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        server = self._server(tmp_path)
        monkeypatch.setenv("CCDB_DECK_HOME", str(tmp_path / "deck"))
        with patch("claude_discord.ultraplan.find_main", AsyncMock(return_value=21)):
            snap = await UltraplanStatusRoutes(server).read()
        assert us.project_blocks(snap) == (
            "🟡 Blue harbor (Vega)\nLast done: wrote the notes\n"
            f"Needs you: {CHANNEL} (1 card) · <#21>\nNext: study the channel",
        )

    async def test_read_writes_the_decks_crew_words(
        self, live, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        server = self._server(tmp_path)
        monkeypatch.setenv("CCDB_DECK_HOME", str(tmp_path / "deck"))
        monkeypatch.setenv(folder_labels.SEED_ENV, "sunny-rentals=pavo")
        with patch("claude_discord.ultraplan.find_main", AsyncMock(return_value=None)):
            await UltraplanStatusRoutes(server).read()
        saved = json.loads((tmp_path / "deck" / folder_labels.DECK_CREWS_FILE).read_text())
        assert saved == {
            "sunny-rentals": "Pavo",
            "blue-harbor": "Vega",
            "discord-ai-crew": "Atlas",
        }


class TestDeckCrewsFile:
    def test_written_once_and_only_when_changed(self, tmp_path: Path) -> None:
        assert folder_labels.write_deck_crews(tmp_path, {"blue-harbor": "vega"}) is True
        assert folder_labels.write_deck_crews(tmp_path, {"blue-harbor": "vega"}) is False
        assert json.loads((tmp_path / "crews.json").read_text()) == {"blue-harbor": "Vega"}
        assert folder_labels.write_deck_crews(tmp_path / "missing", {"a": "b"}) is False


class TestSorterLine:
    def test_every_project_name_carries_its_crew_word(self) -> None:
        pieces = [
            Piece(1, 0, SEND, "Blue Harbor", "/home/x/blue-harbor", "a"),
            Piece(1, 1, SEND, "Acme email", "/home/x/acme-email-system", "b"),
            Piece(1, 2, HERE, "here", "here", "c"),
            Piece(1, 3, UNDO, "Acme gaming", "/home/x/Acme-gaming", "d"),
        ]
        crews = {"blue-harbor": "vega", "acme-email-system": "castor", "acme-gaming": "lyra"}
        assert SorterLane.line_for(pieces, crews=crews) == (
            "→ Blue Harbor (Vega), Acme email (Castor), the bot (here)"
            " · ↩ pulled back from Acme gaming (Lyra)"
        )

    def test_without_words_the_line_is_unchanged(self) -> None:
        pieces = [Piece(1, 0, SEND, "Blue Harbor", "/home/x/blue-harbor", "a")]
        assert SorterLane.line_for(pieces) == "→ Blue Harbor"
