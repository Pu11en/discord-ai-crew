"""Safety net: what a project chat asks Casey always ends up on its Deck tab (6 Dec 2026)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import discord
import pytest

from claude_discord import deck_net
from claude_discord.cogs import _run_helper
from claude_discord.cogs.run_config import RunConfig
from claude_discord.deck_cards import DeckWriter
from claude_discord.deck_status import deck_key, project_root
from claude_discord.goal_card import GoalCard
from tests.test_deck_cards import FAKE_SERVER

THREAD_URL = "https://discord.com/channels/1/4242"


@pytest.fixture
def writer(tmp_path: Path) -> DeckWriter:
    server = tmp_path / "server.py"
    server.write_text(FAKE_SERVER)
    home = tmp_path / "deck-home"
    home.mkdir()
    return DeckWriter(home=home, server=server, node=sys.executable)


@pytest.fixture
def folder(tmp_path: Path) -> str:
    path = tmp_path / "acme-email"
    path.mkdir()
    return str(path)


def _tab_cards(writer: DeckWriter, folder: str) -> list[dict]:
    tab = writer.home / "sessions" / deck_key(project_root(folder))
    if not tab.is_dir():
        return []
    return [
        q
        for s in sorted(tab.iterdir())
        for q in json.loads((s / "state.json").read_text())["questions"]
    ]


def _put_card(writer: DeckWriter, folder: str, title: str) -> None:
    writer.add_cards(
        folder,
        [{"title": title, "body": "b", "options": [{"k": "A", "text": "Yes"}], "status": "open"}],
        topic="t",
    )


class TestAskLines:
    @pytest.mark.parametrize(
        "text",
        [
            "Drafts are ready. Should I send them tomorrow?",
            "**Which subject line do you like?**",
            "I need you to approve the price change.",
            "Do you want the blue one or the red one.",
            "Can you send me the login page link.",
            "Which one: the short or the long.",
            "Here's the preview: https://example.com/p_1#top",
        ],
    )
    def test_asks(self, text: str) -> None:
        assert deck_net.ask_lines(text)

    @pytest.mark.parametrize(
        "text",
        [
            "Done. Tests pass, commit abc123.",
            "Fixed the bug, which was a typo.",
            "**🟡 3 cards waiting on the Deck**",
            "",
        ],
    )
    def test_not_asks(self, text: str) -> None:
        assert deck_net.ask_lines(text) == []

    def test_only_the_ask_sentences(self) -> None:
        text = "I fixed the lobby. All tests pass.\n\nShould I put it live tonight?"
        assert deck_net.ask_lines(text) == ["Should I put it live tonight?"]


class TestBuildCard:
    def test_card_shape(self, folder: str) -> None:
        text = "Drafts ready.\n**Should I send all three?** Or only the first?"
        card = deck_net.build_card(text, folder=folder, thread_url=THREAD_URL)
        assert card is not None
        assert card["title"] == "Should I send all three?"
        body = str(card["body"]).splitlines()
        assert "acme-email" in body[0]
        assert body[1:] == [
            "Should I send all three?",
            "Or only the first?",
            f"Thread: {THREAD_URL}",
        ]
        assert card["options"] == [{"k": "A", "text": "Got it"}]
        assert card["status"] == "open"

    def test_no_ask_no_card(self, folder: str) -> None:
        assert deck_net.build_card("All done.", folder=folder, thread_url=None) is None

    def test_long_reply_stays_short(self, folder: str) -> None:
        text = "\n".join(f"Question number {n} {'word ' * 100}?" for n in range(20))
        card = deck_net.build_card(text, folder=folder, thread_url=None)
        assert card is not None
        assert len(str(card["title"])) <= deck_net.MAX_TITLE_CHARS
        assert len(str(card["body"]).splitlines()) == 1 + deck_net.MAX_BODY_LINES


class TestEnsureOnDeck:
    def test_ask_with_no_card_this_turn_gets_one(self, writer: DeckWriter, folder: str) -> None:
        before = deck_net.tab_fingerprint(writer, folder)
        card = deck_net.ensure_on_deck(
            writer, folder, before=before, text="Send it now?", thread_url=THREAD_URL
        )
        assert card is not None
        cards = _tab_cards(writer, folder)
        assert [c["title"] for c in cards] == ["Send it now?"]
        assert THREAD_URL in cards[0]["body"]

    def test_a_card_made_this_turn_means_no_net_card(self, writer: DeckWriter, folder: str) -> None:
        before = deck_net.tab_fingerprint(writer, folder)
        _put_card(writer, folder, "Send the drafts?")
        assert (
            deck_net.ensure_on_deck(
                writer, folder, before=before, text="Send it now?", thread_url=None
            )
            is None
        )
        assert len(_tab_cards(writer, folder)) == 1

    def test_a_card_changed_this_turn_means_no_net_card(
        self, writer: DeckWriter, folder: str
    ) -> None:
        _put_card(writer, folder, "Send the drafts?")
        before = deck_net.tab_fingerprint(writer, folder)
        state_file = next((writer.home / "sessions").rglob("state.json"))
        state = json.loads(state_file.read_text())
        state["questions"][0]["body"] = "new info: the price changed"
        state_file.write_text(json.dumps(state))
        assert (
            deck_net.ensure_on_deck(writer, folder, before=before, text="OK?", thread_url=None)
            is None
        )

    def test_casey_answering_a_card_is_not_the_chat_carding(
        self, writer: DeckWriter, folder: str
    ) -> None:
        _put_card(writer, folder, "Old card?")
        before = deck_net.tab_fingerprint(writer, folder)
        state_file = next((writer.home / "sessions").rglob("state.json"))
        state = json.loads(state_file.read_text())
        state["questions"][0]["status"] = "answered"
        state["questions"][0]["answer"] = {"kind": "option", "option": "A"}
        state_file.write_text(json.dumps(state))
        assert deck_net.ensure_on_deck(
            writer, folder, before=before, text="Next: the logo?", thread_url=None
        )

    def test_no_ask_no_card(self, writer: DeckWriter, folder: str) -> None:
        before = deck_net.tab_fingerprint(writer, folder)
        assert (
            deck_net.ensure_on_deck(writer, folder, before=before, text="Done.", thread_url=None)
            is None
        )
        assert _tab_cards(writer, folder) == []

    def test_same_open_ask_is_not_carded_twice(self, writer: DeckWriter, folder: str) -> None:
        deck_net.ensure_on_deck(writer, folder, before={}, text="Send it?", thread_url=None)
        before = deck_net.tab_fingerprint(writer, folder)
        assert (
            deck_net.ensure_on_deck(writer, folder, before=before, text="Send it?", thread_url=None)
            is None
        )
        assert len(_tab_cards(writer, folder)) == 1


# -- the bot's turn path -------------------------------------------------------------


def _config(folder: str, **kw: object) -> RunConfig:
    thread = MagicMock(spec=discord.Thread)
    thread.id = 4242
    thread.jump_url = THREAD_URL
    runner = MagicMock()
    runner.working_dir = folder
    runner.api_port = 9876
    store = MagicMock()
    store.get = AsyncMock(return_value=None)
    return RunConfig(
        runner=runner,
        prompt="hi",
        thread=thread,
        backend_settings=SimpleNamespace(repo=store),  # type: ignore[arg-type]
        **kw,  # type: ignore[arg-type]
    )


@pytest.fixture
def deck_env(writer: DeckWriter, monkeypatch: pytest.MonkeyPatch) -> DeckWriter:
    monkeypatch.setenv("CCDB_DECK_HOME", str(writer.home))
    monkeypatch.setenv("CCDB_DECK_SERVER", str(writer.server))
    monkeypatch.setenv("CCDB_DECK_NODE", sys.executable)
    return writer


@pytest.fixture
def goal():
    loaded = GoalCard("purpose", "scope", "done")
    with patch("claude_discord.cogs._run_helper.load_goal_card", AsyncMock(return_value=loaded)):
        yield loaded


class TestHint:
    async def test_project_chat_gets_the_deck_line(self, folder, deck_env, goal) -> None:
        hints = await _run_helper._dynamic_hints(_config(folder))
        assert hints["deck"] == deck_net.HINT
        assert "never the only copy" in hints["deck"]

    async def test_no_deck_no_line(self, folder, goal) -> None:
        assert "deck" not in await _run_helper._dynamic_hints(_config(folder))

    async def test_scheduled_run_gets_no_line(self, folder, deck_env, goal) -> None:
        assert "deck" not in await _run_helper._dynamic_hints(_config(folder, unattended=True))

    async def test_ultraplan_gets_no_line(self, folder, deck_env, goal, monkeypatch) -> None:
        monkeypatch.setattr("claude_discord.ultraplan.is_ultraplan", lambda _t: True)
        assert "deck" not in await _run_helper._dynamic_hints(_config(folder))

    async def test_helper_gets_no_line(self, folder, deck_env, goal) -> None:
        config = _config(folder)
        meta = json.dumps({"parent_thread_id": "1", "role": "helper"})
        config.backend_settings.repo.get = AsyncMock(return_value=meta)  # type: ignore[union-attr]
        assert "deck" not in await _run_helper._dynamic_hints(config)


def _processor(text: str | None, error: str | None = None) -> SimpleNamespace:
    return SimpleNamespace(final_assistant_text=text, final_error=error)


class TestTurnPath:
    async def test_snapshot_then_net_card(self, folder, deck_env) -> None:
        config = await _run_helper._deck_net_snapshot(_config(folder))
        assert config.deck_before == {}
        await _run_helper._deck_net_finish(config, _processor("Which logo do you like?"))
        cards = _tab_cards(deck_env, folder)
        assert [c["title"] for c in cards] == ["Which logo do you like?"]
        assert THREAD_URL in cards[0]["body"]

    async def test_snapshot_is_kept_across_reruns(self, folder, deck_env) -> None:
        config = await _run_helper._deck_net_snapshot(_config(folder))
        _put_card(deck_env, folder, "Made mid-turn?")
        again = await _run_helper._deck_net_snapshot(config)
        assert again.deck_before == {}, "a rerun keeps the turn's first snapshot"
        await _run_helper._deck_net_finish(again, _processor("Send it?"))
        assert len(_tab_cards(deck_env, folder)) == 1

    async def test_no_net_without_a_deck(self, folder) -> None:
        config = await _run_helper._deck_net_snapshot(_config(folder))
        assert config.deck_before is None
        await _run_helper._deck_net_finish(config, _processor("Send it?"))

    async def test_failed_turn_gets_no_card(self, folder, deck_env) -> None:
        config = await _run_helper._deck_net_snapshot(_config(folder))
        await _run_helper._deck_net_finish(config, _processor("Send it?", error="429"))
        assert _tab_cards(deck_env, folder) == []

    async def test_a_deck_failure_never_breaks_the_turn(self, folder, deck_env) -> None:
        config = await _run_helper._deck_net_snapshot(_config(folder))
        with patch.object(deck_net, "ensure_on_deck", side_effect=RuntimeError("boom")):
            await _run_helper._deck_net_finish(config, _processor("Send it?"))

    async def test_finish_turn_runs_the_net(self, folder) -> None:
        config = _config(folder, deck_before={})
        processor = MagicMock()
        processor.compact_occurred = False
        processor.pending_wakeup = None
        processor.pending_ask = None
        processor.final_error = None
        processor.final_assistant_text = "Send it?"
        with (
            patch.object(_run_helper, "_get_pr_completion_prompt", AsyncMock(return_value=None)),
            patch.object(_run_helper, "_deck_net_finish", AsyncMock()) as net,
        ):
            await _run_helper._finish_turn(config, processor)
        net.assert_awaited_once_with(config, processor)
