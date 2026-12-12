"""A card the Deck refuses is never lost silently (Casey, q1187 A problem 3).

The Chris email card was refused by the Deck and nobody heard. With
``CCDB_DECK_REFUSED_ALERT`` on, a refusal sends one plain line to Alerts naming the
project and the card title; the caller still gets the ``DeckError`` as before.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import sys
import threading
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from claude_discord import deck_cards
from claude_discord.deck_cards import DeckError, DeckWriter

#: A scratch Deck: ``new`` makes a tab session, ``patch`` refuses a card without a
#: recommendation the way the real Deck does (``q1.rec must be an object``).
SCRATCH_DECK = r"""
import json, os, sys, pathlib
args = sys.argv[1:]
home = pathlib.Path(os.environ["GRILL_HOME"])
opt = {args[i][2:]: args[i + 1] for i in range(1, len(args) - 1, 2)}
if args[0] == "new":
    root = os.path.realpath(os.getcwd())
    key = root.lstrip("/").replace("/", "-")
    session = home / "sessions" / key / "20261207-200000"
    session.mkdir(parents=True)
    (session / "state.json").write_text(json.dumps({"project": root, "questions": []}))
    print(json.dumps({"session": str(session), "key": key}))
elif args[0] == "patch":
    state_file = pathlib.Path(opt["session"]) / "state.json"
    state = json.loads(state_file.read_text())
    patch = json.loads(pathlib.Path(opt["file"]).read_text())
    for q in patch["questions"]:
        if not isinstance(q.get("rec"), dict):
            print("patch rejected (state.json unchanged): " + q["id"] + ".rec must be an object",
                  file=sys.stderr)
            sys.exit(1)
    state["questions"] += patch["questions"]
    state_file.write_text(json.dumps(state))
    print(json.dumps({"ok": True}))
"""

TITLE = "Send the follow-up email to Chris today?"


def _careful_card(title: str = TITLE, *, rec: bool = False) -> dict[str, object]:
    card: dict[str, object] = {
        "title": title,
        "body": "Chris asked for the quote by Friday.",
        "level": "careful",
        "levelReason": "It goes to a client.",
        "options": [{"k": "A", "text": "Send it"}, {"k": "B", "text": "Wait"}],
        "status": "open",
    }
    if rec:
        card["rec"] = {"option": "A", "why": "He asked for it."}
    return card


@pytest.fixture(autouse=True)
def _no_hook() -> Iterator[None]:
    deck_cards.set_refused_alert(None)
    yield
    deck_cards.set_refused_alert(None)


@pytest.fixture
def scratch(tmp_path: Path) -> DeckWriter:
    server = tmp_path / "server.py"
    server.write_text(SCRATCH_DECK)
    home = tmp_path / "deck-home"
    home.mkdir()
    return DeckWriter(home=home, server=server, node=sys.executable)


@pytest.fixture
def project(tmp_path: Path) -> Path:
    folder = tmp_path / "acme-email-system"
    folder.mkdir()
    return folder


class TestRefusedAlert:
    def test_a_refused_card_sends_one_alert_naming_project_and_title(
        self, scratch: DeckWriter, project: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CCDB_DECK_REFUSED_ALERT", "on")
        sent: list[str] = []
        deck_cards.set_refused_alert(sent.append)
        with pytest.raises(DeckError, match="rec must be an object"):
            scratch.add_cards(str(project), [_careful_card()], topic="Asked in chat")
        assert len(sent) == 1
        assert "acme-email-system" in sent[0]
        assert TITLE in sent[0]
        assert "\n" not in sent[0], "one plain line"

    def test_off_by_default_nothing_is_sent(self, scratch: DeckWriter, project: Path) -> None:
        sent: list[str] = []
        deck_cards.set_refused_alert(sent.append)
        with pytest.raises(DeckError):
            scratch.add_cards(str(project), [_careful_card()], topic="x")
        assert sent == []

    def test_an_accepted_card_sends_nothing(
        self, scratch: DeckWriter, project: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CCDB_DECK_REFUSED_ALERT", "on")
        sent: list[str] = []
        deck_cards.set_refused_alert(sent.append)
        assert scratch.add_cards(str(project), [_careful_card(rec=True)], topic="x") == ["q1"]
        assert sent == []

    def test_on_without_a_hook_still_raises(
        self, scratch: DeckWriter, project: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CCDB_DECK_REFUSED_ALERT", "on")
        with pytest.raises(DeckError):
            scratch.add_cards(str(project), [_careful_card()], topic="x")

    def test_a_broken_sender_never_hides_the_refusal(
        self, scratch: DeckWriter, project: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CCDB_DECK_REFUSED_ALERT", "on")

        def broken(_text: str) -> None:
            raise RuntimeError("Discord is down")

        deck_cards.set_refused_alert(broken)
        with pytest.raises(DeckError, match="rec must be an object"):
            scratch.add_cards(str(project), [_careful_card()], topic="x")

    def test_two_refused_cards_are_one_alert_naming_both(
        self, scratch: DeckWriter, project: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CCDB_DECK_REFUSED_ALERT", "on")
        sent: list[str] = []
        deck_cards.set_refused_alert(sent.append)
        cards = [_careful_card(), _careful_card("Book the van for Monday?")]
        with pytest.raises(DeckError):
            scratch.add_cards(str(project), cards, topic="x")
        assert len(sent) == 1
        assert TITLE in sent[0] and "Book the van for Monday?" in sent[0]


_NODE = shutil.which("node") or "/home/user/.local/bin/node"
_REAL = Path("/home/user/projects/grill-with-ui/server.mjs")


@pytest.mark.skipif(
    not (_REAL.is_file() and Path(_NODE).exists()), reason="the real Deck is not on this machine"
)
def test_the_real_deck_refusal_sends_one_alert(
    tmp_path: Path, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real Deck (a scratch home, never the live one) refuses a careful card with no rec."""
    home = tmp_path / "real-home"
    home.mkdir()
    subprocess.run(["git", "init", "-q", str(project)], check=True)
    monkeypatch.setenv("CCDB_DECK_REFUSED_ALERT", "on")
    sent: list[str] = []
    deck_cards.set_refused_alert(sent.append)
    writer = DeckWriter(home=home, server=_REAL, node=_NODE)
    with pytest.raises(DeckError, match="rec"):
        writer.add_cards(str(project), [_careful_card()], topic="Asked in chat")
    assert len(sent) == 1
    assert "acme-email-system" in sent[0] and TITLE in sent[0]


class TestWiredAtSetup:
    """setup wires the hook to one plain line in the Alerts channel (post_plain)."""

    def _bot(self) -> tuple[MagicMock, MagicMock]:
        channel = MagicMock()
        channel.send = AsyncMock()
        bot = MagicMock()
        bot.get_channel.return_value = channel
        return bot, channel

    async def test_a_refusal_in_a_worker_thread_posts_once_in_alerts(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from claude_discord.setup import _wire_deck_refused_alert

        monkeypatch.setenv("CCDB_ALERTS_CHANNEL_ID", "777")
        bot, channel = self._bot()
        _wire_deck_refused_alert(bot)
        hook = deck_cards._refused_alert
        assert hook is not None
        worker = threading.Thread(target=hook, args=("The Deck refused a card",))
        worker.start()
        worker.join()
        for _ in range(20):
            await asyncio.sleep(0.01)
            if channel.send.await_count:
                break
        bot.get_channel.assert_called_once_with(777)
        channel.send.assert_awaited_once()
        assert channel.send.await_args.args == ("The Deck refused a card",)

    async def test_a_refusal_on_the_bot_loop_posts_once(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from claude_discord.setup import _wire_deck_refused_alert

        monkeypatch.setenv("CCDB_ALERTS_CHANNEL_ID", "777")
        bot, channel = self._bot()
        _wire_deck_refused_alert(bot)
        assert deck_cards._refused_alert is not None
        deck_cards._refused_alert("refused here")
        for _ in range(20):
            await asyncio.sleep(0.01)
            if channel.send.await_count:
                break
        channel.send.assert_awaited_once()

    async def test_no_alerts_channel_no_hook(self) -> None:
        from claude_discord.setup import _wire_deck_refused_alert

        bot, _channel = self._bot()
        _wire_deck_refused_alert(bot)
        assert deck_cards._refused_alert is None


def test_state_files_untouched_after_refusal(scratch: DeckWriter, project: Path) -> None:
    """Nothing half-written: the refused card is not on the tab (the Deck's own guarantee)."""
    with pytest.raises(DeckError):
        scratch.add_cards(str(project), [_careful_card()], topic="x")
    states = list((scratch.home / "sessions").rglob("state.json"))
    assert all(json.loads(s.read_text())["questions"] == [] for s in states)
