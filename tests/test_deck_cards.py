"""The bot puts cards on a Deck tab through the Deck's own CLI (``server.mjs new|patch``)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from claude_discord.deck_cards import DeckError, DeckWriter, writer_from_env
from claude_discord.deck_status import count_open_cards, deck_key, project_root

#: A stand-in for server.mjs: ``new`` makes a session folder, ``patch`` merges questions.
#: It also records the environment it got, so the test can see no secret leaked.
FAKE_SERVER = r"""
import json, os, sys, pathlib
args = sys.argv[1:]
home = pathlib.Path(os.environ["GRILL_HOME"])
(home / "env.json").write_text(json.dumps(sorted(os.environ)))
opt = {args[i][2:]: args[i + 1] for i in range(1, len(args) - 1, 2)}
if args[0] == "new":
    root = os.path.realpath(os.getcwd())
    key = root.lstrip("/").replace("/", "-")
    session = home / "sessions" / key / "20261204-180000"
    session.mkdir(parents=True)
    (session / "state.json").write_text(json.dumps(
        {"topic": opt.get("topic", ""), "project": root, "questions": []}))
    print(json.dumps({"session": str(session), "key": key}))
elif args[0] == "patch":
    state_file = pathlib.Path(opt["session"]) / "state.json"
    state = json.loads(state_file.read_text())
    patch = json.loads(pathlib.Path(opt["file"]).read_text())
    if patch.get("fail"):
        print("patch rejected (state.json unchanged): bad", file=sys.stderr)
        sys.exit(1)
    state["questions"] += patch["questions"]
    state["agent"] = patch.get("agent")
    state_file.write_text(json.dumps(state))
    print(json.dumps({"ok": True, "questions": len(state["questions"])}))
"""


def _card(title: str) -> dict:
    return {
        "title": title,
        "body": "You said: hi",
        "level": "yours",
        "levelReason": "Only you know.",
        "options": [{"k": "A", "text": "Yes"}, {"k": "B", "text": "No"}],
        "rec": {"option": "A", "why": "Because."},
        "status": "open",
    }


@pytest.fixture
def fake(tmp_path: Path) -> DeckWriter:
    server = tmp_path / "server.py"
    server.write_text(FAKE_SERVER)
    home = tmp_path / "deck-home"
    home.mkdir()
    return DeckWriter(home=home, server=server, node=sys.executable)


class TestFromEnv:
    def test_off_without_a_deck(self) -> None:
        assert writer_from_env() is None

    def test_needs_home_and_server(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake: DeckWriter
    ) -> None:
        monkeypatch.setenv("CCDB_DECK_HOME", str(fake.home))
        assert writer_from_env() is None, "no server.mjs named"
        monkeypatch.setenv("CCDB_DECK_SERVER", str(tmp_path / "missing.mjs"))
        assert writer_from_env() is None, "server.mjs not there"
        monkeypatch.setenv("CCDB_DECK_SERVER", str(fake.server))
        monkeypatch.setenv("CCDB_DECK_NODE", sys.executable)
        writer = writer_from_env()
        assert writer is not None and writer.server == fake.server


class TestAddCards:
    def test_first_cards_make_the_tab_and_get_fresh_ids(
        self, fake: DeckWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        folder = tmp_path / "ultraplan"
        folder.mkdir()
        monkeypatch.setenv("CCDB_API_SECRET", "do-not-leak")
        ids = fake.add_cards(str(folder), [_card("One?"), _card("Two?")], topic="Ultraplan")
        assert ids == ["q1", "q2"]
        assert count_open_cards(fake.home, folder) == 2
        env = json.loads((fake.home / "env.json").read_text())
        assert "CCDB_API_SECRET" not in env and set(env) <= {
            "HOME",
            "PATH",
            "GRILL_HOME",
            "PWD",
            "LC_CTYPE",
        }

        # Later cards go on the same tab with the next ids and the next round.
        assert fake.add_cards(str(folder), [_card("Three?")], topic="Ultraplan") == ["q3"]
        sessions = list((fake.home / "sessions" / deck_key(project_root(folder))).iterdir())
        assert len(sessions) == 1
        state = json.loads((sessions[0] / "state.json").read_text())
        assert [q["round"] for q in state["questions"]] == [1, 1, 2]
        assert state["agent"] == {"status": "waiting"}

    def test_a_refused_patch_raises(self, fake: DeckWriter, tmp_path: Path) -> None:
        card = _card("Bad?")
        with pytest.raises(DeckError, match="rejected"):
            fake.add_cards(str(tmp_path), [card], topic="x", extra={"fail": True})

    def test_a_finished_tab_session_is_not_reused(self, fake: DeckWriter, tmp_path: Path) -> None:
        old = fake.home / "sessions" / deck_key(project_root(tmp_path)) / "20261101-000000"
        old.mkdir(parents=True)
        q = {"id": "q9", "round": 4, "status": "answered"}
        (old / "state.json").write_text(json.dumps({"finished": True, "questions": [q]}))
        assert fake.add_cards(str(tmp_path), [_card("New?")], topic="x") == ["q10"]
        assert count_open_cards(fake.home, tmp_path) == 1


_NODE = shutil.which("node") or "/home/user/.local/bin/node"
_REAL = Path(os.environ.get("DECK_TEST_SERVER", "/home/user/projects/grill-with-ui/server.mjs"))


@pytest.mark.skipif(
    not (_REAL.is_file() and Path(_NODE).exists()), reason="the real Deck is not on this machine"
)
def test_the_real_deck_takes_the_cards(tmp_path: Path) -> None:
    """The cards pass the real Deck's own checks (a scratch home, never the live one)."""
    home = tmp_path / "deck-home"
    home.mkdir()
    folder = tmp_path / "ultraplan"
    folder.mkdir()
    subprocess.run(["git", "init", "-q", str(folder)], check=True)
    writer = DeckWriter(home=home, server=_REAL, node=_NODE)
    assert writer.add_cards(str(folder), [_card("Real?")], topic="Ultraplan") == ["q1"]
    assert count_open_cards(home, folder) == 1


class TestAnsweredForYou:
    """Casey (q466 C): a card answered for them carries a mark the Deck shows as a tag."""

    def test_a_card_answered_for_him_is_marked_and_answered(
        self, fake: DeckWriter, tmp_path: Path
    ) -> None:
        card = {**_card("Plain words in replies?"), "answered_for_you": True}
        ids = fake.add_cards(str(tmp_path), [card, _card("Still yours?")], topic="x")
        session = next((fake.home / "sessions" / deck_key(project_root(tmp_path))).iterdir())
        state = json.loads((session / "state.json").read_text())
        mine, open_card = state["questions"]
        assert mine["id"] == ids[0]
        assert mine["answered_for_you"] is True and mine["status"] == "answered"
        assert mine["answer"] == {"kind": "option", "option": "A"}, "their usual pick, the rec"
        assert "answered_for_you" not in open_card and open_card["status"] == "open"
        assert count_open_cards(fake.home, tmp_path) == 1

    def test_answer_card_can_mark_it_answered_for_him(
        self, fake: DeckWriter, tmp_path: Path
    ) -> None:
        fake.add_cards(str(tmp_path), [_card("One?")], topic="x")
        (hit,) = fake.find_card("q1")
        fake.answer_card(hit, ["B"], "Matches your 4 Dec answer.", for_you=True)
        session = Path(hit.session)
        last = json.loads((session / "state.json").read_text())["questions"][-1]
        assert last["answered_for_you"] is True and last["status"] == "answered"

    def test_a_plain_answer_has_no_mark(self, fake: DeckWriter, tmp_path: Path) -> None:
        fake.add_cards(str(tmp_path), [_card("One?")], topic="x")
        (hit,) = fake.find_card("q1")
        fake.answer_card(hit, ["A"], "He said A.")
        last = json.loads((Path(hit.session) / "state.json").read_text())["questions"][-1]
        assert "answered_for_you" not in last


@pytest.mark.skipif(
    not (_REAL.is_file() and Path(_NODE).exists()), reason="the real Deck is not on this machine"
)
def test_the_real_deck_takes_an_answered_for_you_card(tmp_path: Path) -> None:
    home = tmp_path / "deck-home"
    home.mkdir()
    folder = tmp_path / "proj"
    folder.mkdir()
    subprocess.run(["git", "init", "-q", str(folder)], check=True)
    writer = DeckWriter(home=home, server=_REAL, node=_NODE)
    card = {**_card("Real for you?"), "answered_for_you": True}
    assert writer.add_cards(str(folder), [card, _card("Open?")], topic="x") == ["q1", "q2"]
    assert count_open_cards(home, folder) == 1
    session = next((home / "sessions" / deck_key(project_root(folder))).iterdir())
    q1 = json.loads((session / "state.json").read_text())["questions"][0]
    assert q1["answered_for_you"] is True and q1["status"] == "answered"
