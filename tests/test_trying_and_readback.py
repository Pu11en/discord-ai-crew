"""Trying an answer, and a short read-back after a spoken round (9 Dec 2026).

- q653 A: "six two seven A, trying" (or "let's try") saves A marked trying; the card comes
  back open after a few days of real use (3 days; the check runs with the day's first
  Ultraplan message, the morning card), asking "You were trying A: keep it?".
- q651 B: after a round of spoken answers the reply shows back only the answers the bot
  was not sure about (a word fixed through the voice mix-up list); otherwise it just
  says how many were saved ("Saved 6 answers.").

Behind ``CCDB_TRYING_READBACK`` (off by default). Made-up cards on a made-up Deck (a
temp folder read by the real Deck reader); one test runs the real Deck command line on a
scratch home when it is on this machine.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from claude_discord import morning_card, spoken_cards, trying_cards
from claude_discord.deck_cards import DeckWriter
from claude_discord.deck_status import deck_key, project_root
from claude_discord.spoken_cards import DEFER, YES
from claude_discord.ultraplan_rules import WORDS_ENV, CardHit, FixedRules

DEEP = "/p/blue-harbor-made-up"
DAY = dt.date(2026, 12, 9)


def q(card: str, *words: str, rec: str = "A", **more: Any) -> dict[str, Any]:
    options = [
        {"k": "ABCDEFGH"[i], "text": f"**{w}** choice {i + 1}" if w else f"Choice {i + 1}"}
        for i, w in enumerate(words or ("", ""))
    ]
    return {
        "id": card,
        "round": 1,
        "title": f"Made-up question {card}",
        "options": options,
        "rec": {"option": rec, "why": "made up"},
        "status": more.pop("status", "open"),
        **more,
    }


class Deck:
    """The real Deck reader over a temp Deck home. Writes change state.json the way the
    Deck's own patch does (merge one level, null deletes, thread appends)."""

    def __init__(self, home: Path, tabs: dict[str, list[dict[str, Any]]]) -> None:
        self.reader = DeckWriter(home=home, server=home / "none.mjs", node="node")
        self.answered: list[tuple[str, tuple[str, ...]]] = []
        self.notes: dict[str, str] = {}
        self.patches: list[dict[str, Any]] = []
        for folder, cards in tabs.items():
            session = home / "sessions" / deck_key(project_root(folder)) / "20261209-0900"
            session.mkdir(parents=True)
            (session / "state.json").write_text(json.dumps({"project": folder, "questions": cards}))

    def find_card(self, card: str) -> list[CardHit]:
        return self.reader.find_card(card)

    def card(self, card: str) -> Any:
        return self.reader.card(card)

    def _all_sessions(self) -> Any:
        return self.reader._all_sessions()

    def state_of(self, card: str) -> dict[str, Any]:
        found = self.reader.card(card)
        assert found is not None
        return dict(found[1])

    def patch_card(self, session: Path, fields: dict[str, Any]) -> None:
        self.patches.append(fields)
        state_file = Path(session) / "state.json"
        state = json.loads(state_file.read_text())
        for c in state["questions"]:
            if c["id"] != fields["id"]:
                continue
            for k, v in fields.items():
                if v is None:
                    c.pop(k, None)
                elif k == "thread":
                    c["thread"] = [*c.get("thread", []), *v]
                else:
                    c[k] = v
        state_file.write_text(json.dumps(state))

    def answer_card(self, hit: CardHit, options: Any, note: str) -> None:
        self.answered.append((hit.card, tuple(options)))
        self.notes[hit.card] = note
        answer = {"kind": "option", "option": options[0]}
        if len(options) > 1:
            answer = {"kind": "option", "options": list(options)}
        self.patch_card(
            Path(hit.session),
            {
                "id": hit.card,
                "status": "answered",
                "answer": answer,
                "thread": [{"who": "agent", "text": note}],
            },
        )

    def defer_card(self, hit: CardHit, note: str) -> None:
        self.patch_card(Path(hit.session), {"id": hit.card, "status": "deferred"})


class Work:
    def __init__(self) -> None:
        self.delivered: list[tuple[str, str]] = []

    def projects(self) -> list[str]:
        return []

    async def stop(self, folder: str | None) -> list[str]:
        return []

    async def go_on(self, folder: str | None) -> list[str]:
        return []

    async def deliver(self, folder: str, words: str, *, key: str) -> bool:
        self.delivered.append((folder, words))
        return True


@pytest.fixture
def on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(trying_cards.ENV, "on")


def _rules(tmp_path: Path, cards: list[dict[str, Any]]) -> tuple[FixedRules, Deck]:
    deck = Deck(tmp_path, {DEEP: cards})
    rules = FixedRules(deck, Work())
    rules.today = lambda: DAY
    return rules, deck


def _five() -> list[dict[str, Any]]:
    return [
        q("q627", "Rigel", "Vega"),
        q("q630", "Rigel", "Vega"),
        q("q641"),
        q("q652", rec="B"),
        q("q663"),
    ]


# -- reading the words -----------------------------------------------------------------


@pytest.mark.parametrize(
    "said",
    [
        "six two seven A, trying",
        "Six twenty seven, A. Trying.",
        "six two seven A, let's try",
        "Six two seven, A, let's try it.",
        "627 A trying",
        "six two seven yes, trying",
    ],
)
def test_trying_after_an_answer_marks_it(said: str) -> None:
    found = spoken_cards.only_answers(said, trying=True)
    assert found is not None and len(found) == 1
    assert found[0].card == "q627" and found[0].trying is True
    assert found[0].options in (("A",), (YES,))


def test_trying_belongs_to_the_answer_it_follows() -> None:
    found = spoken_cards.only_answers("six two seven A, trying, six three oh B", trying=True)
    assert found is not None
    assert [(s.card, s.options, s.trying) for s in found] == [
        ("q627", ("A",), True),
        ("q630", ("B",), False),
    ]


@pytest.mark.parametrize(
    "said",
    [
        "six two seven, trying",  # no answer to try
        "six two seven no, trying",  # skip for now is nothing to try
        "trying six two seven A",
        "six two seven A, trying it with the client",
    ],
)
def test_trying_without_a_pick_is_no_answer(said: str) -> None:
    assert spoken_cards.only_answers(said, trying=True) is None


def test_without_the_setting_trying_is_not_read() -> None:
    assert spoken_cards.only_answers("six two seven A, trying") is None
    plain = spoken_cards.only_answers("six two seven A")
    assert plain is not None and plain[0].trying is False


def test_a_word_fixed_through_the_mix_up_list_is_marked_unsure() -> None:
    def crew(card: str) -> dict[str, str]:
        return {"rigel": "A", "vega": "B"}

    heard = spoken_cards.only_answers("six two seven, Rigil", choices=crew)
    assert heard is not None and heard[0].options == ("A",)
    assert "Rigil" in heard[0].doubt and "Rigel" in heard[0].doubt
    sure = spoken_cards.only_answers("six two seven, Rigel", choices=crew)
    assert sure is not None and sure[0].doubt == ""
    letter = spoken_cards.only_answers("six two seven A", choices=crew)
    assert letter is not None and letter[0].doubt == ""


def test_a_skip_is_never_unsure_or_trying() -> None:
    found = spoken_cards.only_answers("six two seven no", trying=True)
    assert found is not None and found[0].options == (DEFER,)
    assert found[0].trying is False and found[0].doubt == ""


# -- works when 1: "six two seven A, trying" and the comeback 3 days later ---------------


async def test_trying_saves_the_answer_and_brings_the_card_back_after_3_days(
    tmp_path: Path, on: None
) -> None:
    rules, deck = _rules(tmp_path, [q("q627", rec="B")])
    handled = await rules.handle("six two seven A, trying", key="1001")
    assert handled is not None
    assert deck.answered == [("q627", ("A",))]
    card = deck.state_of("q627")
    assert card["status"] == "answered" and card["answer"]["option"] == "A"
    assert card["trying"] is True
    assert card["come_back"] == "2026-12-12"
    assert "marked trying" in deck.notes["q627"]
    assert handled.lines == ["Saved 1 answer. Card 627 is marked trying: it comes back Sat 12 Dec."]

    for day in (DAY, DAY + dt.timedelta(days=1), DAY + dt.timedelta(days=2)):
        assert trying_cards.reopen_due(deck, day) == []
    assert deck.state_of("q627")["status"] == "answered"

    assert trying_cards.reopen_due(deck, DAY + dt.timedelta(days=3)) == ["q627"]
    card = deck.state_of("q627")
    assert card["status"] == "reopened"
    assert "answer" not in card
    assert "trying" not in card and "come_back" not in card
    assert card["thread"][-1] == {"who": "agent", "text": "You were trying A: keep it?"}
    assert card["rec"]["option"] == "A", "what he tried is the pick now"
    assert trying_cards.reopen_due(deck, DAY + dt.timedelta(days=4)) == [], "only once"

    kept = await rules.handle("six two seven, yes", key="1005")
    assert kept is not None and kept.lines == ["Saved 1 answer."]
    assert deck.answered[-1] == ("q627", ("A",)), "a yes keeps what he tried"
    assert "trying" not in deck.state_of("q627")
    assert trying_cards.reopen_due(deck, DAY + dt.timedelta(days=9)) == []


async def test_a_card_answered_outright_never_comes_back(tmp_path: Path, on: None) -> None:
    rules, deck = _rules(tmp_path, [q("q627")])
    await rules.handle("six two seven A", key="1002")
    assert "trying" not in deck.state_of("q627")
    assert trying_cards.reopen_due(deck, DAY + dt.timedelta(days=30)) == []


async def test_a_card_reopened_or_open_again_is_left_alone(tmp_path: Path) -> None:
    due = {"trying": True, "come_back": "2026-12-12"}
    deck = Deck(tmp_path, {DEEP: [q("q627", **due), q("q630", status="deferred", **due)]})
    assert trying_cards.reopen_due(deck, DAY + dt.timedelta(days=5)) == []


def test_two_letters_tried_read_back_both(tmp_path: Path) -> None:
    tried = {
        "status": "answered",
        "answer": {"kind": "option", "options": ["A", "C"]},
        "trying": True,
        "come_back": "2026-12-12",
    }
    deck = Deck(tmp_path, {DEEP: [q("q627", "", "", "", **tried)]})
    assert trying_cards.reopen_due(deck, DAY + dt.timedelta(days=3)) == ["q627"]
    card = deck.state_of("q627")
    assert card["thread"][-1]["text"] == "You were trying A and C: keep it?"
    assert card["rec"]["options"] == ["A", "C"]


async def test_off_by_default_trying_is_left_to_the_chat(tmp_path: Path) -> None:
    rules, deck = _rules(tmp_path, [q("q627")])
    assert await rules.handle("six two seven A, trying", key="1004") is None
    assert deck.answered == []


# -- works when 2: only the unsure answers are read back ---------------------------------


async def test_five_sure_answers_reply_just_the_count(tmp_path: Path, on: None) -> None:
    rules, deck = _rules(tmp_path, _five())
    said = "six two seven A, six three oh B, six four one A, six five two yes, six six three B"
    handled = await rules.handle(said, key="2001")
    assert handled is not None
    assert len(deck.answered) == 5
    assert handled.lines == ["Saved 5 answers."]


async def test_one_answer_fixed_through_the_mix_up_list_is_the_only_one_named(
    tmp_path: Path, on: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(WORDS_ENV, "on")
    rules, deck = _rules(tmp_path, _five())
    said = "six two seven A, six three oh, Rigil, six four one A, six five two yes, six six three B"
    handled = await rules.handle(said, key="2002")
    assert handled is not None
    assert ("q630", ("A",)) in deck.answered and len(deck.answered) == 5
    assert handled.lines[0] == "Saved 5 answers."
    rest = "\n".join(handled.lines[1:])
    assert len(handled.lines) == 2
    assert "630" in rest and "Rigil" in rest and "Rigel" in rest
    for other in ("627", "641", "652", "663"):
        assert other not in rest


async def test_a_problem_is_still_said(tmp_path: Path, on: None) -> None:
    rules, _deck = _rules(tmp_path, [q("q627")])
    handled = await rules.handle("six two seven A, nine nine nine B", key="2003")
    assert handled is not None
    assert handled.lines == [
        "Saved 1 answer.",
        "❓ Card 999 isn't on any Deck tab; nothing was changed.",
    ]


async def test_nothing_saved_says_no_count(tmp_path: Path, on: None) -> None:
    rules, _deck = _rules(tmp_path, [q("q627")])
    handled = await rules.handle("nine nine nine B", key="2004")
    assert handled is not None
    assert handled.lines == ["❓ Card 999 isn't on any Deck tab; nothing was changed."]


async def test_off_by_default_every_answer_is_read_back(tmp_path: Path) -> None:
    rules, _deck = _rules(tmp_path, _five())
    handled = await rules.handle("six two seven A, six three oh B", key="2005")
    assert handled is not None
    assert handled.lines == [
        "✅ Card 627 → A (Blue harbor made up)",
        "✅ Card 630 → B (Blue harbor made up)",
    ]


async def test_typed_answers_get_the_short_reply_too(tmp_path: Path, on: None) -> None:
    rules, _deck = _rules(tmp_path, _five())
    handled = await rules.handle("627 A, 630 B", key="2006")
    assert handled is not None and handled.lines == ["Saved 2 answers."]


async def test_a_catch_up_round_gets_the_short_reply(tmp_path: Path, on: None) -> None:
    rules, deck = _rules(tmp_path, _five())
    inside = await rules.answers_inside("six two seven A, six three oh, trying, B", key="2007")
    assert inside.lines == []  # "trying, B" is not a plain answer: nothing saved
    inside = await rules.answers_inside("six two seven A, six three oh B, trying", key="2008")
    assert inside.lines == ["Saved 2 answers. Card 630 is marked trying: it comes back Sat 12 Dec."]
    assert deck.state_of("q630")["trying"] is True


async def test_trying_not_marked_is_said(tmp_path: Path, on: None) -> None:
    rules, deck = _rules(tmp_path, [q("q627")])

    def refuse(session: Path, fields: dict[str, Any]) -> None:
        raise RuntimeError("no")

    real = deck.answer_card

    def answer(hit: CardHit, options: Any, note: str) -> None:
        real(hit, options, note)
        deck.patch_card = refuse  # type: ignore[method-assign]

    deck.answer_card = answer  # type: ignore[method-assign]
    handled = await rules.handle("six two seven A, trying", key="2009")
    assert handled is not None
    assert len(handled.lines) == 1 and handled.lines[0].startswith("⚠️ Card 627")
    assert "not marked trying" in handled.lines[0]


# -- the check runs with the day's first Ultraplan message (the morning card) ------------


async def test_the_morning_card_runs_the_comeback_check(
    tmp_path: Path, on: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    ran: list[dt.date] = []

    async def fake(today: dt.date) -> list[str]:
        ran.append(today)
        return []

    class Store:
        def __init__(self) -> None:
            self.data: dict[str, str] = {}

        async def get(self, key: str) -> str | None:
            return self.data.get(key)

        async def set(self, key: str, value: str) -> None:
            self.data[key] = value

    class Channel:
        id = 42

        def __init__(self) -> None:
            self.sent: list[str] = []

        async def send(self, text: str) -> None:
            self.sent.append(text)

    class Message:
        id = 7
        channel = Channel()

    async def no_facts(store: Any, *, now: float) -> morning_card.MorningFacts:
        return morning_card.MorningFacts(cards=0)

    monkeypatch.setenv(morning_card.ENV, "on")
    monkeypatch.setattr(trying_cards, "reopen_due_now", fake)
    monkeypatch.setattr(morning_card, "gather", no_facts)
    monkeypatch.setattr("claude_discord.ultraplan.is_ultraplan", lambda cid: cid == 42)
    monkeypatch.setattr(morning_card, "_store", Store())
    noon = dt.datetime(2026, 12, 12, 12, 0).timestamp()
    assert await morning_card.greet(Message(), now=noon)
    assert not await morning_card.greet(Message(), now=noon + 60)
    assert ran == [dt.date(2026, 12, 12)], "once a day, with the card"


async def test_reopen_due_now_is_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(trying_cards, "writer_from_env", lambda: pytest.fail("read the Deck"))
    assert await trying_cards.reopen_due_now(DAY) == []


async def test_reopen_due_now_never_raises(on: None, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken() -> Any:
        raise OSError("disk")

    monkeypatch.setattr(trying_cards, "writer_from_env", broken)
    assert await trying_cards.reopen_due_now(DAY) == []


# -- the real Deck command line (a scratch home, never the live one) ---------------------

_NODE = shutil.which("node") or "/home/user/.local/bin/node"
_REAL = Path(os.environ.get("DECK_TEST_SERVER", "/home/user/projects/grill-with-ui/server.mjs"))


@pytest.mark.skipif(
    not (_REAL.is_file() and Path(_NODE).exists()), reason="the real Deck is not on this machine"
)
async def test_the_real_deck_takes_trying_and_the_comeback(tmp_path: Path, on: None) -> None:
    home = tmp_path / "deck-home"
    home.mkdir()
    (home / ".card-ids.json").write_text(json.dumps({"top": 626}))
    folder = tmp_path / "proj"
    folder.mkdir()
    subprocess.run(["git", "init", "-q", str(folder)], check=True)
    writer = DeckWriter(home=home, server=_REAL, node=_NODE)
    card = {"title": "Made up?", "options": [{"k": "A", "text": "x"}, {"k": "B", "text": "y"}]}
    assert writer.add_cards(str(folder), [{**card, "rec": {"option": "B"}}], topic="x") == ["q627"]
    rules = FixedRules(writer, Work())
    rules.today = lambda: DAY
    handled = await rules.handle("six two seven A, trying", key="3001")
    assert handled is not None and handled.lines[0].startswith("Saved 1 answer.")
    state = writer.card("q627")
    assert state is not None
    assert state[1]["trying"] is True and state[1]["come_back"] == "2026-12-12"
    assert await asyncio.to_thread(trying_cards.reopen_due, writer, dt.date(2026, 12, 11)) == []
    assert trying_cards.reopen_due(writer, dt.date(2026, 12, 12)) == ["q627"]
    state = writer.card("q627")
    assert state is not None
    after = state[1]
    assert after["status"] == "reopened" and "answer" not in after and "trying" not in after
    assert after["thread"][-1]["text"] == "You were trying A: keep it?"
    assert after["rec"]["option"] == "A"
