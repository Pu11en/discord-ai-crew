"""Short spoken answer words (9 Dec 2026, Casey's cards q647-q652).

- q649 A + q647: every choice starts with one bold word and he says it after the card
  number: "six two seven, quiet" picks the choice that starts with **Quiet**.
- q650 E: "yes except six two seven and six three oh": the pick on every other open
  question card on that tab; money, publishing, sending, deleting and client cards stay
  open (the plan-mode rule).
- q652 E: "explain / show me / skip / your call <number>".

The 7 Dec safety rule holds for all of it: an answer is saved only when the whole
message is nothing but card answers. Everything sits behind ``CCDB_SPOKEN_ANSWER_WORDS``.
Made-up cards on a made-up Deck (a temp folder read by the real Deck reader).
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from claude_discord import spoken_cards
from claude_discord.deck_cards import DeckWriter
from claude_discord.deck_status import deck_key, project_root
from claude_discord.spoken_cards import DEFER, EXPLAIN, SHOW_ME, YES
from claude_discord.ultraplan_rules import WORDS_ENV, CardHit, FixedRules, parse_spoken

DEEP = "/p/blue-harbor-made-up"
OTHER = "/p/acme-made-up"


def q(card: str, *words: str, rec: str = "A", **more: Any) -> dict[str, Any]:
    """A Deck question card whose choices start with the given bold words."""
    options = [
        {"k": "ABCDEFGH"[i], "text": f"**{w}** choice {i + 1}" if w else f"Choice {i + 1}"}
        for i, w in enumerate(words or ("", ""))
    ]
    return {
        "id": card,
        "round": 1,
        "title": more.pop("title", f"Made-up question {card}"),
        "body": more.pop("body", ""),
        "options": options,
        "rec": {"option": rec, "why": "made up"} if rec else None,
        "status": more.pop("status", "open"),
        "level": more.pop("level", "check"),
        "levelReason": more.pop("levelReason", "made up"),
        **more,
    }


def info(card: str) -> dict[str, Any]:
    return {
        "id": card,
        "round": 1,
        "title": f"Made-up fact {card}",
        "options": [{"k": "A", "text": "Got it"}],
        "rec": {"option": "A"},
        "status": "open",
    }


class Deck:
    """The real Deck reader over a temp Deck home; writes are recorded, not run."""

    def __init__(self, home: Path, tabs: dict[str, list[dict[str, Any]]]) -> None:
        self.reader = DeckWriter(home=home, server=home / "none.mjs", node="node")
        self.answered: list[tuple[str, tuple[str, ...]]] = []
        self.notes: dict[str, str] = {}
        self.deferred: list[str] = []
        self.files: dict[str, Path] = {}
        for folder, cards in tabs.items():
            session = home / "sessions" / deck_key(project_root(folder)) / "20261209-0900"
            session.mkdir(parents=True)
            state = session / "state.json"
            state.write_text(json.dumps({"project": folder, "questions": cards}))
            self.files[folder] = state

    def find_card(self, card: str) -> list[CardHit]:
        return self.reader.find_card(card)

    def card(self, card: str) -> Any:
        return self.reader.card(card)

    def tab_cards(self, folder: str) -> Any:
        return self.reader.tab_cards(folder)

    def _set(self, hit: CardHit, status: str) -> None:
        state_file = Path(hit.session) / "state.json"
        state = json.loads(state_file.read_text())
        for c in state["questions"]:
            if c["id"] == hit.card:
                c["status"] = status
        state_file.write_text(json.dumps(state))

    def answer_card(self, hit: CardHit, options: Any, note: str) -> None:
        self.answered.append((hit.card, tuple(options)))
        self.notes[hit.card] = note
        self._set(hit, "answered")

    def defer_card(self, hit: CardHit, note: str) -> None:
        self.deferred.append(hit.card)
        self._set(hit, "deferred")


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
def words_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(WORDS_ENV, "on")


def _deck(tmp_path: Path, tabs: dict[str, list[dict[str, Any]]]) -> tuple[FixedRules, Deck, Work]:
    deck = Deck(tmp_path, tabs)
    work = Work()
    return FixedRules(deck, work), deck, work


def _quiet_loud(tmp_path: Path) -> tuple[FixedRules, Deck, Work]:
    return _deck(tmp_path, {DEEP: [q("q627", "Quiet", "Loud", rec="B"), q("q630", "Map", "List")]})


# -- the bold first word ------------------------------------------------------------


def test_choice_words_are_the_bold_first_word_of_each_choice() -> None:
    options = [
        {"k": "A", "text": "**Quiet** only ping me at night"},
        {"k": "B", "text": "**Loud:** ping me every time"},
        {"k": "C", "text": "No bold word here"},
        {"k": "D", "text": "**Two words** are not one word"},
    ]
    assert spoken_cards.choice_words(options) == {"quiet": "A", "loud": "B"}


def test_two_choices_with_the_same_bold_word_give_neither() -> None:
    options = [
        {"k": "A", "text": "**Quiet** at night"},
        {"k": "B", "text": "**quiet** all day"},
        {"k": "C", "text": "**Loud**"},
    ]
    assert spoken_cards.choice_words(options) == {"loud": "C"}


def _words(card: str) -> dict[str, str]:
    return {"q627": {"quiet": "A", "loud": "B"}, "q630": {"map": "A", "list": "B"}}.get(card, {})


@pytest.mark.parametrize(
    ("said", "want"),
    [
        ("six two seven, quiet", [("q627", ("A",))]),
        ("Six twenty seven, Quiet.", [("q627", ("A",))]),
        ("627 loud", [("q627", ("B",))]),
        ("six two seven quiet and six three oh, list", [("q627", ("A",)), ("q630", ("B",))]),
        ("six two seven, quiet. Six three oh, yes.", [("q627", ("A",)), ("q630", (YES,))]),
    ],
)
def test_a_bold_word_after_the_number_picks_that_choice(
    said: str, want: list[tuple[str, tuple[str, ...]]]
) -> None:
    found = spoken_cards.only_answers(said, choices=_words)
    assert found is not None
    assert [(s.card, s.options) for s in found] == want


@pytest.mark.parametrize(
    "said",
    [
        "six two seven, purple",  # no choice starts with it
        "six two seven, quiet or loud",  # he has not picked
        "six two seven quiet B",  # two different answers
        "six two seven, quiet please, it's late",
        "I think six two seven, quiet",
        "six two seven, map",  # card 630's word, not 627's
    ],
)
def test_anything_else_is_no_answer(said: str) -> None:
    assert spoken_cards.only_answers(said, choices=_words) is None


def test_without_the_word_lookup_a_bold_word_is_no_answer() -> None:
    assert spoken_cards.only_answers("six two seven, quiet") is None


def test_a_crew_name_mishearing_still_matches_its_bold_word() -> None:
    """The voice mix-up list: "Rigil" is how the recogniser writes Rigel."""

    def crew(card: str) -> dict[str, str]:
        return spoken_cards.choice_words(
            [{"k": "A", "text": "**Rigel** takes it"}, {"k": "B", "text": "**Vega** takes it"}]
        )

    found = spoken_cards.only_answers("six two seven, Rigil", choices=crew)
    assert found is not None and found[0].options == ("A",)


# -- explain / show me / skip / your call ---------------------------------------------


@pytest.mark.parametrize(
    ("said", "want"),
    [
        ("skip six two seven", [("q627", (DEFER,))]),
        ("Skip six two seven.", [("q627", (DEFER,))]),
        ("your call six two seven", [("q627", (YES,))]),
        ("Your call on six two seven.", [("q627", (YES,))]),
        ("explain six two seven", [("q627", (EXPLAIN,))]),
        ("Show me six two seven.", [("q627", (SHOW_ME,))]),
        ("skip six two seven and six three oh", [("q627", (DEFER,)), ("q630", (DEFER,))]),
        ("explain card six two seven", [("q627", (EXPLAIN,))]),
        (
            "six two seven, quiet. Explain six three oh.",
            [("q627", ("A",)), ("q630", (EXPLAIN,))],
        ),
    ],
)
def test_the_four_words_before_a_number(said: str, want: list[tuple[str, Any]]) -> None:
    found = spoken_cards.only_answers(said, choices=_words, verbs=True)
    assert found is not None
    assert [(s.card, s.options) for s in found] == want


@pytest.mark.parametrize(
    "said",
    [
        "I'll skip six two seven tomorrow",
        "Can you explain six two seven?",
        "explain why six two seven",
        "show me six forty dollars",
        "skip to six forty",
        "skip it",
        "your call",
        "skip six two seven, A",  # skip and A for one card: which?
    ],
)
def test_the_four_words_inside_talk_are_no_answer(said: str) -> None:
    assert spoken_cards.only_answers(said, choices=_words, verbs=True) is None


def test_the_four_words_are_off_without_verbs() -> None:
    for said in ("skip six two seven", "your call six two seven", "explain six two seven"):
        assert spoken_cards.only_answers(said) is None


# -- yes except --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("said", "want"),
    [
        ("yes except six two seven and six three oh", ("q627", "q630")),
        ("Yes, except six two seven and six three oh.", ("q627", "q630")),
        ("yes to all except 627, 630", ("q627", "q630")),
        ("Yes to the rest except six twenty seven.", ("q627",)),
        ("okay, yes except six two seven", ("q627",)),
        ("yes all except six two seven, six three oh and six four one", ("q627", "q630", "q641")),
        ("Yeah, everything except six two seven", ("q627",)),
    ],
)
def test_yes_except_names_the_cards_left_open(said: str, want: tuple[str, ...]) -> None:
    assert spoken_cards.yes_except(said) == want


@pytest.mark.parametrize(
    "said",
    [
        "yes except",
        "yes except for dinner",
        "yes except six two seven is wrong",
        "I said yes except six two seven",
        "yes except six two seven six three oh",  # one run of six words is no card
        "yes except $627",
        "no except six two seven",
        "yes except six two seven?",
    ],
)
def test_anything_else_is_not_yes_except(said: str) -> None:
    assert spoken_cards.yes_except(said) is None


# -- through the fixed rules (works-when) ---------------------------------------------


def test_six_two_seven_quiet_saves_option_a(tmp_path: Path, words_on: None) -> None:
    rules, deck, work = _quiet_loud(tmp_path)
    done = asyncio.run(rules.handle("six two seven, quiet", key="1001"))
    assert done is not None
    assert deck.answered == [("q627", ("A",))]
    assert work.delivered and "q627 A" in work.delivered[0][1]


def test_six_two_seven_purple_saves_nothing_and_goes_to_the_sorter(
    tmp_path: Path, words_on: None
) -> None:
    rules, deck, work = _quiet_loud(tmp_path)
    assert asyncio.run(rules.handle("six two seven, purple", key="1002")) is None
    inside = asyncio.run(rules.answers_inside("six two seven, purple", key="1002"))
    assert inside.lines == [] and inside.handled == []
    assert deck.answered == [] and deck.deferred == [] and work.delivered == []


def test_the_word_also_lands_at_the_sorters_turn(tmp_path: Path, words_on: None) -> None:
    rules, deck, _ = _quiet_loud(tmp_path)
    inside = asyncio.run(rules.answers_inside("six two seven, loud", key="1003"))
    assert inside.handled == ["six two seven, loud"]
    assert deck.answered == [("q627", ("B",))]


def _yes_except_tab(tmp_path: Path) -> tuple[FixedRules, Deck, Work]:
    return _deck(
        tmp_path,
        {
            DEEP: [
                q("q627", rec="A"),
                q("q628", rec="B"),
                q("q629", "", "", "", rec="C"),
                q("q630", rec="A"),
                q(
                    "q631",
                    rec="A",
                    title="Pay for the voice add-on?",
                    level="careful",
                    levelReason="spends money",
                ),
            ],
            OTHER: [q("q700", rec="A")],
        },
    )


def test_yes_except_takes_the_pick_on_the_others_and_leaves_the_money_card(
    tmp_path: Path, words_on: None
) -> None:
    rules, deck, work = _yes_except_tab(tmp_path)
    done = asyncio.run(rules.handle("yes except six two seven and six three oh", key="2001"))
    assert done is not None
    assert sorted(deck.answered) == [("q628", ("B",)), ("q629", ("C",))]
    open_cards = {h.card for c in ("q627", "q630", "q631", "q700") for h in deck.find_card(c)}
    assert all(deck.find_card(c)[0].status == "open" for c in open_cards)
    said = "\n".join(done.lines)
    assert "628" in said and "629" in said and "631" in said, said
    assert len(done.lines) <= 3, "one short summary, not a line per card"
    assert len(work.delivered) == 1 and work.delivered[0][0] == DEEP
    assert "q628 B" in work.delivered[0][1] and "q629 C" in work.delivered[0][1]


@pytest.mark.parametrize(
    ("title", "reason"),
    [
        ("Send the quote to Mark now?", "made up"),
        ("Which words go in the email?", "sending to a client"),
        ("Post the video on YouTube?", "publishing"),
        ("Clear out the old folders?", "deletes your files"),
        ("What price goes on the offer?", "money, the number Mark hears"),
        ("How should the site greet them?", "a client will read it"),
    ],
)
def test_yes_except_never_answers_a_money_sending_or_client_card(
    tmp_path: Path, words_on: None, title: str, reason: str
) -> None:
    rules, deck, _ = _deck(
        tmp_path, {DEEP: [q("q627"), q("q628", title=title, levelReason=reason)]}
    )
    asyncio.run(rules.handle("yes except six two seven", key="2002"))
    assert deck.answered == []


def test_yes_except_leaves_answered_info_deferred_and_no_pick_cards(
    tmp_path: Path, words_on: None
) -> None:
    rules, deck, _ = _deck(
        tmp_path,
        {
            DEEP: [
                q("q627"),
                q("q628", status="answered"),
                info("q629"),
                q("q630", status="deferred"),
                q("q631", rec=""),
                q("q632", status="reopened", rec="B"),
            ]
        },
    )
    asyncio.run(rules.handle("yes except six two seven", key="2003"))
    assert deck.answered == [("q632", ("B",))]


def test_yes_except_said_again_does_nothing_the_second_time(tmp_path: Path, words_on: None) -> None:
    rules, deck, work = _yes_except_tab(tmp_path)
    asyncio.run(rules.handle("yes except six two seven and six three oh", key="2004"))
    again = asyncio.run(rules.handle("yes except six two seven and six three oh", key="2004"))
    assert again is not None and again.repeat
    assert len(deck.answered) == 2 and len(work.delivered) == 1


def test_yes_except_a_card_on_no_tab_changes_nothing(tmp_path: Path, words_on: None) -> None:
    rules, deck, _ = _yes_except_tab(tmp_path)
    done = asyncio.run(rules.handle("yes except nine nine one", key="2005"))
    assert done is not None and deck.answered == []
    assert "991" in done.lines[0]


def test_yes_except_cards_on_two_tabs_changes_nothing(tmp_path: Path, words_on: None) -> None:
    rules, deck, _ = _yes_except_tab(tmp_path)
    done = asyncio.run(rules.handle("yes except 627 and 700", key="2007"))
    assert done is not None and deck.answered == []
    assert "two tabs" in done.lines[0] or "different tabs" in done.lines[0]


def test_skip_defers_the_card(tmp_path: Path, words_on: None) -> None:
    rules, deck, _ = _quiet_loud(tmp_path)
    done = asyncio.run(rules.handle("skip six two seven", key="3001"))
    assert done is not None and deck.deferred == ["q627"] and deck.answered == []


def test_your_call_saves_the_pick(tmp_path: Path, words_on: None) -> None:
    rules, deck, work = _quiet_loud(tmp_path)
    done = asyncio.run(rules.handle("your call six two seven", key="3002"))
    assert done is not None and deck.answered == [("q627", ("B",))]
    assert work.delivered and "q627 B" in work.delivered[0][1]


@pytest.mark.parametrize(
    ("said", "asks"),
    [("explain six two seven", "simpler"), ("show me six two seven", "picture")],
)
def test_explain_and_show_me_save_nothing_and_reach_the_cards_chat(
    tmp_path: Path, words_on: None, said: str, asks: str
) -> None:
    rules, deck, work = _quiet_loud(tmp_path)
    done = asyncio.run(rules.handle(said, key="3003"))
    assert done is not None and done.lines
    assert deck.answered == [] and deck.deferred == []
    assert len(work.delivered) == 1
    folder, words = work.delivered[0]
    assert folder == DEEP
    assert "627" in words and asks in words
    assert asyncio.run(rules.handle(said, key="3003")) == type(done)([], repeat=True)
    assert len(work.delivered) == 1, "asked once per message"


def test_everything_is_off_without_the_setting(tmp_path: Path) -> None:
    rules, deck, work = _yes_except_tab(tmp_path)
    for n, said in enumerate(
        (
            "six two seven, quiet",
            "yes except six two seven and six three oh",
            "skip six two seven",
            "your call six two seven",
            "explain six two seven",
            "show me six two seven",
        )
    ):
        assert asyncio.run(rules.handle(said, key=f"40{n}")) is None
    assert deck.answered == [] and deck.deferred == [] and work.delivered == []


def test_parse_spoken_keeps_its_old_answers(tmp_path: Path) -> None:
    found = parse_spoken("Six twenty seven, yes.")
    assert found is not None and found[0].options == (YES,)
