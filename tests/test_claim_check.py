"""Deck read-back footer (q888 A, redesign 7 Dec): a reply's written card numbers get
one line with each card's real Deck state. No claim reading, no correction, no repair."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from claude_discord import claim_check as cc


def _card(
    qid: str, *, status: str = "answered", answer: dict[str, object] | None = None
) -> dict[str, object]:
    card: dict[str, object] = {"id": qid, "title": f"Card {qid}", "status": status}
    if answer is not None:
        card["answer"] = answer
    return card


def _opt(letter: str) -> dict[str, object]:
    return {"kind": "option", "option": letter}


def _deck(tmp_path: Path, tabs: dict[str, list[dict[str, object]]]) -> Path:
    home = tmp_path / "deck"
    for tab, cards in tabs.items():
        session = home / "sessions" / f"home-user-projects-{tab}" / "20261207-000000"
        session.mkdir(parents=True)
        state = {"project": f"/home/user/projects/{tab}", "questions": cards}
        (session / "state.json").write_text(json.dumps(state), encoding="utf-8")
    return home


@pytest.fixture
def spec_deck(tmp_path: Path) -> Path:
    return _deck(
        tmp_path,
        {
            "widgetco": [
                _card("q555", answer=_opt("A")),
                _card("q558", answer=_opt("B")),
                _card("q560", status="open"),
            ]
        },
    )


# --- which numbers are read ---------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "cards"),
    [
        ("Saved: 555 yes, 558 yes, 560 B", ["q555", "q558", "q560"]),
        ("See q1234 and Q555.", ["q1234", "q555"]),
        ("card 555 and card #556 are done", ["q555", "q556"]),
        ("cards 555, 558 and 560 wait", ["q555", "q558", "q560"]),
        ("- **824 A:** goes out at 8 am", ["q824"]),
        ("Saved: 555 yes, 555 B, q555", ["q555"]),
        ("- **561:** no practice run\n- **884, extra chats:** my pick", ["q561", "q884"]),
        ("**560**: open", ["q560"]),
    ],
)
def test_written_card_numbers_are_read(text: str, cards: list[str]) -> None:
    assert cc.card_refs(text) == cards


@pytest.mark.parametrize(
    "text",
    [
        "Yes to five fifty five and five fifty eight.",
        "It costs $500 and frees 7.7 GB; the call is at 9:30 for 15 minutes.",
        "In 2026 we had 300 people.",
        "**500 GB** freed, **7.7 GB** more later.",
        "A short reply about nothing.",
        "",
    ],
)
def test_spoken_and_other_numbers_are_not_read(text: str) -> None:
    assert cc.card_refs(text) == []


def test_at_most_eight_cards() -> None:
    text = " ".join(f"q{n}" for n in range(100, 112))
    assert cc.card_refs(text) == [f"q{n}" for n in range(100, 108)]


# --- the footer -----------------------------------------------------------------------


def test_spec_footer(spec_deck: Path) -> None:
    line = cc.readback_line("Saved: 555 yes, 558 yes, 560 B", spec_deck)
    assert line == "-# Deck now: 555 ✅ A · 558 ✅ B · 560 ⏳ open"


def test_other_states(tmp_path: Path) -> None:
    home = _deck(
        tmp_path,
        {
            "bot": [
                _card("q1", answer={"kind": "options", "options": ["C", "A"]}),
                _card("q2", answer={"kind": "text", "text": "free words"}),
                _card("q3", status="deferred"),
                _card("q4", status="reopened"),
            ]
        },
    )
    assert cc.readback_line("q1 q2 q3 q4", home) == (
        "-# Deck now: 1 ✅ A+C · 2 ✅ your words · 3 ⏸ parked · 4 ⏳ open"
    )


def test_cards_not_on_any_deck_are_skipped(spec_deck: Path) -> None:
    assert cc.readback_line("q555 and q9999", spec_deck) == "-# Deck now: 555 ✅ A"
    assert cc.readback_line("Only q9999 here.", spec_deck) is None
    assert cc.readback_line("No cards at all.", spec_deck) is None


def test_same_number_on_two_tabs_shows_the_tab(tmp_path: Path) -> None:
    home = _deck(
        tmp_path,
        {"widgetco": [_card("q3", status="open")], "blue-harbor": [_card("q3", answer=_opt("A"))]},
    )
    assert (
        cc.readback_line("card 3", home)
        == "-# Deck now: 3 ✅ A (blue-harbor) · 3 ⏳ open (widgetco)"
    )


@pytest.mark.parametrize("state", ["{not json", "{}", "null", '{"questions": "x"}'])
def test_unreadable_deck_gives_no_footer(spec_deck: Path, state: str) -> None:
    odd = spec_deck / "sessions" / "other" / "s1"
    odd.mkdir(parents=True)
    (odd / "state.json").write_text(state, encoding="utf-8")
    assert cc.readback_line("q555", spec_deck) is None


def test_missing_deck_gives_no_footer(tmp_path: Path) -> None:
    assert cc.readback_line("q555", tmp_path / "nope") is None


@pytest.mark.parametrize(
    "text",
    [
        "I'll save your answer to card 560 after you choose.",
        "For example: Saved: 560 B",
        "A short reply. card 560 is next.",
        "Have I saved your answer to card 560?",
        'Example: "I saved your answer to card 560.\nJust wording."',
        "I haven't saved your answer to card 560 yet.",
    ],
)
def test_checker_probes_only_get_the_fact(spec_deck: Path, text: str) -> None:
    line = cc.readback_line(text, spec_deck)
    assert line == "-# Deck now: 560 ⏳ open"
    assert "\n" not in line


def test_only_the_newest_session_copy_on_a_tab_counts(tmp_path: Path) -> None:
    """Whole-build try (7 Dec): an old session's q2 (open) showed next to the newer answered
    q2 on the same tab. Like DeckWriter.card, the newest session on a tab wins."""
    home = tmp_path / "deck"
    tab = home / "sessions" / "home-user-projects-bot"
    for name, card in (
        ("20261203-020621", _card("q2", status="open")),
        ("20261203-133418", _card("q2", answer=_opt("A"))),
    ):
        (tab / name).mkdir(parents=True)
        state = {"project": "/home/user/projects/bot", "questions": [card]}
        (tab / name / "state.json").write_text(json.dumps(state), encoding="utf-8")
    assert cc.readback_line("q2", home) == "-# Deck now: 2 ✅ A"
