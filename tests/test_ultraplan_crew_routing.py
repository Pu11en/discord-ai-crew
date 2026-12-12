"""Crew names route by fixed rule (q376 A, 9 Dec 2026).

Casey: "each project folder gets one crew name for good; saying it (or something
close, since voice mishears) sends it straight there". A message that starts with a
project's crew name, or a listed mishearing of it, goes to that project without the
Opus sorter; anything unclear falls through to the sorter as before.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from claude_discord import ultraplan_rules as ur
from claude_discord.ultraplan_sorters import SEND, Intake, Project

from .test_ultraplan_sorters import FakePoster, Sorter, _lane

CREWS = {"blue-harbor": "vega", "acme-email-system": "castor", "discord-ai-crew": "atlas"}


@pytest.fixture
def projects(tmp_path: Path) -> list[Project]:
    out = []
    for name in ("blue-harbor", "acme-email-system", "news", "bh-video"):
        (tmp_path / name).mkdir()
        out.append(Project(name, str(tmp_path / name)))
    return out


def _folder(projects: list[Project], name: str) -> str:
    return next(p.folder for p in projects if p.name == name)


def _route(text: str, projects: list[Project], **kw: object) -> list[tuple[str, str]] | None:
    pieces = ur.crew_pieces(text, projects, CREWS, **kw)  # type: ignore[arg-type]
    if pieces is None:
        return None
    return [(Path(p["folder"]).name, p["text"]) for p in pieces]


# -- the rule ----------------------------------------------------------------------


def test_his_crew_name_first_sends_it_to_that_project(projects: list[Project]) -> None:
    said = "Vega, make the menu prices bigger"
    assert _route(said, projects) == [("blue-harbor", said)]


@pytest.mark.parametrize("heard", ["Vegah", "veega", "VEGAH"])
def test_a_listed_mishearing_counts(projects: list[Project], heard: str) -> None:
    said = f"{heard}, make the menu prices bigger"
    assert _route(said, projects) == [("blue-harbor", said)]


@pytest.mark.parametrize(
    "said",
    [
        "the zoo was fun",
        "Zoros menu is too small",  # not the name on its own
        "I told Vega to make the menu bigger",  # named, but not first
        "Vega",  # nothing for it to do
        "Vega?",
        "Atlas, why is the Jog empty?",  # the bot itself: the sorter keeps it here
        "Kochab, make it bigger",  # a crew word no project holds
        "no wait, Vega, that was for the email one",  # a correction: the sorter's job
        "Vega, no wait, that was for the email one",
    ],
)
def test_anything_unclear_is_left_to_the_sorter(projects: list[Project], said: str) -> None:
    assert _route(said, projects) is None


def test_a_mishearing_that_is_also_a_name_needs_his_pause(projects: list[Project]) -> None:
    """ "Rigil" is how voice hears Rigel, and also a person: only "Rigil, ..." addresses
    the project. The crew word itself needs no pause (no one else is called Vega)."""
    crews = {**CREWS, "news": "rigel"}
    news = _folder(projects, "news")

    def route(said: str) -> list[str] | None:
        found = ur.crew_pieces(said, projects, crews)
        return None if found is None else [p["folder"] for p in found]

    assert route("Rigil called me today about the site") is None
    assert route("Rigil, call me back about the site") == [news]
    assert route("Vega make the menu prices bigger") == [_folder(projects, "blue-harbor")]


def test_words_he_may_say_first(projects: list[Project]) -> None:
    for said in ("Hey Vega, make the menu bigger.", "For Castor, yes. Send it."):
        assert _route(said, projects) is not None


def test_each_crew_name_starts_its_own_piece(projects: list[Project]) -> None:
    said = "Vega, make the menu prices bigger. Use red. Castor, send Chris the update."
    assert _route(said, projects) == [
        ("blue-harbor", "Vega, make the menu prices bigger. Use red."),
        ("acme-email-system", "Castor, send Chris the update."),
    ]


def test_one_piece_per_project_in_his_order(projects: list[Project]) -> None:
    said = "Vega, bigger prices. Castor, send it. Vega, and a red menu."
    assert _route(said, projects) == [
        ("blue-harbor", "Vega, bigger prices.\n…\nVega, and a red menu."),
        ("acme-email-system", "Castor, send it."),
    ]


def test_a_later_sentence_about_another_project_goes_to_the_sorter(
    projects: list[Project],
) -> None:
    said = "Vega, make the menu bigger. The acme email system needs a new signature."
    assert _route(said, projects) is None
    assert _route("Vega, bigger menu. Tell Atlas too.", projects) is None


def test_things_named_in_his_crew_sentence_are_what_it_is_about(
    projects: list[Project],
) -> None:
    said = "Vega, put the news ticker on the menu."
    assert _route(said, projects) == [("blue-harbor", said)]


def test_said_again_goes_to_the_sorter(projects: list[Project]) -> None:
    said = "Vega, make the menu prices bigger."
    assert _route(said, projects, recent=["vega,  make the menu prices bigger"]) is None


def test_a_long_rant_goes_to_the_sorter(projects: list[Project]) -> None:
    said = "Vega, make the menu bigger. " + "It should look nice. " * 100
    assert _route(said, projects) is None


def test_two_folders_with_one_crew_name_are_unclear(projects: list[Project], tmp_path) -> None:
    other = tmp_path / "x" / "blue-harbor"
    other.mkdir(parents=True)
    both = [*projects, Project("blue-harbor", str(other))]
    assert _route("Vega, make the menu bigger", both) is None


def test_off_unless_switched_on(monkeypatch: pytest.MonkeyPatch) -> None:
    assert not ur.crew_routing_enabled()
    monkeypatch.setenv(ur.CREW_ENV, "on")
    assert ur.crew_routing_enabled()


# -- in the sorter lane: no sorter call ----------------------------------------------


async def _say_in_ultraplan(
    tmp_path: Path, projects: list[Project], texts: list[str]
) -> tuple[Sorter, FakePoster, list]:
    sorter = Sorter({p.name: p.folder for p in projects})
    poster = FakePoster()

    async def crews() -> dict[str, str]:
        return dict(CREWS)

    lane, said = _lane(tmp_path, sorter, poster, crews=crews)
    for n, text in enumerate(texts, 1):
        lane.take(Intake(n, text, time.time()))
        await lane.drain()
    return sorter, poster, said


@pytest.mark.parametrize("heard", ["Vega", "Vegah"])
async def test_the_lane_routes_his_crew_name_with_no_sorter_call(
    tmp_path: Path, projects: list[Project], monkeypatch: pytest.MonkeyPatch, heard: str
) -> None:
    monkeypatch.setenv(ur.CREW_ENV, "on")
    said = f"{heard}, make the menu prices bigger"
    sorter, poster, lines = await _say_in_ultraplan(tmp_path, projects, [said])
    assert sorter.prompts == [], "the Opus sorter was never asked"
    assert [(p.kind, p.folder, p.text) for p in poster.posts] == [
        (SEND, _folder(projects, "blue-harbor"), said)
    ]
    assert lines[0][0] == "→ blue-harbor (Vega)"


async def test_the_lane_still_sorts_anything_else(
    tmp_path: Path, projects: list[Project], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ur.CREW_ENV, "on")
    sorter, poster, _ = await _say_in_ultraplan(tmp_path, projects, ["the zoo was fun"])
    assert len(sorter.prompts) == 1
    assert [p.kind for p in poster.posts] == ["here"]  # just talk: the bot answers them


async def test_switched_off_the_sorter_decides(tmp_path: Path, projects: list[Project]) -> None:
    sorter, _, _ = await _say_in_ultraplan(
        tmp_path, projects, ["Vega, make the menu prices bigger"]
    )
    assert len(sorter.prompts) == 1


async def test_a_card_on_the_deck_in_a_crew_message_goes_to_the_sorter(
    tmp_path: Path, projects: list[Project], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A card number belongs to that card's project, which only the sorter weighs
    against the crew name; a number that is no card stays with the crew name."""
    monkeypatch.setenv(ur.CREW_ENV, "on")
    sorter = Sorter({p.name: p.folder for p in projects})
    poster = FakePoster()

    async def crews() -> dict[str, str]:
        return dict(CREWS)

    async def tabs(card: str) -> list[tuple[str, str]]:
        return [("/elsewhere/sysmap", "open")] if card == "q640" else []

    lane, _ = _lane(tmp_path, sorter, poster, crews=crews, card_tabs=tabs)
    lane.take(Intake(1, "Vega, make the menu bigger. 640 A.", time.time()))
    await lane.drain()
    assert len(sorter.prompts) == 1
    lane.take(Intake(2, "Vega, make the burger 300 dollars.", time.time()))
    await lane.drain()
    assert len(sorter.prompts) == 1, "300 is no card: routed by the crew name"
    assert poster.posts[-1].text == "Vega, make the burger 300 dollars."


def test_card_numbers_need_the_deck_to_tell(projects: list[Project]) -> None:
    said = "Vega, make the burger 300 dollars."
    assert _route(said, projects) is None  # no Deck to ask: could be a card
    assert _route(said, projects, on_deck=lambda card: False) == [("blue-harbor", said)]
    assert _route(said, projects, on_deck=lambda card: card == "q300") is None
