"""Ultraplan's Jog tells each busy project in plain words (Casey, 5 Dec).

"Blue Harbor one chat working doesn't help me. I need to know what's going on ... up to
date on each project in actual language so I can understand." And: "whenever you show
the project folder name, the tag needs to be right next to it."
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from claude_discord import ultraplan_status as us
from claude_discord.goal_card import GoalCard

NOW = 1_800_000_000.0
CHANNEL = "Which garden channel did Sam see, the one that does what we do but gets far more views?"


@pytest.fixture
def folders(tmp_path: Path) -> dict[str, str]:
    out = {}
    for name in ("sunny-rentals", "acme-email-system", "blue-harbor", "discord-ai-crew"):
        (tmp_path / name).mkdir()
        out[name] = str(tmp_path / name)
    return out


CREWS = {"blue-harbor": "vega", "sunny-rentals": "pavo", "discord-ai-crew": "atlas"}


def _card(**kw: object) -> GoalCard:
    base: dict[str, object] = {"purpose": "p", "in_scope": "s", "done_when": "d"}
    base.update(kw)
    return GoalCard(**base)  # type: ignore[arg-type]


def test_busy_project_gets_a_plain_words_block(folders: dict[str, str]) -> None:
    snap = us.collect(
        now=NOW,
        sessions=[
            {
                "working_dir": folders["blue-harbor"],
                "state": "running",
                "now": "studying the channel Sam saw",
            }
        ],
        deck=[{"folder": folders["blue-harbor"], "open": 1, "titles": [CHANNEL]}],
        crews=CREWS,
    )
    harbor = snap.projects[0]
    us.tell_story(
        harbor, _card(done=["wrote the Short notes"], next="build the next Short from the notes")
    )
    assert us.project_blocks(snap) == (
        "🟢 Blue harbor (Vega)\n"
        "Doing now: studying the channel Sam saw\n"
        "Last done: wrote the Short notes\n"
        f"Needs you: {CHANNEL} (1 card)\n"
        "Next: build the next Short from the notes",
    )


def test_cards_only_project_is_yellow_and_counts_the_rest(folders: dict[str, str]) -> None:
    snap = us.collect(
        now=NOW,
        deck=[
            {
                "folder": folders["sunny-rentals"],
                "open": 17,
                "titles": ["Should we do a practice run of Monday's meeting?", "older"],
            }
        ],
        crews=CREWS,
    )
    assert us.project_blocks(snap) == (
        "🟡 Sunny rentals (Pavo)\n"
        "Needs you: Should we do a practice run of Monday's meeting? (+16 more cards)",
    )


def test_quiet_projects_and_the_bot_itself_are_left_out(folders: dict[str, str]) -> None:
    snap = us.collect(
        now=NOW,
        deck=[
            {"folder": folders["acme-email-system"], "open": 0, "titles": []},
            {"folder": folders["discord-ai-crew"], "open": 3, "titles": ["Voice name?"]},
        ],
        crews=CREWS,
    )
    # The Discord Bot's own story is the Ultraplan goal card, not a block.
    assert us.project_blocks(snap, skip=[folders["discord-ai-crew"]]) == ()
    assert us.project_choices(snap, skip=[folders["discord-ai-crew"]]) == ()


def test_finished_chat_says_what_it_did(folders: dict[str, str]) -> None:
    snap = us.collect(
        now=NOW,
        finished=[
            {"folder": folders["blue-harbor"], "at": NOW - 60, "words": "Found the channel."}
        ],
        crews=CREWS,
    )
    assert us.project_blocks(snap) == (
        "✅ Blue harbor (Vega)\nLast done: Found the channel.\nNeeds you: nothing",
    )


def test_running_then_waiting_then_done(folders: dict[str, str]) -> None:
    snap = us.collect(
        now=NOW,
        sessions=[{"working_dir": folders["acme-email-system"], "state": "running"}],
        deck=[{"folder": folders["sunny-rentals"], "open": 2, "titles": ["A?", "B?"]}],
        finished=[{"folder": folders["blue-harbor"], "at": NOW - 60, "words": "Found it."}],
        crews=CREWS,
    )
    heads = [b.splitlines()[0] for b in us.project_blocks(snap)]
    assert heads == ["🟢 Acme email system", "🟡 Sunny rentals (Pavo)", "✅ Blue harbor (Vega)"]


def test_many_projects_shrink_to_one_line_each() -> None:
    projects = [
        us.ProjectStatus(
            name=f"Project {i}",
            key=f"/p/{i}",
            crew="Vega",
            needs=["1 card on the Deck"],
            cards=1,
            titles=["x" * 300],
            last="y" * 300,
            next="z" * 300,
        )
        for i in range(12)
    ]
    blocks = us.project_blocks(us.Snapshot(projects=projects), max_chars=1500)
    assert len(blocks) == 12  # nobody dropped here; Jog's own fit says "+N more"
    assert sum(len(b) + 2 for b in blocks) <= 1500
    assert all("\n" not in b and b.startswith("🟡 Project") for b in blocks)


def test_choices_come_from_projects_with_open_cards(folders: dict[str, str]) -> None:
    snap = us.collect(
        now=NOW,
        deck=[
            {"folder": folders["blue-harbor"], "open": 1, "titles": [CHANNEL]},
            {"folder": folders["sunny-rentals"], "open": 17, "titles": ["Practice run?"]},
        ],
        crews=CREWS,
    )
    assert us.project_choices(snap) == (
        "Sunny rentals (Pavo): Practice run? (17 cards)",
        f"Blue harbor (Vega): {CHANNEL} (1 card)",
    )


def test_board_and_answer_show_the_crew_next_to_the_name(folders: dict[str, str]) -> None:
    snap = us.collect(
        now=NOW, deck=[{"folder": folders["blue-harbor"], "open": 2, "titles": []}], crews=CREWS
    )
    assert "**Blue harbor (Vega):** 2 cards on the Deck" in us.board_text(snap, now=NOW)
    assert us.answer_text(snap) == "🔴 **Blue harbor (Vega):** 2 cards on the Deck"


def test_deck_tabs_lists_open_titles_newest_first(tmp_path: Path) -> None:
    session = tmp_path / "sessions" / "k" / "s1"
    session.mkdir(parents=True)
    questions = [
        {"id": "q1", "status": "open", "title": "Old question?"},
        {"id": "q2", "status": "answered", "title": "Answered?"},
        {"id": "q3", "status": "reopened", "title": "New question?"},
    ]
    (session / "state.json").write_text(json.dumps({"project": "/x/k", "questions": questions}))
    assert us.deck_tabs(tmp_path) == [
        {"folder": "/x/k", "open": 2, "titles": ["New question?", "Old question?"]}
    ]
