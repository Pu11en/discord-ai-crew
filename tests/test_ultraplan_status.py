from __future__ import annotations

import json
from pathlib import Path

import pytest

from claude_discord import ultraplan_status as us

NOW = 1_800_000_000.0


@pytest.fixture
def folders(tmp_path: Path) -> dict[str, str]:
    out = {}
    for name in ("acme-email-system", "Acme-gaming", "blue-harbor", "discord-ai-crew"):
        (tmp_path / name).mkdir()
        out[name] = str(tmp_path / name)
    return out


@pytest.mark.parametrize(
    "text",
    [
        "what's running?",
        "What’s running",
        "whats running right now?",
        "status",
        "what is going on?",
        "Atlas, what's running?",
        "what are you all working on",
    ],
)
def test_status_question_matches_fixed_words(text: str) -> None:
    assert us.is_status_question(text)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "what's running in the email project? also fix the logo",
        "status of the quote email",
        "go",
    ],
)
def test_other_words_are_not_status(text: str) -> None:
    assert not us.is_status_question(text)


def test_collect_groups_live_facts(folders: dict[str, str]) -> None:
    snap = us.collect(
        now=NOW,
        workers={
            "Acme email": {"folder": folders["acme-email-system"], "state": "needs your yes"},
            "Acme gaming": {"folder": folders["Acme-gaming"], "state": "working"},
            "Blue Harbor": {"folder": folders["blue-harbor"], "state": "idle"},
        },
        yeses=[
            {
                "folder": folders["acme-email-system"],
                "project": "Acme email",
                "title": "Send this email?",
            }
        ],
        reports=[
            {
                "folder": folders["blue-harbor"],
                "project": "Blue Harbor",
                "short": "Logo done.\nmore",
                "at": NOW - 60,
            },
            {
                "folder": folders["blue-harbor"],
                "project": "Blue Harbor",
                "short": "old",
                "at": NOW - 99999,
            },
        ],
        sessions=[{"working_dir": folders["discord-ai-crew"], "state": "running"}],
        builds=[
            {
                "title": "One chat",
                "project_dir": folders["discord-ai-crew"],
                "state": "running",
                "parts": [{"state": "merged"}, {"state": "building"}, {"state": "stopped"}],
            }
        ],
        deck=[
            {"folder": folders["acme-email-system"], "open": 3},
            {"folder": folders["blue-harbor"], "open": 0},
        ],
    )
    by_name = {p.name: p for p in snap.projects}
    assert set(by_name) == {"Acme email", "Acme gaming", "Blue Harbor", "Discord ai crew"}
    email = by_name["Acme email"]
    assert email.needs == ["waits for your yes: Send this email?", "3 cards on the Deck"]
    assert by_name["Acme gaming"].working == ["worker on it"]
    assert by_name["Blue Harbor"].done == ["done: Logo done."]
    bot = by_name["Discord ai crew"]
    assert bot.working == ["1 chat working", "building One chat (1/3 parts done)"]
    assert bot.needs == ["1 build part stopped"]
    assert snap.cards == 3 and snap.yeses == 1
    # Needs you first, then working, then done.
    assert [p.group for p in snap.projects] == ["needs", "needs", "working", "done"]


def test_idle_projects_without_anything_are_left_out(folders: dict[str, str]) -> None:
    snap = us.collect(
        now=NOW,
        workers={"Blue Harbor": {"folder": folders["blue-harbor"], "state": "idle"}},
        deck=[{"folder": folders["blue-harbor"], "open": 0}],
    )
    assert snap.projects == []
    assert us.answer_text(snap) == "Nothing running right now, and nothing waits on you."
    assert us.jog_lines(snap) == ()
    assert us.jog_waiting(snap) == ""


def test_answer_is_one_line_per_project(folders: dict[str, str]) -> None:
    snap = us.collect(
        now=NOW,
        workers={
            "Acme gaming": {"folder": folders["Acme-gaming"], "state": "working"},
            "Blue Harbor": {"folder": folders["blue-harbor"], "state": "waiting in line"},
        },
        deck=[{"folder": folders["Acme-gaming"], "open": 2}],
    )
    lines = us.answer_text(snap).splitlines()
    assert lines == [
        "🔴 **Acme gaming:** 2 cards on the Deck · worker on it",
        "🟢 **Blue Harbor:** waiting for a free worker",
    ]


def test_board_groups_needs_working_done(folders: dict[str, str]) -> None:
    snap = us.collect(
        now=NOW,
        workers={"Acme gaming": {"folder": folders["Acme-gaming"], "state": "working"}},
        deck=[{"folder": folders["Acme-gaming"], "open": 2}],
    )
    text = us.board_text(snap, now=NOW)
    assert text.startswith("📋 **What every project is doing** (updated ")
    body = text.split("\n", 1)[1]
    assert body == (
        "\n🔴 **Needs you**\n• **Acme gaming:** 2 cards on the Deck"
        "\n\n🟢 **Working**\n• **Acme gaming:** worker on it"
        "\n\n✅ **Done**\n• nothing"
    )
    assert us.board_body(text) == us.board_body(us.board_text(snap, now=NOW + 3600))


def test_jog_lists_every_busy_project_in_one_line(folders: dict[str, str]) -> None:
    snap = us.collect(
        now=NOW,
        workers={
            "Acme gaming": {"folder": folders["Acme-gaming"], "state": "working"},
            "Acme email": {"folder": folders["acme-email-system"], "state": "needs your yes"},
        },
        yeses=[{"folder": folders["acme-email-system"], "title": "Send?"}],
        sessions=[
            {"working_dir": folders["discord-ai-crew"], "state": "running"},
            {"working_dir": folders["discord-ai-crew"], "state": "queued"},
        ],
        deck=[{"folder": folders["blue-harbor"], "open": 4}],
    )
    assert us.jog_lines(snap) == (
        "Acme gaming: worker on it",
        "Discord ai crew: 1 chat working · 1 chat waiting to start",
    )
    assert us.jog_waiting(snap) == "1 yes, and 4 cards across all tabs"


def test_finished_build_and_old_results(folders: dict[str, str]) -> None:
    snap = us.collect(
        now=NOW,
        builds=[
            {
                "title": "New",
                "project_dir": folders["blue-harbor"],
                "state": "finished",
                "finished_at": "2027-01-15T07:00:00+00:00",
            },
            {"title": "Paused one", "project_dir": folders["Acme-gaming"], "state": "paused"},
        ],
    )
    names = {p.name: p for p in snap.projects}
    assert names["Acme gaming"].needs == ["build paused: Paused one"]
    assert names["Blue harbor"].done == ["build finished: New"]


def test_deck_tabs_reads_every_tab(tmp_path: Path) -> None:
    home = tmp_path / "deck"

    def tab(key: str, project: str, statuses: list[str], finished: bool = False) -> None:
        session = home / "sessions" / key / f"s{len(statuses)}{finished}"
        session.mkdir(parents=True)
        state = {
            "project": project,
            "finished": finished,
            "questions": [{"id": f"q{i}", "status": s} for i, s in enumerate(statuses)],
        }
        (session / "state.json").write_text(json.dumps(state))

    tab("a", "/x/a", ["open", "answered", "reopened"])
    # A finished session's open card stays on the Deck tab, so it still counts.
    tab("a", "/x/a", ["open"], finished=True)
    tab("b", "/x/b", ["answered"])
    (home / "sessions" / "broken" / "s").mkdir(parents=True)
    (home / "sessions" / "broken" / "s" / "state.json").write_text("{nope")
    assert us.deck_tabs(home) == [
        {"folder": "/x/a", "open": 3, "titles": []},
        {"folder": "/x/b", "open": 0, "titles": []},
    ]
    assert us.deck_tabs(None) == []
    assert us.deck_tabs(tmp_path / "missing") == []


def test_deck_tabs_leave_got_it_info_cards_out_of_the_count(tmp_path: Path) -> None:
    session = tmp_path / "sessions" / "a" / "s1"
    session.mkdir(parents=True)
    got_it = [{"k": "A", "text": "Got it"}]
    state = {
        "project": "/x/a",
        "questions": [
            {"id": "q1", "status": "open", "title": "FYI", "options": got_it},
            {"id": "q2", "status": "open", "title": "Pick one", "options": [{"k": "A"}]},
        ],
    }
    (session / "state.json").write_text(json.dumps(state))
    assert us.deck_tabs(tmp_path) == [{"folder": "/x/a", "open": 1, "titles": ["Pick one"]}]


async def test_snapshot_reads_the_registered_source(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    async def source() -> us.Snapshot:
        calls.append(1)
        return us.Snapshot(projects=[])

    us.register(source)
    try:
        monkeypatch.delenv(us.ENV, raising=False)
        assert await us.snapshot() is None
        monkeypatch.setenv(us.ENV, "on")
        assert await us.snapshot() == us.Snapshot(projects=[])
        assert await us.snapshot() == us.Snapshot(projects=[])
        assert len(calls) == 2  # read fresh every time, never cached
    finally:
        us.register(None)


def _many(n: int) -> us.Snapshot:
    fact = "x" * 118
    return us.Snapshot(
        projects=[
            us.ProjectStatus(name=f"Project {i}", key=f"/p/{i}", needs=[f"{fact}a", f"{fact}b"])
            for i in range(n)
        ]
        + [us.ProjectStatus(name="Shipped", key="/p/s", done=["done: video"])]
    )


def test_long_answer_keeps_every_project_across_messages() -> None:
    messages = us.answer_messages(_many(10))
    assert len(messages) > 1
    assert all(len(m) <= us.MAX_MESSAGE for m in messages)
    lines = "\n".join(messages).splitlines()
    assert len(lines) == 11
    assert all(line.endswith("b") or "Shipped" in line for line in lines)  # nothing cut off


def test_long_board_keeps_every_heading_and_project() -> None:
    text = us.board_text(_many(10), now=NOW)
    assert len(text) <= us.MAX_MESSAGE
    for heading in ("🔴 **Needs you**", "🟢 **Working**", "✅ **Done**"):
        assert heading in text
    for i in range(10):
        assert f"**Project {i}" in text
    assert "**Shipped" in text


def test_huge_board_says_how_many_are_left_out() -> None:
    text = us.board_text(_many(200), now=NOW)
    assert len(text) <= us.MAX_MESSAGE
    assert "✅ **Done**\n• **Shipped**" in text
    assert 'more (ask "what\'s running?")' in text


# -- Casey (5 Dec): every project's state in Ultraplan's Jog ----------------------


def test_running_chat_shows_crew_and_its_now_line(folders: dict[str, str]) -> None:
    """'🟢 Blue Harbor (Vega): researching the other channel' — the chat's own words."""
    snap = us.collect(
        now=NOW,
        sessions=[
            {
                "working_dir": folders["blue-harbor"],
                "state": "running",
                "now": "researching the other channel",
            }
        ],
        crews={"blue-harbor": "vega"},
    )
    assert us.jog_lines(snap) == ("Blue harbor (Vega): researching the other channel",)


def test_running_chat_without_now_line_keeps_the_count(folders: dict[str, str]) -> None:
    snap = us.collect(
        now=NOW,
        sessions=[{"working_dir": folders["blue-harbor"], "state": "running"}],
        crews={"blue-harbor": "vega"},
    )
    assert us.jog_lines(snap) == ("Blue harbor (Vega): 1 chat working",)


def test_finished_piece_with_cards_is_yellow(folders: dict[str, str]) -> None:
    snap = us.collect(
        now=NOW,
        finished=[{"folder": folders["blue-harbor"], "at": NOW - 600, "words": "Found it."}],
        deck=[{"folder": folders["blue-harbor"], "open": 2}],
        crews={"blue-harbor": "vega"},
    )
    assert us.jog_lines(snap) == ("🟡 Blue harbor (Vega): done, 2 cards waiting",)


def test_finished_piece_without_cards_is_a_tick(folders: dict[str, str]) -> None:
    snap = us.collect(
        now=NOW,
        finished=[{"folder": folders["blue-harbor"], "at": NOW - 600, "words": "Found it."}],
        deck=[{"folder": folders["blue-harbor"], "open": 0}],
        crews={"blue-harbor": "vega"},
    )
    assert us.jog_lines(snap) == ("✅ Blue harbor (Vega): done",)
    assert snap.projects[0].done == ["done: Found it."]


def test_old_finished_piece_leaves_the_jog(folders: dict[str, str]) -> None:
    snap = us.collect(
        now=NOW,
        finished=[{"folder": folders["blue-harbor"], "at": NOW - us.FINISHED_SECONDS - 1}],
    )
    assert us.jog_lines(snap) == ()


def test_running_beats_finished_and_comes_first(folders: dict[str, str]) -> None:
    snap = us.collect(
        now=NOW,
        sessions=[{"working_dir": folders["blue-harbor"], "state": "running", "now": "on it"}],
        finished=[
            {"folder": folders["blue-harbor"], "at": NOW - 60},
            {"folder": folders["acme-email-system"], "at": NOW - 60},
        ],
        deck=[{"folder": folders["acme-email-system"], "open": 1}],
    )
    assert us.jog_lines(snap) == (
        "Blue harbor: on it",
        "🟡 Acme email system: done, 1 card waiting",
    )


def test_finished_pieces_are_remembered_per_folder(folders: dict[str, str]) -> None:
    us.forget_finished()
    try:
        us.note_finished(folders["blue-harbor"], chat=5, words="First.", at=NOW - 100)
        us.note_finished(folders["blue-harbor"], chat=5, words="Second.", at=NOW - 10)
        assert [(r["chat"], r["words"]) for r in us.finished_pieces()] == [(5, "Second.")]
    finally:
        us.forget_finished()


@pytest.mark.parametrize(
    ("result", "cards", "expected"),
    [
        (
            "Found the channel.\nMore detail.",
            0,
            "Blue Harbor (Vega): Found the channel. More detail.",
        ),
        ("<@123> Found it.", 2, "Blue Harbor (Vega): Found it. · 2 cards waiting"),
        (
            "\n\n**Done:** logo saved",
            1,
            "Blue Harbor (Vega): **Done:** logo saved · 1 card waiting",
        ),
    ],
)
def test_result_line(result: str, cards: int, expected: str) -> None:
    assert us.result_line("Vega", "Blue Harbor", result, cards=cards) == expected


def test_result_line_without_crew_or_words() -> None:
    assert us.result_line("", "Blue Harbor", "Found it.") == "Blue Harbor: Found it."
    assert us.result_line("Vega", "Blue Harbor", "  ") is None


# The 5 Dec UTC line: Blue Harbor's reply started "Got it:" and Ultraplan got only
# "blue-harbor (Vega): Got it:". The line must say what the chat actually did.
GOT_IT_REPLY = (
    "Got it:\n"
    "\n"
    "- I moved the Vega map work back into the Blue Harbor chat and stopped the copy "
    "Atlas started in the bot chat, so only one chat works on it now. "
    "The SYS map keeps the river look you liked.\n"
    "- Next I'll put the level two boxes on the canvas.\n"
    "\n"
    "<@123>"
)


def test_result_line_skips_a_got_it_opener() -> None:
    line = us.result_line("Vega", "blue-harbor", GOT_IT_REPLY, cards=3)
    assert line == (
        "blue-harbor (Vega): I moved the Vega map work back into the Blue Harbor chat and "
        "stopped the copy Atlas started in the bot chat, so only one chat works on it "
        "now. · 3 cards waiting"
    )


def test_summary_takes_enough_words_and_skips_openers() -> None:
    assert us.summary("Done.\nOk\nHere is what changed:\nShort one.") == "Short one."
    # One short sentence is topped up with the next one to reach ~15 words.
    text = "Fixed it. The Jog card now shows four lines on your phone and the Deck links."
    assert us.summary(text) == text
    # Two long sentences stop after the first that reaches enough words.
    long_first = "The map " + "really " * 14 + "works now."
    assert us.summary(f"{long_first} Second sentence here.") == long_first
    assert us.summary("Got it\nDone!\n<@1>") == ""


def test_summary_cuts_cleanly_near_250_characters() -> None:
    text = " ".join(["word"] * 120)
    cut = us.summary(text)
    assert len(cut) <= us.MAX_SUMMARY + 1
    assert cut.endswith("word…")
    assert "  " not in cut


# -- dots on the pinned board (jog-dots, q417 A) ------------------------------------


def test_board_dots_show_quiet_needs_you_stuck_and_working(
    folders: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CCDB_JOG_DOTS", "on")
    snap = us.collect(
        now=NOW,
        workers={
            "Acme gaming": {"folder": folders["Acme-gaming"], "state": "working"},
            "Acme email": {"folder": folders["acme-email-system"], "state": "stuck"},
        },
        deck=[{"folder": folders["discord-ai-crew"], "open": 3}],
        reports=[
            {
                "folder": folders["blue-harbor"],
                "project": "Blue Harbor",
                "short": "Logo done.",
                "at": NOW - 60,
            },
        ],
    )
    body = us.board_text(snap, now=NOW).split("\n", 1)[1]
    assert body == (
        "\n🟡 **Needs you**\n• **Discord ai crew:** 3 cards on the Deck"
        "\n\n🔴 **Stuck**\n• **Acme email:** its worker is stuck"
        "\n\n🟢 **Working**\n• **Acme gaming:** worker on it"
        "\n\n⚪ **Quiet**\n• **Blue Harbor:** done: Logo done."
    )


def test_board_without_the_flag_is_unchanged(
    folders: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CCDB_JOG_DOTS", raising=False)
    snap = us.collect(now=NOW, deck=[{"folder": folders["blue-harbor"], "open": 1}])
    assert "🔴 **Needs you**" in us.board_text(snap, now=NOW)
    assert "⚪" not in us.board_text(snap, now=NOW)


def test_board_dots_put_a_stopped_build_part_under_stuck(
    folders: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CCDB_JOG_DOTS", "on")
    build = {
        "project_dir": folders["blue-harbor"],
        "title": "Logo",
        "state": "running",
        "parts": [{"state": "stopped"}, {"state": "building"}],
    }
    body = us.board_text(us.collect(now=NOW, builds=[build]), now=NOW)
    assert "🔴 **Stuck**\n• **Blue harbor:** 1 build part stopped" in body
    assert "🟡 **Needs you**\n• nothing" in body


def test_board_dots_show_an_idle_project_under_quiet(
    folders: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CCDB_JOG_DOTS", "on")
    old = {
        "folder": folders["blue-harbor"],
        "project": "Blue Harbor",
        "short": "x",
        "at": NOW - 13 * 3600,
    }
    snap = us.collect(
        now=NOW,
        workers={
            "Blue Harbor": {"folder": folders["blue-harbor"], "running": False, "pending": False}
        },
        deck=[{"folder": folders["blue-harbor"], "open": 0}],
        reports=[old],
    )
    body = us.board_text(snap, now=NOW)
    assert "⚪ **Quiet**\n• **Blue Harbor:** nothing going on" in body
    # Flag off: the idle project still stays off the board, as before.
    monkeypatch.delenv("CCDB_JOG_DOTS")
    assert "Blue Harbor" not in us.board_text(snap, now=NOW)
    assert snap.projects == []


def test_board_dots_show_a_build_with_only_merged_parts_as_needs_you(
    folders: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CCDB_JOG_DOTS", "on")
    build = {
        "project_dir": folders["blue-harbor"],
        "title": "Logo",
        "state": "running",
        "parts": [{"state": "merged"}, {"state": "passed"}],
    }
    body = us.board_text(us.collect(now=NOW, builds=[build]), now=NOW)
    assert "🟢 **Working**\n• nothing" in body
    assert (
        "🟡 **Needs you**\n• **Blue harbor:** build Logo done, waiting to merge or go live" in body
    )


def test_board_dots_keep_a_deck_only_project_under_quiet_after_its_last_card(
    folders: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CCDB_JOG_DOTS", "on")
    one = us.board_text(
        us.collect(now=NOW, deck=[{"folder": folders["blue-harbor"], "open": 1}]), now=NOW
    )
    assert "🟡 **Needs you**\n• **Blue harbor:** 1 card on the Deck" in one
    snap = us.collect(now=NOW, deck=[{"folder": folders["blue-harbor"], "open": 0}])
    assert "⚪ **Quiet**\n• **Blue harbor:** nothing going on" in us.board_text(snap, now=NOW)
    monkeypatch.delenv("CCDB_JOG_DOTS")
    assert "Blue harbor" not in us.board_text(snap, now=NOW)
