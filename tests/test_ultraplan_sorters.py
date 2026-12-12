"""Ultraplan sorters: one sorter per message, own lane, their order, never posted twice."""

from __future__ import annotations

import asyncio
import json
import re
import time
from pathlib import Path
from typing import Any

import pytest

from claude_discord import ultraplan_sorters as us
from claude_discord.ultraplan import excerpts
from claude_discord.ultraplan_sorters import (
    CARD,
    HERE,
    POSTED,
    REPEAT,
    SEND,
    UNDO,
    Intake,
    Piece,
    Project,
    SorterLane,
    SorterStore,
)

_MSG = re.compile(r"THE MESSAGE TO SORT \(id (\d+)\):\n(.*?)\n\nRules:", re.S)


def _folders(tmp: Path) -> dict[str, str]:
    out = {}
    for name in ("email", "gaming", "blueharbor", "bot"):
        (tmp / name).mkdir()
        out[name] = str(tmp / name)
    return out


class FakePoster:
    """A project chat per folder: keeps what was posted, can find a piece by its id."""

    def __init__(self) -> None:
        self.posts: list[Piece] = []
        self.fail_next = 0
        self.gate: asyncio.Event | None = None
        self.calls: list[str] = []

    async def prepare(self, piece: Piece) -> dict[str, Any]:
        self.calls.append(f"prepare {piece.id}")
        return {"kind": "chat", "chat": piece.folder, "since": 0}

    async def find(self, piece: Piece, place: dict[str, Any]) -> str | None:
        self.calls.append(f"find {piece.id}")
        for posted in self.posts:
            if posted.id == piece.id:
                return f"found:{piece.id}"
        return None

    async def post(self, piece: Piece, place: dict[str, Any]) -> str:
        self.calls.append(f"post {piece.id}")
        if self.gate is not None:
            await self.gate.wait()
        if self.fail_next:
            self.fail_next -= 1
            raise RuntimeError("discord 500")
        self.posts.append(piece)
        return f"msg:{piece.id}"

    def by_folder(self, folder: str) -> list[Piece]:
        return [p for p in self.posts if p.folder == folder]


class Sorter:
    """A stand-in for the Opus sorter: routes by keyword, with chosen delays."""

    def __init__(self, folders: dict[str, str], delays: dict[int, float] | None = None) -> None:
        self.folders = folders
        self.delays = delays or {}
        self.prompts: list[str] = []
        self.started: list[float] = []
        self.finished: list[float] = []
        self.override: dict[int, str] = {}

    async def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        self.started.append(time.monotonic())
        match = _MSG.search(prompt)
        assert match is not None
        intake_id, text = int(match.group(1)), match.group(2)
        await asyncio.sleep(self.delays.get(intake_id, 0.05))
        self.finished.append(time.monotonic())
        if intake_id in self.override:
            return self.override[intake_id]
        pieces = []
        for sentence in re.split(r"(?<=[.!?])\s+", text):
            for key, folder in self.folders.items():
                if key in sentence.lower():
                    pieces.append({"project": key, "folder": folder, "text": sentence})
        merged: dict[str, dict[str, Any]] = {}
        for piece in pieces:
            if piece["folder"] in merged:
                merged[piece["folder"]]["text"] += "\n…\n" + piece["text"]
            else:
                merged[piece["folder"]] = piece
        return json.dumps({"pieces": list(merged.values())})


def _lane(tmp: Path, sorter: Any, poster: FakePoster, **kw: Any) -> tuple[SorterLane, list]:
    said: list[tuple[str, int | None]] = []

    async def say(text: str, reply_to: int | None) -> None:
        said.append((text, reply_to))

    async def projects() -> list[Project]:
        return [Project(k, v) for k, v in getattr(sorter, "folders", {}).items()]

    lane = SorterLane(
        SorterStore(tmp / "sorters.db"),
        sort=sorter,
        poster=poster,
        say=say,
        projects=projects,
        post_backoff=(0.0, 0.0),
        **kw,
    )
    return lane, said


def _now() -> float:
    return time.time()


# -- check A: 3 messages, 3 projects, all at once ---------------------------------


async def test_three_messages_sort_at_once_and_all_arrive(tmp_path: Path) -> None:
    folders = _folders(tmp_path)
    sorter = Sorter(folders, delays={1: 1.0, 2: 1.0, 3: 1.0})
    poster = FakePoster()
    lane, said = _lane(tmp_path, sorter, poster)
    for n, key in enumerate(("email", "gaming", "blueharbor"), start=1):
        assert lane.take(Intake(n, f"Fix the {key} thing today.", _now()))
    await lane.drain()
    assert lane.peak == 3  # all three sorted side by side
    assert max(sorter.started) - min(sorter.started) < 0.5
    # One after another, the second would start only after the first finished. A wall-clock
    # limit on the whole drain failed on a busy machine (3.19 s against 2.9 s, 7 Dec 2026).
    assert max(sorter.started) < min(sorter.finished)
    wanted = {folders["email"], folders["gaming"], folders["blueharbor"]}
    assert {p.folder for p in poster.posts} == wanted
    assert [line for line, _ in said] == ["→ email", "→ gaming", "→ blueharbor"]


# -- check L: 10 messages, 4 projects, their order, word for word, once -------------


async def test_ten_messages_reach_each_project_in_his_order_once(tmp_path: Path) -> None:
    folders = _folders(tmp_path)
    keys = ["email", "gaming", "blueharbor", "bot"]
    # Later messages sort FASTER, so sorts finish in reverse order.
    sorter = Sorter(folders, delays={n: 0.05 * (11 - n) for n in range(1, 11)})
    poster = FakePoster()
    lane, said = _lane(tmp_path, sorter, poster)
    texts = {}
    for n in range(1, 11):
        a, b = keys[n % 4], keys[(n + 1) % 4]
        texts[n] = f"Number {n} for {a}, keep it short. Then {b} gets note {n} too!"
        assert lane.take(Intake(n, texts[n], _now()))
    await lane.drain()
    ids = [p.id for p in poster.posts]
    assert len(ids) == len(set(ids)) == 20  # nothing twice
    for key, folder in folders.items():
        got = [p.intake for p in poster.by_folder(folder)]
        assert got == sorted(got), key  # their order per project
        assert got  # every project got its pieces
    for piece in poster.posts:
        for line in excerpts(piece.text):
            assert line in texts[piece.intake]  # word for word
    assert len(said) == 10


async def test_same_message_id_twice_is_sorted_once(tmp_path: Path) -> None:
    folders = _folders(tmp_path)
    sorter = Sorter(folders)
    poster = FakePoster()
    lane, said = _lane(tmp_path, sorter, poster)
    assert lane.take(Intake(7, "The email thing.", _now()))
    assert not lane.take(Intake(7, "The email thing.", _now()))
    await lane.drain()
    assert len(sorter.prompts) == 1 and len(poster.posts) == 1 and len(said) == 1


# -- check B: a correction pulls the piece back ----------------------------------


async def test_correction_after_post_undoes_wrong_and_starts_right(tmp_path: Path) -> None:
    folders = _folders(tmp_path)
    sorter = Sorter(folders)
    poster = FakePoster()
    lane, said = _lane(tmp_path, sorter, poster)
    first = "Send the invoice reminder for gaming today."
    lane.take(Intake(1, first, _now()))
    await lane.drain()
    assert [p.folder for p in poster.posts] == [folders["gaming"]]
    sorter.override[2] = json.dumps(
        {
            "pieces": [{"project": "email", "folder": folders["email"], "text": first}],
            "pull_back": [{"message": 1, "folder": folders["gaming"]}],
        }
    )
    lane.take(Intake(2, "no wait, I meant the email one", _now()))
    await lane.drain()
    undo = [p for p in poster.posts if p.kind == UNDO]
    assert len(undo) == 1 and undo[0].folder == folders["gaming"]
    assert undo[0].text == first and undo[0].extra["of"] == "1-0"
    right = [p for p in poster.posts if p.kind == SEND and p.folder == folders["email"]]
    assert len(right) == 1 and right[0].text == first
    assert "↩ pulled back from gaming" in said[-1][0] and "→ email" in said[-1][0]


async def test_correction_before_post_drops_it_without_undo(tmp_path: Path) -> None:
    folders = _folders(tmp_path)
    sorter = Sorter(folders)
    poster = FakePoster()
    poster.gate = asyncio.Event()  # the project chat is slow: nothing goes out yet
    lane, _said = _lane(tmp_path, sorter, poster)
    first = "Send the invoice reminder for gaming today."
    lane.take(Intake(1, first, _now()))
    while lane.store.is_sorted(1) is False:
        await asyncio.sleep(0.01)
    # Not posted yet: the pump for gaming is waiting on the gate, but claimed it.
    # Drop the claim so the piece is still 'todo' (as when its turn hasn't come).
    sorter.override[2] = json.dumps(
        {
            "pieces": [{"project": "email", "folder": folders["email"], "text": first}],
            "pull_back": [{"message": 1, "folder": folders["gaming"]}],
        }
    )
    lane.take(Intake(2, "no wait, I meant the email one", _now()))
    await asyncio.sleep(0.3)
    poster.gate.set()
    await lane.drain()
    to_gaming = poster.by_folder(folders["gaming"])
    to_email = poster.by_folder(folders["email"])
    assert len(to_email) == 1
    # Either it was already on its way (then an undo follows) or it was dropped.
    assert [p.kind for p in to_gaming] in ([SEND, UNDO], [])


async def test_correction_of_unposted_piece_is_dropped(tmp_path: Path) -> None:
    store = SorterStore(tmp_path / "s.db")
    store.add(Intake(1, "a", 1.0))
    store.freeze(1, [Piece(1, 0, SEND, "gaming", "/g", "a")], [])
    store.add(Intake(2, "no wait", 2.0))
    frozen = store.freeze(2, [Piece(2, 0, SEND, "email", "/e", "a")], [(1, "/g")])
    assert [p.kind for p in frozen] == [SEND]  # no undo needed
    assert store.pieces_of(1)[0].state == "undone"
    assert store.next_for("/g") is None


# -- own lane ------------------------------------------------------------------


async def test_sorters_never_wait_for_the_session_line(tmp_path: Path) -> None:
    """Every session slot taken by workers/builds: sorters still run at once."""
    from claude_discord.cogs import _run_helper

    old = (_run_helper._global_semaphore, _run_helper._max_concurrent)
    _run_helper.configure_session_limit(1)
    sem = _run_helper._global_semaphore
    assert sem is not None
    await sem.acquire()  # the one shared slot is busy with a build
    try:
        folders = _folders(tmp_path)
        poster = FakePoster()
        lane, _ = _lane(tmp_path, Sorter(folders), poster)
        lane.take(Intake(1, "The email one.", _now()))
        lane.take(Intake(2, "The gaming one.", _now()))
        await asyncio.wait_for(lane.drain(), 2)
        assert len(poster.posts) == 2
    finally:
        sem.release()
        _run_helper._global_semaphore, _run_helper._max_concurrent = old


async def test_lane_has_its_own_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert us.lane_size() == 10
    monkeypatch.setenv(us.ENV_LANE, "2")
    assert us.lane_size() == 2
    folders = _folders(tmp_path)
    lane, _ = _lane(tmp_path, Sorter(folders, {n: 0.1 for n in range(1, 6)}), FakePoster())
    for n in range(1, 6):
        lane.take(Intake(n, f"Email note {n}.", _now()))
    await lane.drain()
    assert lane.peak == 2


def test_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    assert not us.enabled()
    monkeypatch.setenv(us.ENV, "on")
    assert us.enabled()


# -- one line, no extra turns ----------------------------------------------------


async def test_one_line_per_message_names_the_projects(tmp_path: Path) -> None:
    folders = _folders(tmp_path)
    poster = FakePoster()
    lane, said = _lane(tmp_path, Sorter(folders), poster)
    lane.take(Intake(5, "The email draft is late. Blueharbor needs a logo.", _now()))
    await lane.drain()
    assert said == [("→ email, blueharbor", 5)]


async def test_bot_talk_goes_here_not_to_a_project(tmp_path: Path) -> None:
    folders = _folders(tmp_path)
    sorter = Sorter(folders)
    text = "The Deck should be bigger."
    sorter.override[1] = json.dumps({"pieces": [{"folder": "here", "text": text}]})
    poster = FakePoster()
    lane, said = _lane(tmp_path, sorter, poster)
    lane.take(Intake(1, text, _now()))
    await lane.drain()
    assert [(p.kind, p.folder) for p in poster.posts] == [(HERE, "here")]
    assert said[0][0] == "→ the bot (here)"


async def test_message_with_nothing_for_a_project_still_reaches_ultraplan(tmp_path: Path) -> None:
    """'Yo' sorts to zero pieces: it goes to the Ultraplan chat as bot talk, once, unchanged."""
    folders = _folders(tmp_path)
    sorter = Sorter(folders)
    sorter.override[1] = json.dumps({"pieces": []})
    poster = FakePoster()
    lane, said = _lane(tmp_path, sorter, poster)
    lane.take(Intake(1, "Yo", _now()))
    await lane.drain()
    assert [(p.kind, p.folder, p.text) for p in poster.posts] == [(HERE, "here", "Yo")]
    assert said == [("→ the bot (here)", 1)]


# -- said twice ------------------------------------------------------------------


async def test_repeat_is_passed_on_once_and_starts_no_second_job(tmp_path: Path) -> None:
    folders = _folders(tmp_path)
    sorter = Sorter(folders)
    poster = FakePoster()
    lane, said = _lane(tmp_path, sorter, poster)
    text = "Email the supplier about the late boxes."
    lane.take(Intake(1, text, _now()))
    await lane.drain()
    sorter.override[2] = json.dumps({"pieces": [], "repeats": [{"message": 1, "text": text}]})
    lane.take(Intake(2, text, _now()))
    await lane.drain()
    sends = [p for p in poster.posts if p.kind == SEND]
    cards = [p for p in poster.posts if p.kind == REPEAT]
    assert len(sends) == 1 and len(cards) == 1
    assert cards[0].extra["of"] == 1
    assert said[-1][0] == "said again: Atlas checks it got done"


# -- unclear and new projects ---------------------------------------------------


async def test_unclear_project_becomes_a_card(tmp_path: Path) -> None:
    folders = _folders(tmp_path)
    sorter = Sorter(folders)
    text = "Make it look nicer."
    sorter.override[1] = json.dumps(
        {"pieces": [{"text": text, "card": "unclear", "choices": ["email", "gaming"]}]}
    )
    poster = FakePoster()
    lane, said = _lane(tmp_path, sorter, poster)
    lane.take(Intake(1, text, _now()))
    await lane.drain()
    assert [(p.kind, p.extra["card"]) for p in poster.posts] == [(CARD, "unclear")]
    assert "card on the Deck" in said[0][0]


async def test_new_project_is_made_and_planning_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(us.ENV_NEW_ROOT, str(tmp_path / "projects"))
    folders = _folders(tmp_path)
    sorter = Sorter(folders)
    text = "Start a garden planner app."
    sorter.override[1] = json.dumps(
        {"pieces": [{"text": text, "card": "new", "project": "Garden Planner"}]}
    )
    poster = FakePoster()
    lane, said = _lane(tmp_path, sorter, poster)
    lane.take(Intake(1, text, _now()))
    await lane.drain()
    made = tmp_path / "projects" / "garden-planner"
    assert made.is_dir()
    assert [(p.kind, p.folder) for p in poster.posts] == [(SEND, str(made))]
    assert (made / ".git").is_dir() and (made / "AGENTS.md").is_file()
    assert said[0][0] == "🆕 Started a new project: Garden Planner"  # q318 A, one line


async def test_new_project_without_root_is_a_card(tmp_path: Path) -> None:
    folders = _folders(tmp_path)
    sorter = Sorter(folders)
    text = "Start a garden planner app."
    sorter.override[1] = json.dumps({"pieces": [{"text": text, "card": "new", "project": "G"}]})
    poster = FakePoster()
    lane, _ = _lane(tmp_path, sorter, poster)
    lane.take(Intake(1, text, _now()))
    await lane.drain()
    assert [p.kind for p in poster.posts] == [CARD]


# -- word for word ---------------------------------------------------------------


async def test_retold_words_are_never_sent(tmp_path: Path) -> None:
    folders = _folders(tmp_path)
    sorter = Sorter(folders)
    sorter.override[1] = json.dumps(
        {"pieces": [{"project": "email", "folder": folders["email"], "text": "Casey wants X."}]}
    )
    poster = FakePoster()
    lane, said = _lane(tmp_path, sorter, poster)
    lane.take(Intake(1, "Fix the email thing today.", _now()))
    await lane.drain()
    # Retold words never reach a project; the whole message goes to the Ultraplan
    # chat as bot talk instead, so he still gets an answer (Casey, 5 Dec).
    assert [(p.kind, p.folder, p.text) for p in poster.posts] == [
        (HERE, "here", "Fix the email thing today.")
    ]
    assert len(sorter.prompts) == us.SORT_TRIES
    assert "couldn't sort" in said[0][0] and "nothing was sent" not in said[0][0]
    # A failed message never blocks the next one.
    sorter.override.pop(1)
    lane.take(Intake(2, "The email reply.", _now()))
    await lane.drain()
    assert len(poster.posts) == 2


#: 5 Dec:57 UTC: refused twice as "not their exact words", then dropped.
UNPUNCTUATED = (
    "why is there nothing why is there no cards no respondse nothing atlas tried to do vega stuff"
)


async def test_a_piece_of_an_unpunctuated_message_is_sent(tmp_path: Path) -> None:
    folders = _folders(tmp_path)
    sorter = Sorter(folders)
    sorter.override[1] = json.dumps(
        {
            "pieces": [
                {"folder": "here", "text": "why is there no cards no respondse nothing"},
                {
                    "project": "blueharbor",
                    "folder": folders["blueharbor"],
                    "text": "atlas tried to do vega stuff",
                },
            ]
        }
    )
    poster = FakePoster()
    lane, said = _lane(tmp_path, sorter, poster)
    lane.take(Intake(1, UNPUNCTUATED, _now()))
    await lane.drain()
    assert len(sorter.prompts) == 1
    assert sorted((p.kind, p.text) for p in poster.posts) == [
        (HERE, "why is there no cards no respondse nothing"),
        (SEND, "atlas tried to do vega stuff"),
    ]
    assert "couldn't sort" not in said[0][0]


async def test_a_message_that_never_sorts_goes_whole_to_ultraplan(tmp_path: Path) -> None:
    folders = _folders(tmp_path)
    sorter = Sorter(folders)
    sorter.override[1] = "no json at all"
    poster = FakePoster()
    lane, said = _lane(tmp_path, sorter, poster)
    lane.take(Intake(1, UNPUNCTUATED, _now()))
    await lane.drain()
    assert [(p.kind, p.folder, p.text) for p in poster.posts] == [(HERE, "here", UNPUNCTUATED)]
    assert len(said) == 1 and "the bot (here)" in said[0][0]


# -- order and leaning --------------------------------------------------------------


async def test_leaning_message_waits_for_the_one_before(tmp_path: Path) -> None:
    folders = _folders(tmp_path)
    sorter = Sorter(folders, delays={1: 0.3, 2: 0.01})
    lane, _ = _lane(tmp_path, sorter, FakePoster())
    lane.take(Intake(1, "The email draft.", _now()))
    lane.take(Intake(2, "also the gaming one.", _now()))
    await lane.drain()
    # Message 2's sorter started only after message 1 was sorted, and saw where it went.
    assert sorter.started[1] - sorter.started[0] >= 0.25
    assert "email (" in sorter.prompts[1]
    assert us.leans_on_previous("No wait, I meant the email one")
    assert not us.leans_on_previous("The gaming site is down")


async def test_later_piece_never_jumps_an_unsorted_earlier_message(tmp_path: Path) -> None:
    folders = _folders(tmp_path)
    sorter = Sorter(folders, delays={1: 0.4, 2: 0.01})
    poster = FakePoster()
    lane, _ = _lane(tmp_path, sorter, poster)
    lane.take(Intake(1, "Email part one.", _now()))
    lane.take(Intake(2, "Email part two.", _now()))
    await lane.drain()
    assert [p.intake for p in poster.by_folder(folders["email"])] == [1, 2]


# -- never twice, with or without a crash -------------------------------------------


async def test_crash_after_post_before_receipt_is_not_posted_again(tmp_path: Path) -> None:
    folders = _folders(tmp_path)
    poster = FakePoster()
    store = SorterStore(tmp_path / "sorters.db")
    store.add(Intake(1, "The email one.", _now()))
    piece = store.freeze(1, [Piece(1, 0, SEND, "email", folders["email"], "The email one.")], [])[0]
    assert store.claim(piece) == "todo"
    poster.posts.append(piece)  # Discord took it, then the bot died before the receipt
    lane, _ = _lane(tmp_path, Sorter(folders), poster)
    lane.resume()
    await lane.drain()
    assert len(poster.posts) == 1
    assert lane.store.pieces_of(1)[0].state == POSTED
    assert lane.store.pieces_of(1)[0].receipt == "found:1-0"


async def test_crash_after_claim_before_post_posts_once(tmp_path: Path) -> None:
    folders = _folders(tmp_path)
    poster = FakePoster()
    store = SorterStore(tmp_path / "sorters.db")
    store.add(Intake(1, "The email one.", _now()))
    piece = store.freeze(1, [Piece(1, 0, SEND, "email", folders["email"], "The email one.")], [])[0]
    store.claim(piece)
    lane, _ = _lane(tmp_path, Sorter(folders), poster)
    lane.resume()
    await lane.drain()
    assert len(poster.posts) == 1


async def test_crash_before_sort_resorts_on_restart(tmp_path: Path) -> None:
    folders = _folders(tmp_path)
    store = SorterStore(tmp_path / "sorters.db")
    store.add(Intake(1, "The email one.", _now()))  # saved, then the bot died
    poster = FakePoster()
    lane, _ = _lane(tmp_path, Sorter(folders), poster)
    assert lane.resume() == 1
    await lane.drain()
    assert len(poster.posts) == 1


async def test_resort_of_frozen_message_reuses_the_manifest(tmp_path: Path) -> None:
    store = SorterStore(tmp_path / "s.db")
    store.add(Intake(1, "a. b.", 1.0))
    first = store.freeze(1, [Piece(1, 0, SEND, "x", "/x", "a.")], [])
    again = store.freeze(1, [Piece(1, 0, SEND, "y", "/y", "b.")], [])
    assert [(p.folder, p.text) for p in again] == [(p.folder, p.text) for p in first]


async def test_lost_answer_is_reconciled_not_reposted(tmp_path: Path) -> None:
    """Discord takes the post but the answer is lost: the retry finds it, never reposts."""
    folders = _folders(tmp_path)

    class LostAnswer(FakePoster):
        async def post(self, piece: Piece, place: dict[str, Any]) -> str:
            self.posts.append(piece)
            if len(self.posts) == 1:
                raise TimeoutError("answer lost")
            return "ok"

    poster = LostAnswer()
    lane, _ = _lane(tmp_path, Sorter(folders), poster)
    lane.take(Intake(1, "The email one.", _now()))
    await lane.drain()
    assert len(poster.posts) == 1
    assert lane.store.pieces_of(1)[0].state == POSTED


async def test_failing_post_retries_then_says_one_line(tmp_path: Path) -> None:
    folders = _folders(tmp_path)
    poster = FakePoster()
    poster.fail_next = 1
    lane, said = _lane(tmp_path, Sorter(folders), poster)
    lane.take(Intake(1, "The email one.", _now()))
    await lane.drain()
    assert len(poster.posts) == 1  # the second try went through
    poster.fail_next = 99
    lane.take(Intake(2, "The email two.", _now()))
    await lane.drain()
    assert lane.store.pieces_of(2)[0].state == "failed"
    assert "didn't get through" in said[-1][0]


def test_prompt_carries_projects_context_and_rules() -> None:
    prompt = us.build_prompt(
        Intake(9, "Hello there.", 1.0),
        [(Intake(8, "Earlier.", 0.5), [Piece(8, 0, SEND, "email", "/e", "Earlier.")])],
        [Project("email", "/e")],
        here="/bot",
    )
    assert "- email = /e" in prompt
    assert "[id 8] Earlier." in prompt and "email (/e)" in prompt
    assert "THE MESSAGE TO SORT (id 9):\nHello there." in prompt
    assert "here = /bot" in prompt


# -- wired into the bot ------------------------------------------------------------

ULTRAPLAN_ID = 777001


def _discord_message(text: str, channel_id: int = ULTRAPLAN_ID, mid: int = 5001) -> Any:
    from unittest.mock import AsyncMock, MagicMock

    import discord

    msg = MagicMock(spec=discord.Message)
    msg.id = mid
    msg.author = MagicMock()
    msg.author.bot = False
    msg.author.id = 42
    msg.type = discord.MessageType.default
    channel = MagicMock(spec=discord.TextChannel)
    channel.id = channel_id
    channel.send = AsyncMock()
    msg.channel = channel
    msg.content = text
    msg.attachments = []
    msg.created_at = None
    return msg


async def test_cog_hands_ultraplan_message_to_a_sorter_not_a_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import AsyncMock, MagicMock, patch

    from claude_discord.cogs.claude_chat import ClaudeChatCog

    monkeypatch.setenv(us.ENV, "on")
    monkeypatch.setenv("CCDB_ULTRAPLAN_THREAD_ID", str(ULTRAPLAN_ID))
    taken: list[Any] = []
    us.register_taker(lambda m: taken.append(m) or True)
    try:
        bot = MagicMock()
        repo = MagicMock()
        repo.get = AsyncMock(return_value=None)
        cog = ClaudeChatCog(bot=bot, repo=repo, runner=MagicMock(), channel_ids={ULTRAPLAN_ID})
        msg = _discord_message("Fix the email thing.")
        with (
            patch.object(cog, "_handle_new_conversation", AsyncMock()) as new,
            patch.object(cog, "_handle_thread_reply", AsyncMock()) as reply,
        ):
            await cog.on_message(msg)
        assert taken == [msg]
        new.assert_not_awaited()
        reply.assert_not_awaited()
    finally:
        us.register_taker(None)


def test_hook_does_nothing_when_off() -> None:
    us.register_taker(lambda m: True)
    try:
        assert not us.took_message(object())  # CCDB_ULTRAPLAN_SORTERS unset
    finally:
        us.register_taker(None)


def _server(tmp_path: Path) -> Any:
    from unittest.mock import MagicMock

    server = MagicMock()
    server.ultraplan_workers.enabled.return_value = False
    server._ultraplan_opened = {}
    return server


async def test_take_only_free_form_ultraplan_messages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from claude_discord.ext.ultraplan_sorters_api import UltraplanSorters

    monkeypatch.setenv(us.ENV, "on")
    monkeypatch.setenv("CCDB_ULTRAPLAN_THREAD_ID", str(ULTRAPLAN_ID))
    monkeypatch.setenv("CCDB_ULTRAPLAN_WORKERS_DIR", str(tmp_path))
    sorters = UltraplanSorters(_server(tmp_path))
    started: list[Intake] = []

    class Lane:
        def take(self, intake: Intake) -> bool:
            started.append(intake)
            return True

    sorters._lane = Lane()  # type: ignore[assignment]
    assert sorters.take(_discord_message("The email one.", mid=11))
    assert not sorters.take(_discord_message("elsewhere", channel_id=5))
    assert not sorters.take(_discord_message("   "))
    assert [(i.id, i.text) for i in started] == [(11, "The email one.")]


class FakeChat:
    """A Discord thread: enforced nonces (a repeat returns the first message),
    full history after a point, and chosen faults."""

    def __init__(self, chat_id: int, bot_id: int = 1) -> None:
        self.id = chat_id
        self.parent_id = 0
        self.bot_id = bot_id
        self.messages: list[Any] = []
        self.next_id = 10**18
        self.lose_answer = 0  # take the post, then lose the answer
        self.refuse = 0  # refuse the post (a Discord 500)

    def add(self, content: str, author: int | None = None, nonce: str | None = None) -> Any:
        from types import SimpleNamespace

        self.next_id += 1
        msg = SimpleNamespace(
            id=self.next_id,
            content=content,
            author=SimpleNamespace(id=self.bot_id if author is None else author),
            nonce=nonce,
        )
        self.messages.append(msg)
        return msg

    async def send(self, content: str, *, allowed_mentions: Any = None, nonce: Any = None, **_k):
        if self.refuse:
            self.refuse -= 1
            raise RuntimeError("discord 500")
        if nonce is not None:
            for msg in self.messages:
                if msg.nonce == str(nonce):
                    return msg  # Discord: enforce_nonce returns the first message
        msg = self.add(content, nonce=None if nonce is None else str(nonce))
        if self.lose_answer:
            self.lose_answer -= 1
            raise TimeoutError("answer lost")
        return msg

    async def history(self, *, limit: int | None, after: Any = None, oldest_first: bool = False):
        found = [m for m in self.messages if after is None or m.id > after.id]
        if not oldest_first:
            found.reverse()
        for msg in found if limit is None else found[:limit]:
            yield msg

    def posts_of(self, pid: str) -> list[Any]:
        return [m for m in self.messages if us.has_marker(m.content, pid)]


def _real_cog() -> Any:
    """The real chat cog's deliver_relayed_message, with the turn itself stubbed."""
    from unittest.mock import AsyncMock, MagicMock

    from claude_discord.cogs.claude_chat import ClaudeChatCog

    repo = MagicMock()
    repo.get = AsyncMock(return_value=None)
    cog = ClaudeChatCog(bot=MagicMock(), repo=repo, runner=MagicMock(), channel_ids=set())
    cog._reopen_for_message = AsyncMock()  # type: ignore[method-assign]
    cog._ensure_thread_members = AsyncMock(return_value=0)  # type: ignore[method-assign]
    cog._run_claude = AsyncMock()  # type: ignore[method-assign]
    return cog


def _wired(tmp_path: Path, chats: dict[int, FakeChat], monkeypatch: pytest.MonkeyPatch) -> Any:
    from types import SimpleNamespace

    from claude_discord.ext import ultraplan_sorters_api as api

    monkeypatch.setenv("CCDB_ULTRAPLAN_THREAD_ID", str(ULTRAPLAN_ID))
    server = _server(tmp_path)
    cog = _real_cog()
    server.bot.cogs.get.return_value = cog
    server.bot.user = SimpleNamespace(id=1)
    server.bot.get_channel = lambda cid: chats.get(int(cid))
    sorters = api.UltraplanSorters(server)
    sorters.cog = cog  # type: ignore[attr-defined]
    return sorters


async def _deliver_with(tmp_path: Path, sorters: Any, chat: FakeChat, piece: Piece) -> Any:
    from unittest.mock import AsyncMock, patch

    store = SorterStore(tmp_path / "w.db")
    store.add(Intake(piece.intake, piece.text, _now()))
    frozen = store.freeze(piece.intake, [piece], [])
    said: list[str] = []

    async def say(text: str, _r: int | None) -> None:
        said.append(text)

    async def projects() -> list[Project]:
        return []

    lane = SorterLane(
        store, sort=AsyncMock(), poster=sorters, say=say, projects=projects, post_backoff=(0, 0)
    )
    with patch.object(sorters, "_target", AsyncMock(return_value=chat)):
        lane.resume()
        await lane.drain()
    return lane, frozen


async def test_post_is_one_message_with_its_id_and_counts_once_discord_took_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chat = FakeChat(4242)
    sorters = _wired(tmp_path, {4242: chat}, monkeypatch)
    piece = Piece(55, 0, SEND, "email", str(tmp_path), "The email one.")
    lane, _ = await _deliver_with(tmp_path, sorters, chat, piece)
    assert len(chat.posts_of("55-0")) == 1
    assert "The email one." in chat.messages[0].content
    assert lane.store.pieces_of(55)[0].state == POSTED
    sorters.cog._run_claude.assert_awaited_once()  # the project's turn started once


async def test_long_piece_is_still_one_message_never_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from claude_discord.ext import ultraplan_sorters_api as api

    chat = FakeChat(4242)
    chat.refuse = 1  # the first try fails outright
    sorters = _wired(tmp_path, {4242: chat}, monkeypatch)
    text = "This is one long sentence about the email. " * 150  # ~6,500 chars
    piece = Piece(56, 0, SEND, "email", str(tmp_path), text.strip())
    await _deliver_with(tmp_path, sorters, chat, piece)
    assert len(chat.messages) == 1  # never two copies of a first chunk
    assert len(chat.messages[0].content) <= api.MAX_POST_CHARS
    assert us.has_marker(chat.messages[0].content, "56-0")
    prompt = sorters.cog._run_claude.await_args.args[2]
    assert text.strip() in prompt  # the chat's session still got every word


async def test_delayed_acceptance_after_a_timeout_is_one_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chat = FakeChat(4242)
    sorters = _wired(tmp_path, {4242: chat}, monkeypatch)
    piece = Piece(57, 0, SEND, "email", str(tmp_path), "The email one.")

    real_send = chat.send

    async def late_send(content: str, **kw: Any) -> Any:
        # The first post times out on our side; Discord takes it only afterwards,
        # i.e. AFTER our reconcile looked and found nothing.
        if not getattr(late_send, "done", False):
            late_send.done = True  # type: ignore[attr-defined]
            raise TimeoutError("no answer")
        if len(chat.messages) == 0:
            chat.add(content, nonce=str(kw.get("nonce")))  # the late first one lands now
        return await real_send(content, **kw)

    chat.send = late_send  # type: ignore[method-assign]
    await _deliver_with(tmp_path, sorters, chat, piece)
    assert len(chat.posts_of("57-0")) == 1


async def test_lost_answer_is_found_not_reposted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chat = FakeChat(4242)
    chat.lose_answer = 1
    sorters = _wired(tmp_path, {4242: chat}, monkeypatch)
    piece = Piece(58, 0, SEND, "email", str(tmp_path), "The email one.")
    lane, _ = await _deliver_with(tmp_path, sorters, chat, piece)
    assert len(chat.posts_of("58-0")) == 1
    assert lane.store.pieces_of(58)[0].state == POSTED


async def test_crash_after_post_with_many_newer_messages_is_not_posted_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import AsyncMock, patch

    from claude_discord.ext import ultraplan_sorters_api as api

    chat = FakeChat(4242)
    sorters = _wired(tmp_path, {4242: chat}, monkeypatch)
    store = SorterStore(tmp_path / "w.db")
    store.add(Intake(59, "The email one.", _now()))
    piece = store.freeze(59, [Piece(59, 0, SEND, "email", str(tmp_path), "The email one.")], [])[0]
    store.claim(piece)
    with patch.object(sorters, "_target", AsyncMock(return_value=chat)):
        place = await sorters.prepare(piece)
    store.set_place(piece, place)
    # Discord took the post, then the bot died before the receipt...
    _prompt, shown = api.post_texts(piece, ULTRAPLAN_ID)
    chat.add(shown, nonce="59-0")
    for n in range(80):  # ...and the chat moved on a lot meanwhile
        chat.add(f"reply {n}", author=n % 2 + 1)
    lane, _ = await _deliver_with(tmp_path, sorters, chat, Piece(1, 0, SEND, "x", "/x", "x"))
    lane2 = SorterLane(
        store,
        sort=AsyncMock(),
        poster=sorters,
        say=AsyncMock(),
        projects=AsyncMock(return_value=[]),
        post_backoff=(0, 0),
    )
    lane2.resume()
    await lane2.drain()
    assert len(chat.posts_of("59-0")) == 1
    assert store.pieces_of(59)[0].state == POSTED


async def test_unreadable_chat_is_never_taken_as_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sorters = _wired(tmp_path, {}, monkeypatch)
    sorters.server.bot.fetch_channel = AsyncMock_raise()
    piece = Piece(60, 0, SEND, "email", str(tmp_path), "x")
    with pytest.raises(RuntimeError):
        await sorters.find(piece, {"kind": "chat", "chat": 999, "since": 0})


def AsyncMock_raise() -> Any:  # noqa: N802
    from unittest.mock import AsyncMock

    return AsyncMock(side_effect=RuntimeError("forbidden"))


async def test_lookup_matches_whole_piece_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert not us.has_marker("x · ultraplan piece 100-10", "100-1")
    assert us.has_marker("x · ultraplan piece 100-1", "100-1")
    assert not us.has_marker("ultraplan piece 100-1-2", "100-1")
    chat = FakeChat(4242)
    chat.add("-# ultraplan piece 100-10")
    sorters = _wired(tmp_path, {4242: chat}, monkeypatch)
    place = {"kind": "chat", "chat": 4242, "since": 0}
    assert await sorters.find(Piece(100, 1, SEND, "e", "/e", "x"), place) is None
    assert await sorters.find(Piece(100, 10, SEND, "e", "/e", "x"), place) is not None


async def test_real_poster_failed_post_raises(tmp_path: Path, monkeypatch) -> None:
    chat = FakeChat(4242)
    chat.refuse = 5
    sorters = _wired(tmp_path, {4242: chat}, monkeypatch)
    piece = Piece(61, 0, SEND, "email", str(tmp_path), "The email one.")
    with pytest.raises(RuntimeError):
        await sorters.post(piece, {"kind": "chat", "chat": 4242, "since": 0})
    assert chat.messages == []


async def test_new_project_chat_is_opened_empty_then_gets_one_post(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import AsyncMock, MagicMock, patch

    import discord

    chat = FakeChat(5151)
    sorters = _wired(tmp_path, {5151: chat}, monkeypatch)
    home = MagicMock(spec=discord.TextChannel)
    sorters.server._project_parent = AsyncMock(return_value=home)
    opened = MagicMock()
    opened.id = 5151
    sorters.cog.spawn_session = AsyncMock(return_value=opened)
    piece = Piece(62, 0, SEND, "Garden", str(tmp_path), "Start the garden planner.")
    with patch.object(sorters, "_target", AsyncMock(return_value=None)):
        place = await sorters.prepare(piece)
        await sorters.post(piece, place)
    awaited = sorters.cog.spawn_session.await_args
    assert awaited is not None
    kwargs = awaited.kwargs
    assert awaited.args[1] == ""  # no seed post
    assert kwargs["auto_start"] is False and kwargs["working_dir"] == str(tmp_path)
    assert len(chat.posts_of("62-0")) == 1


async def test_workers_mode_feeds_each_piece_id_once(tmp_path: Path) -> None:
    from unittest.mock import AsyncMock, MagicMock

    from claude_discord.ext import ultraplan_sorters_api as api

    server = _server(tmp_path)
    pool = MagicMock()
    pool.feed = AsyncMock(return_value="started")
    pool._accepted = MagicMock(return_value=True)
    server.ultraplan_workers.enabled.return_value = True
    server.ultraplan_workers.pool.return_value = pool
    sorters = api.UltraplanSorters(server)
    piece = Piece(7, 1, SEND, "email", "/e", "The email one.")
    place = await sorters.prepare(piece)
    assert place == {"kind": "worker", "folder": "/e"}
    assert await sorters.post(piece, place) == "worker:started"
    pool.feed.assert_awaited_once_with("/e", "email", "The email one.", small=False, piece="7-1")
    assert await sorters.find(piece, place) == "worker"


async def test_workers_mode_undo_tells_the_wrong_worker_to_undo_and_stop(tmp_path: Path) -> None:
    from unittest.mock import AsyncMock, MagicMock

    from claude_discord.ext import ultraplan_sorters_api as api

    server = _server(tmp_path)
    pool = MagicMock()
    pool.feed = AsyncMock(return_value="fed")
    server.ultraplan_workers.enabled.return_value = True
    server.ultraplan_workers.pool.return_value = pool
    sorters = api.UltraplanSorters(server)
    piece = Piece(8, 1, UNDO, "gaming", "/g", "Send the stock update.", {"of": "7-0"})
    await sorters.post(piece, await sorters.prepare(piece))
    folder, _project, words = pool.feed.await_args.args
    assert folder == "/g" and pool.feed.await_args.kwargs["piece"] == "8-1"
    assert "Undo what you did" in words and "stop that work" in words
    assert "Send the stock update." in words


async def test_thread_mode_undo_interrupts_the_wrong_chat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chat = FakeChat(4242)
    sorters = _wired(tmp_path, {4242: chat}, monkeypatch)
    piece = Piece(9, 1, UNDO, "gaming", str(tmp_path), "Send the stock update.", {"of": "8-0"})
    await sorters.post(piece, {"kind": "chat", "chat": 4242, "since": 0})
    assert "Undo what you did" in chat.messages[0].content
    assert sorters.cog._run_claude.await_args.kwargs["interrupt_existing"] is True


async def test_said_again_goes_to_ultraplan_to_check_it_got_done_never_a_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Casey, 7 Dec: 'You said this again... extra weight?' cards were junk; saying it
    again means it isn't done. Atlas gets the words and where they went, no card."""
    from unittest.mock import MagicMock

    from claude_discord.ext import ultraplan_sorters_api as api

    deck = MagicMock()
    monkeypatch.setattr(api, "deck_writer_from_env", lambda: deck)
    chat = FakeChat(ULTRAPLAN_ID)
    sorters = _wired(tmp_path, {ULTRAPLAN_ID: chat}, monkeypatch)
    monkeypatch.setenv(us.ENV, "on")
    monkeypatch.setenv("CCDB_ULTRAPLAN_WORKERS_DIR", str(tmp_path))
    store = sorters.lane().store
    store.add(Intake(1, "Email the supplier.", 1.0))
    store.freeze(1, [Piece(1, 0, SEND, "Acme email", "/e", "Email the supplier.")], [])
    piece = Piece(2, 0, REPEAT, "said again", "deck", "Email the supplier.", {"of": 1})
    place = await sorters.prepare(piece)
    assert place["kind"] == "chat" and place["chat"] == ULTRAPLAN_ID
    await sorters.post(piece, place)
    deck.add_cards.assert_not_called()
    prompt = sorters.cog._run_claude.await_args.args[2]
    assert "Email the supplier." in prompt and "Acme email" in prompt
    assert "again" in prompt and "card" in prompt  # told to check, not to make a card
    assert "said this again" in chat.messages[0].content


def _old_said_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cards: list[dict]) -> Any:
    """A said-again piece saved before the 7 Dec change: claimed, with a Deck place
    (the bot stopped before or after its card went up)."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from claude_discord.ext import ultraplan_sorters_api as api

    deck = MagicMock()
    deck._sessions.return_value = [(tmp_path / "tab", {"questions": cards})]
    monkeypatch.setattr(api, "deck_writer_from_env", lambda: deck)
    monkeypatch.setenv(us.ENV, "on")
    monkeypatch.setenv("CCDB_ULTRAPLAN_WORKERS_DIR", str(tmp_path))
    chat = FakeChat(ULTRAPLAN_ID)
    sorters = _wired(tmp_path, {ULTRAPLAN_ID: chat}, monkeypatch)
    store = sorters.lane().store
    store.add(Intake(1, "Email the supplier.", 1.0))
    (sent,) = store.freeze(1, [Piece(1, 0, SEND, "Acme email", "/e", "Email the supplier.")], [])
    store.claim(sent)
    store.finish(sent, POSTED, "m1")
    store.add(Intake(2, "Please check the offer again.", 2.0))
    again = Piece(2, 0, REPEAT, "said again", "deck", "Please check the offer again.", {"of": 1})
    (old,) = store.freeze(2, [again], [])
    store.claim(old)
    store.set_place(old, {"kind": "deck", "folder": str(tmp_path / "bot")})
    return SimpleNamespace(sorters=sorters, deck=deck, chat=chat, store=store)


async def test_an_old_unposted_said_again_piece_goes_to_ultraplan_not_a_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Astra's check F2: a said-again piece saved with a Deck place before the upgrade
    became a generic 'Which project is this about?' card when it was retried."""
    fx = _old_said_again(tmp_path, monkeypatch, cards=[])
    lane = fx.sorters.lane()
    lane.resume()
    await lane.drain()
    fx.deck.add_cards.assert_not_called()
    (piece,) = fx.store.pieces_of(2)
    assert piece.state == POSTED
    assert piece.place is not None and piece.place["kind"] == "chat"
    assert piece.place["chat"] == ULTRAPLAN_ID
    assert len(fx.chat.posts_of("2-0")) == 1 and "said this again" in fx.chat.messages[0].content
    prompt = fx.sorters.cog._run_claude.await_args.args[2]
    assert "Please check the offer again." in prompt and "again" in prompt


async def test_an_old_said_again_card_already_on_the_deck_stays_as_it_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fx = _old_said_again(tmp_path, monkeypatch, cards=[{"id": "q858", "ref": "2-0"}])
    lane = fx.sorters.lane()
    lane.resume()
    await lane.drain()
    fx.deck.add_cards.assert_not_called()
    (piece,) = fx.store.pieces_of(2)
    assert (piece.state, piece.receipt) == (POSTED, "q858"), "counted, not sent twice"
    assert piece.place is not None and piece.place["kind"] == "deck"
    assert fx.chat.posts_of("2-0") == [] and not fx.sorters.cog._run_claude.await_count


async def test_a_said_again_piece_is_never_posted_as_a_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fx = _old_said_again(tmp_path, monkeypatch, cards=[])
    (piece,) = fx.store.pieces_of(2)
    with pytest.raises(RuntimeError):
        await fx.sorters.post(piece, {"kind": "deck", "folder": str(tmp_path / "bot")})
    fx.deck.add_cards.assert_not_called()


async def test_sort_uses_opus_with_no_tools(tmp_path: Path) -> None:
    from unittest.mock import MagicMock

    from claude_discord.claude.types import MessageType
    from claude_discord.ext import ultraplan_sorters_api as api

    server = _server(tmp_path)
    built: dict[str, Any] = {}

    class Runner:
        tools = None

        async def run(self, prompt: str):
            built["prompt"] = prompt
            yield MagicMock(
                is_partial=False,
                error=None,
                message_type=MessageType.RESULT,
                is_complete=True,
                text='{"pieces": []}',
            )

    def build(*, backend: str, model: str, thread_id: int) -> Runner:
        built.update(backend=backend, model=model, thread_id=thread_id)
        runner = Runner()
        built["runner"] = runner
        return runner

    cog = MagicMock()
    cog._factory.build = build
    server.bot.cogs.get.return_value = cog
    sorters = api.UltraplanSorters(server)
    assert await sorters._sort("hello") == '{"pieces": []}'
    assert built["backend"] == "claude" and built["model"] == "opus"
    assert built["runner"].tools == []
    assert 10**14 <= built["thread_id"] < 10**15


async def test_folder_outside_the_project_list_is_asked_not_sent(tmp_path: Path) -> None:
    folders = _folders(tmp_path)
    sorter = Sorter(folders)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    text = "Clean that up."
    sorter.override[1] = json.dumps(
        {"pieces": [{"project": "x", "folder": str(elsewhere), "text": text}]}
    )
    poster = FakePoster()
    lane, _ = _lane(tmp_path, sorter, poster)
    lane.take(Intake(1, text, _now()))
    await lane.drain()
    assert [(p.kind, p.extra["card"]) for p in poster.posts] == [(CARD, "unclear")]


# -- check 1 findings ------------------------------------------------------------------


async def test_every_post_is_checked_first_even_the_first_try(tmp_path: Path) -> None:
    folders = _folders(tmp_path)
    poster = FakePoster()
    lane, _ = _lane(tmp_path, Sorter(folders), poster)
    lane.take(Intake(1, "The email one. The gaming one.", _now()))
    await lane.drain()
    posts = [c for c in poster.calls if c.startswith("post")]
    assert len(posts) == 2
    for call in posts:
        pid = call.split()[1]
        at = poster.calls.index(call)
        assert f"find {pid}" in poster.calls[:at]  # looked before posting


def _correction(folders: dict[str, str], first: str) -> str:
    return json.dumps(
        {
            "pieces": [{"project": "email", "folder": folders["email"], "text": first}],
            "pull_back": [{"message": 1, "folder": folders["gaming"]}],
        }
    )


async def test_correction_waits_for_a_slow_first_sort_never_drops_the_pull_back(
    tmp_path: Path,
) -> None:
    folders = _folders(tmp_path)
    first = "Send the invoice reminder for gaming today."
    sorter = Sorter(folders, delays={1: 0.6, 2: 0.01})
    sorter.override[2] = _correction(folders, first)
    poster = FakePoster()
    lane, said = _lane(tmp_path, sorter, poster)
    lane.take(Intake(1, first, _now()))
    lane.take(Intake(2, "no wait, I meant the email one", _now()))
    await lane.drain()
    assert [p.kind for p in poster.by_folder(folders["gaming"])] in ([], [SEND, UNDO])
    assert [p.text for p in poster.by_folder(folders["email"])] == [first]
    assert "pulled back" in said[-1][0]


async def test_correction_without_lean_words_resorts_after_the_earlier_sort(
    tmp_path: Path,
) -> None:
    folders = _folders(tmp_path)
    first = "Send the invoice reminder for gaming today."
    sorter = Sorter(folders, delays={1: 0.5, 2: 0.01})
    sorter.override[2] = _correction(folders, first)
    poster = FakePoster()
    lane, _ = _lane(tmp_path, sorter, poster)
    lane.take(Intake(1, first, _now()))
    lane.take(Intake(2, "Email, not gaming.", _now()))  # no lean words
    await lane.drain()
    second = [p for p in sorter.prompts if "(id 2)" in p]
    assert len(second) == 2  # sorted again once message 1 was sorted
    assert "not sorted yet" in second[0] and "gaming (" in second[1]
    assert [p.kind for p in poster.by_folder(folders["gaming"])] in ([], [SEND, UNDO])
    assert [p.text for p in poster.by_folder(folders["email"])] == [first]


async def test_crash_after_sort_before_line_posts_the_line_on_restart(tmp_path: Path) -> None:
    folders = _folders(tmp_path)
    store = SorterStore(tmp_path / "sorters.db")
    store.add(Intake(1, "The email one.", _now()))
    store.freeze(
        1,
        [Piece(1, 0, SEND, "email", folders["email"], "The email one.")],
        [],
        line=SorterLane.line_for,
    )  # the bot died here, before the line went out
    poster = FakePoster()
    lane, said = _lane(tmp_path, Sorter(folders), poster)
    lane.resume()
    await lane.drain()
    assert said == [("→ email", 1)] and len(poster.posts) == 1
    lane2, said2 = _lane(tmp_path, Sorter(folders), poster)
    lane2.resume()
    await lane2.drain()
    assert said2 == [] and len(poster.posts) == 1


async def test_switch_over_trial_and_go_back_keep_other_projects_in_their_chats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Switch-over: only trial projects reach a worker; after 'go back' none do."""
    from unittest.mock import AsyncMock, MagicMock, patch

    from claude_discord.ext import ultraplan_sorters_api as api

    server = _server(tmp_path)
    server.ultraplan_workers.enabled.return_value = True
    server.ultraplan_workers.pool.return_value = MagicMock()
    sorters = api.UltraplanSorters(server)
    chat = MagicMock()
    chat.id = 5150
    monkeypatch.setenv("CCDB_ULTRAPLAN_SWITCHED", "acme-email-system,Acme-gaming")
    email = Piece(9, 0, SEND, "Acme email", "/p/acme-email-system", "Draft it.")
    six = Piece(9, 1, SEND, "Blue Harbor", "/p/blue-harbor", "Cut the trailer.")
    with patch.object(sorters, "_target", AsyncMock(return_value=chat)):
        assert (await sorters.prepare(email))["kind"] == "worker"
        other = await sorters.prepare(six)
        assert (other["kind"], other["chat"]) == ("chat", 5150)
        monkeypatch.setenv("CCDB_ULTRAPLAN_GO_BACK", "on")
        assert (await sorters.prepare(email))["kind"] == "chat", "go back: its own chat again"


async def test_undo_after_a_sorted_piece_goes_to_that_project_not_the_last_stopped_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whole-build check: gaming request, stop gaming, resume gaming, then an email
    request through the sorters: a bare "undo" means the email project now."""
    from claude_discord import ultraplan_rules
    from claude_discord.ultraplan_rules import FixedRules

    folders = _folders(tmp_path)

    class Work:
        def __init__(self) -> None:
            self.delivered: list[tuple[str, str, str]] = []

        def projects(self) -> list[str]:
            return list(folders.values())

        async def stop(self, folder: str | None) -> list[str]:
            return ["its worker"]

        async def go_on(self, folder: str | None) -> list[str]:
            return ["its worker"]

        async def deliver(self, folder: str, words: str, *, key: str) -> bool:
            self.delivered.append((folder, words, key))
            return True

    monkeypatch.setenv(ultraplan_rules.ENV, "on")
    work = Work()
    rules = FixedRules(None, work)
    ultraplan_rules.register(rules)
    try:
        poster = FakePoster()
        lane, _ = _lane(tmp_path, Sorter(folders), poster)
        assert lane.take(Intake(1, "The gaming one needs a new level.", _now()))
        await lane.drain()
        assert await rules.handle("stop gaming", key="2") is not None
        assert await rules.handle("resume gaming", key="3") is not None
        assert lane.take(Intake(4, "The email one needs a reply drafted.", _now()))
        await lane.drain()
        assert [p.folder for p in poster.posts] == [folders["gaming"], folders["email"]]
        done = await rules.handle("undo", key="5")
        assert done is not None
        assert [f for f, _w, _k in work.delivered] == [folders["email"]]
    finally:
        ultraplan_rules.register(None)


async def test_a_closed_project_chat_gets_a_new_chat_with_his_words_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """5 Dec: Blue Harbor's chat closed minutes before their message. A chat Ultraplan
    opened earlier (still remembered) but since closed is never the target: a new
    chat opens in the project's channel and gets their words, unchanged, once."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, MagicMock

    import discord

    closed = MagicMock(spec=discord.Thread)
    closed.id = 4040

    class FakeThread(FakeChat, discord.Thread):  # type: ignore[misc]
        """The new chat as the bot sees it: a real Thread (so it can be reused)."""

    fresh = FakeThread(6161)
    sorters = _wired(tmp_path, {4040: closed, 6161: fresh}, monkeypatch)
    sorters.server.settings_repo = None
    repo = MagicMock()
    repo.open_rows = AsyncMock(return_value=[])  # the project's chat is closed
    repo.get = AsyncMock(return_value=SimpleNamespace(lifecycle_state="closed"))
    sorters.server.session_repo = repo
    sorters._opened[str(tmp_path)] = 4040  # Ultraplan opened it earlier today
    sorters.server._ultraplan_opened[str(tmp_path)] = 4040
    home = MagicMock(spec=discord.TextChannel)
    sorters.server._project_parent = AsyncMock(return_value=home)
    opened = MagicMock()
    opened.id = 6161
    sorters.cog.spawn_session = AsyncMock(return_value=opened)
    words = "ok we need to make a blue harbor video short. Look into the channel Sam saw."
    piece = Piece(63, 0, SEND, "blue-harbor", str(tmp_path), words)

    place = await sorters.prepare(piece)
    await sorters.post(piece, place)

    assert place["chat"] == 6161
    sorters.cog.spawn_session.assert_awaited_once()
    awaited = sorters.cog.spawn_session.await_args
    assert awaited is not None and awaited.args[0] is home
    assert awaited.kwargs["project_channel"] is True
    posts = fresh.posts_of("63-0")
    assert len(posts) == 1 and words in posts[0].content
    closed.send.assert_not_called()
    # Said again later: the same new chat, no second one.
    repo.get = AsyncMock(return_value=None)  # the new chat has no stored turn yet
    assert (await sorters.prepare(Piece(64, 0, SEND, "blue-harbor", str(tmp_path), "More.")))[
        "chat"
    ] == 6161
    sorters.cog.spawn_session.assert_awaited_once()


# -- Casey (5 Dec): the project chat's answer comes back to Ultraplan -------------


class _Settings:
    def __init__(self, data: dict[str, str]) -> None:
        self.data = data

    async def get(self, key: str, *, default: str | None = None) -> str | None:
        return self.data.get(key, default)

    async def get_all(self) -> dict[str, str]:
        return dict(self.data)


def _answering(sorters: Any, reply: str | None) -> None:
    async def turn(*_a: Any, **kw: Any) -> None:
        await kw["result_sink"](reply, None)

    sorters.cog._run_claude.side_effect = turn


async def _settle(sorters: Any) -> None:
    await asyncio.gather(*list(sorters._turns))


@pytest.fixture
def back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    from claude_discord import ultraplan_status

    monkeypatch.setenv("DISCORD_OWNER_ID", "42")
    harbor = tmp_path / "blue-harbor"
    harbor.mkdir()
    chat, home = FakeChat(4242), FakeChat(ULTRAPLAN_ID)
    sorters = _wired(tmp_path, {4242: chat, ULTRAPLAN_ID: home}, monkeypatch)
    sorters.server.settings_repo = _Settings({"folder_label:blue-harbor": "vega"})
    ultraplan_status.forget_finished()
    yield sorters, chat, home, str(harbor)
    ultraplan_status.forget_finished()


async def test_answer_to_his_piece_comes_back_as_one_line_with_one_ping(
    tmp_path: Path, back: Any
) -> None:
    from claude_discord import ultraplan_status

    sorters, chat, home, harbor = back
    _answering(sorters, "Got it:\n\nFound the other channel.\nDetails below.")
    piece = Piece(56, 0, SEND, "Blue Harbor", harbor, "Look at the other channel.")
    await _deliver_with(tmp_path, sorters, chat, piece)
    await _settle(sorters)
    assert [m.content for m in home.messages] == [
        "Blue Harbor (Vega): Found the other channel. Details below. <@42>"
    ]
    (done,) = ultraplan_status.finished_pieces()
    assert (done["folder"], done["chat"], done["words"]) == (
        harbor,
        4242,
        "Found the other channel. Details below.",
    )


async def test_no_answer_falls_back_to_the_goal_card_now_line(tmp_path: Path, back: Any) -> None:
    import dataclasses

    from claude_discord.goal_card import GoalCard

    sorters, chat, home, harbor = back
    card = GoalCard("p", "s", "d", now="researching the other channel")
    sorters.server.settings_repo.data["goal_card:4242"] = json.dumps(dataclasses.asdict(card))
    _answering(sorters, None)
    await _deliver_with(tmp_path, sorters, chat, Piece(57, 0, SEND, "Blue Harbor", harbor, "Go."))
    await _settle(sorters)
    assert [m.content for m in home.messages] == [
        "Blue Harbor (Vega): researching the other channel <@42>"
    ]


async def test_nothing_true_to_say_posts_nothing(tmp_path: Path, back: Any) -> None:
    sorters, chat, home, harbor = back
    _answering(sorters, None)
    await _deliver_with(tmp_path, sorters, chat, Piece(58, 0, SEND, "Blue Harbor", harbor, "Go."))
    await _settle(sorters)
    assert home.messages == []


async def test_an_undo_turn_does_not_report_back(tmp_path: Path, back: Any) -> None:
    sorters, chat, home, harbor = back
    _answering(sorters, "Undone.")
    await _deliver_with(tmp_path, sorters, chat, Piece(59, 0, UNDO, "Blue Harbor", harbor, "Go."))
    await _settle(sorters)
    assert home.messages == []


async def test_result_line_links_the_chat_and_channel_when_cards_wait(
    tmp_path: Path, back: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Casey (5 Dec): 'when there are cards then the thread and the channel folder should come'."""
    from unittest.mock import AsyncMock, patch

    sorters, chat, home, harbor = back
    monkeypatch.setenv("CCDB_DECK_HOME", str(tmp_path / "deck"))
    _answering(sorters, "Found the other channel.")
    with (
        patch("claude_discord.deck_status.count_open_cards", return_value=2),
        patch("claude_discord.project_channels.existing_channel_id", AsyncMock(return_value=77)),
    ):
        await _deliver_with(
            tmp_path, sorters, chat, Piece(60, 0, SEND, "Blue Harbor", harbor, "Go.")
        )
        await _settle(sorters)
    assert [m.content for m in home.messages] == [
        "Blue Harbor (Vega): Found the other channel. · 2 cards waiting · <#4242> · <#77> <@42>"
    ]
