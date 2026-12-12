"""Ultraplan workers: one hidden worker per project, full report saved, short one posted."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from claude_discord.ultraplan_workers import (
    NOTES_DIR,
    WorkerPool,
    draft_id,
    enabled,
    worker_brief,
)


class FakeSessions:
    """HeadlessSessions stand-in: turns run until ``finish`` is called."""

    def __init__(self) -> None:
        self.started: list[dict[str, Any]] = []
        self.messages: list[tuple[int, str]] = []
        self.restarts: list[tuple[int, str]] = []
        self.running: set[int] = set()
        self.seen: dict[int, float] = {}
        self.on_idle: Any = None
        self.taken: dict[int, set[str | None]] = {}
        self._next = 10**14

    def new_id(self) -> int:
        self._next += 1
        return self._next

    async def start(
        self, *, folder, title, prompt, working_dir, backend, model, sid=None, piece=None
    ) -> int:
        if sid is None:
            sid = self.new_id()
        if any(s["sid"] == sid for s in self.started):
            await self.message(sid, prompt, piece=piece)
            return sid
        self.taken.setdefault(sid, set()).add(piece)
        self.started.append(
            {
                "sid": sid,
                "folder": folder,
                "title": title,
                "prompt": prompt,
                "working_dir": working_dir,
                "backend": backend,
                "model": model,
            }
        )
        self.running.add(sid)
        return sid

    async def message(self, sid: int, prompt: str, *, piece: str | None = None) -> None:
        taken = self.taken.setdefault(sid, set())
        if piece is not None and piece in taken:
            return
        taken.add(piece)
        self.messages.append((sid, prompt))
        self.running.add(sid)

    async def resend_unanswered(self, sid: int) -> bool:
        return False

    async def restart(self, sid: int, prompt: str) -> None:
        self.restarts.append((sid, prompt))
        self.running.add(sid)

    def is_running(self, sid: int) -> bool:
        return sid in self.running

    def last_seen(self, sid: int) -> float | None:
        return self.seen.get(sid)

    async def finish(self, sid: int) -> None:
        self.running.discard(sid)
        if self.on_idle is not None:
            await self.on_idle(sid)


class Clock:
    def __init__(self) -> None:
        self.now = 1_000_000.0

    def __call__(self) -> float:
        return self.now


class Posts:
    def __init__(self) -> None:
        self.sent: list[tuple[str, list[str]]] = []

    async def __call__(self, text: str, files: list[str]) -> int:
        self.sent.append((text, list(files)))
        return 5000 + len(self.sent)


class FakeDeck:
    def __init__(self) -> None:
        self.added: list[tuple[str, list[dict[str, Any]], str]] = []

    def add_cards(self, folder, cards, *, topic, extra=None) -> list[str]:
        # Like the real Deck: a new card without a rec is refused (7 Dec 2026, the
        # Chris yes card never reached Casey because of exactly this).
        for card in cards:
            if not isinstance(card.get("rec"), dict):
                raise RuntimeError("grill: patch rejected (state.json unchanged): needs rec")
        self.added.append((folder, cards, topic))
        return [f"q{900 + len(self.added)}{n}" for n in range(len(cards))]


@pytest.fixture
def projects(tmp_path: Path) -> dict[str, str]:
    out = {}
    for name in ("acme-email", "acme-gaming", "blue-harbor", "discord-bot", "ebay", "shop"):
        (tmp_path / "p" / name).mkdir(parents=True)
        out[name] = str(tmp_path / "p" / name)
    return out


@pytest.fixture
def pool(tmp_path: Path) -> tuple[WorkerPool, FakeSessions, Posts, Clock, FakeDeck]:
    sessions = FakeSessions()
    posts = Posts()
    clock = Clock()
    deck = FakeDeck()
    made = WorkerPool(sessions, root=str(tmp_path / "state"), post=posts, deck=deck, clock=clock)
    sessions.on_idle = made.on_idle
    return made, sessions, posts, clock, deck


def test_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CCDB_ULTRAPLAN_WORKERS", raising=False)
    assert enabled() is False
    monkeypatch.setenv("CCDB_ULTRAPLAN_WORKERS", "on")
    assert enabled() is True


class TestFeed:
    async def test_first_piece_starts_a_hidden_opus_worker_in_the_project(
        self, pool, projects
    ) -> None:
        workers, sessions, posts, _, _ = pool
        action = await workers.feed(projects["acme-email"], "Acme email", "Draft the reply.")
        assert action == "started"
        [start] = sessions.started
        assert start["working_dir"] == projects["acme-email"]
        assert start["backend"] == "claude" and start["model"] == "opus"
        assert "Draft the reply." in start["prompt"]
        assert "/api/ultraplan/report" in start["prompt"]
        assert NOTES_DIR in start["prompt"]
        assert posts.sent == [], "starting a worker posts nothing"

    async def test_more_words_for_a_busy_project_feed_the_same_worker(self, pool, projects) -> None:
        workers, sessions, _, _, _ = pool
        await workers.feed(projects["acme-email"], "Acme email", "Draft the reply.")
        action = await workers.feed(projects["acme-email"], "Acme email", "Make it shorter.")
        assert action == "fed"
        assert len(sessions.started) == 1
        sid = sessions.started[0]["sid"]
        assert sessions.messages[0][0] == sid and "Make it shorter." in sessions.messages[0][1]

    async def test_an_idle_worker_keeps_its_memory(self, pool, projects) -> None:
        workers, sessions, _, _, _ = pool
        await workers.feed(projects["blue-harbor"], "Blue Harbor", "One.")
        sid = sessions.started[0]["sid"]
        await sessions.finish(sid)
        assert await workers.feed(projects["blue-harbor"], "Blue Harbor", "Two.") == "fed"
        assert sessions.messages[-1][0] == sid

    async def test_four_at_once_then_wait_in_line(self, pool, projects) -> None:
        workers, sessions, _, _, _ = pool
        names = ["acme-email", "acme-gaming", "blue-harbor", "discord-bot"]
        for name in names:
            assert await workers.feed(projects[name], name, "Go.") == "started"
        assert await workers.feed(projects["ebay"], "ebay", "Fix photos.") == "queued"
        assert len(sessions.started) == 4
        # A small job may still start, up to eight.
        assert await workers.feed(projects["shop"], "shop", "Typo.", small=True) == "started"
        # One finishes: the waiting job starts with its words.
        await sessions.finish(sessions.started[0]["sid"])
        assert len(sessions.started) == 6
        assert "Fix photos." in sessions.started[-1]["prompt"]
        assert workers.status()["ebay"]["state"] == "working"

    async def test_small_jobs_stop_at_eight(self, pool, tmp_path: Path) -> None:
        workers, sessions, _, _, _ = pool
        actions = []
        for n in range(9):
            folder = tmp_path / f"s{n}"
            folder.mkdir()
            actions.append(await workers.feed(str(folder), f"s{n}", "x", small=True))
        assert actions == ["started"] * 8 + ["queued"]

    async def test_workers_are_remembered_on_disk(self, pool, projects, tmp_path) -> None:
        workers, sessions, posts, clock, deck = pool
        await workers.feed(projects["blue-harbor"], "Blue Harbor", "One.")
        again = WorkerPool(
            sessions, root=str(tmp_path / "state"), post=posts, deck=deck, clock=clock
        )
        assert await again.feed(projects["blue-harbor"], "Blue Harbor", "Two.") == "fed"
        assert len(sessions.started) == 1


class TestReport:
    async def test_two_projects_post_short_and_keep_full(self, pool, projects) -> None:
        workers, sessions, posts, _, _ = pool
        await workers.feed(projects["acme-email"], "Acme email", "Draft it.")
        await workers.feed(projects["acme-gaming"], "Acme gaming", "Fix the lobby.")
        email_sid, gaming_sid = (s["sid"] for s in sessions.started)
        email_full = "# Acme email\n\nDrafted 3 replies.\n" + "detail line\n" * 50
        gaming_full = "# Acme gaming\n\nLobby fixed; tests pass.\n"

        g = await workers.report(gaming_sid, short="Acme gaming: lobby fixed.", full=gaming_full)
        e = await workers.report(email_sid, short="Acme email: 3 drafts ready.", full=email_full)

        assert [text.split("\n")[0] for text, _ in posts.sent] == [
            "Acme gaming: lobby fixed.",
            "Acme email: 3 drafts ready.",
        ], "one message each, as they finish, short version unchanged"
        for record, folder, full in (
            (g, projects["acme-gaming"], gaming_full),
            (e, projects["acme-email"], email_full),
        ):
            saved = Path(record["path"])
            assert saved.is_relative_to(Path(folder) / NOTES_DIR)
            assert saved.read_text() == full

        newest = workers.latest_report()
        assert newest is not None and newest["project"] == "Acme email"
        assert newest["full"] == email_full
        gaming = workers.latest_report("acme gaming")
        assert gaming is not None and gaming["full"] == gaming_full

    async def test_every_result_pings(self, pool, projects) -> None:
        workers, sessions, posts, _, _ = pool
        workers.owner_id = 488
        await workers.feed(projects["blue-harbor"], "Blue Harbor", "Go.")
        await workers.report(sessions.started[0]["sid"], short="Blue Harbor: done.", full="all")
        text, _ = posts.sent[0]
        assert text.startswith("Blue Harbor: done.") and "<@488>" in text

    async def test_full_report_from_a_file_inside_the_project(self, pool, projects) -> None:
        workers, sessions, posts, _, _ = pool
        await workers.feed(projects["blue-harbor"], "Blue Harbor", "Go.")
        draft = Path(projects["blue-harbor"]) / "draft.md"
        draft.write_text("the whole story")
        picture = Path(projects["blue-harbor"]) / "shot.png"
        picture.write_bytes(b"\x89PNG")
        record = await workers.report(
            sessions.started[0]["sid"],
            short="Blue Harbor: done.",
            full_file=str(draft),
            picture=str(picture),
        )
        assert Path(record["path"]).read_text() == "the whole story"
        assert posts.sent[0][1] == [str(picture)]

    async def test_a_file_outside_the_project_is_refused(self, pool, projects, tmp_path) -> None:
        workers, sessions, _, _, _ = pool
        await workers.feed(projects["blue-harbor"], "Blue Harbor", "Go.")
        outside = tmp_path / "secret.txt"
        outside.write_text("nope")
        with pytest.raises(ValueError):
            await workers.report(sessions.started[0]["sid"], short="x", full_file=str(outside))

    async def test_unknown_worker_is_refused(self, pool) -> None:
        workers, _, _, _, _ = pool
        with pytest.raises(KeyError):
            await workers.report(123, short="x", full="y")

    async def test_tell_me_more_with_nothing_yet(self, pool) -> None:
        workers, _, _, _, _ = pool
        assert workers.latest_report() is None


class TestYes:
    async def _waiting(self, pool, projects) -> tuple[int, int]:
        workers, sessions, posts, _, deck = pool
        await workers.feed(projects["acme-email"], "Acme email", "Answer Bob.")
        await workers.feed(projects["shop"], "Shop", "Post the sale.")
        email_sid, shop_sid = (s["sid"] for s in sessions.started)
        await workers.ask(
            email_sid,
            kind="yes",
            title="Send this email to Bob?",
            what="Hi Bob, the quote is $400. Casey",
        )
        await workers.ask(shop_sid, kind="yes", title="Publish the sale page?", what="Sale page v2")
        return email_sid, shop_sid

    async def test_a_yes_card_is_red_on_top_and_pings(self, pool, projects) -> None:
        workers, sessions, posts, _, deck = pool
        workers.owner_id = 488
        await workers.feed(projects["acme-email"], "Acme email", "Answer Bob.")
        sid = sessions.started[0]["sid"]
        await sessions.finish(sid)
        result = await workers.ask(
            sid, kind="yes", title="Send this email to Bob?", what="Hi Bob, $400."
        )
        folder, [card], _ = deck.added[0]
        assert folder == projects["acme-email"]
        assert card["urgent"] is True and card["title"].startswith("🔴")
        assert "Hi Bob, $400." in card["body"]
        assert result["card_id"]
        text, _ = posts.sent[-1]
        assert "<@488>" in text and "Acme email" in text
        assert workers.status()["Acme email"]["state"] == "needs your yes"

    async def test_a_guess_card_does_not_stop_the_work(self, pool, projects) -> None:
        workers, sessions, posts, _, deck = pool
        await workers.feed(projects["blue-harbor"], "Blue Harbor", "Go.")
        sid = sessions.started[0]["sid"]
        await workers.ask(sid, kind="guess", title="I used blue, is it right?")
        _, [card], _ = deck.added[0]
        assert "urgent" not in card and card["options"]
        assert posts.sent == []
        assert workers.status()["Blue Harbor"]["state"] == "working"

    async def test_yes_for_exactly_that_email(self, pool, projects) -> None:
        workers, sessions, _, _, _ = pool
        email_sid, shop_sid = await self._waiting(pool, projects)
        result = await workers.yes("yes send the acme email")
        assert result["status"] == "approved"
        assert [a["project"] for a in result["approved"]] == ["Acme email"]
        sid, prompt = sessions.messages[-1]
        assert sid == email_sid and "Hi Bob, the quote is $400. Casey" in prompt
        assert all(s != shop_sid for s, _ in sessions.messages)
        assert [w["project"] for w in workers.waiting_yeses()] == ["Shop"]

    async def test_a_vague_yes_with_two_waiting_reads_both_back(self, pool, projects) -> None:
        workers, sessions, posts, _, _ = pool
        await self._waiting(pool, projects)
        before = len(sessions.messages)
        result = await workers.yes("yes, send it")
        assert result["status"] == "ask"
        assert len(sessions.messages) == before, "nothing approved on a guess"
        readback = posts.sent[-1][0]
        lines = readback.splitlines()
        assert any("Acme email" in line and "Send this email to Bob?" in line for line in lines)
        assert any("Shop" in line and "Publish the sale page?" in line for line in lines)
        assert "both" in readback.lower()
        assert len(workers.waiting_yeses()) == 2

        both = await workers.yes("both")
        assert both["status"] == "approved" and len(both["approved"]) == 2
        assert workers.waiting_yeses() == []

    async def test_one_waiting_and_a_plain_yes(self, pool, projects) -> None:
        workers, sessions, _, _, _ = pool
        await workers.feed(projects["acme-email"], "Acme email", "Answer Bob.")
        sid = sessions.started[0]["sid"]
        await workers.ask(sid, kind="yes", title="Send it?", what="Hi Bob")
        assert (await workers.yes("yes"))["status"] == "approved"

    async def test_a_yes_by_card_number(self, pool, projects) -> None:
        workers, _, _, _, _ = pool
        await self._waiting(pool, projects)
        card = workers.waiting_yeses()[1]["card_id"]
        result = await workers.yes("yes", card_id=card)
        assert [a["project"] for a in result["approved"]] == ["Shop"]

    async def test_nothing_waiting(self, pool) -> None:
        workers, _, _, _, _ = pool
        assert (await workers.yes("yes"))["status"] == "none"


class TestQuiet:
    async def test_quiet_30_minutes_restart_once_then_one_line(self, pool, projects) -> None:
        workers, sessions, posts, clock, _ = pool
        await workers.feed(projects["blue-harbor"], "Blue Harbor", "Go.")
        sid = sessions.started[0]["sid"]
        sessions.seen[sid] = clock.now
        clock.now += 29 * 60
        assert await workers.check_quiet() == []
        clock.now += 2 * 60
        assert await workers.check_quiet() == [("Blue Harbor", "restarted")]
        assert sessions.restarts[0][0] == sid and NOTES_DIR in sessions.restarts[0][1]
        assert posts.sent == []
        sessions.seen[sid] = clock.now
        clock.now += 31 * 60
        assert await workers.check_quiet() == [("Blue Harbor", "told")]
        [(line, _)] = posts.sent
        assert "Blue Harbor" in line and len(line.splitlines()) == 1
        clock.now += 60 * 60
        assert await workers.check_quiet() == [], "told once"

    async def test_a_worker_that_talks_is_left_alone(self, pool, projects) -> None:
        workers, sessions, _, clock, _ = pool
        await workers.feed(projects["blue-harbor"], "Blue Harbor", "Go.")
        sid = sessions.started[0]["sid"]
        for _ in range(5):
            clock.now += 20 * 60
            sessions.seen[sid] = clock.now
            assert await workers.check_quiet() == []

    async def test_an_idle_worker_is_not_quiet(self, pool, projects) -> None:
        workers, sessions, _, clock, _ = pool
        await workers.feed(projects["blue-harbor"], "Blue Harbor", "Go.")
        await sessions.finish(sessions.started[0]["sid"])
        clock.now += 5 * 3600
        assert await workers.check_quiet() == []


def test_brief_names_the_project_and_the_rules() -> None:
    text = worker_brief(project="Acme email", folder="/p/acme", words="Hi")
    assert "Acme email" in text and "/p/acme" in text and text.rstrip().endswith("Hi")
    for needle in ("/api/ultraplan/report", "/api/ultraplan/ask", '"kind": "yes"', "notes"):
        assert needle in text


async def test_state_file_is_json(pool, projects, tmp_path: Path) -> None:
    workers, *_ = pool
    await workers.feed(projects["blue-harbor"], "Blue Harbor", "Go.")
    data = json.loads((tmp_path / "state" / "workers.json").read_text())
    assert data["workers"][0]["project"] == "Blue Harbor"


async def test_feeds_never_double_start(pool, projects) -> None:
    workers, sessions, _, _, _ = pool
    results = await asyncio.gather(
        *(workers.feed(projects["blue-harbor"], "Blue Harbor", f"m{n}") for n in range(3))
    )
    assert sorted(results) == ["fed", "fed", "started"]
    assert len(sessions.started) == 1


# -- the real hidden sessions underneath -----------------------------------------


class GatedRunner:
    """A CLI runner stand-in whose turn waits on ``gate``; records kills."""

    turns: list[str] = []
    killed: list[int] = []

    def __init__(self, sid: int, gate: asyncio.Event) -> None:
        self.sid = sid
        self.gate = gate

    async def run(self, prompt: str, session_id: str | None = None):
        from claude_discord.claude.types import MessageType, StreamEvent

        GatedRunner.turns.append(prompt)
        yield StreamEvent(message_type=MessageType.SYSTEM, session_id="sess-w")
        await self.gate.wait()
        yield StreamEvent(message_type=MessageType.RESULT, is_complete=True, text="Done.")

    async def kill(self) -> None:
        GatedRunner.killed.append(self.sid)


async def test_hidden_sessions_restart_and_tell_when_idle(tmp_path: Path) -> None:
    from claude_discord.ultrabuild_headless import HeadlessSessions

    GatedRunner.turns, GatedRunner.killed = [], []
    gate = asyncio.Event()
    idle: list[int] = []

    async def on_idle(sid: int) -> None:
        idle.append(sid)

    sessions = HeadlessSessions(
        lambda backend, model, sid, wd: GatedRunner(sid, gate),
        root=str(tmp_path),
        on_idle=on_idle,
    )
    sid = await sessions.start(
        folder=str(tmp_path / "w" / "sessions"),
        title="worker",
        prompt="first",
        working_dir=str(tmp_path),
        backend="claude",
        model="opus",
    )
    await asyncio.sleep(0.01)
    assert sessions.is_running(sid)
    seen = sessions.last_seen(sid)
    assert seen is not None
    await sessions.restart(sid, "carry on")
    await asyncio.sleep(0.01)
    assert GatedRunner.killed == [sid]
    # The killed turn never got a result: its exact prompt goes again, not a note.
    assert GatedRunner.turns == ["first", "first"]
    assert idle == [], "a restart is not the end of the work"
    assert sessions.is_running(sid)
    gate.set()
    await sessions.drain()
    assert not sessions.is_running(sid)
    assert idle == [sid]


async def test_pool_on_real_hidden_sessions_starts_no_thread(tmp_path: Path) -> None:
    from claude_discord.ultrabuild_headless import HeadlessSessions, is_headless_id

    GatedRunner.turns = []
    gate = asyncio.Event()
    gate.set()
    holder: dict[str, WorkerPool] = {}

    async def on_idle(sid: int) -> None:
        await holder["pool"].on_idle(sid)

    sessions = HeadlessSessions(
        lambda backend, model, sid, wd: GatedRunner(sid, gate),
        root=str(tmp_path / "state"),
        on_idle=on_idle,
    )
    posts = Posts()
    holder["pool"] = WorkerPool(sessions, root=str(tmp_path / "state"), post=posts)
    project = tmp_path / "acme"
    project.mkdir()
    assert await holder["pool"].feed(str(project), "Acme", "Go.") == "started"
    await sessions.drain()
    sid = holder["pool"].status()["Acme"]["sid"]
    assert is_headless_id(sid)
    assert "Go." in GatedRunner.turns[0]


# -- check 1 findings ------------------------------------------------------------


class TestYesIsScoped:
    async def _two_emails(self, pool, projects) -> int:
        workers, sessions, _, _, _ = pool
        await workers.feed(projects["acme-email"], "Acme email", "Answer Bob and Alice.")
        sid = sessions.started[0]["sid"]
        await workers.ask(sid, kind="yes", title="Send this email to Bob?", what="Hi Bob, $400.")
        await workers.ask(
            sid, kind="yes", title="Send this email to Alice?", what="Hi Alice, $900."
        )
        return sid

    async def test_two_emails_in_one_project_are_not_both_sent_on_a_project_name(
        self, pool, projects
    ) -> None:
        workers, sessions, posts, _, _ = pool
        await self._two_emails(pool, projects)
        result = await workers.yes("yes send the acme email")
        assert result["status"] == "ask"
        assert sessions.messages == []
        assert "Bob" in posts.sent[-1][0] and "Alice" in posts.sent[-1][0]

    async def test_naming_the_draft_sends_only_that_one(self, pool, projects) -> None:
        workers, sessions, _, _, _ = pool
        await self._two_emails(pool, projects)
        result = await workers.yes("yes send the one to Alice")
        assert [a["title"] for a in result["approved"]] == ["Send this email to Alice?"]
        [(_, prompt)] = sessions.messages
        assert "Hi Alice, $900." in prompt and "Bob" not in prompt

    async def test_not_both_approves_nothing(self, pool, projects) -> None:
        workers, sessions, _, _, _ = pool
        await self._two_emails(pool, projects)
        for text in ("not both", "no", "don't send them", "wait"):
            assert (await workers.yes(text))["status"] == "ask", text
        assert sessions.messages == []
        assert len(workers.waiting_yeses()) == 2

    async def test_empty_or_unclear_never_approves_a_sole_email(self, pool, projects) -> None:
        workers, sessions, _, _, _ = pool
        await workers.feed(projects["acme-email"], "Acme email", "Answer Bob.")
        sid = sessions.started[0]["sid"]
        await workers.ask(sid, kind="yes", title="Send it?", what="Hi Bob")
        for text in ("", "   ", "hmm"):
            assert (await workers.yes(text))["status"] == "ask", text
        assert sessions.messages == []
        assert (await workers.yes("yes"))["status"] == "approved"

    async def test_both_in_one_project_after_the_read_back(self, pool, projects) -> None:
        workers, sessions, _, _, _ = pool
        await self._two_emails(pool, projects)
        assert (await workers.yes("yes send both"))["status"] == "approved"
        assert len(sessions.messages) == 2


async def _real_pool(tmp_path: Path, make_runner):
    from claude_discord.ultrabuild_headless import HeadlessSessions

    holder: dict[str, WorkerPool] = {}

    async def on_idle(sid: int) -> None:
        await holder["pool"].on_idle(sid)

    sessions = HeadlessSessions(make_runner, root=str(tmp_path / "state"), on_idle=on_idle)
    posts = Posts()
    clock = Clock()
    holder["pool"] = WorkerPool(sessions, root=str(tmp_path / "state"), post=posts, clock=clock)
    project = tmp_path / "proj"
    project.mkdir()
    return holder["pool"], sessions, posts, clock, str(project)


async def test_a_quiet_restart_keeps_words_fed_while_busy(tmp_path: Path) -> None:
    GatedRunner.turns, GatedRunner.killed = [], []
    gate = asyncio.Event()
    workers, sessions, _, clock, project = await _real_pool(
        tmp_path, lambda backend, model, sid, wd: GatedRunner(sid, gate)
    )
    assert await workers.feed(project, "Proj", "first job") == "started"
    await asyncio.sleep(0.01)
    assert await workers.feed(project, "Proj", "URGENT NEW WORDS") == "fed"
    sid = workers.status()["Proj"]["sid"]
    sessions._seen[sid] = clock.now
    clock.now += 1801
    assert await workers.check_quiet() == [("Proj", "restarted")]
    gate.set()
    await sessions.drain()
    assert any("URGENT NEW WORDS" in turn for turn in GatedRunner.turns[1:]), GatedRunner.turns


class CrashRunner:
    runs: list[str] = []

    def __init__(self, crashes: int) -> None:
        self.crashes = crashes

    async def run(self, prompt: str, session_id: str | None = None):
        from claude_discord.claude.types import MessageType, StreamEvent

        CrashRunner.runs.append(prompt)
        if len(CrashRunner.runs) <= self.crashes:
            raise RuntimeError("CLI died")
        yield StreamEvent(message_type=MessageType.RESULT, is_complete=True, text="Done.")


async def test_a_crashed_worker_is_restarted_once_and_told(tmp_path: Path) -> None:
    CrashRunner.runs = []
    workers, sessions, posts, _, project = await _real_pool(
        tmp_path, lambda backend, model, sid, wd: CrashRunner(crashes=1)
    )
    await workers.feed(project, "Proj", "do it")
    await sessions.drain()
    assert len(CrashRunner.runs) == 2, "restarted once after the crash"
    assert NOTES_DIR in CrashRunner.runs[1]
    [(line, _)] = posts.sent
    assert "Proj" in line and len(line.splitlines()) == 1


async def test_a_second_crash_is_told_and_not_restarted_again(tmp_path: Path) -> None:
    CrashRunner.runs = []
    workers, sessions, posts, _, project = await _real_pool(
        tmp_path, lambda backend, model, sid, wd: CrashRunner(crashes=99)
    )
    await workers.feed(project, "Proj", "do it")
    await sessions.drain()
    assert len(CrashRunner.runs) == 2
    assert len(posts.sent) == 2
    assert "still" in posts.sent[-1][0].lower() and "Proj" in posts.sent[-1][0]
    assert workers.status()["Proj"]["state"] == "stuck"
    # New words for the project start it fresh again.
    await workers.feed(project, "Proj", "try again")
    await sessions.drain()
    # The new words run, and the earlier prompt that never got a result goes again
    # with them (Casey, 5 Dec: unanswered prompts are kept and resent, never dropped);
    # both fail, are restarted once with exactly those prompts, then he is told.
    assert len(CrashRunner.runs) == 6
    assert sum("try again" in run for run in CrashRunner.runs) == 2
    assert "still" in posts.sent[-1][0].lower()


async def test_after_a_read_back_a_name_alone_answers(pool, projects) -> None:
    workers, sessions, _, _, _ = pool
    await TestYesIsScoped()._two_emails(pool, projects)
    assert (await workers.yes("yes send the acme email"))["status"] == "ask"
    result = await workers.yes("the one to Bob")
    assert [a["title"] for a in result["approved"]] == ["Send this email to Bob?"]


# -- check 2 findings ------------------------------------------------------------


class TestYesIsStrict:
    async def test_questions_never_approve(self, pool, projects) -> None:
        workers, sessions, _, _, _ = pool
        await TestYesIsScoped()._two_emails(pool, projects)
        for text in (
            "can you show me both?",
            "can you show me both",
            "is everything ready?",
            "is everything ready",
            "what do both say",
            "yes?",
        ):
            assert (await workers.yes(text))["status"] == "ask", text
        assert sessions.messages == []
        assert len(workers.waiting_yeses()) == 2

    async def test_a_different_recipient_never_approves(self, pool, projects) -> None:
        workers, sessions, _, _, _ = pool
        await workers.feed(projects["acme-email"], "Acme email", "Answer Bob.")
        sid = sessions.started[0]["sid"]
        await workers.ask(sid, kind="yes", title="Send this email to Bob?", what="Hi Bob, $400.")
        assert (await workers.yes("yes send the one to Charlie"))["status"] == "ask"
        assert sessions.messages == []
        assert (await workers.yes("yes send the one to Bob"))["status"] == "approved"

    async def test_a_yes_with_a_change_or_condition_never_approves(self, pool, projects) -> None:
        workers, sessions, _, _, _ = pool
        await workers.feed(projects["acme-email"], "Acme email", "Answer Bob.")
        sid = sessions.started[0]["sid"]
        await workers.ask(sid, kind="yes", title="Send this email to Bob?", what="Hi Bob, $400.")
        for text in (
            "yes send it after changing the price to $500",
            "yes but make it $500",
            "yes send it if Bob agrees",
            "yes, once the logo is fixed",
            "send it with the new price",
            "ok send it tomorrow",
        ):
            assert (await workers.yes(text))["status"] == "ask", text
        assert sessions.messages == []
        assert len(workers.waiting_yeses()) == 1


class ExitRunner:
    """Like the real CLI runner when the CLI exits non-zero: an error event, no exception."""

    runs: list[str] = []

    def __init__(self, failures: int) -> None:
        self.failures = failures

    async def run(self, prompt: str, session_id: str | None = None):
        from claude_discord.claude.types import MessageType, StreamEvent

        ExitRunner.runs.append(prompt)
        if len(ExitRunner.runs) <= self.failures:
            yield StreamEvent(message_type=MessageType.RESULT, error="CLI exited with code 1")
            return
        yield StreamEvent(message_type=MessageType.RESULT, is_complete=True, text="Done.")


async def test_a_cli_exit_error_event_counts_as_a_failure(tmp_path: Path) -> None:
    ExitRunner.runs = []
    workers, sessions, posts, _, project = await _real_pool(
        tmp_path, lambda backend, model, sid, wd: ExitRunner(failures=1)
    )
    await workers.feed(project, "Proj", "do it")
    await sessions.drain()
    assert len(ExitRunner.runs) == 2, "restarted once after the CLI exited"
    [(line, _)] = posts.sent
    assert "Proj" in line


async def test_the_real_cli_runner_failing_is_restarted_then_told(tmp_path: Path) -> None:
    from claude_code_core.runner import ClaudeRunner

    runs: list[int] = []

    def make(backend, model, sid, wd):
        runs.append(sid)
        return ClaudeRunner(command="/usr/bin/false", working_dir=wd)

    workers, sessions, posts, _, project = await _real_pool(tmp_path, make)
    await workers.feed(project, "Proj", "do it")
    await sessions.drain()
    assert len(runs) == 2
    assert len(posts.sent) == 2 and "still" in posts.sent[-1][0].lower()
    assert workers.status()["Proj"]["state"] == "stuck"


# -- Casey's answers after check 3 -----------------------------------------------------


class SteerRunner(GatedRunner):
    """A runner that takes words into its live run (like the CLI with steering)."""

    steered: list[str] = []

    async def steer(self, text: str) -> bool:
        SteerRunner.steered.append(text)
        return True


async def test_words_for_a_busy_worker_reach_the_running_job_right_away(tmp_path: Path) -> None:
    GatedRunner.turns, SteerRunner.steered = [], []
    gate = asyncio.Event()
    workers, sessions, _, _, project = await _real_pool(
        tmp_path, lambda backend, model, sid, wd: SteerRunner(sid, gate)
    )
    assert await workers.feed(project, "Proj", "first job") == "started"
    await asyncio.sleep(0.01)
    assert await workers.feed(project, "Proj", "NEW WORDS") == "fed"
    assert any("NEW WORDS" in text for text in SteerRunner.steered), "before the turn ends"
    assert not gate.is_set()
    gate.set()
    await sessions.drain()
    assert len(GatedRunner.turns) == 1, "taken into the same job, no second turn"


async def test_a_runner_that_cannot_steer_still_gets_the_words_next(tmp_path: Path) -> None:
    GatedRunner.turns = []
    gate = asyncio.Event()
    workers, sessions, _, _, project = await _real_pool(
        tmp_path, lambda backend, model, sid, wd: GatedRunner(sid, gate)
    )
    await workers.feed(project, "Proj", "first job")
    await asyncio.sleep(0.01)
    await workers.feed(project, "Proj", "NEW WORDS")
    gate.set()
    await sessions.drain()
    assert len(GatedRunner.turns) == 2 and "NEW WORDS" in GatedRunner.turns[1]


class TestVagueYes:
    async def _waiting(self, pool, projects) -> int:
        workers, sessions, _, _, _ = pool
        await workers.feed(projects["acme-email"], "Acme email", "Answer Bob and Alice.")
        sid = sessions.started[0]["sid"]
        await workers.ask(
            sid,
            kind="yes",
            title="Send it to Bob?",
            what="Hi Bob, the quote is $400.",
            subject="Quote $400",
        )
        await workers.ask(
            sid,
            kind="yes",
            title="Send this email to Alice?",
            what="Hi Alice, invoice $900.",
            subject="Invoice $900",
        )
        return sid

    @pytest.mark.parametrize(
        "text",
        [
            "yes",
            "yes send it",
            "yes send this",
            "yes send this email",
            "yes send that",
            "ok send it to them",
            "send the email",
            "yes send the acme email",
            "yes, send it",
        ],
    )
    async def test_generic_words_never_pick_one(self, pool, projects, text) -> None:
        workers, sessions, posts, _, _ = pool
        await self._waiting(pool, projects)
        result = await workers.yes(text)
        assert result["status"] == "ask", text
        assert sessions.messages == [], "nobody woken"
        readback = posts.sent[-1][0].splitlines()
        assert any("Send it to Bob?" in line for line in readback)
        assert any("Send this email to Alice?" in line for line in readback)

    @pytest.mark.parametrize(
        ("text", "title"),
        [
            ("yes send the one to Bob", "Send it to Bob?"),
            ("yes Alice", "Send this email to Alice?"),
            ("yes the $900 one", "Send this email to Alice?"),
            ("yes send the quote", "Send it to Bob?"),
            ("yes the invoice", "Send this email to Alice?"),
        ],
    )
    async def test_a_word_only_one_has_picks_it(self, pool, projects, text, title) -> None:
        workers, sessions, _, _, _ = pool
        await self._waiting(pool, projects)
        result = await workers.yes(text)
        assert [a["title"] for a in result.get("approved", [])] == [title], text
        assert len(sessions.messages) == 1

    async def test_both_approves_both(self, pool, projects) -> None:
        workers, sessions, _, _, _ = pool
        await self._waiting(pool, projects)
        assert (await workers.yes("both"))["status"] == "approved"
        assert len(sessions.messages) == 2


class LosingRunner(SteerRunner):
    """Takes steered words but the CLI never gets to them (ends the run first)."""

    def untaken(self) -> list[str]:
        return list(SteerRunner.steered)


async def test_steered_words_the_cli_never_took_in_come_next(tmp_path: Path) -> None:
    GatedRunner.turns, SteerRunner.steered = [], []
    gate = asyncio.Event()
    made: list[int] = []

    def make(backend, model, sid, wd):
        made.append(sid)
        return LosingRunner(sid, gate) if len(made) == 1 else GatedRunner(sid, gate)

    workers, sessions, _, _, project = await _real_pool(tmp_path, make)
    await workers.feed(project, "Proj", "first job")
    await asyncio.sleep(0.01)
    await workers.feed(project, "Proj", "NEW WORDS")
    gate.set()
    await sessions.drain()
    assert len(GatedRunner.turns) == 2 and "NEW WORDS" in GatedRunner.turns[1]


class TestScopedBoth:
    async def _ask(self, pool, projects, drafts: list[tuple[str, str]]) -> None:
        workers, sessions, _, _, _ = pool
        await workers.feed(projects["acme-email"], "Acme email", "Answer them.")
        sid = sessions.started[0]["sid"]
        for title, what in drafts:
            await workers.ask(sid, kind="yes", title=title, what=what)

    async def test_both_bob_emails_never_send_alice(self, pool, projects) -> None:
        workers, sessions, _, _, _ = pool
        await self._ask(
            pool,
            projects,
            [
                ("Send the quote to Bob?", "Hi Bob, quote $400."),
                ("Send the invoice to Bob?", "Hi Bob, invoice $120."),
                ("Send this email to Alice?", "Hi Alice, $900."),
            ],
        )
        result = await workers.yes("yes send both Bob emails")
        assert sorted(a["title"] for a in result["approved"]) == [
            "Send the invoice to Bob?",
            "Send the quote to Bob?",
        ]
        assert len(sessions.messages) == 2
        assert all("Alice" not in prompt for _, prompt in sessions.messages)
        assert [y["title"] for y in workers.waiting_yeses()] == ["Send this email to Alice?"]

    async def test_all_to_bob_sends_only_bobs(self, pool, projects) -> None:
        workers, sessions, _, _, _ = pool
        await self._ask(
            pool,
            projects,
            [("Send it to Bob?", "Hi Bob, $400."), ("Send this email to Alice?", "Hi Alice.")],
        )
        result = await workers.yes("yes send all to Bob")
        assert [a["title"] for a in result["approved"]] == ["Send it to Bob?"]
        assert len(sessions.messages) == 1 and "Hi Bob" in sessions.messages[0][1]

    async def test_both_naming_someone_not_waiting_sends_nothing(self, pool, projects) -> None:
        workers, sessions, _, _, _ = pool
        await self._ask(
            pool,
            projects,
            [("Send it to Bob?", "Hi Bob, $400."), ("Send this email to Alice?", "Hi Alice.")],
        )
        assert (await workers.yes("yes send both Charlie emails"))["status"] == "ask"
        assert sessions.messages == []

    async def test_plain_both_still_sends_both(self, pool, projects) -> None:
        workers, sessions, _, _, _ = pool
        await self._ask(
            pool,
            projects,
            [("Send it to Bob?", "Hi Bob, $400."), ("Send this email to Alice?", "Hi Alice.")],
        )
        assert (await workers.yes("yes both"))["status"] == "approved"
        assert len(sessions.messages) == 2


class TestBodyIsNotScope:
    async def test_a_name_in_another_emails_body_never_authorizes_it(self, pool, projects) -> None:
        workers, sessions, _, _, _ = pool
        await workers.feed(projects["acme-email"], "Acme email", "Answer them.")
        sid = sessions.started[0]["sid"]
        await workers.ask(sid, kind="yes", title="Send the quote to Bob?", what="Hi Bob, $400.")
        await workers.ask(sid, kind="yes", title="Send the invoice to Bob?", what="Hi Bob, $120.")
        await workers.ask(
            sid,
            kind="yes",
            title="Send this email to Alice?",
            what="Hi Alice, Bob asked me to share the schedule.",
        )
        result = await workers.yes("yes send both Bob emails")
        assert sorted(a["title"] for a in result["approved"]) == [
            "Send the invoice to Bob?",
            "Send the quote to Bob?",
        ]
        assert len(sessions.messages) == 2
        assert all("Alice" not in prompt for _, prompt in sessions.messages)
        assert [y["title"] for y in workers.waiting_yeses()] == ["Send this email to Alice?"]

    async def test_a_body_word_never_picks_one_alone(self, pool, projects) -> None:
        workers, sessions, _, _, _ = pool
        await workers.feed(projects["acme-email"], "Acme email", "Answer them.")
        sid = sessions.started[0]["sid"]
        await workers.ask(sid, kind="yes", title="Send it to Bob?", what="Hi Bob, schedule.")
        await workers.ask(sid, kind="yes", title="Send it to Alice?", what="Hi Alice, $900.")
        assert (await workers.yes("yes the schedule one"))["status"] == "ask"
        assert (await workers.yes("yes the $900 one"))["status"] == "ask"
        assert sessions.messages == []

    async def test_recipient_and_subject_fields_identify_a_draft(self, pool, projects) -> None:
        workers, sessions, posts, _, _ = pool
        await workers.feed(projects["acme-email"], "Acme email", "Answer them.")
        sid = sessions.started[0]["sid"]
        await workers.ask(
            sid, kind="yes", title="Send this email?", what="Hi.", to="Bob", subject="Quote $400"
        )
        await workers.ask(
            sid, kind="yes", title="Send this email?", what="Hi.", to="Alice", subject="Invoice"
        )
        assert "Alice" in posts.sent[-1][0], "the ping names who it goes to"
        result = await workers.yes("yes the $400 quote")
        assert [w["to"] for w in workers.waiting_yeses()] == ["Alice"]
        assert result["status"] == "approved" and len(sessions.messages) == 1


# -- Casey's answers: count words must match, approvals carry the draft's identity ----


THREE = [
    ("Send the quote to Bob?", "Hi Bob, $400.", "Bob", "Quote"),
    ("Send the invoice to Bob?", "Hi Bob, $120.", "Bob", "Invoice"),
    ("Send this email to Alice?", "Hi Alice.", "Alice", "Hello"),
]


async def _file(pool, projects, drafts) -> tuple[int, list[dict[str, Any]]]:
    workers, sessions, _, _, _ = pool
    await workers.feed(projects["acme-email"], "Acme email", "Answer them.")
    sid = sessions.started[0]["sid"]
    out = []
    for title, what, to, subject in drafts:
        out.append(
            await workers.ask(sid, kind="yes", title=title, what=what, to=to, subject=subject)
        )
    return sid, out


class TestCountWords:
    async def test_both_with_three_waiting_approves_nothing(self, pool, projects) -> None:
        workers, sessions, posts, _, _ = pool
        await _file(pool, projects, THREE)
        result = await workers.yes("yes both")
        assert result["status"] == "ask" and sessions.messages == []
        readback = posts.sent[-1][0]
        assert all(title in readback for title, *_ in THREE), "every item read back"
        assert len(workers.waiting_yeses()) == 3

    async def test_all_with_three_waiting_approves_all(self, pool, projects) -> None:
        workers, sessions, _, _, _ = pool
        await _file(pool, projects, THREE)
        assert len((await workers.yes("yes all"))["approved"]) == 3

    async def test_both_with_a_name_that_picks_two(self, pool, projects) -> None:
        workers, sessions, _, _, _ = pool
        await _file(pool, projects, THREE)
        result = await workers.yes("yes send both Bob emails")
        assert sorted(a["subject"] for a in result["approved"]) == ["Invoice", "Quote"]

    async def test_both_with_a_name_that_picks_one_or_three_approves_nothing(
        self, pool, projects
    ) -> None:
        workers, sessions, _, _, _ = pool
        await _file(pool, projects, THREE)
        assert (await workers.yes("yes send both Alice emails"))["status"] == "ask"
        assert (await workers.yes("yes send both acme emails"))["status"] == "ask"
        assert sessions.messages == []

    async def test_a_singular_yes_that_picks_two_approves_nothing(self, pool, projects) -> None:
        workers, sessions, _, _, _ = pool
        await _file(pool, projects, THREE)
        assert (await workers.yes("yes send the Bob email"))["status"] == "ask"
        assert sessions.messages == []

    async def test_both_with_two_waiting(self, pool, projects) -> None:
        workers, sessions, _, _, _ = pool
        await _file(pool, projects, THREE[:2])
        assert len((await workers.yes("yes both"))["approved"]) == 2


class TestDraftIdentity:
    TWINS = [
        ("Send this email?", "Thanks for your order.", "Bob", "Order 17"),
        ("Send this email?", "Thanks for your order.", "Alice", "Order 18"),
    ]

    async def test_twins_get_different_draft_ids(self, pool, projects) -> None:
        _, filed = await _file(pool, projects, self.TWINS)
        assert filed[0]["draft_id"] != filed[1]["draft_id"]
        assert all(len(f["draft_id"]) >= 12 for f in filed)

    async def test_a_plain_yes_with_twins_approves_nothing(self, pool, projects) -> None:
        workers, sessions, _, _, _ = pool
        await _file(pool, projects, self.TWINS)
        assert (await workers.yes("yes"))["status"] == "ask"
        assert (await workers.yes("yes send it"))["status"] == "ask"
        assert sessions.messages == []

    async def test_the_wake_up_carries_exactly_one_drafts_identity(self, pool, projects) -> None:
        workers, sessions, _, _, _ = pool
        sid, filed = await _file(pool, projects, self.TWINS)
        result = await workers.yes("yes the one to Bob")
        [approved] = result["approved"]
        assert approved["draft_id"] == filed[0]["draft_id"]
        [(woken, prompt)] = sessions.messages
        assert woken == sid
        for needle in (filed[0]["card_id"], "Bob", "Order 17", filed[0]["draft_id"]):
            assert needle in prompt
        for other in ("Alice", "Order 18", filed[1]["draft_id"]):
            assert other not in prompt

    async def test_the_worker_can_send_only_the_approved_draft(self, pool, projects) -> None:
        workers, sessions, _, _, _ = pool
        sid, filed = await _file(pool, projects, self.TWINS)
        bob, alice = filed
        bob_draft = {"to": "Bob", "subject": "Order 17", "what": "Thanks for your order."}
        assert not workers.verify(sid, bob["draft_id"], **bob_draft), "no yes yet"
        await workers.yes("yes the one to Bob")
        assert workers.verify(sid, bob["draft_id"], **bob_draft)
        # Anything that differs from the approved draft is refused.
        assert not workers.verify(sid, bob["draft_id"], **{**bob_draft, "to": "Alice"})
        assert not workers.verify(sid, bob["draft_id"], **{**bob_draft, "subject": "Order 18"})
        assert not workers.verify(sid, bob["draft_id"], **{**bob_draft, "what": "Thanks!"})
        assert not workers.verify(
            sid, alice["draft_id"], to="Alice", subject="Order 18", what="Thanks for your order."
        )
        assert not workers.verify(999, bob["draft_id"], **bob_draft), "another worker"


async def test_concurrent_asks_each_get_their_own_draft_id(tmp_path: Path, projects) -> None:
    sessions = FakeSessions()
    hold = asyncio.Event()
    sent: list[str] = []

    async def post(text: str, files: list[str]) -> int:
        sent.append(text)
        if "Order 17" in text:
            await hold.wait()  # Bob's ping is slow to reach Discord
        return 1

    workers = WorkerPool(sessions, root=str(tmp_path / "s"), post=post, deck=FakeDeck())
    sessions.on_idle = workers.on_idle
    await workers.feed(projects["acme-email"], "Acme email", "Answer Bob.")
    await workers.feed(projects["shop"], "Shop", "Answer Alice.")
    bob_sid, alice_sid = (s["sid"] for s in sessions.started)
    body = "Thanks for your order."
    bob_task = asyncio.create_task(
        workers.ask(bob_sid, kind="yes", title="Send?", what=body, to="Bob", subject="Order 17")
    )
    await asyncio.sleep(0.01)
    alice = await workers.ask(
        alice_sid, kind="yes", title="Send?", what=body, to="Alice", subject="Order 18"
    )
    hold.set()
    bob = await bob_task
    assert bob["draft_id"] == draft_id("Bob", "Order 17", body)
    assert alice["draft_id"] == draft_id("Alice", "Order 18", body)
    await workers.yes("yes the one to Bob")
    assert workers.verify(bob_sid, bob["draft_id"], to="Bob", subject="Order 17", what=body)


class TestYesReplacesTheSameEmail:
    async def test_a_new_version_of_the_same_email_replaces_the_old_yes(
        self, pool, projects
    ) -> None:
        workers, sessions, posts, _, deck = pool
        await workers.feed(projects["acme-email"], "Acme email", "Write Chris.")
        sid = sessions.started[0]["sid"]
        await sessions.finish(sid)
        for what in ("Hi Chris, v1.", "Hi Chris, v2 with video.", "Hi Chris, v2 with video."):
            await workers.ask(
                sid,
                kind="yes",
                title="Send this to Chris?",
                what=what,
                to="chris@example.com",
                subject="Re: audit",
            )
        result = await workers.yes("yes")
        assert result["status"] == "approved"
        assert [a["title"] for a in result["approved"]] == ["Send this to Chris?"]

    async def test_two_different_emails_still_both_wait(self, pool, projects) -> None:
        workers, sessions, posts, _, deck = pool
        await workers.feed(projects["acme-email"], "Acme email", "Write two.")
        sid = sessions.started[0]["sid"]
        await sessions.finish(sid)
        await workers.ask(
            sid, kind="yes", title="To Bob?", what="Hi Bob.", to="bob@x.com", subject="A"
        )
        await workers.ask(
            sid, kind="yes", title="To Ann?", what="Hi Ann.", to="ann@x.com", subject="B"
        )
        result = await workers.yes("yes")
        assert result.get("status") != "approved"
