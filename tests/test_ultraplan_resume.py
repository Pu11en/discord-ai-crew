"""Resume after a restart or a crash: every job picks back up, one line says which.

Check E: a clean restart mid-job resumes every worker and sorter job; one line lists them.
Check G: a hard kill (no clean shutdown) resumes them too, because the who-is-working
list is written while work runs.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from claude_discord.ultrabuild_headless import HeadlessSessions
from claude_discord.ultraplan_resume import JobLedger, ResumeBoard, enabled, resumed_line
from claude_discord.ultraplan_workers import WorkerPool
from tests.test_ultraplan_workers import FakeSessions, Posts


class Lines:
    def __init__(self) -> None:
        self.sent: list[str] = []

    async def __call__(self, text: str) -> None:
        self.sent.append(text)


class RecordingRunner:
    """A CLI runner stand-in: each turn waits on ``gate`` and records its session id."""

    turns: list[tuple[str, str | None]] = []

    def __init__(self, gate: asyncio.Event, *, answers: bool = True) -> None:
        self.gate = gate
        self.answers = answers

    async def run(self, prompt: str, session_id: str | None = None):
        from claude_discord.claude.types import MessageType, StreamEvent

        RecordingRunner.turns.append((prompt, session_id))
        yield StreamEvent(message_type=MessageType.SYSTEM, session_id=f"sess-{len(self.turns)}")
        if self.answers:
            # The model answered: the CLI has the prompt in its conversation.
            yield StreamEvent(message_type=MessageType.ASSISTANT, text="On it.")
        await self.gate.wait()
        yield StreamEvent(message_type=MessageType.RESULT, is_complete=True, text="Done.")

    async def kill(self) -> None:
        return None


def _bot(tmp: Path, gate: asyncio.Event) -> tuple[WorkerPool, HeadlessSessions, Posts]:
    """One 'bot process': a fresh pool and hidden sessions reading the same state folder."""
    holder: dict[str, WorkerPool] = {}

    async def on_idle(sid: int) -> None:
        await holder["pool"].on_idle(sid)

    root = str(tmp / "state")
    sessions = HeadlessSessions(
        lambda b, m, sid, wd: RecordingRunner(gate), root=root, on_idle=on_idle
    )
    posts = Posts()
    holder["pool"] = WorkerPool(sessions, root=root, post=posts)
    return holder["pool"], sessions, posts


@pytest.fixture
def folders(tmp_path: Path) -> dict[str, str]:
    out = {}
    # The route fixture (tests.test_ultraplan.fx) needs its own folders here too.
    for name in ("acme-email", "blue-harbor", "shop", "discord-bot", "ebay-bot", "new-shop"):
        (tmp_path / "p" / name).mkdir(parents=True)
        out[name] = str(tmp_path / "p" / name)
    return out


def test_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CCDB_ULTRAPLAN_RESUME", raising=False)
    assert enabled() is False
    monkeypatch.setenv("CCDB_ULTRAPLAN_RESUME", "on")
    assert enabled() is True


def test_the_line() -> None:
    assert resumed_line([]) is None
    assert (
        resumed_line(["Acme email", "Blue Harbor"]) == "🔄 Back. Resumed: Acme email, Blue Harbor"
    )
    assert resumed_line(["Acme email", "Acme email"]) == "🔄 Back. Resumed: Acme email"


# -- the who-is-working list is on disk while work runs ------------------------------


async def test_a_busy_worker_is_on_disk_while_it_works(tmp_path: Path, folders) -> None:
    sessions = FakeSessions()
    pool = WorkerPool(sessions, root=str(tmp_path / "s"), post=Posts())
    sessions.on_idle = pool.on_idle
    await pool.feed(folders["acme-email"], "Acme email", "Answer Bob.")
    saved = json.loads((tmp_path / "s" / "workers.json").read_text())
    assert [w["busy"] for w in saved["workers"]] == [True], "written as work starts"
    await sessions.finish(sessions.started[0]["sid"])
    saved = json.loads((tmp_path / "s" / "workers.json").read_text())
    assert [w["busy"] for w in saved["workers"]] == [False], "cleared when the job ends"


async def test_a_worker_waiting_for_his_yes_is_not_resumed(tmp_path: Path, folders) -> None:
    sessions = FakeSessions()
    pool = WorkerPool(sessions, root=str(tmp_path / "s"), post=Posts())
    sessions.on_idle = pool.on_idle
    await pool.feed(folders["acme-email"], "Acme email", "Answer Bob.")
    sid = sessions.started[0]["sid"]
    await pool.ask(sid, kind="yes", title="Send it?", what="Hi Bob")
    await sessions.finish(sid)  # it ends its turn and waits for their yes

    after = FakeSessions()
    again = WorkerPool(after, root=str(tmp_path / "s"), post=Posts())
    assert await again.resume() == []
    assert after.messages == [] and after.started == []
    assert again.status()["Acme email"]["state"] == "needs your yes"


# -- check E: clean restart --------------------------------------------------------


class DyingRunner(RecordingRunner):
    """The CLI is killed by the shutdown: its turn ends with an error, not cancelled."""

    async def run(self, prompt: str, session_id: str | None = None):
        from claude_discord.claude.types import MessageType, StreamEvent

        RecordingRunner.turns.append((prompt, session_id))
        yield StreamEvent(message_type=MessageType.SYSTEM, session_id=f"sess-{len(self.turns)}")
        await self.gate.wait()
        yield StreamEvent(message_type=MessageType.RESULT, error="killed by SIGTERM")


async def test_a_clean_restart_mid_job_resumes_every_worker_with_one_line(
    tmp_path: Path, folders, monkeypatch: pytest.MonkeyPatch
) -> None:
    RecordingRunner.turns = []
    gate = asyncio.Event()
    holder: dict[str, WorkerPool] = {}

    async def on_idle(sid: int) -> None:
        await holder["pool"].on_idle(sid)

    root = str(tmp_path / "state")
    sessions = HeadlessSessions(lambda b, m, sid, wd: DyingRunner(gate), root=root, on_idle=on_idle)
    posts = Posts()
    pool = holder["pool"] = WorkerPool(sessions, root=root, post=posts)
    for project in ("acme-email", "blue-harbor"):
        await pool.feed(folders[project], project, "Go.")
    await asyncio.sleep(0.01)
    for worker in pool._workers.values():
        worker.restarts = 1  # even a worker restarted once before

    # Clean shutdown: the bot is told first, then its CLIs die with an error.
    pool.stopping()
    gate.set()
    await sessions.drain()
    assert posts.sent == [], "no 'failed' or 'stuck' line for a shutdown"

    RecordingRunner.turns = []
    gate2 = asyncio.Event()
    pool2, sessions2, _ = _bot(tmp_path, gate2)
    # A sorter was handing their message to the Shop worker when the bot stopped.
    pool2.jobs.begin(
        "handoff",
        "req-1",
        "Shop",
        {"pieces": [{"project": "Shop", "folder": folders["shop"], "text": "New prices."}]},
    )
    lines = Lines()
    board = ResumeBoard(lines)
    board.add("workers", pool2.resume)
    board.add("sorters", pool2.resume_deliveries)
    await board.run_once()
    await asyncio.sleep(0.01)
    assert lines.sent == ["🔄 Back. Resumed: acme-email, blue-harbor, your words for Shop"]
    assert {s for _, s in RecordingRunner.turns} >= {"sess-1", "sess-2"}
    assert any("New prices." in prompt for prompt, _ in RecordingRunner.turns)
    assert pool2.jobs.open("handoff") == []
    gate2.set()
    await sessions2.drain()


def test_the_signal_handler_marks_the_shutdown_before_closing() -> None:
    import inspect

    from claude_discord import main

    source = inspect.getsource(main)
    assert source.index("api_server.prepare_shutdown()") < source.index(
        "asyncio.create_task(bot.close())"
    )


# -- check G: hard kill --------------------------------------------------------------


async def test_a_hard_kill_resumes_every_busy_worker_in_its_own_conversation(
    tmp_path: Path, folders
) -> None:
    RecordingRunner.turns = []
    gate = asyncio.Event()
    pool, sessions, _ = _bot(tmp_path, gate)
    await pool.feed(folders["acme-email"], "Acme email", "Answer Bob.")
    await pool.feed(folders["blue-harbor"], "Blue Harbor", "Fix the map.")
    await asyncio.sleep(0.01)
    first = {p: w["sid"] for p, w in pool.status().items()}

    # Hard kill: no shutdown hook, no on_idle, no save at the end. The process is gone.
    for task in list(sessions._tasks.values()):
        task.cancel()
    await asyncio.gather(*sessions._tasks.values(), return_exceptions=True)
    RecordingRunner.turns = []

    pool2, sessions2, _ = _bot(tmp_path, gate)
    resumed = await pool2.resume()
    await asyncio.sleep(0.01)
    assert sorted(resumed) == ["Acme email", "Blue Harbor"]
    # Same hidden sessions, same CLI conversations (their notes and memory).
    assert {p: w["sid"] for p, w in pool2.status().items()} == first
    assert {s for _, s in RecordingRunner.turns} == {"sess-1", "sess-2"}
    # Killed before a real result: each gets its own exact prompt back, word for word.
    assert sorted("Answer Bob." in p for p, _ in RecordingRunner.turns) == [False, True]
    assert sorted("Fix the map." in p for p, _ in RecordingRunner.turns) == [False, True]
    assert all(w["state"] == "working" for w in pool2.status().values())
    gate.set()
    await sessions2.drain()
    assert all(w["state"] == "idle" for w in pool2.status().values())
    assert await _bot(tmp_path, gate)[0].resume() == [], "finished jobs never resume again"


async def test_words_waiting_in_line_start_after_a_restart(tmp_path: Path, folders) -> None:
    sessions = FakeSessions()
    pool = WorkerPool(sessions, root=str(tmp_path / "s"), post=Posts(), usual=1)
    sessions.on_idle = pool.on_idle
    await pool.feed(folders["acme-email"], "Acme email", "Answer Bob.")
    assert await pool.feed(folders["shop"], "Shop", "New prices.") == "queued"

    after = FakeSessions()
    again = WorkerPool(after, root=str(tmp_path / "s"), post=Posts(), usual=1)
    after.on_idle = again.on_idle
    assert await again.resume() == ["Acme email"]
    assert after.started == [], "the busy one resumes in its own session"
    await after.finish(after.messages[0][0])
    assert [s["working_dir"] for s in after.started] == [folders["shop"]]
    assert "New prices." in after.started[0]["prompt"]


async def test_a_worker_whose_session_record_is_gone_starts_fresh_from_its_notes(
    tmp_path: Path, folders
) -> None:
    class Gone(FakeSessions):
        async def message(self, sid: int, prompt: str) -> None:
            raise RuntimeError(f"no hidden session {sid}")

    sessions = FakeSessions()
    pool = WorkerPool(sessions, root=str(tmp_path / "s"), post=Posts())
    await pool.feed(folders["acme-email"], "Acme email", "Answer Bob.")

    after = Gone()
    again = WorkerPool(after, root=str(tmp_path / "s"), post=Posts())
    assert await again.resume() == ["Acme email"]
    [started] = after.started
    assert started["working_dir"] == folders["acme-email"]
    assert "notes" in started["prompt"]


# -- the board: every kind of job, one line -----------------------------------------


async def test_the_board_resumes_workers_and_sorters_and_posts_one_line() -> None:
    lines = Lines()
    board = ResumeBoard(lines)

    async def workers() -> list[str]:
        return ["Acme email", "Blue Harbor"]

    async def sorters() -> list[str]:
        return ["sorting 2 of your messages"]

    board.add("workers", workers)
    board.add("sorters", sorters)
    assert await board.run_once() == ["Acme email", "Blue Harbor", "sorting 2 of your messages"]
    assert lines.sent == ["🔄 Back. Resumed: Acme email, Blue Harbor, sorting 2 of your messages"]
    assert await board.run_once() == [], "once per start"
    assert len(lines.sent) == 1


async def test_nothing_running_means_no_line() -> None:
    lines = Lines()
    board = ResumeBoard(lines)

    async def nothing() -> list[str]:
        return []

    board.add("workers", nothing)
    assert await board.run_once() == []
    assert lines.sent == []


async def test_one_kind_failing_never_stops_the_others_and_is_said() -> None:
    lines = Lines()
    board = ResumeBoard(lines)

    async def broken() -> list[str]:
        raise RuntimeError("database locked")

    async def workers() -> list[str]:
        return ["Blue Harbor"]

    board.add("sorters", broken)
    board.add("workers", workers)
    assert await board.run_once() == ["Blue Harbor"]
    [line] = lines.sent
    assert line.startswith("🔄 Back. Resumed: Blue Harbor")
    assert "could not resume: sorters" in line


# -- the bot: off by default, runs once when Discord is ready ------------------------


def _server(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, on: bool) -> Any:
    from claude_discord.ext.api_server import ApiServer

    monkeypatch.setenv("CCDB_ULTRAPLAN_THREAD_ID", "777")
    monkeypatch.setenv("CCDB_ULTRAPLAN_WORKERS", "on")
    monkeypatch.setenv("CCDB_ULTRAPLAN_WORKERS_DIR", str(tmp_path / "w"))
    if on:
        monkeypatch.setenv("CCDB_ULTRAPLAN_RESUME", "on")
    else:
        monkeypatch.delenv("CCDB_ULTRAPLAN_RESUME", raising=False)
    bot = MagicMock()
    ready = asyncio.Event()

    async def wait_until_ready() -> None:
        await ready.wait()

    bot.wait_until_ready = wait_until_ready
    server = ApiServer(repo=MagicMock(db_path=str(tmp_path / "n.db")), bot=bot)
    return server, ready


async def test_the_bot_resumes_workers_once_discord_is_ready(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, folders
) -> None:
    server, ready = _server(monkeypatch, tmp_path, on=True)
    # A worker that was busy when the last process died.
    before = FakeSessions()
    await WorkerPool(before, root=str(tmp_path / "w"), post=Posts()).feed(
        folders["blue-harbor"], "Blue Harbor", "Fix the map."
    )
    after = FakeSessions()
    lines = Lines()
    server.ultraplan_workers._pool = WorkerPool(after, root=str(tmp_path / "w"), post=Posts())
    server.ultraplan_resume.post = lines

    task = server.start_ultraplan_resume()
    assert task is not None
    await asyncio.sleep(0.01)
    assert lines.sent == [], "waits for Discord"
    ready.set()
    await task
    assert lines.sent == ["🔄 Back. Resumed: Blue Harbor"]
    assert [sid for sid, _ in after.messages] == [before.started[0]["sid"]]


async def test_off_the_bot_resumes_nothing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    server, _ = _server(monkeypatch, tmp_path, on=False)
    assert server.start_ultraplan_resume() is None


# -- check 1 findings: approved jobs, queued follow-ups, real sorter jobs ------------


async def test_a_job_woken_by_his_yes_resumes_after_a_restart(tmp_path: Path, folders) -> None:
    sessions = FakeSessions()
    pool = WorkerPool(sessions, root=str(tmp_path / "s"), post=Posts())
    sessions.on_idle = pool.on_idle
    await pool.feed(folders["acme-email"], "Acme email", "Answer Bob.")
    sid = sessions.started[0]["sid"]
    await pool.ask(sid, kind="yes", title="Send it?", what="Hi Bob")
    await sessions.finish(sid)
    assert (await pool.yes("yes"))["status"] == "approved"
    saved = json.loads((tmp_path / "s" / "workers.json").read_text())
    assert [w["busy"] for w in saved["workers"]] == [True], "sending the approved email"

    after = FakeSessions()
    assert await WorkerPool(after, root=str(tmp_path / "s"), post=Posts()).resume() == [
        "Acme email"
    ]
    assert [s for s, _ in after.messages] == [sid]


@pytest.mark.parametrize("clean", [True, False], ids=["clean restart", "hard kill"])
async def test_follow_up_words_waiting_for_a_busy_turn_survive_a_restart(
    tmp_path: Path, folders, clean: bool
) -> None:
    RecordingRunner.turns = []
    gate = asyncio.Event()
    pool, sessions, _ = _bot(tmp_path, gate)
    await pool.feed(folders["blue-harbor"], "Blue Harbor", "Fix the map.")
    await asyncio.sleep(0.01)
    # The runner can't steer: the words wait for the running turn.
    assert await pool.feed(folders["blue-harbor"], "Blue Harbor", "Also the legend.") == "fed"
    if clean:
        pool.stopping()
    for task in list(sessions._tasks.values()):
        task.cancel()
    await asyncio.gather(*sessions._tasks.values(), return_exceptions=True)
    RecordingRunner.turns = []

    gate2 = asyncio.Event()
    gate2.set()
    pool2, sessions2, _ = _bot(tmp_path, gate2)
    assert await pool2.resume() == ["Blue Harbor"]
    await sessions2.drain()
    prompts = [prompt for prompt, _ in RecordingRunner.turns]
    assert len(prompts) == 2
    assert "Fix the map." in prompts[0], "the unanswered task is sent again, word for word"
    assert "Also the legend." in prompts[1], "the accepted follow-up still arrives"
    assert all(s == "sess-1" for _, s in RecordingRunner.turns)


async def test_queued_words_are_saved_and_cleared_as_they_are_taken(tmp_path: Path) -> None:
    gate = asyncio.Event()
    sessions = HeadlessSessions(lambda b, m, sid, wd: RecordingRunner(gate), root=str(tmp_path))
    sid = await sessions.start(
        folder=str(tmp_path / "w" / "sessions"),
        title="w",
        prompt="first",
        working_dir=str(tmp_path),
        backend="claude",
        model="opus",
    )
    await asyncio.sleep(0.01)
    await sessions.message(sid, "second")
    record = json.loads((tmp_path / "w" / "sessions" / f"{sid}.json").read_text())
    assert record["queue"] == ["second"]
    gate.set()
    await sessions.drain()
    record = json.loads((tmp_path / "w" / "sessions" / f"{sid}.json").read_text())
    assert record["queue"] == []


def test_the_ledger_is_on_disk_while_the_job_runs(tmp_path: Path) -> None:
    ledger = JobLedger(tmp_path / "jobs.json")
    ledger.begin("sorter", "k", "Shop", {"pieces": [1, 2]})
    again = JobLedger(tmp_path / "jobs.json")
    [job] = again.open("sorter")
    assert (job.key, job.label, job.payload) == ("k", "Shop", {"pieces": [1, 2]})
    again.update("k", {"pieces": [1, 2], "done": [0]})
    assert JobLedger(tmp_path / "jobs.json").open("sorter")[0].payload["done"] == [0]
    again.end("k")
    assert JobLedger(tmp_path / "jobs.json").open("sorter") == []
    again.set_receipt("r1", {"status": "routed"})
    assert JobLedger(tmp_path / "jobs.json").receipt("r1") == {"status": "routed"}


async def test_a_sorter_hand_off_is_saved_before_any_piece_and_marked_per_piece(
    tmp_path: Path, folders
) -> None:
    sessions = FakeSessions()
    pool = WorkerPool(sessions, root=str(tmp_path / "s"), post=Posts())
    seen: list[list[Any]] = []
    real_feed = pool.feed

    async def feed(folder, project, words, *, small=False, piece=None):
        [job] = JobLedger(tmp_path / "s" / "jobs.json").open("handoff")
        seen.append(list(job.payload.get("done", [])))
        return await real_feed(folder, project, words, small=small, piece=piece)

    pool.feed = feed  # type: ignore[method-assign]
    pieces = [
        {"project": "Shop", "folder": folders["shop"], "text": "New prices."},
        {"project": "Blue Harbor", "folder": folders["blue-harbor"], "text": "Fix the map."},
    ]
    assert await pool.deliver("req-1", pieces) == ["started", "started"]
    assert seen == [[], [0]], "on disk before the first piece, each piece marked as it lands"
    assert pool.jobs.open("handoff") == []


async def test_a_hard_kill_mid_hand_off_delivers_only_the_rest_once(
    tmp_path: Path, folders
) -> None:
    sessions = FakeSessions()
    pool = WorkerPool(sessions, root=str(tmp_path / "s"), post=Posts())
    real_feed = pool.feed
    calls = 0

    async def dies_on_second(folder, project, words, *, small=False, piece=None):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise asyncio.CancelledError  # the process is killed here
        return await real_feed(folder, project, words, small=small, piece=piece)

    pool.feed = dies_on_second  # type: ignore[method-assign]
    pieces = [
        {"project": "Shop", "folder": folders["shop"], "text": "New prices."},
        {"project": "Blue Harbor", "folder": folders["blue-harbor"], "text": "Fix the map."},
    ]
    with pytest.raises(asyncio.CancelledError):
        await pool.deliver("req-1", pieces)

    after = FakeSessions()
    again = WorkerPool(after, root=str(tmp_path / "s"), post=Posts())
    assert await again.resume_deliveries() == ["your words for Blue Harbor"]
    assert [s["working_dir"] for s in after.started] == [folders["blue-harbor"]]
    assert "Fix the map." in after.started[0]["prompt"]
    assert again.jobs.open("handoff") == []
    receipt = again.jobs.receipt("req-1")
    assert receipt is not None and receipt["status"] == "routed"
    assert await again.resume_deliveries() == [], "never twice"


# -- the route: today's sorter hands pieces over through it ---------------------------

import tests.test_ultraplan as base  # noqa: E402
from tests.test_ultraplan import ACME_PIECE, EBAY_PIECE, RANT, ULTRA, _Fx  # noqa: E402

on = base.on
db_path = base.db_path
fx = base.fx


async def test_a_route_retried_after_a_restart_is_not_sent_twice(
    fx: _Fx, tmp_path: Path, folders, monkeypatch: pytest.MonkeyPatch
) -> None:
    from claude_discord.ultraplan import remember_source

    monkeypatch.setenv("CCDB_ULTRAPLAN_WORKERS", "on")
    root = tmp_path / "workers"
    ebay, acme = folders["ebay-bot"], folders["acme-email"]
    sessions = FakeSessions()
    fx.api.ultraplan_workers._pool = WorkerPool(sessions, root=str(root), post=Posts())
    await remember_source(fx.store, ULTRA, RANT)
    body = {
        "from_thread": str(ULTRA),
        "request_id": "sort-42",
        "pieces": [
            {"project": "eBay", "folder": str(ebay), "text": EBAY_PIECE},
            {"project": "Acme email", "folder": str(acme), "text": ACME_PIECE},
        ],
    }
    resp = await fx.client.post("/api/ultraplan/route", json=body)
    assert resp.status == 202, await resp.text()
    assert len(sessions.started) == 2

    # The bot restarts: memory is gone, the receipt is on disk.
    fx.api._ultraplan_receipts.clear()
    after = FakeSessions()
    fx.api.ultraplan_workers._pool = WorkerPool(after, root=str(root), post=Posts())
    resp = await fx.client.post("/api/ultraplan/route", json=body)
    assert resp.status == 200
    assert after.started == [] and after.messages == []


async def test_the_bot_resumes_workers_and_sorter_jobs_with_one_line(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, folders
) -> None:
    server, ready = _server(monkeypatch, tmp_path, on=True)
    before = FakeSessions()
    old = WorkerPool(before, root=str(tmp_path / "w"), post=Posts())
    await old.feed(folders["blue-harbor"], "Blue Harbor", "Fix the map.")
    old.jobs.begin(
        "handoff",
        "req-9",
        "Shop",
        {"pieces": [{"project": "Shop", "folder": folders["shop"], "text": "New prices."}]},
    )
    after = FakeSessions()
    lines = Lines()
    server.ultraplan_workers._pool = WorkerPool(after, root=str(tmp_path / "w"), post=Posts())
    server.ultraplan_resume.post = lines
    task = server.start_ultraplan_resume()
    ready.set()
    await task
    assert lines.sent == ["🔄 Back. Resumed: Blue Harbor, your words for Shop"]
    assert [s["working_dir"] for s in after.started] == [folders["shop"]]


# -- check 2 findings ----------------------------------------------------------------


def _bot_with(tmp: Path, make_runner) -> tuple[WorkerPool, HeadlessSessions]:
    holder: dict[str, WorkerPool] = {}

    async def on_idle(sid: int) -> None:
        await holder["pool"].on_idle(sid)

    root = str(tmp / "state")
    sessions = HeadlessSessions(make_runner, root=root, on_idle=on_idle)
    holder["pool"] = WorkerPool(sessions, root=root, post=Posts())
    return holder["pool"], sessions


async def _kill(sessions: HeadlessSessions, *, hard: bool = True) -> None:
    """SIGKILL: every task stops where it is; nothing after it runs, not even its
    ``finally`` blocks, so the disk keeps exactly what was written before the kill."""
    root = Path(sessions.root)
    before = {p: p.read_bytes() for p in root.rglob("*.json")}
    for task in list(sessions._tasks.values()):
        task.cancel()
    await asyncio.gather(*sessions._tasks.values(), return_exceptions=True)
    if not hard:
        return  # a clean shutdown: cancelled tasks ran their cleanup
    for path in root.rglob("*.json"):
        if path not in before:
            path.unlink()
    for path, data in before.items():
        path.write_bytes(data)


@pytest.mark.parametrize("clean", [True, False], ids=["clean restart", "hard kill"])
async def test_an_approved_job_resumes_while_another_yes_still_waits(
    tmp_path: Path, folders, clean: bool
) -> None:
    RecordingRunner.turns = []
    gate = asyncio.Event()
    pool, sessions = _bot_with(tmp_path, lambda b, m, sid, wd: RecordingRunner(gate))
    gate.set()
    await pool.feed(folders["acme-email"], "Acme email", "Answer Bob and Alice.")
    await sessions.drain()
    sid = pool.status()["Acme email"]["sid"]
    await pool.ask(sid, kind="yes", title="Send this email to Bob?", to="Bob", what="Hi Bob")
    await pool.ask(sid, kind="yes", title="Send this email to Alice?", to="Alice", what="Hi Al")
    gate.clear()
    assert (await pool.yes("yes send the one to Bob"))["status"] == "approved"
    await asyncio.sleep(0.01)
    assert sessions.is_running(sid), "sending Bob's email"
    if clean:
        pool.stopping()
    await _kill(sessions, hard=not clean)

    RecordingRunner.turns = []
    pool2, sessions2 = _bot_with(tmp_path, lambda b, m, sid, wd: RecordingRunner(gate))
    lines = Lines()
    board = ResumeBoard(lines)
    board.add("workers", pool2.resume)
    await board.run_once()
    assert lines.sent == ["🔄 Back. Resumed: Acme email"]
    assert pool2.status()["Acme email"]["state"] == "needs your yes", "Alice still waits"
    assert [len(pool2.waiting_yeses())] == [1]
    gate.set()
    await sessions2.drain()


async def test_a_hard_kill_before_the_first_turn_runs_keeps_the_task(
    tmp_path: Path, folders
) -> None:
    RecordingRunner.turns = []
    gate = asyncio.Event()
    pool, sessions = _bot_with(tmp_path, lambda b, m, sid, wd: RecordingRunner(gate))
    await pool.feed(folders["blue-harbor"], "Blue Harbor", "Fix the map.")
    await _kill(sessions)  # before the scheduled first turn ever ran
    assert RecordingRunner.turns == []

    gate.set()
    pool2, sessions2 = _bot_with(tmp_path, lambda b, m, sid, wd: RecordingRunner(gate))
    assert await pool2.resume() == ["Blue Harbor"]
    await sessions2.drain()
    prompts = [p for p, _ in RecordingRunner.turns]
    assert any("Fix the map." in p for p in prompts), "the task itself still arrives"


async def test_a_hard_kill_before_the_cli_answered_replays_the_words(
    tmp_path: Path, folders
) -> None:
    RecordingRunner.turns = []
    gate = asyncio.Event()
    pool, sessions = _bot_with(tmp_path, lambda b, m, sid, wd: RecordingRunner(gate, answers=False))
    await pool.feed(folders["blue-harbor"], "Blue Harbor", "Fix the map.")
    await asyncio.sleep(0.01)
    assert len(RecordingRunner.turns) == 1, "the turn started, the model never answered"
    await _kill(sessions)

    RecordingRunner.turns = []
    gate.set()
    pool2, sessions2 = _bot_with(tmp_path, lambda b, m, sid, wd: RecordingRunner(gate))
    assert await pool2.resume() == ["Blue Harbor"]
    await sessions2.drain()
    assert any("Fix the map." in p for p, _ in RecordingRunner.turns)


async def test_words_taken_from_the_queue_but_not_yet_answered_survive(
    tmp_path: Path, folders
) -> None:
    RecordingRunner.turns = []
    gate = asyncio.Event()
    made: list[RecordingRunner] = []
    first = asyncio.Event()

    def make(b, m, sid, wd):
        # First turn answers and finishes; the next one is killed before answering.
        runner = RecordingRunner(gate, answers=False) if made else RecordingRunner(first)
        made.append(runner)
        return runner

    pool, sessions = _bot_with(tmp_path, make)
    await pool.feed(folders["blue-harbor"], "Blue Harbor", "Fix the map.")
    await asyncio.sleep(0.01)
    await pool.feed(folders["blue-harbor"], "Blue Harbor", "Also the legend.")
    first.set()
    await asyncio.sleep(0.01)
    assert "Also the legend." in RecordingRunner.turns[-1][0], "taken from the queue"
    await _kill(sessions)

    RecordingRunner.turns = []
    gate.set()
    pool2, sessions2 = _bot_with(tmp_path, lambda b, m, sid, wd: RecordingRunner(gate))
    assert await pool2.resume() == ["Blue Harbor"]
    await sessions2.drain()
    assert any("Also the legend." in p for p, _ in RecordingRunner.turns)
    assert not any("Fix the map." in p for p, _ in RecordingRunner.turns), "answered: not again"


class SteerRunner(RecordingRunner):
    """A steerable CLI: steered words are written in; it echoes none before the kill."""

    def __init__(self, gate: asyncio.Event) -> None:
        super().__init__(gate)
        self.steered: list[str] = []

    async def steer(self, text: str) -> bool:
        self.steered.append(text)
        return True

    def untaken(self) -> list[str]:
        return list(self.steered)


async def test_steered_words_survive_a_hard_kill_before_the_cli_takes_them(
    tmp_path: Path, folders
) -> None:
    RecordingRunner.turns = []
    gate = asyncio.Event()
    runners: list[SteerRunner] = []

    def make(b, m, sid, wd):
        runners.append(SteerRunner(gate))
        return runners[-1]

    pool, sessions = _bot_with(tmp_path, make)
    await pool.feed(folders["blue-harbor"], "Blue Harbor", "Fix the map.")
    await asyncio.sleep(0.01)
    assert await pool.feed(folders["blue-harbor"], "Blue Harbor", "Also the legend.") == "fed"
    assert runners[0].steered, "went into the running CLI"
    await _kill(sessions)

    RecordingRunner.turns = []
    gate.set()
    pool2, sessions2 = _bot_with(tmp_path, lambda b, m, sid, wd: RecordingRunner(gate))
    assert await pool2.resume() == ["Blue Harbor"]
    await sessions2.drain()
    prompts = [p for p, _ in RecordingRunner.turns]
    # No real result before the kill: the task and the steered words, each once.
    assert sum("Also the legend." in p for p in prompts) == 1
    assert sum("Fix the map." in p for p in prompts) == 1


async def test_steered_words_the_cli_took_in_are_not_replayed(tmp_path: Path, folders) -> None:
    class Echoes(SteerRunner):
        def untaken(self) -> list[str]:
            return []  # the CLI echoed every steered message

    RecordingRunner.turns = []
    gate = asyncio.Event()
    runners: list[Echoes] = []

    def make(b, m, sid, wd):
        runners.append(Echoes(gate))
        return runners[-1]

    pool, sessions = _bot_with(tmp_path, make)
    await pool.feed(folders["blue-harbor"], "Blue Harbor", "Fix the map.")
    await asyncio.sleep(0.01)
    await pool.feed(folders["blue-harbor"], "Blue Harbor", "Also the legend.")
    # The CLI takes them in at its next step: an event arrives after the steer.
    gate.set()
    await sessions.drain()
    sid = pool.status()["Blue Harbor"]["sid"]
    record = json.loads(next((tmp_path / "state").glob(f"*/sessions/{sid}.json")).read_text())
    assert record["unanswered"] == [] and record["queue"] == []


# -- Casey's root fixes (5 Dec): answered only on a real result; exactly-once hand-off -----


class EndingRunner:
    """A CLI that ends its turn in a chosen way; records every prompt it got."""

    prompts: list[str] = []

    def __init__(self, how: str) -> None:
        self.how = how

    async def run(self, prompt: str, session_id: str | None = None):
        from claude_discord.claude.types import MessageType, StreamEvent

        EndingRunner.prompts.append(prompt)
        yield StreamEvent(message_type=MessageType.SYSTEM, session_id="sess-e")
        if self.how == "ok":
            yield StreamEvent(message_type=MessageType.ASSISTANT, text="Done it.")
            yield StreamEvent(message_type=MessageType.RESULT, is_complete=True, text="Done it.")
        elif self.how == "error result":
            yield StreamEvent(message_type=MessageType.ASSISTANT, text="Working")
            yield StreamEvent(
                message_type=MessageType.RESULT, is_complete=True, error="CLI exited 143"
            )
        elif self.how == "empty":
            yield StreamEvent(message_type=MessageType.RESULT, is_complete=True, text="")
        elif self.how == "exit error":
            yield StreamEvent(message_type=MessageType.ASSISTANT, text="Working")
            yield StreamEvent(message_type=MessageType.ASSISTANT, error="exit code 1")
        # "just ends": the stream stops with no result at all.


@pytest.mark.parametrize("how", ["error result", "empty", "exit error", "just ends"])
async def test_only_a_real_result_answers_a_prompt(tmp_path: Path, how: str) -> None:
    EndingRunner.prompts = []
    sessions = HeadlessSessions(lambda b, m, sid, wd: EndingRunner(how), root=str(tmp_path))
    sid = await sessions.start(
        folder=str(tmp_path / "w" / "sessions"),
        title="w",
        prompt="Go: fix the map",
        working_dir=str(tmp_path),
        backend="claude",
        model="opus",
    )
    await sessions.drain()
    assert sessions.unanswered(sid) == ["Go: fix the map"], how
    # A fresh process reads it back and sends exactly that prompt again.
    EndingRunner.prompts = []
    again = HeadlessSessions(lambda b, m, sid, wd: EndingRunner("ok"), root=str(tmp_path))
    assert await again.resend_unanswered(sid) is True
    await again.drain()
    assert EndingRunner.prompts == ["Go: fix the map"]
    assert again.unanswered(sid) == []


async def test_a_real_result_answers_it(tmp_path: Path) -> None:
    sessions = HeadlessSessions(lambda b, m, sid, wd: EndingRunner("ok"), root=str(tmp_path))
    sid = await sessions.start(
        folder=str(tmp_path / "w" / "sessions"),
        title="w",
        prompt="Go",
        working_dir=str(tmp_path),
        backend="claude",
        model="opus",
    )
    await sessions.drain()
    assert sessions.unanswered(sid) == []
    assert await sessions.resend_unanswered(sid) is False


async def test_unanswered_is_a_list_a_later_success_never_overwrites(tmp_path: Path) -> None:
    hows = iter(["error result", "ok"])
    gate = asyncio.Event()

    class Slow(EndingRunner):
        async def run(self, prompt, session_id=None):
            await gate.wait()
            async for event in super().run(prompt, session_id):
                yield event

    EndingRunner.prompts = []
    sessions = HeadlessSessions(lambda b, m, sid, wd: Slow(next(hows)), root=str(tmp_path))
    sid = await sessions.start(
        folder=str(tmp_path / "w" / "sessions"),
        title="w",
        prompt="Go",
        working_dir=str(tmp_path),
        backend="claude",
        model="opus",
    )
    await sessions.message(sid, "And the legend")
    gate.set()
    await sessions.drain()
    # "Go" failed, "And the legend" succeeded: "Go" is still owed, word for word.
    assert sessions.unanswered(sid) == ["Go"]


async def test_clean_shutdown_with_an_error_result_resends_the_go_prompt_verbatim(
    tmp_path: Path, folders
) -> None:
    EndingRunner.prompts = []
    gate = asyncio.Event()

    class Dies(EndingRunner):
        async def run(self, prompt, session_id=None):
            await gate.wait()  # the shutdown kills the CLI mid-job
            async for event in super().run(prompt, session_id):
                yield event

    pool, sessions = _bot_with(tmp_path, lambda b, m, sid, wd: Dies("error result"))
    await pool.feed(folders["blue-harbor"], "Blue Harbor", "Go: fix the map.")
    await asyncio.sleep(0.01)
    [go] = EndingRunner.prompts or [None]
    pool.stopping()  # clean shutdown: told first, then the CLI ends with an error result
    gate.set()
    await sessions.drain()
    [go] = EndingRunner.prompts
    assert "Go: fix the map." in go

    EndingRunner.prompts = []
    pool2, sessions2 = _bot_with(tmp_path, lambda b, m, sid, wd: EndingRunner("ok"))
    lines = Lines()
    board = ResumeBoard(lines)
    board.add("workers", pool2.resume)
    await board.run_once()
    await sessions2.drain()
    assert EndingRunner.prompts == [go], "the exact unanswered prompt, not a carry-on note"
    assert lines.sent == ["🔄 Back. Resumed: Blue Harbor"]


# -- exactly-once hand-off: a simulated SIGKILL between every write ---------------------


class Killed(BaseException):
    """The process dies here: nothing after this line runs."""


def _snapshot(root: Path) -> dict[Path, bytes]:
    return {p: p.read_bytes() for p in root.rglob("*.json")}


async def _die(sessions: HeadlessSessions, disk: dict[Path, bytes]) -> None:
    """Stop every task and put the disk back exactly as it was at the kill."""
    for task in list(sessions._tasks.values()):
        task.cancel()
    await asyncio.gather(*sessions._tasks.values(), return_exceptions=True)
    root = Path(sessions.root)
    for path in root.rglob("*.json"):
        if path not in disk:
            path.unlink()
    for path, data in disk.items():
        path.write_bytes(data)


PIECES = [
    {"project": "Shop", "folder": "", "text": "New prices."},
    {"project": "Blue Harbor", "folder": "", "text": "Fix the map."},
]


def _pieces(folders) -> list[dict[str, Any]]:
    return [
        {**PIECES[0], "folder": folders["shop"]},
        {**PIECES[1], "folder": folders["blue-harbor"]},
    ]


def _counts(prompts: list[str]) -> list[int]:
    return [sum(p["text"] in prompt for prompt in prompts) for p in PIECES]


async def _finish(tmp_path: Path) -> tuple[WorkerPool, list[str]]:
    """A fresh process: resume everything, let every turn succeed, return what ran."""
    EndingRunner.prompts = []
    pool, sessions = _bot_with(tmp_path, lambda b, m, sid, wd: EndingRunner("ok"))
    await pool.resume()
    await pool.resume_deliveries()
    await sessions.drain()
    return pool, list(EndingRunner.prompts)


def _arm(obj: Any, name: str, disk: dict[str, Any], *, after: bool, nth: int = 1) -> None:
    """Make ``obj.name`` kill the process on its ``nth`` call (before or after it runs)."""
    original = getattr(obj, name)
    calls = {"n": 0}
    root = Path(disk["root"])

    if asyncio.iscoroutinefunction(original):

        async def wrapped(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == nth and not after:
                disk["at"] = _snapshot(root)
                raise Killed
            result = await original(*args, **kwargs)
            if calls["n"] == nth and after:
                disk["at"] = _snapshot(root)
                raise Killed
            return result

    else:

        def wrapped(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == nth and not after:
                disk["at"] = _snapshot(root)
                raise Killed
            result = original(*args, **kwargs)
            if calls["n"] == nth and after:
                disk["at"] = _snapshot(root)
                raise Killed
            return result

    setattr(obj, name, wrapped)


BOUNDARIES = [
    # (where, what to break, after it ran?, which call)
    ("piece accepted, not yet handed to the session", "pool._send", False, 1),
    ("session has it, outbox not yet cleared", "sessions.start", True, 1),
    ("worker has it, job not yet marked", "jobs.update", False, 1),
    ("first piece marked, second not started", "jobs.update", True, 1),
    ("second piece accepted, not handed over", "pool._send", False, 2),
    ("second piece with the session, not marked", "sessions.start", True, 2),
    ("every piece marked, job not yet finished", "jobs.finish", False, 1),
    ("job finished with its receipt", "jobs.finish", True, 1),
]


@pytest.mark.parametrize(
    ("where", "target", "after", "nth"), BOUNDARIES, ids=[b[0] for b in BOUNDARIES]
)
async def test_a_kill_at_any_write_hands_each_piece_over_exactly_once(
    tmp_path: Path, folders, where: str, target: str, after: bool, nth: int
) -> None:
    gate = asyncio.Event()  # nothing in the first process ever gets a real result
    pool, sessions = _bot_with(tmp_path, lambda b, m, sid, wd: RecordingRunner(gate))
    owner = {"pool": pool, "sessions": sessions, "jobs": pool.jobs}[target.split(".")[0]]
    disk: dict[str, Any] = {"root": str(tmp_path / "state")}
    _arm(owner, target.split(".")[1], disk, after=after, nth=nth)
    with pytest.raises(Killed):
        await pool.deliver("req-1", _pieces(folders))
    await _die(sessions, disk["at"])

    pool2, prompts = await _finish(tmp_path)
    assert _counts(prompts) == [1, 1], where
    receipt = pool2.jobs.receipt("req-1")
    assert receipt is not None and receipt["status"] == "routed"
    assert pool2.jobs.open("handoff") == []
    # The sorter retries the same request: the saved receipt, nothing sent again.
    EndingRunner.prompts = []
    assert pool2.jobs.receipt("req-1") == receipt
    assert set(await pool2.deliver("req-1", _pieces(folders))) == {"already"}
    assert EndingRunner.prompts == []


async def test_a_kill_inside_resume_deliveries_still_hands_each_piece_over_once(
    tmp_path: Path, folders
) -> None:
    gate = asyncio.Event()
    pool, sessions = _bot_with(tmp_path, lambda b, m, sid, wd: RecordingRunner(gate))
    disk: dict[str, Any] = {"root": str(tmp_path / "state")}
    _arm(pool, "_send", disk, after=False, nth=1)  # dies before the first hand-over
    with pytest.raises(Killed):
        await pool.deliver("req-1", _pieces(folders))
    await _die(sessions, disk["at"])

    for target, after in (("_send", True), ("update", False), ("update", True)):
        # Second process: resume_deliveries itself is killed part way.
        pool2, sessions2 = _bot_with(tmp_path, lambda b, m, sid, wd: RecordingRunner(gate))
        disk = {"root": str(tmp_path / "state")}
        _arm(pool2 if target == "_send" else pool2.jobs, target, disk, after=after)
        try:
            await pool2.resume()  # the bot's start order: workers, then sorter hand-offs
            await pool2.resume_deliveries()
        except Killed:
            await _die(sessions2, disk["at"])
        else:
            await _die(sessions2, _snapshot(Path(disk["root"])))

    pool3, prompts = await _finish(tmp_path)
    assert _counts(prompts) == [1, 1]
    assert pool3.jobs.open("handoff") == []
    assert pool3.jobs.receipt("req-1") is not None


async def test_build_sessions_keep_their_old_clean_start(tmp_path: Path) -> None:
    """Ultrabuild's hidden sessions don't bring a failed prompt back into the next turn."""
    hows = iter(["error result", "ok"])
    EndingRunner.prompts = []
    sessions = HeadlessSessions(
        lambda b, m, sid, wd: EndingRunner(next(hows)), root=str(tmp_path), replay_unanswered=False
    )
    sid = await sessions.start(
        folder=str(tmp_path / "w" / "sessions"),
        title="w",
        prompt="Build it",
        working_dir=str(tmp_path),
        backend="claude",
        model="opus",
    )
    await sessions.drain()
    await sessions.message(sid, "Check failed: fix it")
    await sessions.drain()
    assert EndingRunner.prompts == ["Build it", "Check failed: fix it"]


def test_the_build_api_keeps_build_sessions_clean() -> None:
    import inspect

    from claude_discord.ext import ultrabuild_api

    assert "replay_unanswered=False" in inspect.getsource(ultrabuild_api)


# -- check findings: never stranded, always in their order -------------------------------


async def test_a_failed_turn_before_a_good_one_is_not_stranded(tmp_path: Path, folders) -> None:
    """First prompt errors, the queued second succeeds: the worker stays owed the first,
    so a restart (or its one retry) sends it again; it is never left idle with it."""
    hows = iter(["error result", "ok", "hang"])
    gate = asyncio.Event()
    hang = asyncio.Event()

    class Mixed(EndingRunner):
        async def run(self, prompt, session_id=None):
            if self.how == "hang":
                EndingRunner.prompts.append(prompt)
                await hang.wait()
                return
            await gate.wait()
            async for event in super().run(prompt, session_id):
                yield event

    EndingRunner.prompts = []
    pool, sessions = _bot_with(tmp_path, lambda b, m, sid, wd: Mixed(next(hows)))
    await pool.feed(folders["blue-harbor"], "Blue Harbor", "FIRST: fix the map.")
    await asyncio.sleep(0.01)
    await pool.feed(folders["blue-harbor"], "Blue Harbor", "SECOND: and the legend.")
    gate.set()
    await asyncio.sleep(0.05)
    # The first failed, the second worked: the worker retries the first, word for word.
    assert [("FIRST" in p, "SECOND" in p) for p in EndingRunner.prompts] == [
        (True, False),
        (False, True),
        (True, False),
    ]
    await _kill(sessions)  # killed while that retry runs

    EndingRunner.prompts = []
    pool2, sessions2 = _bot_with(tmp_path, lambda b, m, sid, wd: EndingRunner("ok"))
    assert await pool2.resume() == ["Blue Harbor"]
    await sessions2.drain()
    assert len(EndingRunner.prompts) == 1 and "FIRST: fix the map." in EndingRunner.prompts[0]
    assert pool2.status()["Blue Harbor"]["state"] == "idle"


async def test_owed_work_keeps_the_worker_busy_even_after_he_was_told_it_is_stuck(
    tmp_path: Path, folders
) -> None:
    EndingRunner.prompts = []
    pool, sessions = _bot_with(tmp_path, lambda b, m, sid, wd: EndingRunner("error result"))
    await pool.feed(folders["blue-harbor"], "Blue Harbor", "FIRST: fix the map.")
    await sessions.drain()  # fails, retried once, fails again: he is told
    saved = json.loads((tmp_path / "state" / "workers.json").read_text())
    assert [w["busy"] for w in saved["workers"]] == [True], "still owed: resumes on restart"

    EndingRunner.prompts = []
    pool2, sessions2 = _bot_with(tmp_path, lambda b, m, sid, wd: EndingRunner("ok"))
    assert await pool2.resume() == ["Blue Harbor"]
    await sessions2.drain()
    assert len(EndingRunner.prompts) == 1 and "FIRST: fix the map." in EndingRunner.prompts[0]


async def test_a_kill_with_a_correction_in_the_outbox_replays_in_his_order(
    tmp_path: Path, folders
) -> None:
    """FIRST is running (no result yet), SECOND (their correction) is saved in the outbox
    and the process dies before the session gets it: after the restart FIRST runs
    before SECOND, so the older words never undo the newer ones."""
    gate = asyncio.Event()
    pool, sessions = _bot_with(tmp_path, lambda b, m, sid, wd: RecordingRunner(gate))
    await pool.feed(folders["blue-harbor"], "Blue Harbor", "FIRST: make it blue.")
    await asyncio.sleep(0.01)
    disk: dict[str, Any] = {"root": str(tmp_path / "state")}
    _arm(pool, "_send", disk, after=False, nth=1)
    with pytest.raises(Killed):
        await pool.feed(folders["blue-harbor"], "Blue Harbor", "SECOND: no, make it red.")
    await _die(sessions, disk["at"])

    EndingRunner.prompts = []
    pool2, sessions2 = _bot_with(tmp_path, lambda b, m, sid, wd: EndingRunner("ok"))
    assert await pool2.resume() == ["Blue Harbor"]
    await sessions2.drain()
    order = [("FIRST" in p) - ("SECOND" in p) for p in EndingRunner.prompts]
    assert order == [1, -1], EndingRunner.prompts


async def test_new_words_come_after_older_unanswered_ones(tmp_path: Path) -> None:
    hows = iter(["error result", "ok", "ok"])
    EndingRunner.prompts = []
    sessions = HeadlessSessions(lambda b, m, sid, wd: EndingRunner(next(hows)), root=str(tmp_path))
    sid = await sessions.start(
        folder=str(tmp_path / "w" / "sessions"),
        title="w",
        prompt="FIRST",
        working_dir=str(tmp_path),
        backend="claude",
        model="opus",
    )
    await sessions.drain()
    await sessions.message(sid, "SECOND")
    await sessions.drain()
    assert EndingRunner.prompts == ["FIRST", "FIRST", "SECOND"]


# -- the hook for sorter jobs (planner decision, 5 Dec: option A) -----------------------
# The sorters part registers its own jobs; this part gives it the registry and proves a
# registered job of kind "sorter" resumes after a clean restart and a hard kill.


@pytest.mark.parametrize("clean", [True, False], ids=["clean restart", "hard kill"])
async def test_a_registered_sorter_job_resumes_and_is_in_the_one_line(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, folders, clean: bool
) -> None:
    # First process: a sorter job is saved while it runs, then the process stops.
    server, _ = _server(monkeypatch, tmp_path, on=True)
    server.ultraplan_workers._pool = WorkerPool(
        FakeSessions(), root=str(tmp_path / "w"), post=Posts(), jobs=server.ultraplan_jobs
    )
    server.ultraplan_jobs.begin("sorter", "msg-41", "sorting your message", {"seq": 41})
    disk = _snapshot(tmp_path / "w")
    if clean:
        server.prepare_shutdown()
    else:
        for path in (tmp_path / "w").rglob("*.json"):  # SIGKILL: only what was on disk
            path.write_bytes(disk[path])

    # Next process: the sorter part registers its resumer; the bot resumes once ready.
    server2, ready = _server(monkeypatch, tmp_path, on=True)
    server2.ultraplan_workers._pool = WorkerPool(
        FakeSessions(), root=str(tmp_path / "w"), post=Posts(), jobs=server2.ultraplan_jobs
    )
    ran: list[dict[str, Any]] = []

    async def sort_again(job) -> None:
        ran.append(job.payload)

    server2.register_ultraplan_job("sorter", sort_again)
    lines = Lines()
    server2.ultraplan_resume.post = lines
    task = server2.start_ultraplan_resume()
    ready.set()
    await task
    assert ran == [{"seq": 41}]
    assert lines.sent == ["🔄 Back. Resumed: sorting your message"]
    assert server2.ultraplan_jobs.open("sorter") == [], "done: never resumed twice"
    assert JobLedger(tmp_path / "w" / "jobs.json").open("sorter") == []


async def test_a_sorter_job_that_fails_to_resume_stays_saved_and_is_said(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    server, ready = _server(monkeypatch, tmp_path, on=True)
    server.ultraplan_jobs.begin("sorter", "msg-7", "sorting your message", {"seq": 7})

    async def broken(job) -> None:
        raise RuntimeError("model away")

    server.register_ultraplan_job("sorter", broken)
    lines = Lines()
    server.ultraplan_resume.post = lines
    task = server.start_ultraplan_resume()
    ready.set()
    await task
    [line] = lines.sent
    assert "could not resume: sorting your message" in line
    assert [j.key for j in JobLedger(tmp_path / "w" / "jobs.json").open("sorter")] == ["msg-7"]


async def test_workers_hand_offs_and_sorter_jobs_share_one_line_and_one_ledger(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, folders
) -> None:
    server, ready = _server(monkeypatch, tmp_path, on=True)
    before = FakeSessions()
    old = WorkerPool(before, root=str(tmp_path / "w"), post=Posts(), jobs=server.ultraplan_jobs)
    await old.feed(folders["blue-harbor"], "Blue Harbor", "Fix the map.")
    server.ultraplan_jobs.begin("sorter", "msg-9", "sorting your message", {"seq": 9})
    server.ultraplan_workers._pool = WorkerPool(
        FakeSessions(), root=str(tmp_path / "w"), post=Posts(), jobs=server.ultraplan_jobs
    )

    async def sort_again(job) -> None:
        return None

    server.register_ultraplan_job("sorter", sort_again)
    lines = Lines()
    server.ultraplan_resume.post = lines
    task = server.start_ultraplan_resume()
    ready.set()
    await task
    assert lines.sent == ["🔄 Back. Resumed: Blue Harbor, sorting your message"]


# -- check findings: truthful hand-off recovery, independent sorter jobs ---------------


async def test_a_hand_off_whose_worker_fails_to_start_is_not_called_resumed_and_retries(
    tmp_path: Path, folders
) -> None:
    EndingRunner.prompts = []
    starts = {"n": 0}

    def flaky(b, m, sid, wd):
        starts["n"] += 1
        if starts["n"] == 1:
            raise RuntimeError("CLI would not start")
        return EndingRunner("ok")

    pool, sessions = _bot_with(tmp_path, flaky)
    posts: list[str] = []

    async def post(text: str, files: list[str]) -> int:
        posts.append(text)
        return 1

    pool.post = post
    # A sorter's hand-off to Shop was cut off by the last restart.
    pool.jobs.begin(
        "handoff",
        "req-5",
        "Shop",
        {"pieces": [{"project": "Shop", "folder": folders["shop"], "text": "New prices."}]},
    )
    lines = Lines()
    board = ResumeBoard(lines)
    board.add("workers", pool.resume)
    board.add("handoffs", pool.resume_deliveries)
    await board.run_once()
    [line] = lines.sent
    assert "Resumed: your words for Shop" not in line
    assert "could not resume" in line and "Shop" in line, line
    receipt = pool.jobs.receipt("req-5")
    assert receipt is not None and receipt["status"] != "partly failed", "saved: never resent"
    assert EndingRunner.prompts == []

    # The bot's background check retries it by itself, and says so truthfully.
    await pool.check_quiet()
    await sessions.drain()
    assert len(EndingRunner.prompts) == 1 and "New prices." in EndingRunner.prompts[0]
    assert posts == ["🔄 Resumed: Shop"]
    await pool.check_quiet()
    await sessions.drain()
    assert len(EndingRunner.prompts) == 1, "once"


async def test_a_worker_that_cannot_start_on_resume_keeps_its_words(
    tmp_path: Path, folders
) -> None:
    gate = asyncio.Event()
    pool, sessions = _bot_with(tmp_path, lambda b, m, sid, wd: RecordingRunner(gate))
    disk: dict[str, Any] = {"root": str(tmp_path / "state")}
    _arm(pool, "_send", disk, after=False, nth=1)
    with pytest.raises(Killed):
        await pool.feed(folders["shop"], "Shop", "New prices.")
    await _die(sessions, disk["at"])

    def broken(b, m, sid, wd):
        raise RuntimeError("CLI would not start")

    pool2, _ = _bot_with(tmp_path, broken)
    result = await pool2.resume()
    assert "Shop" not in list(result)
    assert "Shop" in getattr(result, "failed", [])
    saved = json.loads((tmp_path / "state" / "workers.json").read_text())
    [worker] = saved["workers"]
    assert [item["prompt"] for item in worker["outbox"]][0].count("New prices.") == 1


async def test_saved_sorter_jobs_start_side_by_side_and_one_stuck_blocks_nothing(
    tmp_path: Path,
) -> None:
    ledger = JobLedger(tmp_path / "jobs.json")
    ledger.begin("sorter", "m1", "sorting message 1", {"seq": 1})
    ledger.begin("sorter", "m2", "sorting message 2", {"seq": 2})
    stuck = asyncio.Event()
    started: list[int] = []

    async def sort_again(job) -> None:
        started.append(job.payload["seq"])
        if job.payload["seq"] == 1:
            await stuck.wait()

    async def workers() -> list[str]:
        return ["Blue Harbor"]

    lines = Lines()
    board = ResumeBoard(lines, grace=0.05)
    board.add("workers", workers)
    board.add_jobs("sorter", lambda: ledger, sort_again)
    await asyncio.wait_for(board.run_once(), timeout=2)
    assert started == [1, 2], "the second never waits for the first"
    assert lines.sent == ["🔄 Back. Resumed: Blue Harbor, sorting message 1, sorting message 2"]
    assert [j.key for j in JobLedger(tmp_path / "jobs.json").open("sorter")] == ["m1"]
    stuck.set()
    await board.wait_jobs()
    assert JobLedger(tmp_path / "jobs.json").open("sorter") == []


async def test_a_sorter_job_failing_later_stays_saved_and_is_said(tmp_path: Path) -> None:
    ledger = JobLedger(tmp_path / "jobs.json")
    ledger.begin("sorter", "m1", "sorting message 1", {"seq": 1})
    later = asyncio.Event()

    async def sort_again(job) -> None:
        await later.wait()
        raise RuntimeError("model away")

    lines = Lines()
    board = ResumeBoard(lines, grace=0.05)
    board.add_jobs("sorter", lambda: ledger, sort_again)
    await board.run_once()
    assert lines.sent == ["🔄 Back. Resumed: sorting message 1"]
    later.set()
    await board.wait_jobs()
    assert lines.sent[-1] == "⚠️ Could not resume: sorting message 1 (kept for the next start)"
    assert [j.key for j in JobLedger(tmp_path / "jobs.json").open("sorter")] == ["m1"]
