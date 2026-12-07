"""Fixed-rule stop / go on reach the real work: hidden workers, their sessions, builds."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import discord
import pytest

from claude_discord.ultrabuild import BuildState, PartState
from claude_discord.ultrabuild_headless import HeadlessSessions
from claude_discord.ultraplan_workers import WorkerPool
from tests.test_ultrabuild import FakeBridge, FakeGit, MemStore, engine_for, plan
from tests.test_ultrabuild_quiet import FakeRunner, maker
from tests.test_ultraplan_workers import FakeSessions as _Sessions
from tests.test_ultraplan_workers import Posts


class FakeSessions(_Sessions):
    """Worker sessions that can be stopped with their work kept."""

    def __init__(self) -> None:
        super().__init__()
        self.paused: list[int] = []
        self.owed: dict[int, bool] = {}
        self.resent: list[int] = []

    async def pause(self, sid: int) -> bool:
        if sid not in self.running:
            return False
        self.running.discard(sid)
        self.paused.append(sid)
        self.owed[sid] = True
        return True

    async def resend_unanswered(self, sid: int) -> bool:
        if not self.owed.pop(sid, False):
            return False
        self.resent.append(sid)
        self.running.add(sid)
        return True


# -- hidden sessions: a stopped turn keeps its prompt --------------------------------


@pytest.mark.asyncio
async def test_hidden_session_pause_keeps_the_work(tmp_path: Path) -> None:
    gate = asyncio.Event()
    sessions = HeadlessSessions(maker(gate), root=str(tmp_path))
    sid = await sessions.start(
        folder=str(tmp_path / "s"),
        title="worker",
        prompt="build the intro",
        working_dir=str(tmp_path),
        backend="claude",
        model="opus",
    )
    await asyncio.sleep(0.05)
    assert sessions.is_running(sid)
    assert await sessions.pause(sid)
    assert not sessions.is_running(sid)
    assert sessions.unanswered(sid) == ["build the intro"], "the cut-off prompt is kept"
    assert not await sessions.pause(sid), "nothing runs now"
    # Go on: the kept prompt goes again, word for word.
    gate.set()
    assert await sessions.resend_unanswered(sid)
    await sessions.drain()
    assert [t["prompt"] for t in FakeRunner.turns] == ["build the intro", "build the intro"]
    assert sessions.unanswered(sid) == []


# -- workers ----------------------------------------------------------------------


@pytest.fixture
def pool(tmp_path: Path) -> tuple[WorkerPool, FakeSessions, dict[str, str]]:
    folders = {}
    for name in ("acme-email", "blue-harbor"):
        (tmp_path / name).mkdir()
        folders[name] = str(tmp_path / name)
    sessions = FakeSessions()
    p = WorkerPool(sessions, root=str(tmp_path / "state"), post=Posts())
    sessions.on_idle = p.on_idle
    return p, sessions, folders


@pytest.mark.asyncio
async def test_stop_one_worker_keeps_the_others(pool: Any) -> None:
    p, sessions, f = pool
    await p.feed(f["acme-email"], "Acme email", "draft the reply")
    await p.feed(f["blue-harbor"], "Blue harbor", "cut the video")
    assert await p.stop(f["acme-email"]) == ["Acme email"]
    email = p._workers[f["acme-email"]]
    six = p._workers[f["blue-harbor"]]
    assert sessions.paused == [email.sid]
    assert sessions.is_running(six.sid), "the other project keeps working"
    assert email.paused and email.busy, "its work is kept and owed"
    # A restart does not quietly pick a stopped worker back up.
    await p.resume()
    assert not sessions.is_running(email.sid)
    assert await p.go_on(f["acme-email"]) == ["Acme email"]
    assert sessions.resent == [email.sid] and sessions.is_running(email.sid)


@pytest.mark.asyncio
async def test_stop_everything_and_go_on(pool: Any) -> None:
    p, sessions, f = pool
    await p.feed(f["acme-email"], "Acme email", "draft")
    await p.feed(f["blue-harbor"], "Blue harbor", "cut")
    assert sorted(await p.stop(None)) == ["Acme email", "Blue harbor"]
    assert not sessions.running
    assert sorted(await p.go_on(None)) == ["Acme email", "Blue harbor"]
    assert len(sessions.running) == 2


@pytest.mark.asyncio
async def test_new_words_wait_while_a_worker_is_stopped(pool: Any) -> None:
    p, sessions, f = pool
    await p.feed(f["blue-harbor"], "Blue harbor", "cut")
    await p.stop(f["blue-harbor"])
    await p.feed(f["blue-harbor"], "Blue harbor", "and add music")
    assert p._workers[f["blue-harbor"]].paused, "only go on picks it back up"


# -- builds -----------------------------------------------------------------------


class StoppingBridge(FakeBridge):
    def __init__(self) -> None:
        super().__init__()
        self.stopped: list[int] = []

    async def stop_session(self, thread_id: int) -> bool:
        self.stopped.append(thread_id)
        return True


@pytest.mark.asyncio
async def test_stop_pauses_only_that_projects_build_and_go_on_resumes(tmp_path: Path) -> None:
    bridge, git, store = StoppingBridge(), FakeGit(), MemStore()
    engine = engine_for(tmp_path, (bridge, git, store))
    mine = tmp_path / "mine"
    other = tmp_path / "other"
    mine.mkdir()
    other.mkdir()
    status, a = await engine.start(plan(tmp_path, project_dir=str(mine), title="Mine"))
    assert status == 201
    status, b = await engine.start(plan(tmp_path, project_dir=str(other), title="Other", key="k2"))
    assert status == 201
    a_id, b_id = a["build"]["id"], b["build"]["id"]
    a_threads = [int(p["thread_id"]) for p in a["build"]["parts"] if p["thread_id"]]
    assert a_threads

    assert await engine.hold(str(mine)) == ["Mine"]
    held = await engine.load(a_id)
    other_build = await engine.load(b_id)
    assert held is not None and other_build is not None
    assert held.state == BuildState.PAUSED and held.held
    assert other_build.state == BuildState.RUNNING, "the other project's build keeps going"
    assert sorted(bridge.stopped) == sorted(a_threads)
    # Work kept: the parts are still mid-build with their worktrees and sessions.
    assert all(p.state == PartState.BUILDING for p in held.parts)
    assert not any("usage limit" in text for text, _ in bridge.alerts)
    assert "stopped by you" in engine.jog_line(held)

    before = len(bridge.messages)
    assert await engine.go_on(str(mine)) == ["Mine"]
    back = await engine.load(a_id)
    assert back is not None and back.state == BuildState.RUNNING and not back.held
    told = [t for t, _ in bridge.messages[before:]]
    assert sorted(told) == sorted(a_threads), "each stopped session is told to carry on"


@pytest.mark.asyncio
async def test_stop_everything_pauses_every_build(tmp_path: Path) -> None:
    bridge, git, store = StoppingBridge(), FakeGit(), MemStore()
    engine = engine_for(tmp_path, (bridge, git, store))
    (tmp_path / "x").mkdir()
    (tmp_path / "y").mkdir()
    await engine.start(plan(tmp_path, project_dir=str(tmp_path / "x"), title="X"))
    await engine.start(plan(tmp_path, project_dir=str(tmp_path / "y"), title="Y", key="k2"))
    assert sorted(await engine.hold(None)) == ["X", "Y"]
    assert all(b.state == BuildState.PAUSED for b in await engine.list_builds())
    assert sorted(await engine.go_on(None)) == ["X", "Y"]
    assert all(b.state == BuildState.RUNNING for b in await engine.list_builds())


# -- wired into the bot: a Discord message goes straight there, no turn -----------------

ULTRAPLAN = 777001
PROJECTS_CATEGORY = 555


class _Work:
    def __init__(self, folders: list[str]) -> None:
        self.folders = folders
        self.delivered: list[tuple[str, str, str]] = []
        self.stopped: list[str | None] = []

    def projects(self) -> list[str]:
        return self.folders

    async def stop(self, folder: str | None) -> list[str]:
        self.stopped.append(folder)
        return ["its worker"]

    async def go_on(self, folder: str | None) -> list[str]:
        return []

    async def deliver(self, folder: str, words: str, *, key: str) -> bool:
        self.delivered.append((folder, words, key))
        return True


@pytest.fixture
def wired(monkeypatch: pytest.MonkeyPatch) -> Any:
    from claude_discord import ultraplan_rules
    from claude_discord.ultraplan_rules import FixedRules
    from tests.test_ultraplan_rules import FakeCards

    monkeypatch.setenv("CCDB_ULTRAPLAN_FIXED_RULES", "on")
    monkeypatch.setenv("CCDB_ULTRAPLAN_THREAD_ID", str(ULTRAPLAN))
    monkeypatch.setenv("CCDB_PROJECT_CHANNELS", "on")
    monkeypatch.setenv("CCDB_PROJECTS_CATEGORY_ID", str(PROJECTS_CATEGORY))
    work = _Work(["/p/blue-harbor", "/p/acme-email-system"])
    cards = FakeCards({"q372": ["/p/acme-email-system"]})
    rules = FixedRules(cards, work)
    ultraplan_rules.register(rules)
    yield SimpleNamespace(work=work, cards=cards)
    ultraplan_rules.register(None)


def _cog() -> Any:
    from claude_discord.cogs.claude_chat import ClaudeChatCog

    bot = MagicMock()
    bot.channel_id = 999
    repo = MagicMock()
    repo.get = AsyncMock(return_value=None)
    return ClaudeChatCog(bot=bot, repo=repo, runner=MagicMock(), channel_ids={ULTRAPLAN})


def _message(text: str, channel_id: int, *, name: str = "ultraplan", category: int = 0) -> Any:
    msg = MagicMock(spec=discord.Message)
    msg.id = 1_578_800_000_000_000_001
    msg.author = MagicMock()
    msg.author.bot = False
    msg.author.id = 42
    msg.type = discord.MessageType.default
    channel = MagicMock(spec=discord.TextChannel)
    channel.id = channel_id
    channel.name = name
    channel.category_id = category
    channel.send = AsyncMock()
    msg.channel = channel
    msg.content = text
    msg.attachments = []
    msg.add_reaction = AsyncMock()
    return msg


async def _send(cog: Any, msg: Any) -> tuple[AsyncMock, AsyncMock]:
    with (
        patch.object(cog, "_handle_new_conversation", AsyncMock()) as new,
        patch.object(cog, "_handle_thread_reply", AsyncMock()) as reply,
        patch.object(cog, "_handle_ultraplan_channel", AsyncMock()) as sorter,
        patch.object(cog, "_run_claude", AsyncMock()) as model,
    ):
        await cog.on_message(msg)
    for never in (new, reply, model):
        never.assert_not_awaited()
    return sorter, model


@pytest.mark.asyncio
async def test_card_answer_in_ultraplan_needs_no_turn(wired: Any) -> None:
    cog = _cog()
    msg = _message("372 A", ULTRAPLAN)
    sorter, _ = await _send(cog, msg)
    sorter.assert_not_awaited()
    assert wired.cards.answered == [("q372", "/p/acme-email-system", ("A",))]
    msg.channel.send.assert_awaited_once()
    assert "Card 372 → A" in msg.channel.send.await_args.args[0]


@pytest.mark.asyncio
async def test_stop_in_ultraplan_needs_no_turn(wired: Any) -> None:
    cog = _cog()
    await _send(cog, _message("stop blue harbor", ULTRAPLAN))
    assert wired.work.stopped == ["/p/blue-harbor"]


@pytest.mark.asyncio
async def test_project_channel_message_goes_to_that_projects_worker(wired: Any) -> None:
    cog = _cog()
    msg = _message("shorter intro please", 4242, name="🎬-blue-harbor", category=PROJECTS_CATEGORY)
    await _send(cog, msg)
    assert wired.work.delivered == [("/p/blue-harbor", "shorter intro please", str(msg.id))]
    msg.add_reaction.assert_awaited_once()


@pytest.mark.asyncio
async def test_off_by_default_nothing_changes(monkeypatch: pytest.MonkeyPatch) -> None:
    from claude_discord.cogs.claude_chat import ultraplan_fixed_rules_answered

    monkeypatch.setenv("CCDB_ULTRAPLAN_THREAD_ID", str(ULTRAPLAN))
    assert not await ultraplan_fixed_rules_answered(_message("372 A", ULTRAPLAN))


# -- check 1 findings ---------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_piece_arriving_after_stop_does_not_restart_the_worker(pool: Any) -> None:
    """Finding 3: only 'go on' picks a stopped project back up."""
    p, sessions, f = pool
    await p.feed(f["acme-email"], "Acme email", "draft the reply")
    await p.stop(f["acme-email"])
    email = p._workers[f["acme-email"]]
    # A sorter piece that was in flight before the stop lands now.
    assert await p.feed(f["acme-email"], "Acme email", "and cc Bob", piece="s1") == "queued"
    assert email.paused and not sessions.is_running(email.sid)
    assert email.pending == ["and cc Bob"]
    await p.go_on(f["acme-email"])
    assert not email.paused and sessions.is_running(email.sid)
    assert any("and cc Bob" in text for _, text in sessions.messages)


@pytest.mark.asyncio
async def test_stop_everything_also_stops_a_budget_paused_build(tmp_path: Path) -> None:
    """Finding 2: a build paused at its budget still has a part running."""
    bridge, git, store = StoppingBridge(), FakeGit(), MemStore()
    engine = engine_for(tmp_path, (bridge, git, store))
    status, made = await engine.start(plan(tmp_path, budget_runs=1))
    assert status == 201
    build = await engine.load(made["build"]["id"])
    assert build is not None and build.state == BuildState.PAUSED
    live = [p.thread_id for p in build.parts if p.state == PartState.BUILDING]
    assert live
    assert await engine.hold(None) == ["Booking page"]
    assert bridge.stopped == live
    before = len(bridge.messages)
    assert await engine.go_on(None) == ["Booking page"]
    back = await engine.load(build.id)
    assert back is not None and back.state == BuildState.PAUSED and not back.held
    assert [t for t, _ in bridge.messages[before:]] == live


# -- check 2 findings ---------------------------------------------------------------


@pytest.mark.asyncio
async def test_stop_before_the_first_piece_holds_new_work(pool: Any) -> None:
    """Finding 1: a stopped project with no worker yet does not start on a late piece."""
    p, sessions, f = pool
    await p.stop(f["acme-email"])
    assert await p.feed(f["acme-email"], "Acme email", "late piece", piece="s1") == "queued"
    assert sessions.started == []
    await p.go_on(f["acme-email"])
    assert len(sessions.started) == 1 and "late piece" in sessions.started[0]["prompt"]


@pytest.mark.asyncio
async def test_stop_after_the_last_job_finished_holds_new_work(pool: Any) -> None:
    p, sessions, f = pool
    await p.feed(f["blue-harbor"], "Blue harbor", "cut")
    sid = p._workers[f["blue-harbor"]].sid
    await sessions.finish(sid)
    await p.stop(f["blue-harbor"])
    before = len(sessions.messages)
    assert await p.feed(f["blue-harbor"], "Blue harbor", "more", piece="s2") == "queued"
    assert len(sessions.messages) == before and not sessions.is_running(sid)


@pytest.mark.asyncio
async def test_stop_everything_holds_projects_that_have_no_worker_yet(
    pool: Any, tmp_path: Path
) -> None:
    p, sessions, f = pool
    await p.stop(None)
    assert await p.feed(f["blue-harbor"], "Blue harbor", "new", piece="s3") == "queued"
    assert sessions.started == []
    # Remembered across a restart.
    again = WorkerPool(sessions, root=str(tmp_path / "state"), post=Posts())
    assert await again.feed(f["acme-email"], "Acme email", "x", piece="s4") == "queued"
    await again.go_on(None)
    assert len(sessions.started) == 2


@pytest.mark.asyncio
async def test_main_chat_fallback_confirms_only_once_the_message_is_posted() -> None:
    """Finding 5: with workers off, a relay that fails before posting is not 'told'."""
    from claude_discord.ext.ultraplan_rules_api import LiveWork

    thread = MagicMock(spec=discord.Thread)
    thread.id = 31
    cog = MagicMock()

    async def broken(thread: Any, text: str, **kw: Any) -> None:
        raise RuntimeError("delivery failed")

    async def works(thread: Any, text: str, *, posted_sink: Any = None, **kw: Any) -> None:
        await posted_sink(["9"])
        await asyncio.sleep(3600)  # the turn itself runs long; delivery is already confirmed

    server = MagicMock()
    server.ultraplan_workers.enabled.return_value = False
    server.bot.cogs.get.return_value = cog
    server.bot.get_channel.return_value = thread
    live = LiveWork(server)
    with patch("claude_discord.ext.ultraplan_rules_api.find_main", AsyncMock(return_value=31)):
        cog.deliver_relayed_message = broken
        assert await live.deliver("/p/blue-harbor", "hi", key="k1") is False
        cog.deliver_relayed_message = works
        assert await asyncio.wait_for(live.deliver("/p/blue-harbor", "hi", key="k2"), 1) is True
    for task in list(live._tasks):
        task.cancel()


@pytest.mark.asyncio
async def test_switch_over_go_back_sends_channel_words_to_the_project_chat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Switch-over: with 'go back' (or outside the trial) words skip the hidden worker."""
    from claude_discord.ext.ultraplan_rules_api import LiveWork

    thread = MagicMock(spec=discord.Thread)
    thread.id = 31
    cog = MagicMock()

    async def works(thread: Any, text: str, *, posted_sink: Any = None, **kw: Any) -> None:
        await posted_sink(["9"])

    cog.deliver_relayed_message = works
    pool = MagicMock()
    pool.feed = AsyncMock(return_value="fed")
    server = MagicMock()
    server.ultraplan_workers.enabled.return_value = True
    server.ultraplan_workers.pool.return_value = pool
    server.bot.cogs.get.return_value = cog
    server.bot.get_channel.return_value = thread
    live = LiveWork(server)
    monkeypatch.setenv("CCDB_ULTRAPLAN_SWITCHED", "acme-email-system")
    with patch("claude_discord.ext.ultraplan_rules_api.find_main", AsyncMock(return_value=31)):
        assert await live.deliver("/p/acme-email-system", "hi", key="k1") is True
        pool.feed.assert_awaited_once()
        assert await asyncio.wait_for(live.deliver("/p/blue-harbor", "hi", key="k2"), 1) is True
        monkeypatch.setenv("CCDB_ULTRAPLAN_GO_BACK", "on")
        assert await asyncio.wait_for(live.deliver("/p/acme-email-system", "x", key="k3"), 1)
    assert pool.feed.await_count == 1, "only the trial project, before go back, used the worker"
    for task in list(live._tasks):
        task.cancel()
