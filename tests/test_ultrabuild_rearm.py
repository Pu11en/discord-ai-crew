"""A bot restart re-arms running builds' reminder timers.

Inbox, 8 Dec 2026 (Atlas): "after a bot restart, running builds' part timers aren't
re-armed, so a build cut by a restart (OOM 20:55) sat 'building' all night with no
alert. Re-arm at startup + ping."
"""

from __future__ import annotations

import asyncio
import datetime as dt
import os
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from tests.test_ultrabuild import FakeBridge, FakeGit, MemStore, engine_for, plan, tid


@pytest.fixture
def parts() -> tuple[FakeBridge, FakeGit, MemStore]:
    return FakeBridge(), FakeGit(), MemStore()


@pytest.mark.asyncio
async def test_restart_rearms_a_running_build_and_its_silent_part_gets_reminded(
    tmp_path: Path, parts: tuple[FakeBridge, FakeGit, MemStore]
) -> None:
    bridge, _, _ = parts
    start = dt.datetime(2026, 12, 8, 20, 0)
    before = engine_for(tmp_path, parts, part_timeout_minutes=60, stop_minutes=120)
    before.now = lambda: start
    _, out = await before.start(plan(tmp_path, parts=plan(tmp_path)["parts"][:1]))
    build_id = out["build"]["id"]
    form = int(tid(out["build"], "form"))
    before.close()  # the bot dies: its timers are gone

    # The restarted bot makes a fresh engine on the same store, hours later.
    after = engine_for(tmp_path, parts, part_timeout_minutes=60, stop_minutes=120)
    after.now = lambda: start + dt.timedelta(hours=8)
    assert build_id not in after._timers

    assert await after.rearm() == [build_id]
    assert build_id in after._timers
    loop = asyncio.get_running_loop()
    assert after._timers[build_id].when() - loop.time() <= 2  # overdue: checks right away

    await after.check_timeouts(build_id)
    assert bridge.messages[-1][0] == form and "no report yet" in bridge.messages[-1][1]
    after.close()


@pytest.mark.asyncio
async def test_rearm_skips_builds_that_are_not_running(
    tmp_path: Path, parts: tuple[FakeBridge, FakeGit, MemStore]
) -> None:
    engine = engine_for(tmp_path, parts)
    _, out = await engine.start(plan(tmp_path, parts=plan(tmp_path)["parts"][:1]))
    build = await engine.load(out["build"]["id"])
    assert build is not None
    build.state = "paused"
    await engine._save(build)
    engine.close()

    fresh = engine_for(tmp_path, parts)
    assert await fresh.rearm() == []
    assert not fresh._timers
    fresh.close()


@pytest.mark.asyncio
async def test_api_server_start_rearms_saved_builds(
    tmp_path: Path, parts: tuple[FakeBridge, FakeGit, MemStore], monkeypatch: Any
) -> None:
    from claude_discord.database.notification_repo import NotificationRepository
    from claude_discord.ext.api_server import ApiServer

    repo = NotificationRepository(str(tmp_path / "n.db"))
    await repo.init_db()
    bot = MagicMock()
    bot.wait_until_ready = MagicMock(side_effect=lambda: asyncio.sleep(0))
    api = ApiServer(repo=repo, bot=bot, default_channel_id=1, port=0)
    engine = api.ultrabuild.engine = engine_for(tmp_path, parts)
    called: list[bool] = []

    async def fake_rearm() -> list[str]:
        called.append(True)
        return []

    monkeypatch.setattr(engine, "rearm", fake_rearm)
    task = api.ultrabuild.start_rearm()
    assert task is not None
    await task
    assert called == [True]


@pytest.mark.asyncio
async def test_start_rearm_does_nothing_when_ultrabuild_is_off(
    tmp_path: Path, monkeypatch: Any
) -> None:
    from claude_discord.database.notification_repo import NotificationRepository
    from claude_discord.ext.api_server import ApiServer

    monkeypatch.delenv("CCDB_ULTRABUILD", raising=False)
    repo = NotificationRepository(str(tmp_path / "n.db"))
    await repo.init_db()
    api = ApiServer(repo=repo, bot=MagicMock(), default_channel_id=1, port=0)
    assert api.ultrabuild.start_rearm() is None


# -- picking parts up after a restart (build 20261209, restart-safe-builds) -------------
#
# Casey's need: a restart (8 Dec OOM 20:55, a clean restart 05:42) left a build showing
# 'building' all night with dead part sessions and no alert. With the pickup on
# (CCDB_ULTRABUILD_PICKUP) a part shown building or checking whose session no longer
# runs goes on in its own worktree at once; only a part that cannot go on alerts.


class RunningBridge(FakeBridge):
    """A bridge that can say whether a session is running (none after a restart)."""

    def __init__(self) -> None:
        super().__init__()
        self.running: set[int] = set()
        self.asked: list[int] = []

    async def session_running(self, thread_id: int) -> bool:
        self.asked.append(thread_id)
        return thread_id in self.running


@pytest.fixture
def live() -> tuple[RunningBridge, FakeGit, MemStore]:
    return RunningBridge(), FakeGit(), MemStore()


async def _one_part_build(
    tmp_path: Path, parts: tuple[Any, FakeGit, MemStore], *, worktree: bool = True
) -> tuple[str, int, str]:
    """A saved running build with one part 'building' (its old bot is gone)."""
    before = engine_for(tmp_path, parts, pickup=True)
    _, out = await before.start(plan(tmp_path, parts=plan(tmp_path)["parts"][:1]))
    build_id = out["build"]["id"]
    part = next(p for p in out["build"]["parts"] if p["name"] == "form")
    if worktree:
        os.makedirs(part["worktree"], exist_ok=True)
    before.close()
    return build_id, int(part["thread_id"]), part["worktree"]


@pytest.mark.asyncio
async def test_pickup_relaunches_a_building_part_whose_session_is_gone(
    tmp_path: Path, live: tuple[RunningBridge, FakeGit, MemStore]
) -> None:
    bridge, _, _ = live
    build_id, form, worktree = await _one_part_build(tmp_path, live)
    saved = await engine_for(tmp_path, live).load(build_id)
    assert saved is not None and saved.parts[0].state == "building"
    saved.parts[0].failed_checks = 1  # one failed check before the restart
    saved.parts[0].rounds = 1
    await engine_for(tmp_path, live)._save(saved)
    sessions_before = len(bridge.sessions)
    bridge.messages.clear()

    after = engine_for(tmp_path, live, pickup=True)
    assert await after.rearm() == [build_id]

    assert form in bridge.asked
    # Relaunched in the same session (its working folder is the part's worktree).
    to_form = [text for thread, text in bridge.messages if thread == form]
    assert len(to_form) == 1 and "ULTRABUILD-PROGRESS.md" in to_form[0]
    assert bridge.sessions[0]["working_dir"] == worktree
    assert len(bridge.sessions) == sessions_before  # no second session
    build = await after.load(build_id)
    assert build is not None
    part = build.parts[0]
    assert part.state == "building" and part.worktree == worktree
    assert part.failed_checks == 1 and part.rounds == 1  # no failed check counted
    assert part.since and not part.nudged  # its silence clock starts again now
    assert build_id in after._timers
    assert bridge.alerts == []  # a pickup that works sends Casey nothing
    after.close()


@pytest.mark.asyncio
async def test_pickup_starts_a_fresh_session_in_the_worktree_when_the_old_one_is_unreachable(
    tmp_path: Path, live: tuple[RunningBridge, FakeGit, MemStore]
) -> None:
    bridge, _, _ = live
    build_id, form, worktree = await _one_part_build(tmp_path, live)
    store_view = engine_for(tmp_path, live)
    saved = await store_view.load(build_id)
    assert saved is not None
    saved.parts[0].answer = "make the button blue"  # Casey's earlier answer
    await store_view._save(saved)

    async def gone(thread_id: int, prompt: str) -> None:
        raise RuntimeError("no such session")

    bridge.message_session = gone  # type: ignore[method-assign]
    after = engine_for(tmp_path, live, pickup=True)
    await after.rearm()
    after.close()

    assert len(bridge.sessions) == 2
    fresh = bridge.sessions[-1]
    assert fresh["working_dir"] == worktree
    assert "make the button blue" in fresh["prompt"]  # their answer is not lost
    assert "ULTRABUILD-PROGRESS.md" in fresh["prompt"]
    build = await after.load(build_id)
    assert build is not None and build.parts[0].state == "building"
    assert build.parts[0].thread_id == fresh["id"] != form
    assert bridge.alerts == []

    # A second restart: the note is not stacked up, their answer is still there.
    again = engine_for(tmp_path, live, pickup=True)
    await again.rearm()
    again.close()
    assert len(bridge.sessions) == 3
    brief = bridge.sessions[-1]["prompt"]
    assert "make the button blue" in brief and brief.count("The bot restarted") == 1


@pytest.mark.asyncio
async def test_pickup_leaves_a_part_whose_session_is_running_alone(
    tmp_path: Path, live: tuple[RunningBridge, FakeGit, MemStore]
) -> None:
    bridge, _, _ = live
    build_id, form, _ = await _one_part_build(tmp_path, live)
    bridge.running.add(form)
    sessions_before = len(bridge.sessions)
    bridge.messages.clear()

    after = engine_for(tmp_path, live, pickup=True)
    assert await after.rearm() == [build_id]

    assert form in bridge.asked
    assert len(bridge.sessions) == sessions_before  # no second session started
    assert [m for m in bridge.messages if m[0] == form] == []  # not even a message
    build = await after.load(build_id)
    assert build is not None and build.parts[0].state == "building"
    assert build.parts[0].thread_id == form
    assert bridge.alerts == []
    after.close()


@pytest.mark.asyncio
async def test_pickup_resumes_a_checking_part_whose_checker_is_gone(
    tmp_path: Path, live: tuple[RunningBridge, FakeGit, MemStore]
) -> None:
    from tests.test_ultrabuild import built

    bridge, _, _ = live
    build_id, form, worktree = await _one_part_build(tmp_path, live)
    engine = engine_for(tmp_path, live, pickup=True)
    _, out = await built(engine, build_id, "form", str(form))
    checker = int(tid(out["build"], "form", "check_thread_id"))
    engine.close()
    sessions_before = len(bridge.sessions)
    bridge.messages.clear()

    after = engine_for(tmp_path, live, pickup=True)
    await after.rearm()

    assert checker in bridge.asked
    to_checker = [text for thread, text in bridge.messages if thread == checker]
    assert len(to_checker) == 1 and "restarted" in to_checker[0]
    assert len(bridge.sessions) == sessions_before
    build = await after.load(build_id)
    assert build is not None
    part = build.parts[0]
    assert part.state == "checking" and part.check_thread_id == checker
    assert part.failed_checks == 0 and part.rounds == 0
    assert bridge.alerts == []
    after.close()


@pytest.mark.asyncio
async def test_pickup_alerts_once_when_a_parts_worktree_is_gone(
    tmp_path: Path, live: tuple[RunningBridge, FakeGit, MemStore]
) -> None:
    bridge, _, _ = live
    build_id, form, _ = await _one_part_build(tmp_path, live, worktree=False)
    sessions_before = len(bridge.sessions)
    bridge.messages.clear()

    after = engine_for(tmp_path, live, pickup=True)
    await after.rearm()

    assert len(bridge.alerts) == 1
    text = bridge.alerts[0][0]
    assert "Booking page" in text and "form" in text
    assert "restart" in text and "folder" in text
    assert str(build_id) not in text and "/" not in text.replace("**", "")  # no ids or paths
    assert [m for m in bridge.messages if m[0] == form] == []
    assert len(bridge.sessions) == sessions_before
    build = await after.load(build_id)
    assert build is not None and build.parts[0].state == "stopped"
    after.close()

    # A second restart does not ping again.
    again = engine_for(tmp_path, live, pickup=True)
    await again.rearm()
    assert len(bridge.alerts) == 1
    again.close()


@pytest.mark.asyncio
async def test_pickup_is_off_by_default(
    tmp_path: Path, live: tuple[RunningBridge, FakeGit, MemStore]
) -> None:
    bridge, _, _ = live
    build_id, form, _ = await _one_part_build(tmp_path, live)
    bridge.messages.clear()

    after = engine_for(tmp_path, live)
    assert await after.rearm() == [build_id]
    assert bridge.asked == [] and bridge.messages == []
    after.close()


def test_pickup_flag_reads_the_environment(monkeypatch: Any) -> None:
    from claude_discord.ultrabuild import UltrabuildConfig

    monkeypatch.delenv("CCDB_ULTRABUILD_PICKUP", raising=False)
    assert UltrabuildConfig.from_env().pickup is False
    monkeypatch.setenv("CCDB_ULTRABUILD_PICKUP", "on")
    assert UltrabuildConfig.from_env().pickup is True


@pytest.mark.asyncio
async def test_discord_bridge_says_whether_a_session_is_running(tmp_path: Path) -> None:
    from claude_discord.ext.ultrabuild_api import DiscordBuildBridge
    from claude_discord.ultrabuild import UltrabuildConfig

    server = MagicMock()
    cog = MagicMock()
    cog._active_runners = {111: object()}
    server.bot.cogs.get = lambda name: cog if name == "ClaudeChatCog" else None
    server._is_running = lambda tid: tid in cog._active_runners
    bridge = DiscordBuildBridge(server, UltrabuildConfig(worktree_root=str(tmp_path)))
    assert await bridge.session_running(111) is True
    assert await bridge.session_running(222) is False
    # A hidden build session: none runs after a restart.
    assert bridge.headless is not None
    hidden = bridge.headless.new_id()
    assert await bridge.session_running(hidden) is False


@pytest.mark.asyncio
async def test_quiet_build_part_goes_on_in_its_hidden_session_after_a_restart(
    tmp_path: Path,
) -> None:
    """Live setup (quiet builds): the real hidden-session store and bridge. The restarted
    bot's pickup runs a new turn in the same hidden session, in the part's worktree."""
    from claude_discord.claude.types import MessageType, StreamEvent
    from claude_discord.ext.ultrabuild_api import DiscordBuildBridge
    from claude_discord.ultrabuild import UltrabuildEngine
    from tests.test_ultrabuild import config
    from tests.test_ultrabuild_quiet import FakeRunner, quiet_server

    turns: list[dict[str, Any]] = []  # own record: FakeRunner.turns is shared

    class Runner(FakeRunner):
        async def run(self, prompt: str, session_id: str | None = None) -> Any:
            turns.append({"prompt": prompt, "thread_id": self.thread_id})
            yield StreamEvent(message_type=MessageType.SYSTEM, session_id="sess-abc")
            yield StreamEvent(message_type=MessageType.ASSISTANT, text="carried on")
            yield StreamEvent(message_type=MessageType.RESULT, is_complete=True)

    runners: list[Runner] = []
    store = MemStore()
    server, cog, alerts = quiet_server(store)

    def make(backend: str, model: str, thread_id: int) -> Runner:
        runners.append(Runner(thread_id, "", None))
        return runners[-1]

    cog._factory.build.side_effect = make
    cfg = config(tmp_path, quiet=True, alerts_channel_id=77, pickup=True)
    bridge = DiscordBuildBridge(server, cfg)
    engine = UltrabuildEngine(store, bridge, FakeGit(), cfg)
    _, out = await engine.start(plan(tmp_path, parts=plan(tmp_path)["parts"][:1]))
    build_id = out["build"]["id"]
    sid = int(tid(out["build"], "form"))
    worktree = next(p["worktree"] for p in out["build"]["parts"] if p["name"] == "form")
    os.makedirs(worktree, exist_ok=True)
    assert bridge.headless is not None
    await bridge.headless.drain()
    engine.close()  # the bot dies: the hidden session's turn and the timers are gone
    turns_before = len(turns)

    new_bridge = DiscordBuildBridge(server, cfg)  # the restarted bot
    assert await new_bridge.session_running(sid) is False
    after = UltrabuildEngine(store, new_bridge, FakeGit(), cfg)
    assert await after.rearm() == [build_id]
    assert new_bridge.headless is not None
    await new_bridge.headless.drain()

    assert len(turns) == turns_before + 1
    turn = turns[-1]
    assert turn["thread_id"] == sid  # the same hidden session, not a second one
    assert "ULTRABUILD-PROGRESS.md" in turn["prompt"]
    assert runners[-1].working_dir == worktree
    cog.spawn_session.assert_not_called()
    alerts.send.assert_not_called()  # a pickup that works sends Casey nothing
    build = await after.load(build_id)
    assert build is not None and build.parts[0].state == "building"
    assert build.parts[0].thread_id == sid
    after.close()
