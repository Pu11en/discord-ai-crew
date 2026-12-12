"""Quiet builds: hidden part/check/merge sessions, a Builds note on the Deck, easy Alerts."""

from __future__ import annotations

import asyncio
import datetime as dt
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiohttp.test_utils import TestClient, TestServer

from claude_discord.claude.types import MessageType, StreamEvent
from claude_discord.ext.ultrabuild_api import DiscordBuildBridge
from claude_discord.ultrabuild import Build, UltrabuildConfig, UltrabuildEngine
from claude_discord.ultrabuild_headless import HeadlessSessions, is_headless_id
from claude_discord.ultrabuild_progress import (
    BUILDS_HEADING,
    progress_note,
    write_builds_note,
)
from tests.test_ultrabuild import (
    PLANNING,
    FakeBridge,
    FakeGit,
    MemStore,
    built,
    check,
    config,
    engine_for,
    plan,
    tid,
)


class FakeRunner:
    """A CLI runner stand-in: records each turn and answers with a session id."""

    turns: list[dict[str, Any]] = []

    def __init__(self, thread_id: int, working_dir: str, gate: asyncio.Event | None = None):
        self.thread_id = thread_id
        self.working_dir = working_dir
        self.gate = gate

    async def run(self, prompt: str, session_id: str | None = None) -> AsyncIterator[StreamEvent]:
        FakeRunner.turns.append(
            {"prompt": prompt, "session_id": session_id, "thread_id": self.thread_id}
        )
        yield StreamEvent(message_type=MessageType.SYSTEM, session_id="sess-abc")
        if self.gate is not None:
            await self.gate.wait()
        yield StreamEvent(message_type=MessageType.ASSISTANT, text=f"did: {prompt[:20]}")
        yield StreamEvent(message_type=MessageType.RESULT, is_complete=True)


@pytest.fixture(autouse=True)
def _reset_turns() -> None:
    FakeRunner.turns = []


def maker(gate: asyncio.Event | None = None) -> Any:
    def make(backend: str, model: str, session: int, working_dir: str) -> FakeRunner:
        return FakeRunner(session, working_dir, gate)

    return make


# -- hidden sessions ------------------------------------------------------------


@pytest.mark.asyncio
async def test_hidden_session_runs_keeps_a_transcript_and_resumes(tmp_path: Path) -> None:
    sessions = HeadlessSessions(maker(), root=str(tmp_path))
    folder = tmp_path / "b1" / "sessions"
    sid = await sessions.start(
        folder=str(folder),
        title="build form (Booking page)",
        prompt="Build the form",
        working_dir=str(tmp_path),
        backend="claude",
        model="opus",
    )
    assert sessions.owns(sid) and is_headless_id(sid)
    assert not is_headless_id(110000000000000210)  # a real Discord thread id
    await sessions.drain()
    assert FakeRunner.turns == [{"prompt": "Build the form", "session_id": None, "thread_id": sid}]
    log = next(folder.glob(f"*{sid}.md")).read_text()
    assert "Build the form" in log and "did: Build the form" in log

    await sessions.message(sid, "Fix the findings")
    await sessions.drain()
    assert FakeRunner.turns[-1]["session_id"] == "sess-abc"  # the same conversation

    # After a bot restart the session is found again from its saved record.
    again = HeadlessSessions(maker(), root=str(tmp_path))
    await again.message(sid, "One more")
    await again.drain()
    assert FakeRunner.turns[-1] == {
        "prompt": "One more",
        "session_id": "sess-abc",
        "thread_id": sid,
    }

    await again.close(sid, "passed its check")
    assert "passed its check" in next(folder.glob(f"*{sid}.md")).read_text()
    with pytest.raises(RuntimeError):
        await again.message(sid, "too late")
    with pytest.raises(RuntimeError):
        await again.message(123456789012345, "never started")


@pytest.mark.asyncio
async def test_a_message_during_a_turn_waits_for_it(tmp_path: Path) -> None:
    gate = asyncio.Event()
    sessions = HeadlessSessions(maker(gate), root=str(tmp_path))
    sid = await sessions.start(
        folder=str(tmp_path / "b" / "sessions"),
        title="check form",
        prompt="Check it",
        working_dir=str(tmp_path),
        backend="claude",
        model="opus",
    )
    await asyncio.sleep(0)
    await sessions.message(sid, "Reminder")
    assert len(FakeRunner.turns) == 1  # not a second process at the same time
    gate.set()
    await sessions.drain()
    assert [t["prompt"] for t in FakeRunner.turns] == ["Check it", "Reminder"]


# -- the bridge in quiet mode -------------------------------------------------------


def quiet_server(store: MemStore) -> tuple[MagicMock, MagicMock, MagicMock]:
    cog = MagicMock()
    cog.spawn_session = AsyncMock()
    cog.deliver_relayed_message = AsyncMock()
    cog._factory.build.side_effect = lambda backend, model, thread_id: FakeRunner(
        thread_id, "", None
    )
    alerts = MagicMock()
    alerts.send = AsyncMock()
    server = MagicMock()
    server.bot.cogs.get.return_value = cog
    server.bot.get_channel.return_value = alerts
    server.settings_repo = store
    server.lifecycle.close = AsyncMock()
    server._post_to_parent = AsyncMock()
    server._record_thread_metadata = AsyncMock()
    server._update_goal_card = AsyncMock()
    server._goal_locks = {}
    return server, cog, alerts


@pytest.mark.asyncio
async def test_practice_build_makes_no_discord_threads(tmp_path: Path) -> None:
    """Works when: 0 new threads; only the start notice, one Alerts ping and the Jog line."""
    store = MemStore()
    server, cog, alerts = quiet_server(store)
    cfg = config(tmp_path, quiet=True, alerts_channel_id=77)
    bridge = DiscordBuildBridge(server, cfg)
    engine = UltrabuildEngine(store, bridge, FakeGit(), cfg)
    _, out = await engine.start(plan(tmp_path))
    build = out["build"]
    assert bridge.headless is not None
    # A session reports only after it ran (in real use): let each turn finish first,
    # or a part that passes closes its session before that session's turn started.
    await bridge.headless.drain()
    for name in ("form", "texts", "admin"):
        _, out = await built(engine, build["id"], name, tid(build, name))
        build = out["build"]
    await bridge.headless.drain()
    for name in ("form", "texts", "admin"):
        _, out = await check(engine, build["id"], name, tid(build, name, "check_thread_id"))
        build = out["build"]
    await bridge.headless.drain()
    await asyncio.sleep(0)

    assert build["state"] == "finished"
    cog.spawn_session.assert_not_called()  # no thread for any part, checker or merge
    server.lifecycle.close.assert_not_called()
    # "Build started" plus one line per part that passed (q427 A, 7 Dec).
    assert server._post_to_parent.await_count == 4
    assert "Build started" in server._post_to_parent.await_args_list[0].args[1]
    assert alerts.send.await_count == 1
    server._update_goal_card.assert_awaited()
    # Six hidden sessions ran (3 builders, 3 checkers), each with its own id in its env.
    assert len(FakeRunner.turns) == 6
    assert all(is_headless_id(t["thread_id"]) for t in FakeRunner.turns)
    # Their transcripts stay in the build folder.
    logs = list((Path(cfg.worktree_root) / build["id"] / "sessions").glob("*.md"))
    assert len(logs) == 6
    # The planning chat (a real thread) is still woken the normal way.
    cog.deliver_relayed_message.assert_awaited()
    engine.close()


@pytest.mark.asyncio
async def test_quiet_off_keeps_threads(tmp_path: Path) -> None:
    store = MemStore()
    server, cog, _ = quiet_server(store)
    thread = MagicMock(id=555)
    thread.name = "build form"
    cog.spawn_session.return_value = thread
    bridge = DiscordBuildBridge(server, config(tmp_path))
    import discord

    channel = MagicMock(spec=discord.TextChannel)
    server.bot.get_channel.return_value = channel
    server.default_channel_id = 1
    build = Build(id="b", title="t", project_dir=str(tmp_path), planning_thread_id=9, parts=[])
    got = await bridge.start_session(
        build=build, title="build form", prompt="p", working_dir="/x", backend="claude", model="o"
    )
    assert got == 555
    cog.spawn_session.assert_awaited_once()


def test_quiet_is_off_by_default(monkeypatch: Any) -> None:
    monkeypatch.delenv("CCDB_ULTRABUILD_QUIET", raising=False)
    assert UltrabuildConfig.from_env().quiet is False
    monkeypatch.setenv("CCDB_ULTRABUILD_QUIET", "on")
    monkeypatch.setenv("CCDB_DECK_HOME", "/tmp/deck")
    cfg = UltrabuildConfig.from_env()
    assert cfg.quiet is True and cfg.deck_home == "/tmp/deck"


# -- progress: the Deck's Builds note and GET /api/builds ------------------------------


class ProgressBridge(FakeBridge):
    def __init__(self) -> None:
        super().__init__()
        self.progress: list[str] = []

    async def show_progress(self, build: Build, text: str) -> None:
        self.progress.append(text)


@pytest.mark.asyncio
async def test_mid_build_progress_lists_each_part_state_and_minutes(tmp_path: Path) -> None:
    bridge = ProgressBridge()
    engine = UltrabuildEngine(MemStore(), bridge, FakeGit(), config(tmp_path, quiet=True))
    start = dt.datetime(2026, 12, 4, 18, 0)
    engine.now = lambda: start
    _, out = await engine.start(
        plan(
            tmp_path,
            parts=[
                *plan(tmp_path)["parts"],
                {"name": "later", "goal": "g", "works_when": ["w"], "after": ["form"]},
            ],
        )
    )
    build = out["build"]
    engine.now = lambda: start + dt.timedelta(minutes=12)
    _, out = await built(engine, build["id"], "form", tid(build, "form"))
    note = bridge.progress[-1]
    assert note.startswith(BUILDS_HEADING)
    assert "**" in note and "\n" in note
    assert "form: being checked, 12 min" in note
    assert "texts: building, 12 min" in note
    assert "later: waiting to start" in note
    assert "Booking page" in note
    # The timer keeps the minutes fresh while nothing reports.
    engine.now = lambda: start + dt.timedelta(minutes=20)
    await engine.refresh_progress(build["id"])
    assert "texts: building, 20 min" in bridge.progress[-1]
    engine.close()


@pytest.mark.asyncio
async def test_progress_counts_minutes_until_a_part_is_done(tmp_path: Path) -> None:
    bridge = ProgressBridge()
    engine = UltrabuildEngine(MemStore(), bridge, FakeGit(), config(tmp_path))
    start = dt.datetime(2026, 12, 4, 18, 0)
    engine.now = lambda: start
    _, out = await engine.start(plan(tmp_path, parts=plan(tmp_path)["parts"][:1]))
    build = out["build"]
    engine.now = lambda: start + dt.timedelta(minutes=5)
    _, out = await built(engine, build["id"], "form", tid(build, "form"))
    engine.now = lambda: start + dt.timedelta(minutes=9)
    _, out = await check(engine, build["id"], "form", tid(out["build"], "form", "check_thread_id"))
    saved = await engine.load(build["id"])
    assert saved is not None
    later = start + dt.timedelta(hours=3)
    assert "form: done, 9 min" in progress_note(saved, later)
    engine.close()


def _deck(home: Path, project: Path, sid: str, created: str, **state: Any) -> Path:
    from claude_discord.deck_status import deck_key, project_root

    folder = home / "sessions" / deck_key(project_root(project)) / sid
    folder.mkdir(parents=True)
    body = {"topic": "plans", "created": created, "questions": [{"id": "q1"}], **state}
    (folder / "state.json").write_text(json.dumps(body))
    return folder / "state.json"


def test_builds_note_goes_on_the_projects_deck_tab(tmp_path: Path) -> None:
    home, project = tmp_path / "deck", tmp_path / "proj"
    project.mkdir()
    old = _deck(home, project, "s1", "2026-12-01T00:00", note="old note")
    lead = _deck(home, project, "s2", "2026-12-03T00:00", note="**Build started**\nwaiting on you")
    _deck(home, project, "s3", "2026-12-04T00:00", note="done", finished="2026-12-04")

    block = f"{BUILDS_HEADING}\n**Build: X**\n• form: building, 3 min"
    assert write_builds_note(str(home), str(project), block) is True
    data = json.loads(lead.read_text())
    assert data["note"] == "**Build started**\nwaiting on you\n\n" + block
    assert data["questions"] == [{"id": "q1"}]  # nothing else changes
    assert json.loads(old.read_text())["note"] == "old note"
    # The next update replaces the Builds section, never stacks it.
    block2 = f"{BUILDS_HEADING}\n**Build: X**\n• form: done, 9 min"
    write_builds_note(str(home), str(project), block2)
    assert json.loads(lead.read_text())["note"] == "**Build started**\nwaiting on you\n\n" + block2
    # No Deck tab for the project: nothing is made up.
    other = tmp_path / "other"
    other.mkdir()
    assert write_builds_note(str(home), str(other), block) is False
    assert write_builds_note(str(tmp_path / "nohome"), str(project), block) is False


@pytest.mark.asyncio
async def test_bridge_writes_the_note_only_when_quiet_and_a_deck_is_set(tmp_path: Path) -> None:
    home, project = tmp_path / "deck", tmp_path / "proj"
    project.mkdir()
    lead = _deck(home, project, "s1", "2026-12-03T00:00", note="plan")
    build = Build(id="b", title="t", project_dir=str(project), planning_thread_id=9, parts=[])
    server, _, _ = quiet_server(MemStore())
    await DiscordBuildBridge(server, config(tmp_path, deck_home=str(home))).show_progress(
        build, f"{BUILDS_HEADING}\nx"
    )
    assert json.loads(lead.read_text())["note"] == "plan"  # quiet off: untouched
    await DiscordBuildBridge(
        server, config(tmp_path, quiet=True, deck_home=str(home))
    ).show_progress(build, f"{BUILDS_HEADING}\nx")
    assert json.loads(lead.read_text())["note"] == f"plan\n\n{BUILDS_HEADING}\nx"


@pytest.fixture
async def http(tmp_path: Path) -> AsyncIterator[tuple[TestClient, Any]]:
    from claude_discord.database.notification_repo import NotificationRepository
    from claude_discord.ext.api_server import ApiServer

    repo = NotificationRepository(str(tmp_path / "n.db"))
    await repo.init_db()
    api = ApiServer(repo=repo, bot=MagicMock(), default_channel_id=1)
    client = TestClient(TestServer(api.app))
    await client.start_server()
    yield client, api
    await client.close()


@pytest.mark.asyncio
async def test_get_builds_answers_hows_the_build(
    http: tuple[TestClient, Any], tmp_path: Path
) -> None:
    client, api = http
    engine = api.ultrabuild.engine = engine_for(tmp_path, (FakeBridge(), FakeGit(), MemStore()))
    resp = await client.post("/api/builds", json=plan(tmp_path))
    build = (await resp.json())["build"]
    data = (await (await client.get("/api/builds")).json())["builds"][0]
    assert [p["name"] for p in data["parts"]] == ["form", "texts", "admin"]
    assert data["parts"][0]["state"] == "building" and data["parts"][0]["minutes"] == 0
    assert "form: building" in data["progress"]
    one = await (await client.get(f"/api/builds/{build['id']}")).json()
    assert "texts: building" in one["progress"]
    engine.close()


# -- the Alerts message ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_alerts_read_in_easy_words_with_a_bold_headline(tmp_path: Path) -> None:
    bridge = FakeBridge()
    engine = UltrabuildEngine(MemStore(), bridge, FakeGit(), config(tmp_path))
    _, out = await engine.start(plan(tmp_path, parts=plan(tmp_path)["parts"][:1]))
    build = out["build"]
    _, out = await built(engine, build["id"], "form", tid(build, "form"))
    await check(engine, build["id"], "form", tid(out["build"], "form", "check_thread_id"))
    ((text, _),) = bridge.alerts
    headline, *rest = text.split("\n")
    assert headline.startswith("**") and headline.endswith("**")
    assert "finished" in headline.lower() and "Booking page" in headline
    assert rest and len(text) < 300
    assert "ultrabuild/" not in text and "branch" not in text  # no jargon
    notice = bridge.notices[0][1]
    assert notice.startswith("**") and "\n" in notice
    assert notice.split("\n")[0].count("**") == 2
    assert bridge.notices[0][0] == PLANNING
    engine.close()


# -- quiet build messages: only pass / needs them / finished (q427 A) ------------


class NewsBridge(FakeBridge):
    """Records posts to the #builds channel too."""

    def __init__(self) -> None:
        super().__init__()
        self.builds_posts: list[str] = []

    async def builds_post(self, text: str) -> bool:
        self.builds_posts.append(text)
        return True


def _said(bridge: FakeBridge) -> int:
    """Every message Casey could see: planning notices, Alerts pings, #builds posts."""
    return len(bridge.notices) + len(bridge.alerts) + len(getattr(bridge, "builds_posts", []))


async def _surprise(engine: UltrabuildEngine, build: dict[str, Any], name: str, why: str) -> Any:
    from tests.test_ultrabuild import tok

    return await engine.report(
        build["id"],
        {
            "part": name,
            "kind": "surprise",
            "thread_id": tid(build, name),
            "token": await tok(engine, build["id"], name),
            "summary": why,
            "cards": [f"{why}: A yes, B no (pick A)"],
        },
    )


def _one_part(tmp_path: Path) -> dict[str, Any]:
    return plan(tmp_path, parts=plan(tmp_path)["parts"][:1])


@pytest.mark.asyncio
async def test_table_pass_fixable_stop_surprise_and_finished(tmp_path: Path) -> None:
    bridge, git, store = FakeBridge(), FakeGit(), MemStore()
    engine = UltrabuildEngine(store, bridge, git, config(tmp_path))
    _, out = await engine.start(plan(tmp_path))
    build = out["build"]
    base = _said(bridge)  # "Build started"

    # A part stopped on fixable findings: no message, one build-log event.
    _, out = await built(engine, build["id"], "form", tid(build, "form"))
    before = len((await engine.load(build["id"])).events)  # type: ignore[union-attr]
    await check(engine, build["id"], "form", tid(out["build"], "form", "check_thread_id"), "fail")
    after = (await engine.load(build["id"])).events  # type: ignore[union-attr]
    assert _said(bridge) == base
    assert len(after) == before + 1 and "failed check 1" in after[-1]

    # A part passed: one message.
    _, out = await built(engine, build["id"], "form", tid(build, "form"))
    await check(engine, build["id"], "form", tid(out["build"], "form", "check_thread_id"))
    assert _said(bridge) == base + 1
    assert "form" in bridge.notices[-1][1] and "passed" in bridge.notices[-1][1]

    # A surprise: one message.
    await _surprise(engine, build, "texts", "the text service costs money")
    assert _said(bridge) == base + 2

    # Build finished: one message (a fresh one-part build).
    bridge2 = FakeBridge()
    engine2 = UltrabuildEngine(MemStore(), bridge2, FakeGit(), config(tmp_path / "two"))
    _, out = await engine2.start(_one_part(tmp_path))
    b2 = out["build"]
    _, out = await built(engine2, b2["id"], "form", tid(b2, "form"))
    bridge2.notices.clear()
    await check(engine2, b2["id"], "form", tid(out["build"], "form", "check_thread_id"))
    said = [t for _, t in bridge2.notices] + [t for t, _ in bridge2.alerts]
    assert sum("finished" in t for t in said) == 1
    assert sum("passed its check" in t for t in said) == 1
    assert _said(bridge2) == 2  # the part's pass and the build's finish


@pytest.mark.asyncio
async def test_same_surprise_three_times_pings_once_a_new_kind_pings_again(
    tmp_path: Path,
) -> None:
    bridge, store = FakeBridge(), MemStore()
    engine = UltrabuildEngine(store, bridge, FakeGit(), config(tmp_path))
    _, out = await engine.start(_one_part(tmp_path))
    build = out["build"]
    for _ in range(3):
        status, _ = await _surprise(engine, build, "form", "the form needs a paid plugin")
        assert status == 200
        await engine.resume(build["id"], {"part": "form", "note": "A"})
    assert len(bridge.alerts) == 1
    await _surprise(engine, build, "form", "Impossible: the hosting cannot run offline")
    assert len(bridge.alerts) == 2


@pytest.mark.asyncio
async def test_fixable_check_failures_send_no_alerts(tmp_path: Path) -> None:
    bridge = FakeBridge()
    engine = UltrabuildEngine(MemStore(), bridge, FakeGit(), config(tmp_path, max_check_rounds=2))
    _, out = await engine.start(_one_part(tmp_path))
    build = out["build"]
    for _ in range(2):  # the second failure stops the part (no question for them)
        _, out = await built(engine, build["id"], "form", tid(build, "form"))
        await check(
            engine, build["id"], "form", tid(out["build"], "form", "check_thread_id"), "fail"
        )
    assert (await engine.load(build["id"])).part("form").state == "stopped"  # type: ignore[union-attr]
    assert bridge.alerts == []
    assert len(bridge.notices) == 1  # only "Build started"


@pytest.mark.asyncio
async def test_builds_channel_gets_pass_and_finished_planning_keeps_started(
    tmp_path: Path,
) -> None:
    bridge = NewsBridge()
    engine = UltrabuildEngine(MemStore(), bridge, FakeGit(), config(tmp_path, builds_channel_id=55))
    _, out = await engine.start(_one_part(tmp_path))
    build = out["build"]
    assert "Build started" in bridge.notices[0][1] and not bridge.builds_posts
    _, out = await built(engine, build["id"], "form", tid(build, "form"))
    await check(engine, build["id"], "form", tid(out["build"], "form", "check_thread_id"))
    assert any("passed" in p for p in bridge.builds_posts)
    assert not any("passed its check" in t for _, t in bridge.notices)
    assert any("finished" in p for p in bridge.builds_posts)
    assert any("finished" in t for _, t in bridge.notices)  # and the planning chat
    assert len(bridge.alerts) == 1  # Alerts keeps the finished ping


@pytest.mark.asyncio
async def test_questions_stay_in_planning_with_a_builds_channel(tmp_path: Path) -> None:
    bridge = NewsBridge()
    engine = UltrabuildEngine(MemStore(), bridge, FakeGit(), config(tmp_path, builds_channel_id=55))
    _, out = await engine.start(_one_part(tmp_path))
    await _surprise(engine, out["build"], "form", "the form needs a paid plugin")
    assert bridge.messages[-1][0] == PLANNING and "paid plugin" in bridge.messages[-1][1]
    assert not bridge.builds_posts


@pytest.mark.asyncio
async def test_without_builds_channel_pass_goes_to_planning(tmp_path: Path) -> None:
    bridge = NewsBridge()
    engine = UltrabuildEngine(MemStore(), bridge, FakeGit(), config(tmp_path))
    _, out = await engine.start(_one_part(tmp_path))
    build = out["build"]
    _, out = await built(engine, build["id"], "form", tid(build, "form"))
    await check(engine, build["id"], "form", tid(out["build"], "form", "check_thread_id"))
    assert not bridge.builds_posts
    assert any("passed" in t for _, t in bridge.notices)


def test_builds_channel_setting_from_env(monkeypatch: Any) -> None:
    monkeypatch.delenv("CCDB_BUILDS_CHANNEL_ID", raising=False)
    assert UltrabuildConfig.from_env().builds_channel_id is None
    monkeypatch.setenv("CCDB_BUILDS_CHANNEL_ID", "1234")
    assert UltrabuildConfig.from_env().builds_channel_id == 1234


@pytest.mark.asyncio
async def test_bridge_builds_post_sends_to_the_channel_without_pings(tmp_path: Path) -> None:
    channel = MagicMock()
    channel.send = AsyncMock()
    server = MagicMock()
    server.bot.get_channel.return_value = channel
    bridge = DiscordBuildBridge(server, config(tmp_path, builds_channel_id=55))
    assert await bridge.builds_post("✅ form passed") is True
    server.bot.get_channel.assert_called_with(55)
    args, kwargs = channel.send.call_args
    assert args[0] == "✅ form passed"
    assert kwargs["allowed_mentions"].everyone is False
    assert await DiscordBuildBridge(server, config(tmp_path)).builds_post("x") is False


@pytest.mark.asyncio
async def test_rephrased_same_question_pings_once_impossible_is_another_kind(
    tmp_path: Path,
) -> None:
    """Check 1: the same problem in new words is still one ping per part and kind."""
    bridge = FakeBridge()
    engine = UltrabuildEngine(MemStore(), bridge, FakeGit(), config(tmp_path))
    _, out = await engine.start(_one_part(tmp_path))
    build = out["build"]
    for why in (
        "the form needs a paid plugin, approve it?",
        "A paid plugin is needed for the form; may I buy it?",
        "Approval needed: the form plugin costs money",
    ):
        await _surprise(engine, build, "form", why)
        await engine.resume(build["id"], {"part": "form", "note": "A"})
    assert len(bridge.alerts) == 1
    await _surprise(engine, build, "form", "Impossible: the form cannot save offline")
    assert len(bridge.alerts) == 2


@pytest.mark.asyncio
async def test_fixable_whole_try_failure_sends_no_alerts_ping(tmp_path: Path) -> None:
    """Check 1: a failed whole-build try is fixed by the planning chat, quietly."""
    from tests.test_ultrabuild_whole_try import final_report, finish_part, five_parts

    bridge = FakeBridge()
    engine = UltrabuildEngine(MemStore(), bridge, FakeGit(), config(tmp_path, final_try_parts=4))
    _, out = await engine.start(five_parts(tmp_path))
    build_id = out["build"]["id"]
    for name in ("db", "mail", "api", "page", "report"):
        await finish_part(engine, build_id, name)
    for _ in range(2):  # fails, is fixed and resumed, fails again
        await final_report(engine, build_id, bridge, "fail")
        assert bridge.messages[-1][0] == PLANNING  # the planning chat is woken to fix it
        await engine.resume(build_id, {"note": "fixed on the build branch"})
    assert bridge.alerts == []
