"""One build at a time, and build news to the planning chat's newest open part.

Casey, 7 Dec (8:16 am, three builds at once ran the bot out of memory): only one
Ultrabuild runs at a time; a new one waits in line and starts by itself when the
running one finishes (``CCDB_ULTRABUILD_ONE_AT_A_TIME``). And build news goes to the
chat he is actually in, never a closed old thread (``CCDB_ULTRABUILD_NEWEST_CHAT``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiohttp.test_utils import TestClient, TestServer

from claude_code_core.session_repo import SessionRecord
from claude_discord.ext.ultrabuild_api import DiscordBuildBridge
from claude_discord.session_family import META_KEY, record_continuation
from claude_discord.ultrabuild import UltrabuildConfig, UltrabuildEngine
from tests.test_ultrabuild import (
    PLANNING,
    FakeBridge,
    FakeGit,
    MemStore,
    built,
    check,
    config,
    tid,
)


@pytest.fixture
def parts() -> tuple[FakeBridge, FakeGit, MemStore]:
    return FakeBridge(), FakeGit(), MemStore()


def one_part(tmp_path: Path, title: str, folder: str = "", **kw: Any) -> dict[str, Any]:
    project = tmp_path / folder if folder else tmp_path
    project.mkdir(parents=True, exist_ok=True)
    body: dict[str, Any] = {
        "title": title,
        "project_dir": str(project),
        "planning_thread_id": str(PLANNING),
        "user_id": "488",
        "parts": [
            {"name": "main", "goal": f"{title} goal", "works_when": ["it works"]},
            {"name": "extra", "goal": f"{title} extra", "works_when": ["it also works"]},
        ],
    }
    body.update(kw)
    return body


def queue_engine(
    tmp_path: Path, parts: tuple[FakeBridge, FakeGit, MemStore], **kw: Any
) -> UltrabuildEngine:
    bridge, git, store = parts
    return UltrabuildEngine(store, bridge, git, config(tmp_path, one_at_a_time=True, **kw))


def builders_of(bridge: FakeBridge, title: str) -> list[dict[str, Any]]:
    return [s for s in bridge.by_title("build ") if s["title"].endswith(f"({title})")]


async def finish(engine: UltrabuildEngine, build_id: str) -> dict[str, Any]:
    """Every part of a running build reports built and passes its check."""
    build = await engine.load(build_id)
    assert build is not None
    out: dict[str, Any] = {"build": build.public()}
    for part in build.parts:
        current = await engine.load(build_id)
        assert current is not None
        live = current.part(part.name)
        assert live is not None
        if live.state == "building":
            _, out = await built(engine, build_id, part.name, str(live.thread_id))
        _, out = await check(
            engine, build_id, part.name, tid(out["build"], part.name, "check_thread_id")
        )
    return out


async def state_of(engine: UltrabuildEngine, build_id: str) -> str:
    build = await engine.load(build_id)
    assert build is not None
    return str(build.state)


# -- one build at a time ---------------------------------------------------------


@pytest.mark.asyncio
async def test_second_build_waits_in_line_then_starts_by_itself(
    tmp_path: Path, parts: tuple[FakeBridge, FakeGit, MemStore]
) -> None:
    bridge, _, _ = parts
    engine = queue_engine(tmp_path, parts)
    status, out = await engine.start(one_part(tmp_path, "Alpha"))
    assert status == 201 and out["status"] == "started"
    a = out["build"]["id"]

    status, out = await engine.start(one_part(tmp_path, "Beta", "beta"))
    assert status == 201
    assert out["status"] == "queued"
    b = out["build"]["id"]
    assert out["build"]["state"] == "queued"
    assert builders_of(bridge, "Beta") == []  # no part launched
    assert {p["state"] for p in out["build"]["parts"]} == {"waiting"}
    assert "waiting in line" in bridge.notices[-1][1].lower()
    assert "Alpha" in bridge.notices[-1][1]
    beta = await engine.load(b)
    assert beta is not None
    assert "waiting in line" in engine.jog_line(beta)

    # A finishes: B starts its first parts in the same engine call, nobody asks.
    out = await finish(engine, a)
    assert out["build"]["state"] == "finished"
    assert await state_of(engine, b) == "running"
    assert [s["title"].split()[1] for s in builders_of(bridge, "Beta")] == ["main", "extra"]
    assert any("Build started: Beta" in text for _, text in bridge.notices)


@pytest.mark.asyncio
async def test_get_shows_the_waiting_build(
    tmp_path: Path, parts: tuple[FakeBridge, FakeGit, MemStore]
) -> None:
    from claude_discord.database.notification_repo import NotificationRepository
    from claude_discord.ext.api_server import ApiServer

    repo = NotificationRepository(str(tmp_path / "n.db"))
    await repo.init_db()
    api = ApiServer(repo=repo, bot=MagicMock(), default_channel_id=1)
    client = TestClient(TestServer(api.app))
    await client.start_server()
    try:
        api.ultrabuild.engine = queue_engine(tmp_path, parts)
        assert (await client.post("/api/builds", json=one_part(tmp_path, "Alpha"))).status == 201
        resp = await client.post("/api/builds", json=one_part(tmp_path, "Beta", "beta"))
        assert resp.status == 201
        b = (await resp.json())["build"]["id"]
        data = await (await client.get(f"/api/builds/{b}")).json()
        assert data["build"]["state"] == "queued"
        assert "waiting in line" in data["jog"]
        listed = await (await client.get("/api/builds")).json()
        assert {x["state"] for x in listed["builds"]} == {"running", "queued"}
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_three_builds_go_one_after_another_oldest_first(
    tmp_path: Path, parts: tuple[FakeBridge, FakeGit, MemStore]
) -> None:
    bridge, _, _ = parts
    engine = queue_engine(tmp_path, parts)
    _, out = await engine.start(one_part(tmp_path, "Alpha"))
    a = out["build"]["id"]
    _, out = await engine.start(one_part(tmp_path, "Beta", "beta"))
    b = out["build"]["id"]
    _, out = await engine.start(one_part(tmp_path, "Gamma", "gamma"))
    c = out["build"]["id"]
    assert [await state_of(engine, x) for x in (a, b, c)] == ["running", "queued", "queued"]
    await finish(engine, a)
    assert [await state_of(engine, x) for x in (b, c)] == ["running", "queued"]
    assert builders_of(bridge, "Gamma") == []
    await finish(engine, b)
    assert await state_of(engine, c) == "running"


@pytest.mark.asyncio
async def test_budget_paused_build_keeps_the_slot_while_a_part_is_active(
    tmp_path: Path, parts: tuple[FakeBridge, FakeGit, MemStore]
) -> None:
    bridge, _, _ = parts
    engine = queue_engine(tmp_path, parts)
    _, out = await engine.start(one_part(tmp_path, "Alpha", budget_runs=1))
    a = out["build"]["id"]
    alpha = out["build"]
    assert alpha["state"] == "paused"
    assert [p["state"] for p in alpha["parts"]] == ["building", "waiting"]

    _, out = await engine.start(one_part(tmp_path, "Beta", "beta"))
    b = out["build"]["id"]
    assert out["status"] == "queued"
    assert builders_of(bridge, "Beta") == []

    # A's active part ends: A holds nothing running now, so B starts by itself.
    _, out = await built(engine, a, "main", tid(alpha, "main"))
    assert out["build"]["state"] == "paused"
    assert await state_of(engine, b) == "running"
    assert len(builders_of(bridge, "Beta")) == 2

    # Resuming A (more budget) while B runs puts A in line: nothing of A starts.
    sessions = len(bridge.sessions)
    status, out = await engine.resume(a, {"budget_runs": None})
    assert status == 200
    assert out["status"] == "queued" and out["build"]["state"] == "queued"
    assert len(bridge.sessions) == sessions

    # B finishes: A goes on by itself (its built part is checked, the other starts).
    await finish(engine, b)
    assert await state_of(engine, a) == "running"
    assert bridge.by_title("check main (Alpha)")
    assert len(builders_of(bridge, "Alpha")) == 2


@pytest.mark.asyncio
async def test_a_held_build_stays_held_when_the_slot_frees(
    tmp_path: Path, parts: tuple[FakeBridge, FakeGit, MemStore]
) -> None:
    bridge, _, _ = parts
    bridge.stop_session = AsyncMock(return_value=True)  # type: ignore[attr-defined]
    engine = queue_engine(tmp_path, parts)
    _, out = await engine.start(one_part(tmp_path, "Held", "held"))
    held = out["build"]["id"]
    assert await engine.hold(str(tmp_path / "held")) == ["Held"]
    held_threads = {int(tid(out["build"], n)) for n in ("main", "extra")}

    # Casey stopped it: it holds no slot, so the next build runs at once.
    _, out = await engine.start(one_part(tmp_path, "Alpha"))
    a = out["build"]["id"]
    assert out["status"] == "started"
    _, out = await engine.start(one_part(tmp_path, "Beta", "beta"))
    b = out["build"]["id"]
    assert out["status"] == "queued"

    await finish(engine, a)
    assert await state_of(engine, b) == "running"  # the queued build starts...
    stopped = await engine.load(held)
    assert stopped is not None
    assert stopped.state == "paused" and stopped.held  # ...the held one stays held
    assert not [t for t, _ in bridge.messages if t in held_threads]

    # Go on while B runs: it waits in line, its stopped sessions are not woken yet.
    assert await engine.go_on(str(tmp_path / "held")) == ["Held"]
    assert await state_of(engine, held) == "queued"
    assert not [t for t, _ in bridge.messages if t in held_threads]

    await finish(engine, b)
    assert await state_of(engine, held) == "running"
    woken = {t for t, text in bridge.messages if "said go on" in text}
    assert woken == held_threads


@pytest.mark.asyncio
async def test_owners_stop_all_keeps_the_queued_build_from_starting(
    tmp_path: Path, parts: tuple[FakeBridge, FakeGit, MemStore]
) -> None:
    bridge, _, _ = parts
    bridge.stop_session = AsyncMock(return_value=True)  # type: ignore[attr-defined]
    engine = queue_engine(tmp_path, parts)
    _, out = await engine.start(one_part(tmp_path, "Alpha"))
    a = out["build"]["id"]
    _, out = await engine.start(one_part(tmp_path, "Beta", "beta"))
    b = out["build"]["id"]
    assert sorted(await engine.hold(None)) == ["Alpha", "Beta"]
    assert builders_of(bridge, "Beta") == []
    assert sorted(await engine.go_on(None)) == ["Alpha", "Beta"]
    assert [await state_of(engine, x) for x in (a, b)] == ["running", "queued"]
    assert builders_of(bridge, "Beta") == []


@pytest.mark.asyncio
async def test_resuming_a_stopped_part_while_another_build_runs_waits_its_turn(
    tmp_path: Path, parts: tuple[FakeBridge, FakeGit, MemStore]
) -> None:
    bridge, _, _ = parts
    engine = queue_engine(tmp_path, parts)
    _, out = await engine.start(one_part(tmp_path, "Alpha"))
    a = out["build"]["id"]
    alpha = out["build"]
    # Both of A's parts stop with a question: A is stuck and frees the slot.
    for name in ("main", "extra"):
        status, out = await engine.report(
            a,
            {
                "part": name,
                "kind": "surprise",
                "thread_id": tid(alpha, name),
                "token": (await engine.load(a)).part(name).token,  # type: ignore[union-attr]
                "summary": "which colour?",
                "cards": ["Colour? A red B blue (pick A)"],
            },
        )
        assert status == 200
    assert out["build"]["state"] == "stuck"
    _, out = await engine.start(one_part(tmp_path, "Beta", "beta"))
    b = out["build"]["id"]
    assert out["status"] == "started"

    # Their answer comes while B runs: A waits in line, its session hears nothing yet.
    before = len(bridge.messages)
    status, out = await engine.resume(a, {"part": "main", "note": "red"})
    assert status == 200 and out["build"]["state"] == "queued"
    assert len(bridge.messages) == before

    await finish(engine, b)
    assert await state_of(engine, a) == "running"
    main_thread = int(tid(alpha, "main"))
    told = [text for t, text in bridge.messages if t == main_thread]
    assert told and "red" in told[-1]
    resumed = await engine.load(a)
    assert resumed is not None and resumed.part("main").state == "building"  # type: ignore[union-attr]


@pytest.mark.asyncio
async def test_flag_off_builds_still_run_side_by_side(
    tmp_path: Path, parts: tuple[FakeBridge, FakeGit, MemStore]
) -> None:
    bridge, git, store = parts
    engine = UltrabuildEngine(store, bridge, git, config(tmp_path))
    _, out = await engine.start(one_part(tmp_path, "Alpha"))
    assert out["status"] == "started"
    _, out = await engine.start(one_part(tmp_path, "Beta", "beta"))
    assert out["status"] == "started" and out["build"]["state"] == "running"
    assert len(builders_of(bridge, "Beta")) == 2


def test_flags_from_env(monkeypatch: Any) -> None:
    monkeypatch.delenv("CCDB_ULTRABUILD_ONE_AT_A_TIME", raising=False)
    monkeypatch.delenv("CCDB_ULTRABUILD_NEWEST_CHAT", raising=False)
    cfg = UltrabuildConfig.from_env()
    assert cfg.one_at_a_time is False and cfg.newest_chat is False
    monkeypatch.setenv("CCDB_ULTRABUILD_ONE_AT_A_TIME", "on")
    monkeypatch.setenv("CCDB_ULTRABUILD_NEWEST_CHAT", "on")
    cfg = UltrabuildConfig.from_env()
    assert cfg.one_at_a_time is True and cfg.newest_chat is True


# -- build news to the newest open chat -------------------------------------------


class FakeSessions:
    """The session store's two reads the bridge uses: one row, and every open row."""

    def __init__(self) -> None:
        self.rows: dict[int, SessionRecord] = {}

    def add(self, thread_id: int, folder: str, *, closed: bool = False) -> None:
        self.rows[thread_id] = SessionRecord(
            thread_id=thread_id,
            session_id=f"s{thread_id}",
            working_dir=folder,
            model=None,
            origin="discord",
            summary=None,
            created_at="2026-12-07 08:00:00",
            last_used_at="2026-12-07 08:00:00",
            lifecycle_state="closed" if closed else "open",
        )

    async def get(self, thread_id: int) -> SessionRecord | None:
        return self.rows.get(int(thread_id))

    async def open_rows(self) -> list[SessionRecord]:
        return [r for r in self.rows.values() if r.is_open]


def discord_server(store: MemStore, sessions: FakeSessions) -> Any:
    server = MagicMock()
    server.settings_repo = store
    server.session_repo = sessions
    server._post_to_parent = AsyncMock()
    server._update_goal_card = AsyncMock()
    server._goal_locks = {}
    cog = MagicMock()
    cog.deliver_relayed_message = AsyncMock()
    server.bot.cogs.get.return_value = cog
    server.bot.get_channel.side_effect = lambda i: MagicMock(id=i)
    return server


class RoutedBridge(FakeBridge):
    """Stub sessions, with the real bot's lookup of where build news goes."""

    def __init__(self, real: DiscordBuildBridge) -> None:
        super().__init__()
        self.real = real

    async def newest_chat(self, thread_id: int, project_dir: str) -> int:
        return await self.real.newest_chat(thread_id, project_dir)


def news_engine(
    tmp_path: Path, store: MemStore, sessions: FakeSessions, **kw: Any
) -> tuple[UltrabuildEngine, RoutedBridge]:
    cfg = config(tmp_path, newest_chat=True, **kw)
    bridge = RoutedBridge(DiscordBuildBridge(discord_server(store, sessions), cfg))
    return UltrabuildEngine(store, bridge, FakeGit(), cfg), bridge


@pytest.mark.asyncio
async def test_news_and_wake_go_to_part_2_of_a_continued_planning_chat(tmp_path: Path) -> None:
    store, sessions = MemStore(), FakeSessions()
    sessions.add(PLANNING, str(tmp_path))
    engine, bridge = news_engine(tmp_path, store, sessions)
    _, out = await engine.start(one_part(tmp_path, "Alpha"))
    assert bridge.notices[-1][0] == PLANNING  # still part 1's own chat
    # The planning chat moves to part 2: part 1 closes, part 2 opens in the same folder.
    await record_continuation(store, PLANNING, 901)
    sessions.add(PLANNING, str(tmp_path), closed=True)
    sessions.add(901, str(tmp_path))

    out = await finish(engine, out["build"]["id"])
    assert out["build"]["state"] == "finished"
    after = bridge.notices[1:]
    assert after and {t for t, _ in after} == {901}  # passes and the finished news
    assert bridge.messages[-1][0] == 901  # the wake to put it together
    assert bridge.jog[-1][0] == 901
    assert PLANNING not in {t for t, _ in bridge.messages}


@pytest.mark.asyncio
async def test_closed_planning_chat_without_part_2_goes_to_newest_open_main_chat(
    tmp_path: Path,
) -> None:
    store, sessions = MemStore(), FakeSessions()
    project = tmp_path / "blue-harbor"
    sessions.add(PLANNING, str(project), closed=True)  # closed, no continuation record
    sessions.add(950, str(project))  # an older main chat there
    sessions.add(960, str(project))  # the newest main chat there
    sessions.add(970, str(project))  # newer, but a helper
    await store.set(
        META_KEY.format(thread_id=970),
        '{"parent_thread_id": "960", "role": "helper", "title": "helper for tests"}',
    )
    sessions.add(980, str(tmp_path / "other"))  # newer, another project's chat
    engine, bridge = news_engine(tmp_path, store, sessions)
    _, out = await engine.start(one_part(tmp_path, "Alpha", "blue-harbor"))
    assert bridge.notices[-1][0] == 960
    out = await finish(engine, out["build"]["id"])
    assert {t for t, _ in bridge.notices} == {960}
    assert bridge.messages[-1][0] == 960
    assert bridge.jog[-1][0] == 960


@pytest.mark.asyncio
async def test_the_discord_bots_planning_chat_counts_for_its_own_folder(
    tmp_path: Path, monkeypatch: Any
) -> None:
    monkeypatch.setenv("CCDB_ULTRAPLAN_THREAD_ID", "5000")
    monkeypatch.delenv("CCDB_ULTRAPLAN_CHANNEL_ID", raising=False)
    monkeypatch.delenv("CCDB_ULTRAPLAN_BOT_FOLDER", raising=False)
    store, sessions = MemStore(), FakeSessions()
    bot = tmp_path / "discord-ai-crew"
    sessions.add(PLANNING, str(bot), closed=True)
    sessions.add(5000, str(tmp_path))  # Ultraplan works one folder up
    engine, bridge = news_engine(tmp_path, store, sessions)
    await engine.start(one_part(tmp_path, "Bot fixes", "discord-ai-crew"))
    assert bridge.notices[-1][0] == 5000
    # Another project's build never falls back to the bot's planning chat.
    sessions.add(PLANNING, str(tmp_path / "blue-harbor"), closed=True)
    await engine.start(one_part(tmp_path, "Deep fixes", "blue-harbor"))
    assert bridge.notices[-1][0] == PLANNING


@pytest.mark.asyncio
async def test_open_planning_chat_keeps_its_news(tmp_path: Path) -> None:
    store, sessions = MemStore(), FakeSessions()
    sessions.add(PLANNING, str(tmp_path))
    sessions.add(960, str(tmp_path))  # a newer chat there does not take its news
    engine, bridge = news_engine(tmp_path, store, sessions)
    await engine.start(one_part(tmp_path, "Alpha"))
    assert bridge.notices[-1][0] == PLANNING


@pytest.mark.asyncio
async def test_newest_chat_flag_off_keeps_the_old_address(tmp_path: Path) -> None:
    store, sessions = MemStore(), FakeSessions()
    sessions.add(PLANNING, str(tmp_path), closed=True)
    sessions.add(960, str(tmp_path))
    engine, bridge = news_engine(tmp_path, store, sessions)
    engine.config.newest_chat = False
    await engine.start(one_part(tmp_path, "Alpha"))
    assert bridge.notices[-1][0] == PLANNING


@pytest.mark.asyncio
async def test_bridge_sends_to_the_resolved_chat(tmp_path: Path) -> None:
    """The real bridge posts notices, wakes and Jog to part 2 of a handed-off chat."""
    store, sessions = MemStore(), FakeSessions()
    server = discord_server(store, sessions)
    bridge = DiscordBuildBridge(server, config(tmp_path, newest_chat=True))
    await record_continuation(store, PLANNING, 901)
    await bridge.notice(PLANNING, "news")
    assert server._post_to_parent.await_args.args[0] == 901
    await bridge.message_session(PLANNING, "wake")
    for task in list(bridge._tasks):
        await task
    thread = server.bot.cogs.get.return_value.deliver_relayed_message.await_args.args[0]
    assert thread.id == 901
    await bridge.set_jog(PLANNING, "now")
    assert server._update_goal_card.await_args.args[0] == 901
