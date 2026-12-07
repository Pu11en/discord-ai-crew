"""Hidden helpers: with CCDB_HELPERS_HIDDEN=on a helper runs with no Discord thread.

Casey (4 Dec 2026, "Should helper chats show in Discord?"): helper threads fill their
sidebar. With the setting on, a helper spawned over ``POST /api/spawn`` runs
headless on a transcript file, its one-line result still lands in (and wakes) the
chat that started it, and that chat's Jog shows what is running.
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import discord
import pytest
from aiohttp.test_utils import TestClient, TestServer

from claude_code_core.frontend import ActivitySpec, Notice, NoticeLevel
from claude_code_core.session_repo import SessionRepository
from claude_discord import hidden_helpers
from claude_discord.cogs._run_helper import _build_system_context
from claude_discord.cogs.run_config import RunConfig
from claude_discord.database.models import init_db
from claude_discord.database.notification_repo import NotificationRepository
from claude_discord.database.settings_repo import SettingsRepository
from claude_discord.ext.api_server import ApiServer
from claude_discord.hidden_helpers import (
    HIDDEN_ORIGIN,
    TranscriptSurface,
    open_helper_labels,
)
from claude_discord.jog import JogFacts, build_jog_notice
from claude_discord.lifecycle_adapters import ChatTurnActivity, DiscordThreadSurface
from claude_discord.session_family import (
    FamilyMember,
    StoredWrapUpWriter,
    add_child,
    build_parent_hint,
    child_ids,
    helper_result_prompt,
    load_meta,
)
from claude_discord.session_lifecycle import SessionLifecycleService

PARENT = 110000000000000168
ACTOR = "110000000000000042"
HELPER = {"role": "helper", "goal": "Check the prices", "done_when": "prices file saved"}


@pytest.fixture
async def db_path():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    await init_db(path)
    yield path
    os.unlink(path)


# -- the setting and the surface ---------------------------------------------------


class TestSetting:
    def test_off_by_default(self) -> None:
        assert hidden_helpers.enabled({}) is False

    @pytest.mark.parametrize("value", ["on", "1", "true", "YES"])
    def test_on(self, value: str) -> None:
        assert hidden_helpers.enabled({"CCDB_HELPERS_HIDDEN": value}) is True

    def test_transcript_folder_can_be_set(self, tmp_path: Path) -> None:
        env = {"CCDB_HELPERS_TRANSCRIPT_DIR": str(tmp_path)}
        assert hidden_helpers.transcript_dir(env) == tmp_path
        assert "hidden-helpers" in str(hidden_helpers.transcript_dir({}))


class TestTranscriptSurface:
    async def test_everything_said_lands_in_the_transcript(self, tmp_path: Path) -> None:
        surface = TranscriptSurface.new(tmp_path, working_dir="/tmp/x")
        await surface.send_text("Prices checked: 3 shops")
        await surface.send_notice(Notice(level=NoticeLevel.INFO, title="Done", body="ok"))
        await surface.open_activity(ActivitySpec(kind="tool", title="Bash", detail="ls"))
        text = surface.path.read_text()
        assert "Prices checked: 3 shops" in text and "Done" in text and "Bash" in text
        assert surface.path.parent == tmp_path

    async def test_key_never_looks_like_a_discord_thread(self, tmp_path: Path) -> None:
        a = TranscriptSurface.new(tmp_path)
        b = TranscriptSurface.new(tmp_path)
        assert a.thread_key >= 2**53 and b.thread_key >= 2**53
        assert a.thread_key != b.thread_key and a.path != b.path
        assert a.frontend == HIDDEN_ORIGIN


# -- the parent's view ----------------------------------------------------------------


def _member(hidden: bool) -> FamilyMember:
    return FamilyMember(
        2**53 + 7,
        "helper for lyra: check prices",
        "running",
        None,
        "Check prices",
        None,
        None,
        hidden=hidden,
    )


class TestParentView:
    def test_hidden_helper_row_has_no_thread_link_and_asks_for_the_deck_note(self) -> None:
        hint = build_parent_hint(thread_id=PARENT, actor_id=ACTOR, children=[_member(True)])
        assert hint is not None and "check prices" in hint
        assert f"<#{2**53 + 7}>" not in hint
        assert "no Discord thread" in hint and "Deck note" in hint

    def test_visible_helper_row_is_unchanged(self) -> None:
        hint = build_parent_hint(thread_id=PARENT, actor_id=ACTOR, children=[_member(False)])
        assert hint is not None and f"<#{2**53 + 7}>" in hint
        assert "Deck note" not in hint

    def test_result_prompt_for_a_hidden_helper_has_no_dead_link(self) -> None:
        text = helper_result_prompt(
            child_id=2**53 + 7,
            title="helper for lyra: x",
            result="`make test` 3 passed",
            hidden=True,
        )
        assert "<#" not in text and "3 passed" in text.splitlines()[0]

    def test_jog_shows_running_helpers(self) -> None:
        facts = JogFacts(
            folder="shop",
            about="",
            goal="",
            now="",
            last="",
            next="",
            waiting=None,
            asks_question=False,
            deck_url=None,
            deck_phone_url=None,
            helpers=("check prices (12 min)", "fix login"),
        )
        body = build_jog_notice(facts, level=NoticeLevel.SUCCESS, footer="").body or ""
        # Parentheses are escaped like all agent text; Discord shows them plainly.
        line = "**Helpers working:** check prices \\(12 min\\) · fix login"
        assert line in body.split("\n\n")

    def test_jog_without_helpers_has_no_line(self) -> None:
        facts = JogFacts("shop", "", "", "", "", "", None, False, None, None)
        assert "Helpers" not in (
            build_jog_notice(facts, level=NoticeLevel.INFO, footer="").body or ""
        )

    async def test_open_helper_labels_are_plain_short_titles(self, db_path: str) -> None:
        store = SettingsRepository(db_path)
        repo = SessionRepository(db_path)
        child = 2**53 + 11
        await store.set(
            f"thread_meta:{child}",
            json.dumps(
                {
                    "parent_thread_id": str(PARENT),
                    "role": "helper",
                    "title": "helper for lyra: check prices",
                    "hidden": True,
                    "started_at": "2026-12-04T18:00:00+00:00",
                }
            ),
        )
        await add_child(store, PARENT, child)
        await repo.save(thread_id=child, session_id="s")
        import datetime as dt

        now = dt.datetime(2026, 12, 4, 18, 12, tzinfo=dt.UTC)
        assert await open_helper_labels(store, repo, PARENT, now=now) == ("check prices (12 min)",)


# -- the hidden session's own hint ------------------------------------------------------


async def test_hidden_helper_turn_is_told_it_is_a_helper(db_path: str, tmp_path: Path) -> None:
    store = SettingsRepository(db_path)
    surface = TranscriptSurface.new(tmp_path)
    await store.set(
        f"thread_meta:{surface.thread_key}",
        json.dumps(
            {
                "parent_thread_id": str(PARENT),
                "role": "helper",
                "close_on_done": True,
                "title": "helper for lyra: check prices",
                "goal": "Check the prices",
                "done_when": "prices file saved",
                "hidden": True,
            }
        ),
    )
    runner = MagicMock(working_dir="/tmp/example", model="m", api_port=8080)
    settings = MagicMock()
    settings.repo = store
    context = await _build_system_context(
        RunConfig(
            surface=surface,
            runner=runner,
            prompt="x",
            repo=SessionRepository(db_path),
            backend_settings=settings,
            session_origin=HIDDEN_ORIGIN,
        )
    )
    assert context is not None and "You are a helper session" in context
    assert f"/api/threads/{surface.thread_key}/close" in context
    assert "## Goal card" not in context, "no pinned card: there is no thread to pin in"


async def test_closing_a_hidden_helper_never_touches_discord(db_path: str) -> None:
    repo = SessionRepository(db_path)
    key = 2**53 + 99
    await repo.ensure_working_dir(thread_id=key, working_dir="/tmp/x", origin=HIDDEN_ORIGIN)
    bot = MagicMock()
    bot.fetch_channel = AsyncMock(side_effect=AssertionError("no Discord call"))
    bot.get_channel.return_value = None
    lifecycle = SessionLifecycleService(repo, surface=DiscordThreadSurface(bot, repo))
    from claude_discord.session_lifecycle import CloseAuthorization

    outcome = await lifecycle.close(key, CloseAuthorization.from_user_instruction(ACTOR))
    assert outcome.is_closed and outcome.archived
    bot.fetch_channel.assert_not_awaited()


# -- the works-when line: spawn creates no thread, the result reaches the parent ---------


class _Fx:
    def __init__(self, client, api, cog, channel, parent, transcripts) -> None:
        self.client = client
        self.api = api
        self.cog = cog
        self.channel = channel
        self.parent = parent
        self.transcripts = transcripts


@pytest.fixture
async def fx(db_path: str, tmp_path: Path, monkeypatch):
    monkeypatch.setenv("CCDB_HELPERS_TRANSCRIPT_DIR", str(tmp_path / "transcripts"))
    notif = NotificationRepository(db_path)
    await notif.init_db()
    settings = SettingsRepository(db_path)
    sessions = SessionRepository(db_path)

    parent = MagicMock(spec=discord.Thread)
    parent.id = PARENT
    parent.name = "[lyra] Discord bot"
    parent.send = AsyncMock()

    channel = MagicMock(spec=discord.TextChannel)
    channel.create_thread = AsyncMock(side_effect=AssertionError("no thread may be made"))
    channel.send = AsyncMock()

    cog = MagicMock()
    cog.spawn_session = AsyncMock(side_effect=AssertionError("no visible spawn"))
    cog.deliver_relayed_message = AsyncMock()
    cog._active_runners = {}
    cog._active_tasks = {}
    cog.repo = sessions
    cog._backend_settings = None
    cog._factory = None
    cog._registry = None
    cog.runner = MagicMock()
    cog.runner.working_dir = "/tmp/x"
    cog.runner.clone.return_value = MagicMock(working_dir=None, api_port=8080)

    bot = MagicMock()
    bot.get_channel.side_effect = lambda cid: channel if cid == 12345 else parent
    bot.cogs = {"ClaudeChatCog": cog}

    api = ApiServer(repo=notif, bot=bot, default_channel_id=12345, session_repo=sessions)
    api.settings_repo = settings
    api.lifecycle = SessionLifecycleService(
        sessions, turns=ChatTurnActivity(cog), wrap_up_writer=StoredWrapUpWriter(settings)
    )
    await sessions.save(thread_id=PARENT, session_id="s-parent")
    client = TestClient(TestServer(api.app))
    await client.start_server()
    yield _Fx(client, api, cog, channel, parent, tmp_path / "transcripts")
    # Let every helper run and close finish before the database goes away.
    await asyncio.wait_for(asyncio.gather(*api._wake_tasks, return_exceptions=True), 30)
    await client.close()


async def _wait_for(predicate, timeout: float = 15.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() > deadline:
            raise AssertionError("condition not met in time")
        await asyncio.sleep(0.01)


async def _wait_closed(fx: _Fx, key: int, timeout: float = 15.0):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while True:
        record = await fx.api.session_repo.get(key)
        if record is not None and record.is_closed:
            return record
        if loop.time() > deadline:
            raise AssertionError(f"helper {key} did not close: {record}")
        await asyncio.sleep(0.01)


def _fake_run(release: asyncio.Event, reply: str = "Prices saved"):
    """Stands in for the agent run: records the session, waits, then replies."""
    started: list[RunConfig] = []

    async def run(config: RunConfig) -> str | None:
        started.append(config)
        await config.repo.ensure_working_dir(
            thread_id=config.surface.thread_key, working_dir="/tmp/x", origin=config.session_origin
        )
        await config.surface.send_text("working on it")
        await release.wait()
        if config.result_sink is not None:
            await config.result_sink(reply, None)
        return "s-helper"

    return run, started


async def test_setting_off_keeps_visible_helper_threads(fx: _Fx) -> None:
    fx.cog.spawn_session = AsyncMock(return_value=fx.parent)
    resp = await fx.client.post(
        "/api/spawn", json={"prompt": "x", "parent_thread_id": str(PARENT), **HELPER}
    )
    assert resp.status == 201
    fx.cog.spawn_session.assert_awaited_once()


async def test_spawn_makes_no_thread_and_the_result_reaches_the_parent(
    fx: _Fx, monkeypatch
) -> None:
    monkeypatch.setenv("CCDB_HELPERS_HIDDEN", "on")
    release = asyncio.Event()
    run, started = _fake_run(release)
    monkeypatch.setattr(hidden_helpers, "run_claude_with_config", run)

    resp = await fx.client.post(
        "/api/spawn",
        json={"prompt": "Check the prices", "parent_thread_id": str(PARENT), **HELPER},
    )
    assert resp.status == 201
    body = await resp.json()
    fx.cog.spawn_session.assert_not_awaited()
    fx.channel.create_thread.assert_not_awaited()
    assert body["hidden"] is True and body["voice_label"] is None
    key = int(body["thread_id"])
    assert key >= 2**53
    meta = await load_meta(fx.api.settings_repo, key)
    assert meta is not None and meta["hidden"] is True and meta["role"] == "helper"
    assert await child_ids(fx.api.settings_repo, PARENT) == [key]

    await _wait_for(lambda: bool(started) and key in fx.cog._active_runners)
    config = started[0]
    assert config.session_origin == HIDDEN_ORIGIN and config.thread is None
    assert "Goal: Check the prices" in config.prompt

    # The parent sees it running (children list and Jog labels).
    rows = (await (await fx.client.get(f"/api/threads/{PARENT}/children")).json())["children"]
    assert rows[0]["state"] == "running" and rows[0]["hidden"] is True
    assert rows[0]["transcript"] == body["transcript"]

    # The helper closes itself during its last turn, with proof.
    close = await fx.client.post(
        f"/api/threads/{key}/close",
        json={"done": True, "result": "prices saved: `make test` 4 passed", "wrap_up": "Done."},
    )
    assert (await close.json())["state"] == "pending"
    await _wait_for(lambda: fx.cog.deliver_relayed_message.await_count == 1)
    thread, prompt = fx.cog.deliver_relayed_message.await_args.args
    assert thread.id == PARENT
    assert "4 passed" in prompt and f"<#{key}>" not in prompt

    release.set()
    await _wait_for(lambda: key not in fx.cog._active_runners)
    record = await _wait_closed(fx, key)
    assert record.wrap_up == "Done."
    assert "working on it" in Path(body["transcript"]).read_text()
    fx.parent.send.assert_not_awaited()


async def test_helper_that_stops_without_closing_is_reported_and_closed(
    fx: _Fx, monkeypatch
) -> None:
    monkeypatch.setenv("CCDB_HELPERS_HIDDEN", "on")
    release = asyncio.Event()
    release.set()
    run, _started = _fake_run(release, reply="I could not find the price list.")
    monkeypatch.setattr(hidden_helpers, "run_claude_with_config", run)

    resp = await fx.client.post(
        "/api/spawn",
        json={"prompt": "Check the prices", "parent_thread_id": str(PARENT), **HELPER},
    )
    key = int((await resp.json())["thread_id"])
    await _wait_for(lambda: fx.parent.send.await_count >= 1)
    posted = fx.parent.send.await_args.args[0]
    assert "stopped without a result" in posted and "could not find the price list" in posted
    assert f"<#{key}>" not in posted
    await _wait_for(lambda: key not in fx.cog._active_runners)
    await _wait_closed(fx, key)


async def test_helper_whose_run_fails_is_reported_and_closed(fx: _Fx, monkeypatch) -> None:
    monkeypatch.setenv("CCDB_HELPERS_HIDDEN", "on")

    async def broken(config: RunConfig) -> str | None:
        await config.repo.ensure_working_dir(
            thread_id=config.surface.thread_key, working_dir="/tmp/x", origin=HIDDEN_ORIGIN
        )
        raise RuntimeError("boom")

    monkeypatch.setattr(hidden_helpers, "run_claude_with_config", broken)
    resp = await fx.client.post(
        "/api/spawn",
        json={"prompt": "Check the prices", "parent_thread_id": str(PARENT), **HELPER},
    )
    key = int((await resp.json())["thread_id"])
    await _wait_for(lambda: fx.parent.send.await_count >= 1)
    assert "stopped without a result" in fx.parent.send.await_args.args[0]
    await _wait_for(lambda: key not in fx.cog._active_runners)
    await _wait_closed(fx, key)


async def test_hidden_spawn_still_counts_toward_the_helper_limit(fx: _Fx, monkeypatch) -> None:
    monkeypatch.setenv("CCDB_HELPERS_HIDDEN", "on")
    release = asyncio.Event()
    run, _ = _fake_run(release)
    monkeypatch.setattr(hidden_helpers, "run_claude_with_config", run)
    body = {"prompt": "x", "parent_thread_id": str(PARENT), **HELPER}
    for _ in range(5):
        assert (await fx.client.post("/api/spawn", json=body)).status == 201
    await _wait_for(lambda: len(fx.cog._active_runners) == 5)
    assert (await fx.client.post("/api/spawn", json=body)).status == 409
    release.set()
    await _wait_for(lambda: not fx.cog._active_runners)


# -- a bot restart cuts a hidden helper off -------------------------------------------


async def _stale_helper(store: SettingsRepository, repo: SessionRepository, key: int) -> None:
    await store.set(
        f"thread_meta:{key}",
        json.dumps(
            {
                "parent_thread_id": str(PARENT),
                "role": "helper",
                "close_on_done": True,
                "title": "helper for lyra: Check the prices",
                "hidden": True,
                "started_at": "2026-12-04T13:00:00+00:00",
            }
        ),
    )
    await add_child(store, PARENT, key)
    await repo.ensure_working_dir(thread_id=key, working_dir="/tmp/x", origin=HIDDEN_ORIGIN)


class TestRestart:
    async def test_cut_off_helper_is_closed_and_the_parent_is_told(self, db_path: str) -> None:
        store = SettingsRepository(db_path)
        repo = SessionRepository(db_path)
        stale, working, visible = 2**53 + 21, 2**53 + 22, 110000000000000189
        await _stale_helper(store, repo, stale)
        await _stale_helper(store, repo, working)
        await repo.save(thread_id=visible, session_id="s-v")  # a Discord session
        lifecycle = SessionLifecycleService(repo, wrap_up_writer=StoredWrapUpWriter(store))
        notify = AsyncMock()

        closed = await hidden_helpers.reconcile_hidden_helpers(
            repo=repo, store=store, lifecycle=lifecycle, notify=notify, running={working}
        )

        assert closed == [stale]
        record = await repo.get(stale)
        assert record is not None and record.is_closed
        assert "restarted" in (record.wrap_up or "")
        notify.assert_awaited_once()
        parent_id, text = notify.await_args.args
        assert parent_id == PARENT
        assert "**Check the prices**" in text and "stopped without a result" in text
        assert "restarted" in text and "<#" not in text
        working_record = await repo.get(working)
        visible_record = await repo.get(visible)
        assert working_record is not None and working_record.is_open, "a running one is left"
        assert visible_record is not None and visible_record.is_open
        # Jog lists only the one still working, and the cut-off one frees its seat.
        labels = await open_helper_labels(store, repo, PARENT)
        assert len(labels) == 1 and labels[0].startswith("Check the prices")

        again = await hidden_helpers.reconcile_hidden_helpers(
            repo=repo, store=store, lifecycle=lifecycle, notify=notify, running={working}
        )
        assert again == [] and notify.await_count == 1, "told once"

    async def test_startup_closes_cut_off_helpers_and_never_resumes_them(
        self, db_path: str
    ) -> None:
        from types import SimpleNamespace

        from claude_discord.cogs.claude_chat import ClaudeChatCog

        store = SettingsRepository(db_path)
        repo = SessionRepository(db_path)
        await repo.save(thread_id=PARENT, session_id="s-parent")
        key = 2**53 + 31
        await _stale_helper(store, repo, key)

        parent = MagicMock(spec=discord.Thread)
        parent.id = PARENT
        parent.send = AsyncMock()
        bot = MagicMock()
        bot.channel_id = 999
        bot.user = SimpleNamespace(id=1)
        bot.cogs = {}
        bot.get_cog = MagicMock(return_value=None)
        for attr in ("capacity_repo", "ask_repo", "lounge_repo", "resume_repo", "handoff_repo"):
            setattr(bot, attr, None)
        bot.session_repo = None
        bot.get_channel = MagicMock(side_effect=lambda cid: parent if cid == PARENT else None)
        bot.fetch_channel = AsyncMock(side_effect=AssertionError("no Discord lookup"))
        chat = ClaudeChatCog(bot=bot, repo=repo, runner=MagicMock(), settings_repo=store)
        chat.lifecycle = SessionLifecycleService(
            repo, turns=ChatTurnActivity(chat), wrap_up_writer=StoredWrapUpWriter(store)
        )
        chat._run_claude = AsyncMock()
        chat._resume_repo = MagicMock()
        chat._resume_repo.get_pending = AsyncMock(
            return_value=[
                SimpleNamespace(
                    id=7, thread_id=key, session_id="s", reason="bot_shutdown", resume_prompt=None
                )
            ]
        )
        chat._resume_repo.delete = AsyncMock()

        await chat.on_ready()

        chat._run_claude.assert_not_awaited()
        bot.fetch_channel.assert_not_awaited()
        chat._resume_repo.delete.assert_awaited_once_with(7)
        record = await repo.get(key)
        assert record is not None and record.is_closed
        posted = parent.send.await_args.args[0]
        assert "stopped without a result" in posted and "restarted" in posted
        assert parent.send.await_args.kwargs["allowed_mentions"].everyone is False


async def test_cancelled_run_leaves_it_for_the_startup_sweep(fx: _Fx, monkeypatch) -> None:
    """Shutdown cancels the run: it stops counting as running, and the next start's
    sweep closes it and tells the parent."""
    monkeypatch.setenv("CCDB_HELPERS_HIDDEN", "on")
    release = asyncio.Event()  # never set: the run is cut off mid-turn
    run, _ = _fake_run(release)
    monkeypatch.setattr(hidden_helpers, "run_claude_with_config", run)
    resp = await fx.client.post(
        "/api/spawn", json={"prompt": "x", "parent_thread_id": str(PARENT), **HELPER}
    )
    key = int((await resp.json())["thread_id"])
    await _wait_for(lambda: key in fx.cog._active_runners)
    for task in list(fx.api._wake_tasks):
        task.cancel()
    await asyncio.gather(*fx.api._wake_tasks, return_exceptions=True)
    assert key not in fx.cog._active_runners and key not in fx.cog._active_tasks
    fx.parent.send.assert_not_awaited()

    notify = AsyncMock()
    closed = await hidden_helpers.reconcile_hidden_helpers(
        repo=fx.api.session_repo,
        store=fx.api.settings_repo,
        lifecycle=fx.api.lifecycle,
        notify=notify,
        running=set(fx.cog._active_runners),
    )
    assert closed == [key]
    assert notify.await_args.args[0] == PARENT


async def test_a_relay_to_a_hidden_helper_is_refused_plainly_and_never_queued(
    fx: _Fx, monkeypatch
) -> None:
    """7 Dec: queueing words for a running hidden helper could lose them when its turn
    failed (Astra's check, twice). Simplest safe rule: never accept them; the sender is
    told plainly (not a Discord 404) and can wait for the result or start a new helper."""
    monkeypatch.setenv("CCDB_HELPERS_HIDDEN", "on")
    release = asyncio.Event()
    run, started = _fake_run(release)
    monkeypatch.setattr(hidden_helpers, "run_claude_with_config", run)
    resp = await fx.client.post(
        "/api/spawn",
        json={"prompt": "Check the prices", "parent_thread_id": str(PARENT), **HELPER},
    )
    key = int((await resp.json())["thread_id"])
    await _wait_for(lambda: bool(started) and key in fx.cog._active_runners)

    sent = await fx.client.post(
        f"/api/threads/{key}/message", json={"text": "also check eBay", "from_thread": PARENT}
    )
    assert sent.status == 409
    assert "hidden helper" in (await sent.json())["error"]
    release.set()
    await _wait_closed(fx, key)
    assert len(started) == 1  # no second turn: nothing was accepted, so nothing is lost
