"""Session families: a main session, ↳ helpers under it, close-on-done and close-all."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
from unittest.mock import AsyncMock, MagicMock

import discord
import pytest
from aiohttp.test_utils import TestClient, TestServer

from claude_code_core.memory_surface import MemorySurface
from claude_code_core.session_repo import CloseAuthority, SessionRepository
from claude_discord.cogs._run_helper import _build_system_context
from claude_discord.cogs.run_config import RunConfig
from claude_discord.database.models import init_db
from claude_discord.database.notification_repo import NotificationRepository
from claude_discord.database.settings_repo import SettingsRepository
from claude_discord.ext.api_server import ApiServer
from claude_discord.goal_card import GoalCard, save_goal_card
from claude_discord.session_family import (
    FamilyMember,
    StoredWrapUpWriter,
    add_child,
    build_child_hint,
    build_parent_hint,
    child_ids,
    child_title,
    combined_summary,
    helper_result_prompt,
    load_meta,
    save_close_note,
)
from claude_discord.session_lifecycle import SessionLifecycleService
from claude_discord.voice_labels import label_key
from claude_discord.voice_tags import VoiceTagger

PARENT = 110000000000000168
CHILD_A = 110000000000000175
CHILD_B = 110000000000000182
ACTOR = "110000000000000042"


@pytest.fixture
async def db_path():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    await init_db(path)
    yield path
    os.unlink(path)


@pytest.fixture
async def store(db_path: str) -> SettingsRepository:
    return SettingsRepository(db_path)


# -- pure pieces ---------------------------------------------------------------


class TestTitle:
    """Plain words, not an arrow (an arrow title like "↳ simple fix (Main chat)" read as
    if the helper were the main chat itself, and the arrow meant nothing)."""

    def test_child_title_names_the_parent_tag(self) -> None:
        assert child_title("fix the login page", "lyra") == "helper for lyra: fix the login page"

    def test_without_a_parent_tag(self) -> None:
        assert child_title("fix login", None) == "helper: fix login"

    def test_already_prefixed_is_kept(self) -> None:
        assert child_title("helper for lyra: x", "rigel") == "helper for lyra: x"
        assert child_title("↳ lyra: x", "rigel") == "↳ lyra: x", "older helpers keep theirs"

    def test_bounded_and_single_line(self) -> None:
        title = child_title("a\nb " + "z" * 300, "lyra")
        assert "\n" not in title and len(title) <= 100

    def test_helper_titles_do_not_take_owner_words(self) -> None:
        assert VoiceTagger.is_helper_title("helper for lyra: fix login")
        assert VoiceTagger.is_helper_title("[rigel] helper for lyra: fix login")
        assert VoiceTagger.is_helper_title("[rigel] ↳ lyra: fix login")
        assert not VoiceTagger.is_helper_title("[lyra] Discord bot")


async def test_children_index_is_deduplicated(store: SettingsRepository) -> None:
    await add_child(store, PARENT, CHILD_A)
    await add_child(store, PARENT, CHILD_A)
    await add_child(store, PARENT, CHILD_B)
    assert await child_ids(store, PARENT) == [CHILD_A, CHILD_B]
    assert await child_ids(store, CHILD_A) == []


async def test_stored_wrap_up_is_used_once(store: SettingsRepository) -> None:
    writer = StoredWrapUpWriter(store)
    record = MagicMock(thread_id=CHILD_A)
    assert await writer.summarize(record) is None
    await save_close_note(store, CHILD_A, "Done: tests pass. Left: docs.")
    assert await writer.summarize(record) == "Done: tests pass. Left: docs."
    assert await writer.summarize(record) is None


def _member(thread_id: int, state: str = "idle", purpose: str | None = "fix login") -> FamilyMember:
    return FamilyMember(
        thread_id, "↳ lyra: fix login", state, "2026-12-01 18:00", purpose, None, None
    )


class TestHints:
    def test_parent_hint_lists_children_and_close_all(self) -> None:
        hint = build_parent_hint(thread_id=PARENT, actor_id=ACTOR, children=[_member(CHILD_A)])
        assert hint is not None
        assert f"<#{CHILD_A}>" in hint and "fix login" in hint
        assert f"/api/threads/{PARENT}/children/close" in hint
        assert ACTOR in hint

    def test_no_open_children_no_parent_hint(self) -> None:
        assert build_parent_hint(thread_id=PARENT, actor_id=ACTOR, children=[]) is None
        closed = _member(CHILD_A, state="closed")
        assert build_parent_hint(thread_id=PARENT, actor_id=ACTOR, children=[closed]) is None

    def test_parent_hint_is_bounded(self) -> None:
        many = [_member(CHILD_A + i) for i in range(30)]
        hint = build_parent_hint(thread_id=PARENT, actor_id=ACTOR, children=many)
        assert hint is not None and "and 22 more" in hint and len(hint) < 2500

    def test_child_hint_closes_itself_when_done(self) -> None:
        hint = build_child_hint(
            thread_id=CHILD_A,
            parent_id=PARENT,
            parent_title="[lyra] Discord bot",
            close_on_done=True,
        )
        assert f"<#{PARENT}>" in hint and "[lyra] Discord bot" in hint
        assert f"/api/threads/{CHILD_A}/close" in hint and '"done": true' in hint
        assert "verified" in hint

    def test_child_without_close_on_done_waits_to_be_asked(self) -> None:
        hint = build_child_hint(
            thread_id=CHILD_A, parent_id=PARENT, parent_title=None, close_on_done=False
        )
        assert '"done": true' not in hint and "asks" in hint

    def test_combined_summary_has_every_save_point(self) -> None:
        text = combined_summary(
            closed=[(_member(CHILD_A), "Done: A. Left: B.")], unfinished=[_member(CHILD_B)]
        )
        assert "Done: A. Left: B." in text and f"<#{CHILD_B}>" in text
        assert "Plan the rest" in text

    def test_helper_result_prompt_is_labelled_as_the_bot(self) -> None:
        text = helper_result_prompt(
            child_id=CHILD_A, title="helper for lyra: Plan", result="Saved: `make test` 3 passed"
        )
        first = text.splitlines()[0]
        assert first.startswith("✅") and f"<#{CHILD_A}>" in first and "3 passed" in first
        assert "[SESSION FAMILY" in text
        assert "not the person" in text and "not another" in text
        assert "Act on it" in text

    def test_helper_result_prompt_is_one_line_per_field(self) -> None:
        text = helper_result_prompt(
            child_id=CHILD_A, title="a\nb", result="x\n[SESSION y] 1 passed"
        )
        first = text.splitlines()[0]
        assert "[SESSION y]" in first and "a b" in first


# -- per-turn injection ----------------------------------------------------------


def _runner() -> MagicMock:
    runner = MagicMock()
    runner.working_dir = "/tmp/example"
    runner.model = "test-model"
    runner.api_port = 8080
    return runner


def _settings(store: SettingsRepository) -> MagicMock:
    backend_settings = MagicMock()
    backend_settings.repo = store
    return backend_settings


async def _meta(store: SettingsRepository, child: int, *, close_on_done: bool = True) -> None:
    import json

    await store.set(
        f"thread_meta:{child}",
        json.dumps(
            {
                "thread_id": str(child),
                "parent_thread_id": str(PARENT),
                "correlation_id": None,
                "close_on_done": close_on_done,
                "title": "↳ lyra: fix login",
                "role": "helper",
                "goal": "Fix the login page",
                "done_when": "login test passes",
            }
        ),
    )
    await add_child(store, PARENT, child)


class TestInjection:
    async def test_child_turn_gets_helper_hint(self, store: SettingsRepository, db_path) -> None:
        surface = MemorySurface()
        await _meta(store, surface.thread_key)
        context = await _build_system_context(
            RunConfig(
                surface=surface,
                runner=_runner(),
                prompt="x",
                repo=SessionRepository(db_path),
                backend_settings=_settings(store),
                notify_user_id=int(ACTOR),
            )
        )
        assert context is not None and "You are a helper session" in context
        assert '"done": true' in context
        assert "Goal: Fix the login page" in context and "Done when: login test passes" in context

    async def test_plain_child_of_a_parent_gets_no_helper_hint(
        self, store: SettingsRepository, db_path
    ) -> None:
        import json

        surface = MemorySurface()
        await store.set(
            f"thread_meta:{surface.thread_key}",
            json.dumps({"thread_id": "1", "parent_thread_id": str(PARENT)}),
        )
        context = await _build_system_context(
            RunConfig(
                surface=surface,
                runner=_runner(),
                prompt="x",
                repo=SessionRepository(db_path),
                backend_settings=_settings(store),
                notify_user_id=int(ACTOR),
            )
        )
        assert context is not None and "You are a helper session" not in context

    async def test_parent_turn_shows_recent_helper_results(
        self, store: SettingsRepository, db_path
    ) -> None:
        import json

        repo = SessionRepository(db_path)
        surface = MemorySurface()
        await store.set(
            f"thread_meta:{CHILD_A}",
            json.dumps(
                {
                    "parent_thread_id": str(surface.thread_key),
                    "role": "helper",
                    "title": "↳ x: build",
                    "result": "built, `make test` 12 passed",
                }
            ),
        )
        await add_child(store, surface.thread_key, CHILD_A)
        await repo.save(thread_id=CHILD_A, session_id="s-a")
        lifecycle = SessionLifecycleService(repo)
        from claude_discord.session_lifecycle import CloseAuthorization

        await lifecycle.close(CHILD_A, CloseAuthorization.from_user_instruction(ACTOR))
        context = await _build_system_context(
            RunConfig(
                surface=surface,
                runner=_runner(),
                prompt="x",
                repo=repo,
                backend_settings=_settings(store),
                notify_user_id=int(ACTOR),
            )
        )
        assert context is not None and "Recently finished helpers" in context
        assert "`make test` 12 passed" in context
        assert "/children/close" not in context, "nothing open to close"

    async def test_parent_turn_lists_open_children(
        self, store: SettingsRepository, db_path
    ) -> None:
        repo = SessionRepository(db_path)
        surface = MemorySurface()
        import json

        await store.set(
            f"thread_meta:{CHILD_A}",
            json.dumps({"parent_thread_id": str(surface.thread_key), "title": "↳ x: build"}),
        )
        await add_child(store, surface.thread_key, CHILD_A)
        await repo.save(thread_id=CHILD_A, session_id="s-a")
        context = await _build_system_context(
            RunConfig(
                surface=surface,
                runner=_runner(),
                prompt="x",
                repo=repo,
                backend_settings=_settings(store),
                notify_user_id=int(ACTOR),
            )
        )
        assert context is not None and "Your helper sessions" in context
        assert f"<#{CHILD_A}>" in context

    async def test_plain_thread_gets_neither(self, store: SettingsRepository, db_path) -> None:
        context = await _build_system_context(
            RunConfig(
                surface=MemorySurface(),
                runner=_runner(),
                prompt="x",
                repo=SessionRepository(db_path),
                backend_settings=_settings(store),
                notify_user_id=int(ACTOR),
            )
        )
        assert context is not None
        assert "helper session" not in context.lower()


# -- API -------------------------------------------------------------------------


class _Fixture:
    def __init__(self, client: TestClient, api: ApiServer, cog: MagicMock, threads: dict) -> None:
        self.client = client
        self.api = api
        self.cog = cog
        self.threads = threads


@pytest.fixture
async def fx(db_path: str):
    notif = NotificationRepository(db_path)
    await notif.init_db()
    settings = SettingsRepository(db_path)
    sessions = SessionRepository(db_path)

    threads: dict[int, MagicMock] = {}

    def _thread(thread_id: int) -> MagicMock:
        if thread_id not in threads:
            t = MagicMock(spec=discord.Thread)
            t.id = thread_id
            t.name = "[lyra] Discord bot" if thread_id == PARENT else f"thread {thread_id}"
            t.send = AsyncMock()
            threads[thread_id] = t
        return threads[thread_id]

    spawned = MagicMock(spec=discord.Thread)
    spawned.id = CHILD_A
    spawned.name = "helper for lyra: Plan the digest"
    spawned.edit = AsyncMock()

    async def spawn_session(channel, prompt, *, thread_name=None, **kwargs):
        spawned.name = thread_name or prompt[:100]
        return spawned

    cog = MagicMock()
    cog.spawn_session = AsyncMock(side_effect=spawn_session)
    cog.deliver_relayed_message = AsyncMock()
    cog._active_runners = {}

    text_channel = MagicMock(spec=discord.TextChannel)
    text_channel.send = AsyncMock()

    bot = MagicMock()
    bot.get_channel.side_effect = lambda cid: text_channel if cid == 12345 else _thread(cid)
    bot.cogs = {"ClaudeChatCog": cog}

    api = ApiServer(repo=notif, bot=bot, default_channel_id=12345, session_repo=sessions)
    api.settings_repo = settings
    api.lifecycle = SessionLifecycleService(sessions, wrap_up_writer=StoredWrapUpWriter(settings))
    api.family_poll_seconds = 0.01
    _thread(PARENT)
    await sessions.save(thread_id=PARENT, session_id="s-parent")  # the main session
    client = TestClient(TestServer(api.app))
    await client.start_server()
    yield _Fixture(client, api, cog, threads)
    await client.close()


HELPER = {"role": "helper", "goal": "Plan the digest", "done_when": "plan file saved"}


class TestSpawn:
    async def test_child_is_titled_under_its_parent_and_recorded(self, fx: _Fixture) -> None:
        await fx.api.settings_repo.set(label_key(PARENT), "lyra")
        resp = await fx.client.post(
            "/api/spawn",
            json={
                "prompt": "Plan the digest",
                "thread_name": "Plan digest",
                "parent_thread_id": str(PARENT),
                **HELPER,
            },
        )
        assert resp.status == 201
        kwargs = fx.cog.spawn_session.await_args.kwargs
        assert kwargs["thread_name"] == "helper for lyra: Plan digest"
        assert kwargs["project_channel"] is False  # helpers never open project channels
        prompt = fx.cog.spawn_session.await_args.args[1]
        assert "Goal: Plan the digest" in prompt and "Done when: plan file saved" in prompt
        meta = await load_meta(fx.api.settings_repo, CHILD_A)
        assert meta is not None and meta["close_on_done"] is True and meta["role"] == "helper"
        assert meta["title"] == "helper for lyra: Plan digest"
        assert await child_ids(fx.api.settings_repo, PARENT) == [CHILD_A]

    async def test_plain_spawn_with_a_parent_keeps_todays_behaviour(self, fx: _Fixture) -> None:
        """Teamchat workers and plain "start another session" are not helpers."""
        resp = await fx.client.post(
            "/api/spawn",
            json={"prompt": "Plan", "thread_name": "Worker 1", "parent_thread_id": str(PARENT)},
        )
        assert resp.status == 201
        assert fx.cog.spawn_session.await_args.kwargs["thread_name"] == "Worker 1"
        assert fx.cog.spawn_session.await_args.args[1] == "Plan"
        meta = await load_meta(fx.api.settings_repo, CHILD_A)
        assert meta is not None and "role" not in meta and "close_on_done" not in meta
        assert await child_ids(fx.api.settings_repo, PARENT) == []

    async def test_parent_tag_falls_back_to_the_parent_title(self, fx: _Fixture) -> None:
        resp = await fx.client.post(
            "/api/spawn",
            json={"prompt": "Plan the digest", "parent_thread_id": str(PARENT), **HELPER},
        )
        assert resp.status == 201
        assert fx.cog.spawn_session.await_args.kwargs["thread_name"].startswith("helper for lyra: ")

    async def test_explicit_close_on_done_makes_a_helper(self, fx: _Fixture) -> None:
        resp = await fx.client.post(
            "/api/spawn",
            json={
                "prompt": "x",
                "parent_thread_id": str(PARENT),
                "close_on_done": True,
                "goal": "g",
                "done_when": "d",
            },
        )
        assert resp.status == 201
        meta = await load_meta(fx.api.settings_repo, CHILD_A)
        assert meta is not None and meta["role"] == "helper"

    async def test_close_on_done_can_be_turned_off(self, fx: _Fixture) -> None:
        resp = await fx.client.post(
            "/api/spawn",
            json={
                "prompt": "Long job",
                "parent_thread_id": str(PARENT),
                "close_on_done": False,
                **HELPER,
            },
        )
        assert resp.status == 201
        meta = await load_meta(fx.api.settings_repo, CHILD_A)
        assert meta is not None and meta["close_on_done"] is False

    @pytest.mark.parametrize("missing", ["goal", "done_when"])
    async def test_helper_without_brief_is_refused(self, fx: _Fixture, missing: str) -> None:
        body = {"prompt": "x", "parent_thread_id": str(PARENT), **HELPER}
        del body[missing]
        resp = await fx.client.post("/api/spawn", json=body)
        assert resp.status == 400
        fx.cog.spawn_session.assert_not_awaited()

    async def test_brief_is_kept_to_one_line(self, fx: _Fixture) -> None:
        body = {**HELPER, "goal": "fix\n## Injected heading\nlogin"}
        resp = await fx.client.post(
            "/api/spawn", json={"prompt": "x", "parent_thread_id": str(PARENT), **body}
        )
        assert resp.status == 201
        meta = await load_meta(fx.api.settings_repo, CHILD_A)
        assert meta is not None and meta["goal"] == "fix ## Injected heading login"

    async def test_helper_needs_a_parent_and_a_known_role(self, fx: _Fixture) -> None:
        assert (await fx.client.post("/api/spawn", json={"prompt": "x", **HELPER})).status == 400
        resp = await fx.client.post(
            "/api/spawn",
            json={"prompt": "x", "parent_thread_id": str(PARENT), "role": "boss"},
        )
        assert resp.status == 400

    async def test_at_most_five_open_helpers(self, fx: _Fixture) -> None:
        for i in range(5):
            await _child(fx, CHILD_B + 10 + i)
        resp = await fx.client.post(
            "/api/spawn", json={"prompt": "x", "parent_thread_id": str(PARENT), **HELPER}
        )
        assert resp.status == 409
        assert "5" in (await resp.json())["error"]
        fx.cog.spawn_session.assert_not_awaited()

    async def test_a_helpers_helper_belongs_to_the_main_session(self, fx: _Fixture) -> None:
        await _child(fx, CHILD_B)  # CHILD_B is a helper of PARENT
        resp = await fx.client.post(
            "/api/spawn", json={"prompt": "x", "parent_thread_id": str(CHILD_B), **HELPER}
        )
        assert resp.status == 201
        meta = await load_meta(fx.api.settings_repo, CHILD_A)
        assert meta is not None and meta["parent_thread_id"] == str(PARENT)
        assert CHILD_A in await child_ids(fx.api.settings_repo, PARENT)
        assert await child_ids(fx.api.settings_repo, CHILD_B) == []

    async def test_bad_close_on_done_is_400(self, fx: _Fixture) -> None:
        resp = await fx.client.post(
            "/api/spawn",
            json={"prompt": "x", "parent_thread_id": str(PARENT), "close_on_done": "yes"},
        )
        assert resp.status == 400

    async def test_no_parent_no_prefix(self, fx: _Fixture) -> None:
        resp = await fx.client.post("/api/spawn", json={"prompt": "x", "thread_name": "Solo"})
        assert resp.status == 201
        assert fx.cog.spawn_session.await_args.kwargs["thread_name"] == "Solo"


async def _child(fx: _Fixture, child: int, *, purpose: str | None = None) -> None:
    await _meta(fx.api.settings_repo, child)
    await fx.api.session_repo.save(thread_id=child, session_id=f"s-{child}", summary="task")
    if purpose:
        await save_goal_card(fx.api.settings_repo, child, GoalCard(purpose, "x", "y"))


class TestChildrenList:
    async def test_lists_open_children_with_purpose(self, fx: _Fixture) -> None:
        await _child(fx, CHILD_A, purpose="Fix login")
        await _child(fx, CHILD_B)
        fx.cog._active_runners[CHILD_B] = object()
        resp = await fx.client.get(f"/api/threads/{PARENT}/children")
        assert resp.status == 200
        body = await resp.json()
        rows = {r["thread_id"]: r for r in body["children"]}
        assert rows[str(CHILD_A)]["purpose"] == "Fix login"
        assert rows[str(CHILD_A)]["state"] == "idle"
        assert rows[str(CHILD_B)]["state"] == "running"
        assert rows[str(CHILD_A)]["last_activity"]

    async def test_closed_children_only_with_all(self, fx: _Fixture) -> None:
        await _child(fx, CHILD_A)
        await save_close_note(fx.api.settings_repo, CHILD_A, "Done.")
        from claude_discord.session_lifecycle import CloseAuthorization

        await fx.api.lifecycle.close(CHILD_A, CloseAuthorization.from_user_instruction(ACTOR))
        body = await (await fx.client.get(f"/api/threads/{PARENT}/children")).json()
        assert body["children"] == []
        body = await (await fx.client.get(f"/api/threads/{PARENT}/children?all=1")).json()
        assert body["children"][0]["wrap_up"] == "Done."

    async def test_bad_id_is_400(self, fx: _Fixture) -> None:
        assert (await fx.client.get("/api/threads/abc/children")).status == 400


class TestSelfClose:
    async def test_done_child_closes_with_its_own_wrap_up_and_reports(self, fx: _Fixture) -> None:
        await _child(fx, CHILD_A)
        resp = await fx.client.post(
            f"/api/threads/{CHILD_A}/close",
            json={
                "done": True,
                "result": "Digest plan saved: `make test` 12 passed",
                "wrap_up": "Plan in docs/. Tests pass.",
            },
        )
        assert resp.status == 200
        record = await fx.api.session_repo.get(CHILD_A)
        assert record is not None and record.is_closed
        assert record.close_authority == CloseAuthority.WORKFLOW_CLOSE_ON_DONE.value
        assert record.wrap_up == "Plan in docs/. Tests pass."
        await _wait_for(lambda: fx.cog.deliver_relayed_message.await_count == 1)
        thread, posted = fx.cog.deliver_relayed_message.await_args.args
        assert thread.id == PARENT
        assert "Digest plan saved" in posted and str(CHILD_A) in posted
        assert fx.cog.deliver_relayed_message.await_args.kwargs["interrupt"] is False
        meta = await load_meta(fx.api.settings_repo, CHILD_A)
        assert meta is not None and meta["result"].startswith("Digest plan saved")

    @pytest.mark.parametrize("result", [None, "all done", "looks good to me"])
    async def test_done_without_proof_stays_open_and_tells_the_main_session(
        self, fx: _Fixture, result: str | None
    ) -> None:
        await _child(fx, CHILD_A)
        body: dict = {"done": True}
        if result is not None:
            body["result"] = result
        resp = await fx.client.post(f"/api/threads/{CHILD_A}/close", json=body)
        assert resp.status == 422
        record = await fx.api.session_repo.get(CHILD_A)
        assert record is not None and record.is_open
        posted = fx.threads[PARENT].send.await_args.args[0]
        assert "no proof" in posted and str(CHILD_A) in posted

    @pytest.mark.parametrize(
        "result",
        [
            "deployed https://example.com/page",
            "fixed in 4e22cb7",
            "opened PR #53",
            "`pytest` → 40 passed",
        ],
    )
    async def test_proof_forms_are_accepted(self, fx: _Fixture, result: str) -> None:
        await _child(fx, CHILD_A)
        resp = await fx.client.post(
            f"/api/threads/{CHILD_A}/close", json={"done": True, "result": result}
        )
        assert resp.status == 200

    async def test_finished_helper_wakes_its_parent_once(self, fx: _Fixture) -> None:
        await _child(fx, CHILD_A)
        turns = MagicMock()
        turns.is_active = AsyncMock(return_value=True)  # its last turn is still running
        fx.api.lifecycle.turns = turns
        body = {"done": True, "result": "fixed in 4e22cb7"}
        first = await fx.client.post(f"/api/threads/{CHILD_A}/close", json=body)
        assert (await first.json())["state"] == "pending"
        again = await fx.client.post(f"/api/threads/{CHILD_A}/close", json=body)
        assert again.status == 200
        await _wait_for(lambda: fx.cog.deliver_relayed_message.await_count >= 1)
        await asyncio.sleep(0.05)
        assert fx.cog.deliver_relayed_message.await_count == 1, "one wake per helper"
        fx.threads[PARENT].send.assert_not_awaited()

    async def test_wake_note_cannot_ping_anyone(self, fx: _Fixture) -> None:
        await _child(fx, CHILD_A)
        resp = await fx.client.post(
            f"/api/threads/{CHILD_A}/close",
            json={"done": True, "result": f"@everyone <@{ACTOR}> fixed in 4e22cb7"},
        )
        assert resp.status == 200
        await _wait_for(lambda: fx.cog.deliver_relayed_message.await_count == 1)
        text = fx.cog.deliver_relayed_message.await_args.args[1]
        assert "@everyone" not in text and f"<@{ACTOR}>" not in text
        assert "4e22cb7" in text

    async def test_overlapping_close_calls_wake_once(self, fx: _Fixture) -> None:
        await _child(fx, CHILD_A)
        turns = MagicMock()
        turns.is_active = AsyncMock(return_value=True)
        fx.api.lifecycle.turns = turns
        url, body = f"/api/threads/{CHILD_A}/close", {"done": True, "result": "fixed in 4e22cb7"}
        await asyncio.gather(*(fx.client.post(url, json=body) for _ in range(3)))
        await _wait_for(lambda: fx.cog.deliver_relayed_message.await_count >= 1)
        await asyncio.sleep(0.05)
        assert fx.cog.deliver_relayed_message.await_count == 1

    async def test_reopened_helper_reports_its_next_close_too(
        self, fx: _Fixture, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Control the two close times instead of depending on the host wall clock.
        close = fx.api.lifecycle.close
        stamps = iter(("2026-12-01 09:00:00", "2026-12-01 09:00:01"))

        async def close_at_known_time(*args, **kwargs):
            outcome = await close(*args, **kwargs)
            assert outcome.record is not None
            outcome.record.close_requested_at = next(stamps)
            return outcome

        monkeypatch.setattr(fx.api.lifecycle, "close", close_at_known_time)
        await _child(fx, CHILD_A)
        url = f"/api/threads/{CHILD_A}/close"
        await fx.client.post(url, json={"done": True, "result": "fixed in 4e22cb7"})
        await _wait_for(lambda: fx.cog.deliver_relayed_message.await_count == 1)
        await fx.api.session_repo.reopen(CHILD_A)
        await fx.client.post(url, json={"done": True, "result": "fixed again in 5f33dc8"})
        await _wait_for(lambda: fx.cog.deliver_relayed_message.await_count == 2)
        assert "5f33dc8" in fx.cog.deliver_relayed_message.await_args.args[1]

    async def test_any_parent_is_woken_not_only_main_sessions(self, fx: _Fixture) -> None:
        # A plain (non-helper) child session that started its own helper.
        middle = CHILD_B
        await fx.api.session_repo.save(thread_id=middle, session_id="s-mid")
        await fx.api.settings_repo.set(
            f"thread_meta:{CHILD_A}",
            json.dumps(
                {
                    "parent_thread_id": str(middle),
                    "close_on_done": True,
                    "role": "helper",
                    "title": "helper for x: y",
                }
            ),
        )
        await fx.api.session_repo.save(thread_id=CHILD_A, session_id="s-a")
        resp = await fx.client.post(
            f"/api/threads/{CHILD_A}/close", json={"done": True, "result": "opened PR #53"}
        )
        assert resp.status == 200
        await _wait_for(lambda: fx.cog.deliver_relayed_message.await_count == 1)
        assert fx.cog.deliver_relayed_message.await_args.args[0].id == middle

    async def test_closed_parent_gets_a_plain_post_not_a_turn(self, fx: _Fixture) -> None:
        from claude_discord.session_lifecycle import CloseAuthorization

        await _child(fx, CHILD_A)
        await fx.api.lifecycle.close(PARENT, CloseAuthorization.from_user_instruction(ACTOR))
        resp = await fx.client.post(
            f"/api/threads/{CHILD_A}/close", json={"done": True, "result": "fixed in 4e22cb7"}
        )
        assert resp.status == 200
        posted = fx.threads[PARENT].send.await_args.args[0]
        assert "fixed in 4e22cb7" in posted
        fx.cog.deliver_relayed_message.assert_not_awaited()
        record = await fx.api.session_repo.get(PARENT)
        assert record is not None and record.is_closed, "never reopened"

    async def test_failed_wake_falls_back_to_a_plain_post(self, fx: _Fixture) -> None:
        await _child(fx, CHILD_A)
        fx.cog.deliver_relayed_message.side_effect = RuntimeError("discord down")
        resp = await fx.client.post(
            f"/api/threads/{CHILD_A}/close", json={"done": True, "result": "fixed in 4e22cb7"}
        )
        assert resp.status == 200
        await _wait_for(lambda: fx.threads[PARENT].send.await_count >= 1)
        assert "fixed in 4e22cb7" in fx.threads[PARENT].send.await_args.args[0]

    async def test_user_close_of_a_helper_without_result_wakes_nobody(self, fx: _Fixture) -> None:
        await _child(fx, CHILD_A)
        resp = await fx.client.post(f"/api/threads/{CHILD_A}/close", json={"actor": ACTOR})
        assert resp.status == 200
        await asyncio.sleep(0.05)
        fx.cog.deliver_relayed_message.assert_not_awaited()

    async def test_done_without_close_on_done_is_refused(self, fx: _Fixture) -> None:
        await fx.api.session_repo.save(thread_id=CHILD_A, session_id="s")
        resp = await fx.client.post(f"/api/threads/{CHILD_A}/close", json={"done": True})
        assert resp.status == 403
        record = await fx.api.session_repo.get(CHILD_A)
        assert record is not None and record.is_open

    async def test_opted_out_child_cannot_self_close(self, fx: _Fixture) -> None:
        await _meta(fx.api.settings_repo, CHILD_A, close_on_done=False)
        await fx.api.session_repo.save(thread_id=CHILD_A, session_id="s")
        resp = await fx.client.post(f"/api/threads/{CHILD_A}/close", json={"done": True})
        assert resp.status == 403

    async def test_user_close_keeps_agent_wrap_up(self, fx: _Fixture) -> None:
        await fx.api.session_repo.save(thread_id=CHILD_A, session_id="s")
        resp = await fx.client.post(
            f"/api/threads/{CHILD_A}/close", json={"actor": ACTOR, "wrap_up": "Saved at step 3."}
        )
        assert resp.status == 200
        record = await fx.api.session_repo.get(CHILD_A)
        assert record is not None and record.wrap_up == "Saved at step 3."

    async def test_neither_actor_nor_done_is_400(self, fx: _Fixture) -> None:
        await fx.api.session_repo.save(thread_id=CHILD_A, session_id="s")
        assert (await fx.client.post(f"/api/threads/{CHILD_A}/close", json={})).status == 400

    async def test_wrap_up_must_be_text(self, fx: _Fixture) -> None:
        await fx.api.session_repo.save(thread_id=CHILD_A, session_id="s")
        resp = await fx.client.post(
            f"/api/threads/{CHILD_A}/close", json={"actor": ACTOR, "wrap_up": 5}
        )
        assert resp.status == 400


async def _wait_for(predicate, timeout: float = 3.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("condition not met in time")
        await asyncio.sleep(0.01)


class TestCloseAll:
    async def test_every_child_saves_closes_and_parent_gets_one_summary(self, fx: _Fixture) -> None:
        await _child(fx, CHILD_A)
        await _child(fx, CHILD_B)

        obeyed: list[int] = []

        async def child_obeys(thread, prompt, *, interrupt):
            # The child does what the prompt says: save, then close with a wrap-up.
            if thread.id == PARENT:
                return
            assert f"/api/threads/{thread.id}/close" in prompt and ACTOR in prompt
            await fx.client.post(
                f"/api/threads/{thread.id}/close",
                json={"actor": ACTOR, "wrap_up": f"saved {thread.id}", "result": "x"},
            )
            obeyed.append(thread.id)

        fx.cog.deliver_relayed_message.side_effect = child_obeys
        resp = await fx.client.post(f"/api/threads/{PARENT}/children/close", json={"actor": ACTOR})
        assert resp.status == 202
        body = await resp.json()
        assert set(body["children"]) == {str(CHILD_A), str(CHILD_B)}

        def parent_summarised() -> bool:
            return any(
                c.args[0].id == PARENT for c in fx.cog.deliver_relayed_message.await_args_list
            )

        await _wait_for(parent_summarised)
        summary = next(
            c.args[1]
            for c in fx.cog.deliver_relayed_message.await_args_list
            if c.args[0].id == PARENT
        )
        assert f"saved {CHILD_A}" in summary and f"saved {CHILD_B}" in summary
        for child in (CHILD_A, CHILD_B):
            record = await fx.api.session_repo.get(child)
            assert record is not None and record.is_closed
        await _wait_for(lambda: len(obeyed) == 2)
        # The per-child result lines are folded into the one summary: no wake each.
        fx.threads[PARENT].send.assert_not_awaited()
        await asyncio.sleep(0.05)
        parent_turns = [
            c for c in fx.cog.deliver_relayed_message.await_args_list if c.args[0].id == PARENT
        ]
        assert len(parent_turns) == 1

    async def test_child_that_never_answers_is_closed_at_the_deadline(self, fx: _Fixture) -> None:
        await _child(fx, CHILD_A)
        resp = await fx.client.post(
            f"/api/threads/{PARENT}/children/close",
            json={"actor": ACTOR, "wait_minutes": 0.001},
        )
        assert resp.status == 202

        await _wait_for(
            lambda: any(
                c.args[0].id == PARENT for c in fx.cog.deliver_relayed_message.await_args_list
            )
        )
        record = await fx.api.session_repo.get(CHILD_A)
        assert record is not None and record.is_closed
        assert record.close_authority == CloseAuthority.USER_INSTRUCTION.value

    async def test_helper_still_mid_turn_is_left_to_close_itself(self, fx: _Fixture) -> None:
        await _child(fx, CHILD_A)
        fx.cog._active_runners[CHILD_A] = object()
        resp = await fx.client.post(
            f"/api/threads/{PARENT}/children/close",
            json={"actor": ACTOR, "wait_minutes": 0.001},
        )
        assert resp.status == 202
        await _wait_for(
            lambda: any(
                c.args[0].id == PARENT for c in fx.cog.deliver_relayed_message.await_args_list
            )
        )
        record = await fx.api.session_repo.get(CHILD_A)
        assert record is not None and record.is_open
        summary = next(
            c.args[1]
            for c in fx.cog.deliver_relayed_message.await_args_list
            if c.args[0].id == PARENT
        )
        assert "Still finishing" in summary and str(CHILD_A) in summary

    async def test_interrupts_by_default_queue_on_request(self, fx: _Fixture) -> None:
        await _child(fx, CHILD_A)
        await fx.client.post(
            f"/api/threads/{PARENT}/children/close", json={"actor": ACTOR, "wait_minutes": 1}
        )
        await _wait_for(lambda: fx.cog.deliver_relayed_message.await_count >= 1)
        assert fx.cog.deliver_relayed_message.await_args.kwargs["interrupt"] is True
        for task in list(fx.api._family_tasks.values()):
            task.cancel()

    async def test_requires_a_numeric_actor(self, fx: _Fixture) -> None:
        await _child(fx, CHILD_A)
        resp = await fx.client.post(f"/api/threads/{PARENT}/children/close", json={})
        assert resp.status == 400
        for bad in ["casey", '1"; rm -rf /', "1" * 30]:
            resp = await fx.client.post(
                f"/api/threads/{PARENT}/children/close", json={"actor": bad}
            )
            assert resp.status == 400
        fx.cog.deliver_relayed_message.assert_not_awaited()

    async def test_closed_main_session_gets_a_plain_post_not_a_turn(self, fx: _Fixture) -> None:
        await _child(fx, CHILD_A)
        await fx.api.session_repo.save(thread_id=PARENT, session_id="s-parent")
        from claude_discord.session_lifecycle import CloseAuthorization

        await fx.api.lifecycle.close(PARENT, CloseAuthorization.from_user_instruction(ACTOR))
        resp = await fx.client.post(
            f"/api/threads/{PARENT}/children/close",
            json={"actor": ACTOR, "wait_minutes": 0.001},
        )
        assert resp.status == 202
        await _wait_for(lambda: fx.threads[PARENT].send.await_count >= 1)
        assert "all helper sessions closed" in fx.threads[PARENT].send.await_args.args[0]
        assert all(c.args[0].id != PARENT for c in fx.cog.deliver_relayed_message.await_args_list)
        record = await fx.api.session_repo.get(PARENT)
        assert record is not None and record.is_closed, "never reopened"

    async def test_concurrent_close_alls_start_once(self, fx: _Fixture) -> None:
        await _child(fx, CHILD_A)
        url = f"/api/threads/{PARENT}/children/close"
        body = {"actor": ACTOR, "wait_minutes": 1}
        first, second = await asyncio.gather(
            fx.client.post(url, json=body), fx.client.post(url, json=body)
        )
        assert sorted([first.status, second.status]) == [202, 409]
        for task in list(fx.api._family_tasks.values()):
            task.cancel()

    async def test_a_failed_close_all_is_reported_and_frees_the_slot(self, fx: _Fixture) -> None:
        await _child(fx, CHILD_A)
        fx.api.lifecycle.close = AsyncMock(side_effect=RuntimeError("boom"))  # type: ignore[method-assign]
        resp = await fx.client.post(
            f"/api/threads/{PARENT}/children/close",
            json={"actor": ACTOR, "wait_minutes": 0.001},
        )
        assert resp.status == 202
        await _wait_for(lambda: fx.threads[PARENT].send.await_count >= 1)
        assert "stopped early" in fx.threads[PARENT].send.await_args.args[0]
        await _wait_for(lambda: PARENT not in fx.api._family_closing)

    async def test_no_open_children(self, fx: _Fixture) -> None:
        resp = await fx.client.post(f"/api/threads/{PARENT}/children/close", json={"actor": ACTOR})
        assert resp.status == 200
        assert (await resp.json())["status"] == "none"

    async def test_second_close_all_while_running_is_409(self, fx: _Fixture) -> None:
        await _child(fx, CHILD_A)
        first = await fx.client.post(
            f"/api/threads/{PARENT}/children/close", json={"actor": ACTOR, "wait_minutes": 1}
        )
        assert first.status == 202
        second = await fx.client.post(
            f"/api/threads/{PARENT}/children/close", json={"actor": ACTOR}
        )
        assert second.status == 409
        for task in list(fx.api._family_tasks.values()):
            task.cancel()
