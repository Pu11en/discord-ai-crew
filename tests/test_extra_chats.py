"""A project keeps one main chat: idle extra chats are told once to hand over and close."""

# ruff: noqa: F811 — fixtures shared from test_session_family are named as arguments.
from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

from claude_code_core.session_repo import SessionRepository
from claude_discord import extra_chats
from claude_discord.cogs import _run_helper
from claude_discord.concurrency import SessionRegistry
from claude_discord.extra_chats import TOLD_KEY, enabled, tell_extras
from claude_discord.folder_main import folder_hints
from claude_discord.session_family import META_KEY
from tests.test_session_family import db_path, store  # noqa: F401

FOLDER = "/home/x/made-up-shop"
BOT_FOLDER = "/home/x/discord-ai-crew"
MAIN, EXTRA_A, EXTRA_B, HELPER_ID = 101, 202, 303, 404


@pytest.fixture
def repo(db_path: str) -> SessionRepository:  # noqa: F811
    return SessionRepository(db_path)


async def _chat(store, repo, tid: int, folder: str = FOLDER) -> None:
    """An open chat that has done a turn in ``folder`` (so it has a seat)."""
    await repo.save(thread_id=tid, session_id=f"s-{tid}", working_dir=folder)
    await folder_hints(
        store=store,
        repo=repo,
        thread_id=tid,
        folder=folder,
        title=f"chat {tid}",
        created_at=f"2000-01-01 00:{(tid // 100) % 60:02d}:00",
    )


class _Sent:
    def __init__(self) -> None:
        self.calls: list[tuple[int, int, str]] = []

    async def __call__(self, to_thread: int, from_thread: int, text: str) -> bool:
        self.calls.append((to_thread, from_thread, text))
        return True

    @property
    def to(self) -> list[int]:
        return [c[0] for c in self.calls]


class TestSwitch:
    def test_off_by_default(self) -> None:
        assert enabled() is False

    def test_on_when_set(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CCDB_EXTRA_CHATS_CLOSE", "1")
        assert enabled() is True


class TestWhoIsTold:
    async def test_each_idle_extra_gets_one_message_the_main_none(self, store, repo) -> None:
        for tid in (MAIN, EXTRA_A, EXTRA_B):
            await _chat(store, repo, tid)
        sent = _Sent()
        told = await tell_extras(store, repo, FOLDER, send=sent)
        assert sorted(told) == [EXTRA_A, EXTRA_B]
        assert sorted(sent.to) == [EXTRA_A, EXTRA_B]
        assert MAIN not in sent.to
        for _to, from_thread, text in sent.calls:
            assert from_thread == MAIN
            assert f"<#{MAIN}>" in text and "close" in text and "Deck cards" in text
            assert "finish that step first" in text

    async def test_a_busy_extra_waits_until_its_turn_ends(self, store, repo) -> None:
        for tid in (MAIN, EXTRA_A):
            await _chat(store, repo, tid)
        sent = _Sent()
        assert await tell_extras(store, repo, FOLDER, send=sent, running={EXTRA_A}) == []
        assert sent.calls == []
        # Its turn ended: the next check tells it.
        assert await tell_extras(store, repo, FOLDER, send=sent, running=set()) == [EXTRA_A]

    async def test_helpers_are_never_told(self, store, repo) -> None:
        await _chat(store, repo, MAIN)
        meta = {"parent_thread_id": str(MAIN), "role": "helper", "title": "helper for x: y"}
        await store.set(META_KEY.format(thread_id=HELPER_ID), json.dumps(meta))
        await _chat(store, repo, HELPER_ID)
        sent = _Sent()
        assert await tell_extras(store, repo, FOLDER, send=sent) == []
        assert sent.calls == []

    async def test_ultraplan_is_never_told(self, store, repo, monkeypatch) -> None:
        await _chat(store, repo, MAIN)
        await _chat(store, repo, EXTRA_A)
        monkeypatch.setenv("CCDB_ULTRAPLAN_THREAD_ID", str(EXTRA_A))
        sent = _Sent()
        assert await tell_extras(store, repo, FOLDER, send=sent) == []

    async def test_discord_bot_extras_are_told_its_main_never(self, store, repo) -> None:
        for tid in (MAIN, EXTRA_A, EXTRA_B):
            await _chat(store, repo, tid, folder=BOT_FOLDER)
        sent = _Sent()
        told = await tell_extras(store, repo, BOT_FOLDER, send=sent)
        assert sorted(told) == [EXTRA_A, EXTRA_B]
        assert MAIN not in sent.to
        assert {from_thread for _to, from_thread, _t in sent.calls} == {MAIN}

    async def test_the_same_extra_is_told_at_most_once(self, store, repo) -> None:
        for tid in (MAIN, EXTRA_A):
            await _chat(store, repo, tid)
        sent = _Sent()
        for _ in range(3):
            await tell_extras(store, repo, FOLDER, send=sent)
        assert sent.to == [EXTRA_A]
        assert await store.get(TOLD_KEY.format(thread_id=EXTRA_A)) == str(MAIN)

    async def test_an_undelivered_message_is_tried_again(self, store, repo) -> None:
        for tid in (MAIN, EXTRA_A):
            await _chat(store, repo, tid)

        async def refused(*_a: object) -> bool:
            return False

        assert await tell_extras(store, repo, FOLDER, send=refused) == []
        sent = _Sent()
        assert await tell_extras(store, repo, FOLDER, send=sent) == [EXTRA_A]

    async def test_no_known_main_means_no_message(self, store, repo, monkeypatch) -> None:
        for tid in (MAIN, EXTRA_A, EXTRA_B):
            await _chat(store, repo, tid)

        async def no_main(*_a: object) -> None:
            return None

        monkeypatch.setattr(extra_chats, "find_main", no_main)
        sent = _Sent()
        assert await tell_extras(store, repo, FOLDER, send=sent) == []
        assert sent.calls == []

    async def test_a_lone_main_tells_nobody(self, store, repo) -> None:
        await _chat(store, repo, MAIN)
        sent = _Sent()
        assert await tell_extras(store, repo, FOLDER, send=sent) == []


def _config(store, repo, thread_id: int, registry: SessionRegistry | None = None) -> MagicMock:
    config = MagicMock()
    config.surface.thread_key = thread_id
    config.repo = repo
    config.backend_settings.repo = store
    config.runner.working_dir = FOLDER
    config.runner.api_port = 8123
    config.runner.api_secret = "test-secret"
    config.registry = registry
    config.session_origin = "discord"
    config.unattended = False
    config.slim_context = False
    return config


class TestAfterTheTurn:
    async def test_off_by_default_sends_nothing(self, store, repo, monkeypatch) -> None:
        for tid in (MAIN, EXTRA_A):
            await _chat(store, repo, tid)
        sent = _Sent()
        monkeypatch.setattr(extra_chats, "api_sender", lambda *_a: sent)
        await _run_helper._extra_chats_close(_config(store, repo, MAIN))
        assert sent.calls == []

    async def test_on_tells_idle_extras_after_any_turn(self, store, repo, monkeypatch) -> None:
        monkeypatch.setenv("CCDB_EXTRA_CHATS_CLOSE", "1")
        for tid in (MAIN, EXTRA_A, EXTRA_B):
            await _chat(store, repo, tid)
        ports: list[tuple[int, str]] = []
        sent = _Sent()

        def sender(port: int, secret: str) -> _Sent:
            ports.append((port, secret))
            return sent

        monkeypatch.setattr(extra_chats, "api_sender", sender)
        registry = SessionRegistry()
        registry.register(EXTRA_B, "busy", working_dir=FOLDER)
        await _run_helper._extra_chats_close(_config(store, repo, MAIN, registry))
        assert sent.to == [EXTRA_A]
        assert ports == [(8123, "test-secret")]

    async def test_a_failure_never_breaks_the_turn(self, store, repo, monkeypatch) -> None:
        monkeypatch.setenv("CCDB_EXTRA_CHATS_CLOSE", "1")
        for tid in (MAIN, EXTRA_A):
            await _chat(store, repo, tid)

        async def boom(*_a: object, **_k: object) -> list[int]:
            raise RuntimeError("store down")

        monkeypatch.setattr(extra_chats, "tell_extras", boom)
        await _run_helper._extra_chats_close(_config(store, repo, MAIN))


class TestSender:
    async def test_posts_a_queued_message_to_the_thread_api(self) -> None:
        from aiohttp import web
        from aiohttp.test_utils import TestServer

        seen: list[tuple[str, str, dict]] = []

        async def handler(request: web.Request) -> web.Response:
            seen.append((request.path, request.headers["Authorization"], await request.json()))
            return web.json_response({"ok": True}, status=202)

        app = web.Application()
        app.router.add_post("/api/threads/{thread_id}/message", handler)
        server = TestServer(app, host="127.0.0.1")
        await server.start_server()
        try:
            send = extra_chats.api_sender(server.port or 0, "test-secret")
            assert await send(EXTRA_A, MAIN, "hand over") is True
        finally:
            await server.close()
        assert seen == [
            (
                f"/api/threads/{EXTRA_A}/message",
                "Bearer test-secret",
                {"text": "hand over", "from_thread": MAIN, "mode": "queue"},
            )
        ]
