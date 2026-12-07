"""Tests for friendly agent-name routing over the relay API."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from claude_discord.agent_router import parse_agent_routes
from claude_discord.database.notification_repo import NotificationRepository
from claude_discord.ext.api_server import ApiServer


def test_parse_agent_routes_accepts_aliases_and_normalized_names() -> None:
    directory = parse_agent_routes("homepc=110000000000000105|casey,casey ai; laptop:222; dana=333")

    assert directory.resolve("HomePC").thread_id == 110000000000000105
    assert directory.resolve("casey ai").thread_id == 110000000000000105
    assert directory.resolve("casey").thread_id == 110000000000000105
    assert directory.resolve("Laptop").thread_id == 222
    assert directory.resolve("DANA").thread_id == 333


def test_parse_agent_routes_accepts_remote_ccdb_targets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HOMEPC_RELAY_SECRET", "secret-value")
    directory = parse_agent_routes(
        """
        {
          "homepc": {
            "url": "https://casey.example/api/agents/homepc/message",
            "secret_env": "HOMEPC_RELAY_SECRET",
            "aliases": ["casey", "casey ai"]
          }
        }
        """
    )

    route = directory.resolve("Home PC")

    assert route.thread_id is None
    assert route.remote_url == "https://casey.example/api/agents/homepc/message"
    assert route.bearer_token == "secret-value"
    public = route.to_public_dict()
    assert public["target"] == "remote"
    assert "secret-value" not in str(public)


def test_parse_agent_routes_rejects_missing_remote_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HOMEPC_RELAY_SECRET", raising=False)
    with pytest.raises(ValueError, match="HOMEPC_RELAY_SECRET"):
        parse_agent_routes(
            '{"homepc": {"url": "https://casey.example/api/agents/homepc/message",'
            ' "secret_env": "HOMEPC_RELAY_SECRET"}}'
        )


def test_parse_agent_routes_rejects_duplicate_aliases() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        parse_agent_routes("homepc=111|main;dana=222|main")


class FakeThread:
    def __init__(self, thread_id: int, name: str = "Target thread") -> None:
        self.id = thread_id
        self.name = name


@pytest.fixture
async def repo(tmp_path) -> NotificationRepository:
    repo = NotificationRepository(str(tmp_path / "notifications.db"))
    await repo.init_db()
    return repo


@pytest.mark.asyncio
async def test_agent_message_endpoint_delivers_to_named_route(
    repo: NotificationRepository, monkeypatch: pytest.MonkeyPatch
) -> None:
    import discord

    monkeypatch.setenv("CCDB_AGENT_ROUTES", "homepc=777|casey,casey ai")
    monkeypatch.setattr(discord, "Thread", FakeThread)

    target_thread = FakeThread(777, "Overall Discord bot changes")
    cog = MagicMock()
    cog.deliver_relayed_message = AsyncMock()
    bot = MagicMock()
    bot.cogs = {"ClaudeChatCog": cog}
    bot.get_channel.return_value = target_thread

    api = ApiServer(repo=repo, bot=bot, default_channel_id=12345)
    server = TestServer(api.app)
    client = TestClient(server)
    await client.start_server()
    try:
        resp = await client.post(
            "/api/agents/Casey%20AI/message",
            json={"text": "Search Casey's main projects for PhotoBoard tools.", "from_thread": 111},
        )
        assert resp.status == 202
        body = await resp.json()
        assert body["status"] == "delivered"
        assert body["agent_id"] == "homepc"
        assert body["thread_id"] == 777

        await asyncio.sleep(0)
        cog.deliver_relayed_message.assert_awaited_once()
        delivered_thread, prompt = cog.deliver_relayed_message.await_args.args
        assert delivered_thread is target_thread
        assert "Search Casey's main projects for PhotoBoard tools." in prompt
        assert "thread 111" in prompt
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_agent_message_endpoint_forwards_to_remote_route(
    repo: NotificationRepository, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, object] = {}

    async def remote_handler(request: web.Request) -> web.Response:
        seen["auth"] = request.headers.get("Authorization")
        seen["body"] = await request.json()
        return web.json_response(
            {"status": "delivered", "agent_id": "homepc", "thread_id": 999},
            status=202,
        )

    remote_app = web.Application()
    remote_app.router.add_post("/api/agents/homepc/message", remote_handler)
    remote_server = TestServer(remote_app)
    remote_client = TestClient(remote_server)
    await remote_client.start_server()

    try:
        monkeypatch.setenv("HOMEPC_RELAY_SECRET", "secret-value")
        monkeypatch.setenv(
            "CCDB_AGENT_ROUTES",
            (
                '{"homepc": {"url": "'
                f"{remote_client.make_url('/api/agents/homepc/message')}"
                '", "secret_env": "HOMEPC_RELAY_SECRET", "aliases": ["casey"]}}'
            ),
        )
        bot = MagicMock()
        bot.cogs = {}
        api = ApiServer(repo=repo, bot=bot, default_channel_id=12345)
        server = TestServer(api.app)
        client = TestClient(server)
        await client.start_server()
        try:
            resp = await client.post(
                "/api/agents/casey/message",
                json={"text": "find rentdesk", "from_thread": 111, "hop": 1},
            )
            assert resp.status == 202
            body = await resp.json()
            assert body["status"] == "delivered"
            assert body["agent_id"] == "homepc"
            assert seen["auth"] == "Bearer secret-value"
            assert seen["body"] == {"text": "find rentdesk", "from_thread": 111, "hop": 1}
        finally:
            await client.close()
    finally:
        await remote_client.close()


@pytest.mark.asyncio
async def test_agent_project_lookup_endpoint_forwards_to_remote_project_lookup(
    repo: NotificationRepository, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, object] = {}

    async def remote_handler(request: web.Request) -> web.Response:
        seen["body"] = await request.json()
        return web.json_response(
            {
                "status": "spawned",
                "thread_id": "444",
                "thread_name": "🔎 Project lookup · rentdesk",
                "working_dir": "/home/user/projects",
            },
            status=201,
        )

    remote_app = web.Application()
    remote_app.router.add_post("/api/project-lookup", remote_handler)
    remote_server = TestServer(remote_app)
    remote_client = TestClient(remote_server)
    await remote_client.start_server()

    try:
        monkeypatch.setenv("CCDB_AGENT_ID", "dana")
        monkeypatch.setenv(
            "CCDB_AGENT_ROUTES",
            (
                '{"homepc": {"url": "'
                f"{remote_client.make_url('/api/project-lookup')}"
                '", "aliases": ["casey", "casey ai"]}}'
            ),
        )
        bot = MagicMock()
        bot.cogs = {}
        api = ApiServer(repo=repo, bot=bot, default_channel_id=12345)
        server = TestServer(api.app)
        client = TestClient(server)
        await client.start_server()
        try:
            resp = await client.post(
                "/api/agents/casey/project-lookup",
                json={"text": "find the rentdesk folder", "from_thread": 111},
            )
            assert resp.status == 201
            body = await resp.json()
            assert body["status"] == "spawned"
            assert body["agent_id"] == "homepc"
            assert body["target"] == "remote"
            assert body["thread_id"] == "444"
            assert seen["body"] == {
                "text": "find the rentdesk folder",
                "from_thread": 111,
                "from_agent": "dana",
            }
        finally:
            await client.close()
    finally:
        await remote_client.close()


@pytest.mark.asyncio
async def test_agent_project_lookup_endpoint_requires_lookup_text(
    repo: NotificationRepository, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CCDB_AGENT_ROUTES", "homepc=https://casey.example/api/project-lookup")
    bot = MagicMock()
    bot.cogs = {}
    api = ApiServer(repo=repo, bot=bot, default_channel_id=12345)
    server = TestServer(api.app)
    client = TestClient(server)
    await client.start_server()
    try:
        resp = await client.post("/api/agents/homepc/project-lookup", json={})
        assert resp.status == 400
        body = await resp.json()
        assert "text or query is required" in body["error"]
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_agent_message_endpoint_returns_404_for_unknown_agent(
    repo: NotificationRepository, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CCDB_AGENT_ROUTES", "homepc=777")
    bot = MagicMock()
    bot.cogs = {"ClaudeChatCog": MagicMock()}

    api = ApiServer(repo=repo, bot=bot, default_channel_id=12345)
    server = TestServer(api.app)
    client = TestClient(server)
    await client.start_server()
    try:
        resp = await client.post(
            "/api/agents/dana/message",
            json={"text": "hello", "from_thread": 111},
        )
        assert resp.status == 404
        body = await resp.json()
        assert "Known agents: homepc" in body["error"]
    finally:
        await client.close()
