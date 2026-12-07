"""Tests for thread_mode — the session's mode shown in its thread name."""

# ruff: noqa: F811 — pytest fixtures shared from other test modules are named as arguments.
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import discord
import pytest

from claude_discord.thread_mode import default_mode, mode_of, with_mode
from claude_discord.voice_labels import strip_title_tag, tagged_title, title_tag
from tests.test_project_launcher import cog as launcher_cog  # noqa: F401
from tests.test_project_launcher import interaction
from tests.test_session_family import HELPER, PARENT, _Fixture, db_path, fx  # noqa: F401


class TestWithMode:
    def test_puts_the_mode_in_front(self) -> None:
        assert with_mode("eBay listing bot", "plan") == "[plan] eBay listing bot"

    def test_no_mode_leaves_the_title_alone(self) -> None:
        assert with_mode("eBay listing bot", None) == "eBay listing bot"

    def test_replaces_an_existing_mode(self) -> None:
        assert with_mode("[plan] eBay listing bot", "build") == "[build] eBay listing bot"

    def test_keeps_the_spoken_tag_first(self) -> None:
        assert with_mode("[castor] eBay bot", "plan") == "[castor] [plan] eBay bot"
        assert with_mode("[castor] [plan] eBay bot", "build") == "[castor] [build] eBay bot"

    def test_unknown_mode_is_ignored(self) -> None:
        assert with_mode("eBay bot", "party") == "eBay bot"

    def test_fits_discords_limit(self) -> None:
        title = with_mode("x" * 120, "plan")
        assert len(title) == 100 and title.startswith("[plan] ")


class TestModeOf:
    def test_reads_the_mode(self) -> None:
        assert mode_of("[plan] eBay bot") == "plan"
        assert mode_of("[castor] [build] eBay bot") == "build"

    def test_none_without_a_mode(self) -> None:
        assert mode_of("[castor] eBay bot") is None
        assert mode_of("eBay bot") is None


class TestVoiceTagsLeaveTheModeAlone:
    """A mode word must never be read as a spoken tag, or the tagger would eat it."""

    def test_mode_is_not_a_spoken_tag(self) -> None:
        assert title_tag("[plan] eBay bot") is None
        assert strip_title_tag("[plan] eBay bot") == "[plan] eBay bot"

    def test_tagging_keeps_the_mode(self) -> None:
        assert tagged_title("[plan] eBay bot", "castor") == "[castor] [plan] eBay bot"
        assert strip_title_tag("[castor] [plan] eBay bot") == "[plan] eBay bot"


class TestDefaultMode:
    def test_off_by_default(self) -> None:
        assert default_mode() is None

    def test_reads_the_setting(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CCDB_DEFAULT_MODE", "plan")
        assert default_mode() == "plan"

    def test_ignores_unknown_values(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CCDB_DEFAULT_MODE", "party")
        assert default_mode() is None


# -- where new threads are named ----------------------------------------------


def _chat_cog():  # noqa: ANN202
    from claude_discord.cogs.claude_chat import ClaudeChatCog

    repo = MagicMock()
    repo.get = AsyncMock(return_value=None)
    repo.save = AsyncMock()
    cog = ClaudeChatCog(bot=MagicMock(), repo=repo, runner=MagicMock())
    cog._run_claude = AsyncMock()
    return cog


def _message(content: str = "eBay listing bot") -> MagicMock:
    msg = MagicMock(spec=discord.Message)
    msg.author = MagicMock(bot=False, id=42)
    msg.content = content
    msg.attachments = []
    msg.channel = MagicMock(spec=discord.TextChannel)
    msg.channel.id = 111
    thread = MagicMock(spec=discord.Thread)
    thread.send = AsyncMock()
    msg.create_thread = AsyncMock(return_value=thread)
    return msg


class TestNewThreadsShowTheMode:
    async def test_a_typed_message_thread(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CCDB_DEFAULT_MODE", "plan")
        cog = _chat_cog()
        msg = _message()
        await cog._handle_new_conversation(msg)
        assert msg.create_thread.await_args.kwargs["name"] == "[plan] eBay listing bot"

    async def test_unset_means_no_label(self) -> None:
        cog = _chat_cog()
        msg = _message()
        await cog._handle_new_conversation(msg)
        assert msg.create_thread.await_args.kwargs["name"] == "eBay listing bot"

    async def test_a_folder_thread(self, monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
        monkeypatch.setenv("CCDB_DEFAULT_MODE", "plan")
        cog = _chat_cog()
        msg = _message()
        await cog._start_folder_thread(msg, str(tmp_path), "list my shoes")
        assert msg.create_thread.await_args.kwargs["name"] == "[plan] list my shoes"

    async def test_a_suggested_title_keeps_the_mode_and_drops_the_tag(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import claude_discord.cogs.claude_chat as chat_mod

        cog = _chat_cog()
        cog.runner.command = "claude"
        monkeypatch.setattr(chat_mod, "suggest_title", AsyncMock(return_value="eBay bot"))
        thread = MagicMock(spec=discord.Thread)
        thread.id = 5
        thread.name = "[vega] [plan] make an ebay thing"
        thread.edit = AsyncMock()
        await cog._background_rename_thread(thread, "make an ebay thing")
        thread.edit.assert_awaited_once_with(name="[plan] eBay bot")

    async def test_a_launcher_thread(
        self,
        monkeypatch: pytest.MonkeyPatch,
        launcher_cog,
        tmp_path,
    ) -> None:
        monkeypatch.setenv("CCDB_DEFAULT_MODE", "plan")
        event = interaction()
        thread = MagicMock(spec=discord.Thread)
        thread.id = 333
        thread.mention = "<#333>"
        thread.add_user = AsyncMock()
        thread.send = AsyncMock()
        event.channel.create_thread = AsyncMock(return_value=thread)
        await launcher_cog.new_session(event, str(tmp_path))
        name = event.channel.create_thread.await_args.kwargs["name"]
        assert name == f"[plan] 📂 {tmp_path.name}"

    async def test_an_api_spawn(self, monkeypatch: pytest.MonkeyPatch, fx: _Fixture) -> None:
        monkeypatch.setenv("CCDB_DEFAULT_MODE", "plan")
        resp = await fx.client.post("/api/spawn", json={"prompt": "x", "thread_name": "Solo"})
        assert resp.status == 201
        assert fx.cog.spawn_session.await_args.kwargs["thread_name"] == "[plan] Solo"

    async def test_helpers_get_no_mode(self, monkeypatch: pytest.MonkeyPatch, fx: _Fixture) -> None:
        """A helper's title must start "helper for", which the voice tagger reads."""
        monkeypatch.setenv("CCDB_DEFAULT_MODE", "plan")
        resp = await fx.client.post(
            "/api/spawn",
            json={
                "prompt": "x",
                "thread_name": "Digest",
                "parent_thread_id": str(PARENT),
                **HELPER,
            },
        )
        assert resp.status == 201
        assert fx.cog.spawn_session.await_args.kwargs["thread_name"].startswith("helper for")
