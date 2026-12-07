"""Passwords go through a 🔒 pop-up into a 0600 file, never into chat or logs."""

from __future__ import annotations

import logging
import os
import stat
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import discord
import pytest
from aiohttp.test_utils import TestClient, TestServer

from claude_discord.cogs import secret_box as cog_mod
from claude_discord.cogs.secret_box import SecretBoxCog, SecretButton, SecretModal
from claude_discord.database.models import init_db
from claude_discord.database.notification_repo import NotificationRepository
from claude_discord.ext.api_server import ApiServer
from claude_discord.secret_box import normalize_name, save_secret, secret_path, secrets_dir

SECRET = "hunter2-Very$ecret"


@pytest.fixture(autouse=True)
def box(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    where = tmp_path / "secrets"
    monkeypatch.setenv("CCDB_SECRETS_DIR", str(where))
    return where


class TestStore:
    def test_names_are_normalised_or_refused(self) -> None:
        assert normalize_name("wp admin-password") == "WP_ADMIN_PASSWORD"
        assert normalize_name("../etc/passwd") is None
        assert normalize_name("") is None
        assert normalize_name("1ABC") is None

    def test_saved_owner_only_and_atomic(self, box: Path) -> None:
        path = save_secret("WP_PASS", f"  {SECRET}\n")
        assert path == box / "WP_PASS" == secret_path("WP_PASS") and secrets_dir() == box
        assert path.read_text() == SECRET
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert stat.S_IMODE(box.stat().st_mode) == 0o700
        assert [p.name for p in box.iterdir()] == ["WP_PASS"]  # no temp file left

    def test_refuses_bad_names_and_empty_values(self) -> None:
        with pytest.raises(ValueError):
            save_secret("../x", SECRET)
        with pytest.raises(ValueError):
            save_secret("WP_PASS", "   ")


def _interaction(user_id: int = 7) -> MagicMock:
    inter = MagicMock()
    inter.user.id = user_id
    inter.response.send_message = AsyncMock()
    inter.response.send_modal = AsyncMock()
    return inter


class TestDiscord:
    async def test_modal_saves_and_never_echoes_or_logs(
        self, box: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        SecretBoxCog(MagicMock(), allowed_user_ids={7})
        modal = SecretModal("WP_PASS")
        modal.value._value = SECRET  # what the person typed
        inter = _interaction()
        with caplog.at_level(logging.DEBUG):
            await modal.on_submit(inter)
        assert (box / "WP_PASS").read_text() == SECRET
        said = str(inter.response.send_message.await_args)
        assert "WP_PASS" in said and SECRET not in said
        assert SECRET not in caplog.text

    async def test_strangers_cannot_save_or_open(self, box: Path) -> None:
        SecretBoxCog(MagicMock(), allowed_user_ids={7})
        modal = SecretModal("WP_PASS")
        modal.value._value = SECRET
        await modal.on_submit(_interaction(user_id=99))
        assert not (box / "WP_PASS").exists()
        inter = _interaction(user_id=99)
        await SecretButton("WP_PASS").callback(inter)
        inter.response.send_modal.assert_not_awaited()

    async def test_button_opens_the_modal_and_survives_restarts(self) -> None:
        SecretBoxCog(MagicMock(), allowed_user_ids=None)
        button = SecretButton("WP_PASS")
        assert button.item.custom_id == "ccdb:secret:WP_PASS"
        inter = _interaction()
        await button.callback(inter)
        sent = inter.response.send_modal.await_args.args[0]
        assert isinstance(sent, SecretModal) and sent.secret_name == "WP_PASS"
        match = cog_mod.SecretButton.__discord_ui_compiled_template__.fullmatch(
            "ccdb:secret:WP_PASS"
        )
        assert match is not None
        rebuilt = await SecretButton.from_custom_id(inter, button.item, match)
        assert rebuilt.secret_name == "WP_PASS"

    async def test_request_posts_a_button(self) -> None:
        cog = SecretBoxCog(MagicMock(), allowed_user_ids=None)
        channel = MagicMock()
        channel.send = AsyncMock()
        await cog.request(channel, "WP_PASS", "the client's WordPress")
        text = channel.send.await_args.args[0]
        view: discord.ui.View = channel.send.await_args.kwargs["view"]
        assert "WP_PASS" in text and "WordPress" in text
        assert view.children[0].custom_id == "ccdb:secret:WP_PASS"


@pytest.fixture
async def client() -> TestClient:
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    await init_db(path)
    notif = NotificationRepository(path)
    await notif.init_db()
    bot = MagicMock()
    channel = MagicMock()
    channel.send = AsyncMock()
    bot.get_channel.return_value = channel
    bot.cogs = {"SecretBoxCog": SecretBoxCog(bot, allowed_user_ids=None)}
    api = ApiServer(repo=notif, bot=bot, default_channel_id=1, host="127.0.0.1", port=0)
    c = TestClient(TestServer(api.app))
    await c.start_server()
    c.channel = channel  # type: ignore[attr-defined]
    yield c
    await c.close()
    os.unlink(path)


class TestApi:
    async def test_posts_the_button_and_returns_the_path_only(
        self, client: TestClient, box: Path
    ) -> None:
        resp = await client.post(
            "/api/secrets/request", json={"thread_id": "123", "name": "wp pass", "why": "x"}
        )
        assert resp.status == 201
        body = await resp.json()
        assert body == {
            "status": "posted",
            "name": "WP_PASS",
            "path": str(box / "WP_PASS"),
            "saved": False,
        }
        client.channel.send.assert_awaited_once()  # type: ignore[attr-defined]

    async def test_rejects_bad_input(self, client: TestClient) -> None:
        bad_name = await client.post(
            "/api/secrets/request", json={"thread_id": "1", "name": "../x"}
        )
        assert bad_name.status == 400
        bad_thread = await client.post(
            "/api/secrets/request", json={"thread_id": "abc", "name": "OK_NAME"}
        )
        assert bad_thread.status == 400
