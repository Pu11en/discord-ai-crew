"""Jog grouped by folder (Casey, 5 Dec, picture A "Spotlight").

The folder he just talked about in full, then one short line per other folder with
something going on; quiet folders are left out. A chat or helper shows only under
its own working folder (the email manager never shows under the Discord Bot).
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import discord
import pytest

from claude_code_core.frontend import NoticeLevel
from claude_code_core.session_repo import SessionRepository
from claude_discord import ultraplan_status as us
from claude_discord.cogs.event_processor import _jog_notice
from claude_discord.cogs.run_config import RunConfig
from claude_discord.concurrency import SessionRegistry
from claude_discord.database.models import init_db
from claude_discord.database.settings_repo import SettingsRepository
from claude_discord.goal_card import GoalCard
from claude_discord.session_family import add_child

ULTRAPLAN = 777001
EMAIL_CHAT = 2**53 + 21
EMAIL_HELPER = 2**53 + 22
BOT_HELPER = 2**53 + 23


@pytest.fixture
async def db_path():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    await init_db(path)
    yield path
    os.unlink(path)


@pytest.fixture
def folders(tmp_path: Path) -> SimpleNamespace:
    made = SimpleNamespace(
        main=tmp_path / "projects",
        bot=tmp_path / "discord-ai-crew",
        email=tmp_path / "acme-email-system",
        quiet=tmp_path / "blue-harbor",
    )
    for folder in vars(made).values():
        folder.mkdir()
    return made


@pytest.fixture
def live(monkeypatch: pytest.MonkeyPatch, folders: SimpleNamespace):
    """Jog by folder on; the live data a real moment gives (via ``us.collect``):
    the email manager chat is working in Acme email, Blue Harbor is quiet."""
    monkeypatch.setenv("CCDB_JOG", "on")
    monkeypatch.setenv("CCDB_JOG_BY_FOLDER", "on")
    monkeypatch.setenv(us.ENV, "on")
    monkeypatch.setenv("CCDB_ULTRAPLAN_THREAD_ID", str(ULTRAPLAN))
    monkeypatch.setenv("CCDB_HELPERS_HIDDEN", "on")

    async def source() -> us.Snapshot:
        return us.collect(
            now=time.time(),
            sessions=[
                {
                    "working_dir": str(folders.email),
                    "state": "running",
                    "now": "drafting the reply to James",
                },
                {"working_dir": str(folders.email), "state": "running"},
            ],
            deck=[
                {"folder": str(folders.email), "open": 2, "titles": ["Go live?"]},
                {"folder": str(folders.quiet), "open": 0, "titles": []},
                {"folder": str(folders.bot), "open": 5, "titles": ["Voice name?"]},
            ],
            crews={"acme-email-system": "vega"},
        )

    us.register(source)
    card = GoalCard(
        "Run all their chats",
        "scope",
        "done",
        about="The bot that runs all your chats",
        now="one-chat build, 6 of 10 parts done",
        done=["SYS map look approved"],
        next="calmer SYS map",
    )
    with patch("claude_discord.goal_card.load_goal_card", AsyncMock(return_value=card)):
        yield
    us.register(None)


async def _chat(
    store: SettingsRepository,
    repo: SessionRepository,
    key: int,
    folder: Path,
    *,
    role: str | None,
    title: str,
) -> None:
    meta: dict[str, object] = {"parent_thread_id": str(ULTRAPLAN), "title": title}
    if role:
        meta["role"] = role
    await store.set(f"thread_meta:{key}", json.dumps(meta))
    await add_child(store, ULTRAPLAN, key)
    await repo.save(thread_id=key, session_id=f"s{key}", working_dir=str(folder))


def _config(
    db_path: str, thread_id: int, folder: Path, registry: SessionRegistry | None = None
) -> RunConfig:
    thread = MagicMock(spec=discord.Thread)
    thread.id = thread_id
    runner = MagicMock()
    runner.working_dir = str(folder)
    return RunConfig(
        runner=runner,
        prompt="hi",
        thread=thread,
        repo=SessionRepository(db_path),
        registry=registry,
        backend_settings=SimpleNamespace(repo=SettingsRepository(db_path)),  # type: ignore[arg-type]
    )


async def _body(
    db_path: str, thread_id: int, folder: Path, registry: SessionRegistry | None = None
) -> tuple[str, str]:
    config = _config(db_path, thread_id, folder, registry)
    notice = await _jog_notice(config, NoticeLevel.SUCCESS, ())
    assert notice is not None
    return notice.title or "", notice.body or ""


class TestUltraplanByFolder:
    async def test_bot_in_full_first_then_one_line_for_acme_email(
        self, live, db_path: str, folders: SimpleNamespace
    ) -> None:
        title, body = await _body(db_path, ULTRAPLAN, folders.main)
        assert title.startswith("📁 Discord Bot")
        where = body.index("**Where we are:** one-chat build")
        others = body.index("**Your other folders:**")
        email = body.index("**Acme email system \\(Vega\\)**")
        assert where < others < email
        # One short line for Acme email, its chat's own words in it.
        line = body[email:].split("\n")[0]
        assert "drafting the reply to James" in line
        assert body[others:].count("Acme email") == 1
        # Quiet folders are absent; the bot is the section on top, not a line.
        assert "Blue harbor" not in body
        assert "Discord ai crew" not in body
        assert "Busy projects" not in body


class TestEmailManagerShowsOnlyUnderAcmeEmail:
    async def test_not_under_discord_bot_in_ultraplans_jog(
        self, live, db_path: str, folders: SimpleNamespace
    ) -> None:
        store, repo = SettingsRepository(db_path), SessionRepository(db_path)
        await _chat(store, repo, EMAIL_CHAT, folders.email, role=None, title="email manager")
        await _chat(
            store, repo, EMAIL_HELPER, folders.email, role="helper", title="helper: fix the inbox"
        )
        await _chat(
            store, repo, BOT_HELPER, folders.bot, role="helper", title="helper: tidy the SYS map"
        )
        _, body = await _body(db_path, ULTRAPLAN, folders.main)
        own = body[: body.index("**Your other folders:**")]
        assert "**Helpers working:** tidy the SYS map" in own
        assert "email manager" not in body
        assert "fix the inbox" not in own
        assert "**Acme email system \\(Vega\\)**" in body[len(own) :]

    async def test_its_own_jog_is_acme_email_in_full(
        self, live, db_path: str, folders: SimpleNamespace
    ) -> None:
        store, repo = SettingsRepository(db_path), SessionRepository(db_path)
        await _chat(store, repo, EMAIL_CHAT, folders.email, role=None, title="email manager")
        title, body = await _body(db_path, EMAIL_CHAT, folders.email)
        assert title.startswith("📁 acme-email-system")
        assert "**Where we are:**" in body
        others = body[body.index("**Your other folders:**") :]
        # Its own folder is the section on top, never a line again.
        assert "Acme email" not in others
        assert "**Discord ai crew**" in others
        assert "Blue harbor" not in body


class TestCurrentFolderWorkCountsAsRunning:
    """Check 1 (7 Dec): the email Jog said "Nothing running" while an email helper ran."""

    @pytest.fixture
    def registry(self, folders: SimpleNamespace) -> SessionRegistry:
        live = SessionRegistry()
        # The email chat itself is mid-turn while its Jog is made.
        live.register(EMAIL_CHAT, "answer James", str(folders.email))
        return live

    async def test_own_helper_running_is_not_nothing_running(
        self, live, db_path: str, folders: SimpleNamespace, registry: SessionRegistry
    ) -> None:
        store, repo = SettingsRepository(db_path), SessionRepository(db_path)
        await _chat(store, repo, EMAIL_CHAT, folders.email, role=None, title="email manager")
        await store.set(
            f"thread_meta:{EMAIL_HELPER}",
            json.dumps(
                {"parent_thread_id": str(EMAIL_CHAT), "role": "helper", "title": "helper: fix"}
            ),
        )
        await add_child(store, EMAIL_CHAT, EMAIL_HELPER)
        await repo.save(thread_id=EMAIL_HELPER, session_id="h", working_dir=str(folders.email))
        registry.register(EMAIL_HELPER, "fix", str(folders.email))
        _, body = await _body(db_path, EMAIL_CHAT, folders.email, registry)
        assert "**Helpers working:** fix" in body
        assert "Nothing running" not in body
        # Listed once, as its helper, not again as other work in the folder.
        assert "Also working here" not in body
        # The chat itself is not shown as other work.
        assert "answer James" not in body

    async def test_ultraplans_helper_in_acme_email_shows_under_acme_email(
        self, live, db_path: str, folders: SimpleNamespace, registry: SessionRegistry
    ) -> None:
        store, repo = SettingsRepository(db_path), SessionRepository(db_path)
        await _chat(store, repo, EMAIL_CHAT, folders.email, role=None, title="email manager")
        await _chat(
            store, repo, EMAIL_HELPER, folders.email, role="helper", title="helper: fix the inbox"
        )
        registry.register(EMAIL_HELPER, "fix the inbox", str(folders.email))
        _, body = await _body(db_path, EMAIL_CHAT, folders.email, registry)
        own = body[: body.index("**Your other folders:**")]
        assert "**Also working here:** fix the inbox" in own
        assert "Nothing running" not in body

    async def test_ordinary_side_chat_in_the_same_folder_shows_and_counts(
        self, live, db_path: str, folders: SimpleNamespace, registry: SessionRegistry
    ) -> None:
        """Check 2 (7 Dec): a side chat filed as the email chat's child vanished."""
        store, repo = SettingsRepository(db_path), SessionRepository(db_path)
        side = 2**53 + 31
        await store.set(
            f"thread_meta:{side}",
            json.dumps({"parent_thread_id": str(EMAIL_CHAT), "title": "invoice chat"}),
        )
        await add_child(store, EMAIL_CHAT, side)
        await repo.save(thread_id=side, session_id="side", working_dir=str(folders.email))
        registry.register(side, "invoices", str(folders.email))
        _, body = await _body(db_path, EMAIL_CHAT, folders.email, registry)
        own = body[: body.index("**Your other folders:**")]
        assert "**Also working here:** invoice chat" in own
        assert "Helpers working" not in body
        assert "Nothing running" not in body

    async def test_nothing_running_when_only_the_chat_itself_runs(
        self, live, db_path: str, folders: SimpleNamespace, registry: SessionRegistry
    ) -> None:
        _, body = await _body(db_path, EMAIL_CHAT, folders.email, registry)
        assert "Nothing running right now" in body
        assert "Also working here" not in body


class TestFlagOff:
    async def test_other_chats_keep_the_old_jog(
        self, live, db_path: str, folders: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("CCDB_JOG_BY_FOLDER")
        _, body = await _body(db_path, EMAIL_CHAT, folders.email)
        assert "Your other folders" not in body
        assert "Busy projects" not in body
