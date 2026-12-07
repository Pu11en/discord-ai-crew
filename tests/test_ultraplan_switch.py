"""Ultraplan switch-over: trial projects, 'go back', quiet record, channel fallback."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from claude_discord import ultraplan_switch as sw
from claude_discord.ultraplan_workers import NOTES_DIR, WorkerPool

from .test_ultraplan_workers import FakeSessions, Posts

TRIAL = {"CCDB_ULTRAPLAN_SWITCHED": "acme-email-system, Acme-gaming"}


def test_all_off_by_default() -> None:
    assert sw.go_back({}) is False
    assert sw.record_enabled({}) is False
    assert sw.switched({}) is None, "unset = every project, the workers' old behaviour"
    assert sw.uses_worker("/p/blue-harbor", {}) is True


def test_trial_only_the_two_projects_use_workers() -> None:
    assert sw.uses_worker("/p/acme-email-system", TRIAL)
    assert sw.uses_worker("/p/Acme-gaming", TRIAL)
    assert not sw.uses_worker("/p/blue-harbor", TRIAL)
    assert not sw.uses_worker("/p/discord-ai-crew", TRIAL)
    assert sw.uses_worker("/p/x", {"CCDB_ULTRAPLAN_SWITCHED": "all"})
    assert sw.uses_worker("/p/blue-harbor", {"CCDB_ULTRAPLAN_SWITCHED": "/p/blue-harbor"})


def test_go_back_means_no_worker_anywhere() -> None:
    env = {**TRIAL, "CCDB_ULTRAPLAN_GO_BACK": "on"}
    assert not sw.uses_worker("/p/acme-email-system", env)
    assert not sw.uses_worker("/p/x", {"CCDB_ULTRAPLAN_GO_BACK": "on"})


def _notes(folder: Path) -> dict[str, str]:
    notes = folder / NOTES_DIR
    (notes / "reports").mkdir(parents=True)
    (notes / "NOTES.md").write_text("Client prefers short replies.\n")
    (notes / "reports" / "20261205-100000-acme-email.md").write_text("# full report\n")
    return {
        str(p.relative_to(folder)): p.read_text() for p in sorted(notes.rglob("*")) if p.is_file()
    }


def test_notes_hint_only_after_go_back(tmp_path: Path) -> None:
    folder = tmp_path / "acme-email-system"
    before = _notes(folder)
    on = {"CCDB_ULTRAPLAN_WORKERS": "on", **TRIAL}
    assert sw.notes_hint(str(folder), on) is None, "the worker still runs it: no hint"
    hint = sw.notes_hint(str(folder), {**on, "CCDB_ULTRAPLAN_GO_BACK": "on"})
    assert hint is not None
    assert str(folder / NOTES_DIR) in hint and "20261205-100000-acme-email.md" in hint
    assert sw.notes_hint(str(folder), {}) is not None, "workers off: the chat is in charge"
    assert sw.notes_hint(str(tmp_path / "no-notes"), {"CCDB_ULTRAPLAN_GO_BACK": "on"}) is None
    after = {
        str(p.relative_to(folder)): p.read_text()
        for p in sorted((folder / NOTES_DIR).rglob("*"))
        if p.is_file()
    }
    assert after == before, "notes intact"


def test_channel_project_from_the_roots(tmp_path: Path) -> None:
    for name in ("blue-harbor", "Acme-gaming", ".hidden"):
        (tmp_path / name).mkdir()
    env = {"CCDB_PROJECT_ROOTS": str(tmp_path)}
    assert sw.channel_project("🎬-blue-harbor", env=env) == str(tmp_path / "blue-harbor")
    assert sw.channel_project("📂-acme-gaming", env=env) == str(tmp_path / "Acme-gaming")
    assert sw.channel_project("general", env=env) is None
    assert sw.channel_project("hidden", env=env) is None
    assert sw.project_folders(["Acme-gaming", "missing"], env) == [str(tmp_path / "Acme-gaming")]


class Records:
    def __init__(self, fail: bool = False) -> None:
        self.sent: list[tuple[str, str, str, list[str]]] = []
        self.fail = fail

    async def __call__(self, folder: str, project: str, short: str, files: list[str]) -> None:
        if self.fail:
            raise RuntimeError("Discord said no")
        self.sent.append((folder, project, short, list(files)))


async def test_finished_result_also_goes_to_the_quiet_record(tmp_path: Path) -> None:
    folder = tmp_path / "p" / "acme-gaming"
    folder.mkdir(parents=True)
    picture = folder / "lobby.png"
    picture.write_bytes(b"\x89PNG")
    sessions, posts, records = FakeSessions(), Posts(), Records()
    pool = WorkerPool(sessions, root=str(tmp_path / "s"), post=posts, record=records)
    pool.owner_id = 488
    await pool.feed(str(folder), "Acme gaming", "Fix the lobby.")
    sid = sessions.started[0]["sid"]
    await pool.report(sid, short="Acme gaming: lobby fixed.", full="all", picture=str(picture))
    assert posts.sent[0][0].startswith("Acme gaming: lobby fixed.")
    assert records.sent == [
        (str(folder), "Acme gaming", "Acme gaming: lobby fixed.", [str(picture)])
    ], "same words and picture, no ping in the record"


async def test_a_failed_record_never_loses_the_result(tmp_path: Path) -> None:
    folder = tmp_path / "p" / "blue-harbor"
    folder.mkdir(parents=True)
    sessions, posts = FakeSessions(), Posts()
    pool = WorkerPool(sessions, root=str(tmp_path / "s"), post=posts, record=Records(fail=True))
    await pool.feed(str(folder), "Blue Harbor", "Go.")
    record = await pool.report(sessions.started[0]["sid"], short="Blue Harbor: done.", full="x")
    assert record["message_id"] is not None and len(posts.sent) == 1


def test_record_text_has_no_ping() -> None:
    text = sw.record_text("Acme email", "3 drafts ready.")
    assert "Acme email" in text and "3 drafts ready." in text and "<@" not in text


_ = (json, os, Any, pytest)


async def test_a_project_chat_is_told_about_the_worker_notes_after_go_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """'go back': every chat in that folder hears where the worker's notes are."""
    from unittest.mock import AsyncMock, patch

    from claude_discord.cogs import _run_helper
    from claude_discord.goal_card import GoalCard
    from tests.test_unattended_runs import _config

    folder = tmp_path / "acme-email-system"
    _notes(folder)
    config = _config(folder, unattended=False)
    loaded = GoalCard("purpose", "scope", "done")
    monkeypatch.setenv("CCDB_ULTRAPLAN_WORKERS", "on")
    with patch("claude_discord.cogs._run_helper.load_goal_card", AsyncMock(return_value=loaded)):
        assert "ultraplan_notes" not in await _run_helper._dynamic_hints(config)
        monkeypatch.setenv("CCDB_ULTRAPLAN_GO_BACK", "on")
        hints = await _run_helper._dynamic_hints(config)
    assert str(folder / NOTES_DIR) in hints["ultraplan_notes"]


# -- check D: Ultraplan switched off, a project channel still reaches the project ----


def _channel_message(text: str, channel_name: str, category: int) -> Any:
    from unittest.mock import AsyncMock, MagicMock

    import discord

    msg = MagicMock(spec=discord.Message)
    msg.id = 7001
    msg.author = MagicMock()
    msg.author.bot = False
    msg.author.id = 42
    msg.type = discord.MessageType.default
    msg.guild = MagicMock()
    channel = MagicMock(spec=discord.TextChannel)
    channel.id = 6001
    channel.name = channel_name
    channel.category_id = category
    channel.send = AsyncMock()
    msg.channel = channel
    msg.content = text
    msg.attachments = []
    msg.stickers = []
    msg.created_at = None
    thread = MagicMock(spec=discord.Thread)
    thread.id = 6002
    msg.create_thread = AsyncMock(return_value=thread)
    return msg


@pytest.mark.parametrize("fixed_rules", ["", "on"])
async def test_check_d_project_channel_reaches_its_project_with_ultraplan_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fixed_rules: str
) -> None:
    from unittest.mock import AsyncMock, MagicMock

    from claude_discord import ultraplan_rules
    from claude_discord.cogs.claude_chat import ClaudeChatCog

    folder = tmp_path / "Acme-gaming"
    folder.mkdir()
    (tmp_path / "blue-harbor").mkdir()
    monkeypatch.delenv("CCDB_ULTRAPLAN_THREAD_ID", raising=False)  # Ultraplan off on purpose
    monkeypatch.delenv("CCDB_ULTRAPLAN_CHANNEL_ID", raising=False)
    monkeypatch.setenv("CCDB_PROJECT_CHANNELS", "on")
    monkeypatch.setenv("CCDB_PROJECTS_CATEGORY_ID", "900")
    monkeypatch.setenv("CCDB_PROJECT_ROOTS", str(tmp_path))
    monkeypatch.setenv("CCDB_ULTRAPLAN_FIXED_RULES", fixed_rules)
    if fixed_rules:
        work = MagicMock()
        work.projects.return_value = [str(folder)]
        work.deliver = AsyncMock(return_value=False)  # no chat open there (threads closed)
        ultraplan_rules.register(
            ultraplan_rules.FixedRules(None, work, state_file=str(tmp_path / "r.json"))
        )
    try:
        repo = MagicMock()
        repo.get = AsyncMock(return_value=None)
        cog = ClaudeChatCog(bot=MagicMock(), repo=repo, runner=MagicMock(), channel_ids=set())
        cog._ensure_thread_members = AsyncMock(return_value=0)  # type: ignore[method-assign]
        cog._run_claude = AsyncMock()  # type: ignore[method-assign]
        cog._build_prompt_and_images = AsyncMock(  # type: ignore[method-assign]
            return_value=("Fix the lobby music.", [])
        )
        msg = _channel_message("Fix the lobby music.", "🎮-acme-gaming", 900)
        await cog.on_message(msg)
    finally:
        ultraplan_rules.register(None)
    msg.create_thread.assert_awaited_once()
    cog._run_claude.assert_awaited_once()
    call = cog._run_claude.await_args
    assert call.args[2] == "Fix the lobby music.", "their words, unchanged"
    assert call.kwargs["working_dir_override"] == str(folder), "runs in that project"
