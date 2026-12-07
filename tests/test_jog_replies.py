"""Jog after real turns: EventProcessor finishing replies in many folders.

Works-when (Casey, 3 Dec 2026): after 20 replies in different folders every Jog
shows the right folder, status and waiting count, and nothing in it is wrong.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from claude_code_core.frontend import NoticeLevel
from claude_code_core.memory_surface import MemorySurface
from claude_discord.claude.types import MessageType, StreamEvent
from claude_discord.cogs.event_processor import EventProcessor
from claude_discord.cogs.run_config import RunConfig
from claude_discord.database.models import init_db
from claude_discord.database.settings_repo import SettingsRepository
from claude_discord.deck_status import deck_key
from claude_discord.goal_card import GoalCard, save_goal_card

COMPUTER = "http://localhost:8793/"
PHONE = "http://100.1.2.3:8793/?t=abc"


@pytest.fixture
async def store():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    await init_db(path)
    yield SettingsRepository(path)
    os.unlink(path)


def _git(*args: str, cwd: Path) -> None:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_GLOBAL="/dev/null", GIT_AUTHOR_NAME="t", GIT_COMMITTER_NAME="t")
    env.update(GIT_AUTHOR_EMAIL="t@example.invalid", GIT_COMMITTER_EMAIL="t@example.invalid")
    subprocess.run(["git", *args], cwd=cwd, env=env, check=True, capture_output=True)


def _deck(home: Path, root: Path, statuses: list[str], **extra: object) -> None:
    sid = f"s{len(list((home / 'sessions').glob('*/*')))}"
    target = home / "sessions" / deck_key(root.resolve()) / sid
    target.mkdir(parents=True)
    questions = [{"id": f"q{i}", "status": s} for i, s in enumerate(statuses)]
    (target / "state.json").write_text(json.dumps({"questions": questions, **extra}))


async def _reply(
    store: SettingsRepository,
    folder: Path,
    text: str,
    *,
    origin: str = "discord",
    thread: str = "memory:1",
) -> MemorySurface:
    surface = MemorySurface(working_dir=str(folder), external_id=thread)
    runner = MagicMock()
    runner.interrupt = AsyncMock()
    runner.working_dir = str(folder)
    runner.model = "opus"
    runner.describe_api.return_value = None
    settings = MagicMock()
    settings.repo = store
    processor = EventProcessor(
        RunConfig(
            surface=surface,
            runner=runner,
            prompt="go",
            backend_settings=settings,
            session_origin=origin,
        )
    )
    await processor.process(StreamEvent(message_type=MessageType.SYSTEM, session_id="s-1"))
    await processor.process(
        StreamEvent(message_type=MessageType.ASSISTANT, text=text, is_partial=False)
    )
    await processor.process(
        StreamEvent(
            message_type=MessageType.RESULT,
            is_complete=True,
            session_id="s-1",
            duration_ms=4200,
            input_tokens=1200,
            output_tokens=300,
        )
    )
    await processor.finalize()
    return surface


def _jog_on(monkeypatch: pytest.MonkeyPatch, home: Path) -> None:
    monkeypatch.setenv("CCDB_JOG", "on")
    monkeypatch.setenv("CCDB_DECK_HOME", str(home))
    monkeypatch.setenv("CCDB_DECK_URL", COMPUTER)
    monkeypatch.setenv("CCDB_DECK_PHONE_URL", PHONE)


async def test_jog_off_keeps_the_old_done_card(store, tmp_path: Path) -> None:
    surface = await _reply(store, tmp_path, "All set.")
    done = surface.notices[-1]
    assert done.title == "Done" and done.level is NoticeLevel.SUCCESS
    assert dict(done.fields)["Duration"] == "4.2s"
    assert done.footer is None


async def test_jog_replaces_done_card(store, tmp_path: Path, monkeypatch) -> None:
    home = tmp_path / "deck"
    folder = tmp_path / "acme-email"
    folder.mkdir()
    _deck(home, folder, ["open", "open", "answered"])
    _jog_on(monkeypatch, home)
    surface = MemorySurface(working_dir=str(folder))
    card = GoalCard(
        "Fix spam", "s", "d", done=["spam test"], about="Cold emails", now="in spam", next="fix"
    )
    await save_goal_card(store, surface.thread_key, card)
    surface = await _reply(store, folder, "Spam test is done.")
    jog = surface.notices[-1]
    assert jog.title == "📁 acme-email"
    assert jog.body is not None
    assert "**Goal: Fix spam**" in jog.body
    assert "**Where we are:** in spam" in jog.body
    assert "**Last thing done:** spam test" in jog.body
    assert "**Waiting on you: 2 questions on the Deck**" in jog.body
    assert "**Next:** fix" in jog.body
    assert COMPUTER in jog.body and PHONE in jog.body
    assert jog.footer is not None
    assert "claude" in jog.footer and "4.2s" in jog.footer and "1200 in" in jog.footer
    assert jog.fields == ()


async def test_question_reply_is_waiting_even_with_empty_deck(
    store, tmp_path: Path, monkeypatch
) -> None:
    home = tmp_path / "deck"
    (home / "sessions").mkdir(parents=True)
    _jog_on(monkeypatch, home)
    surface = await _reply(store, tmp_path, "Which one do you want, A or B?")
    jog = surface.notices[-1]
    assert jog.level is NoticeLevel.WARNING
    assert "your answer to the question above" in (jog.body or "")
    assert "nothing right now" not in (jog.body or "")
    assert "**Goal: none yet, let's plan one**" in (jog.body or "")


async def test_broken_store_still_shows_jog_without_story(
    store, tmp_path: Path, monkeypatch
) -> None:
    _jog_on(monkeypatch, tmp_path / "no-deck")
    broken = MagicMock()
    broken.get = AsyncMock(side_effect=RuntimeError("db gone"))
    surface = await _reply(broken, tmp_path, "ok")  # type: ignore[arg-type]
    jog = surface.notices[-1]
    assert jog.title == f"📁 {tmp_path.name}"
    assert "Where we are" not in (jog.body or "")


async def test_twenty_replies_in_different_folders(store, tmp_path: Path, monkeypatch) -> None:
    """The works-when check: every Jog names its own folder, story and count."""
    home = tmp_path / "deck"
    (home / "sessions").mkdir(parents=True)
    _jog_on(monkeypatch, home)
    expected: list[tuple[Path, str, int, str | None]] = []
    for i in range(20):
        kind = i % 4
        if kind == 0:  # plain folder, no Deck session
            folder = tmp_path / "plain" / f"project-{i}"
            folder.mkdir(parents=True)
            root, waiting = folder, 0
        elif kind == 1:  # git repo, asked from a subfolder
            root = tmp_path / "repos" / f"repo-{i}"
            root.mkdir(parents=True)
            _git("init", "-q", cwd=root)
            folder = root / "src"
            folder.mkdir()
            _deck(home, root, ["open"] * (i % 5) + ["answered"])
            waiting = i % 5
        elif kind == 2:  # worktree used as its own folder: own name, main checkout's cards
            root = tmp_path / "repos" / f"main-{i}"
            root.mkdir(parents=True)
            _git("init", "-q", cwd=root)
            (root / "f").write_text("x")
            _git("add", "f", cwd=root)
            _git("commit", "-q", "-m", "x", cwd=root)
            folder = tmp_path / "worktrees" / f"wt-{i}"
            _git("worktree", "add", "-q", "-b", f"b{i}", str(folder), cwd=root)
            _deck(home, root, ["open", "reopened", "deferred"])
            _deck(home, root, ["open"], finished="2026-12-01T00:00:00Z")
            waiting = 2
            expected.append((folder, folder.name, waiting, f"step {i} of the work"))
            continue
        else:  # plain folder whose Deck has only answered cards
            folder = tmp_path / "plain" / f"done-{i}"
            folder.mkdir(parents=True)
            _deck(home, folder, ["answered", "deferred"])
            root, waiting = folder, 0
        story = None if i % 3 == 0 else f"step {i} of the work"
        expected.append((folder, root.name, waiting, story))

    # A noisy neighbour: a project nobody replied in, with many open cards.
    _deck(home, tmp_path / "elsewhere", ["open"] * 9)

    for index, (folder, name, waiting, story) in enumerate(expected):
        thread = f"thread-{index}"  # each reply is its own session thread
        surface = MemorySurface(working_dir=str(folder), external_id=thread)
        if story is not None:
            card = GoalCard(f"purpose {index}", "s", "d", now=story, next=f"after {index}")
            await save_goal_card(store, surface.thread_key, card)
        surface = await _reply(store, folder, f"Reply number {index}.", thread=thread)
        jog = surface.notices[-1]
        body = jog.body or ""
        assert jog.title == f"📁 {name}", index
        if waiting == 0:
            assert "**Waiting on you: nothing right now**" in body, index
        else:
            noun = "question" if waiting == 1 else "questions"
            assert f"**Waiting on you: {waiting} {noun} on the Deck**" in body, index
        if story is None:
            assert "Where we are" not in body and "Next" not in body, index
        else:
            assert f"**Where we are:** {story}" in body, index
            assert f"**Next:** after {index}" in body, index
            assert f"purpose {index}" in body, index
        for other_index, other in enumerate(expected):
            if other_index != index and other[3] is not None:
                assert other[3] not in body, (index, other_index)


async def test_teams_turns_keep_done_and_never_get_deck_links(
    store, tmp_path: Path, monkeypatch
) -> None:
    _jog_on(monkeypatch, tmp_path / "deck")
    surface = await _reply(store, tmp_path, "All set.", origin="teams")
    done = surface.notices[-1]
    assert done.title == "Done"
    assert PHONE not in (done.body or "")


async def test_slow_disk_falls_back_to_done(store, tmp_path: Path, monkeypatch) -> None:
    import time

    import claude_discord.jog as jog

    _jog_on(monkeypatch, tmp_path / "deck")
    monkeypatch.setattr(jog, "GATHER_TIMEOUT_S", 0.05)
    monkeypatch.setattr(jog, "_project_and_count", lambda *_: time.sleep(0.5) or ("x", 0))
    surface = await _reply(store, tmp_path, "All set.")
    assert surface.notices[-1].title == "Done"


async def test_story_written_this_turn_shows_on_this_turns_jog(
    store, tmp_path: Path, monkeypatch
) -> None:
    """The session updates the card during its turn; Jog reads it at the end."""
    _jog_on(monkeypatch, tmp_path / "deck")
    surface = MemorySurface(working_dir=str(tmp_path), external_id="t1")
    await save_goal_card(store, surface.thread_key, GoalCard("p", "s", "d", now="old step"))
    first = await _reply(store, tmp_path, "one", thread="t1")
    assert "old step" in (first.notices[-1].body or "")
    await save_goal_card(store, surface.thread_key, GoalCard("p", "s", "d", now="new step"))
    second = await _reply(store, tmp_path, "two", thread="t1")
    body = second.notices[-1].body or ""
    assert "new step" in body and "old step" not in body


async def test_ultraplan_jog_names_the_discord_bot_not_its_folder(
    store, tmp_path: Path, monkeypatch
) -> None:
    """Ultraplan works in projects but is the Discord Bot's chat (Casey, 5 Dec)."""
    home = tmp_path / "deck"
    folder = tmp_path / "projects"
    folder.mkdir()
    _jog_on(monkeypatch, home)
    key = MemorySurface(working_dir=str(folder), external_id="ultra").thread_key
    monkeypatch.setenv("CCDB_ULTRAPLAN_THREAD_ID", str(int(key)))

    ultra = await _reply(store, folder, "Sent on.", thread="ultra")
    other = await _reply(store, folder, "Done.", thread="another chat")

    # Its crew word right next to it (Casey, 5 Dec: "the tag needs to be right next to it").
    assert ultra.notices[-1].title == "📁 Discord Bot (Atlas)"
    assert other.notices[-1].title == "📁 projects"
