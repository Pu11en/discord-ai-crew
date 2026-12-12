"""The plan-mode note names the answered-for-you mark and the one reply line (q466 C)."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from claude_discord import deck_cards
from claude_discord.cogs import _run_helper
from claude_discord.goal_card import GoalCard
from tests.test_deck_cards import FAKE_SERVER
from tests.test_deck_net import _config


@pytest.fixture(autouse=True)
def _goal() -> Iterator[None]:
    loaded = GoalCard("purpose", "scope", "done")
    with patch("claude_discord.cogs._run_helper.load_goal_card", AsyncMock(return_value=loaded)):
        yield


@pytest.fixture
def folder(tmp_path: Path) -> str:
    path = tmp_path / "demo-project"
    path.mkdir()
    return str(path)


@pytest.fixture
def deck_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    server = tmp_path / "server.py"
    server.write_text(FAKE_SERVER)
    home = tmp_path / "deck-home"
    home.mkdir()
    monkeypatch.setenv("CCDB_DECK_HOME", str(home))
    monkeypatch.setenv("CCDB_DECK_SERVER", str(server))
    monkeypatch.setenv("CCDB_DECK_NODE", sys.executable)


def test_the_note_names_the_mark_and_the_reply_line() -> None:
    text = deck_cards.ANSWERED_FOR_YOU_HINT
    assert '"answered_for_you": true' in text
    assert "one line" in text and "plain words" in text
    assert "status" in text and "answered" in text


async def test_off_by_default(folder: str, deck_env: None) -> None:
    hints = await _run_helper._dynamic_hints(_config(folder))
    assert "deck" in hints and "answered_for_you" not in hints


async def test_project_chat_gets_the_note_when_on(
    folder: str, deck_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CCDB_ANSWERED_FOR_YOU", "1")
    hints = await _run_helper._dynamic_hints(_config(folder))
    assert hints["answered_for_you"] == deck_cards.ANSWERED_FOR_YOU_HINT


async def test_ultraplan_gets_the_note_when_on(
    folder: str, deck_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CCDB_ANSWERED_FOR_YOU", "1")
    monkeypatch.setattr("claude_discord.ultraplan.is_ultraplan", lambda _t: True)
    hints = await _run_helper._dynamic_hints(_config(folder))
    assert hints["answered_for_you"] == deck_cards.ANSWERED_FOR_YOU_HINT


async def test_no_deck_no_note(folder: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CCDB_ANSWERED_FOR_YOU", "1")
    assert "answered_for_you" not in await _run_helper._dynamic_hints(_config(folder))
