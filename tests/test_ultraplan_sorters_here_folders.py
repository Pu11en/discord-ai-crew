"""The Discord Bot's folder and Ultraplan's own folder are "here" (5 Dec 2026).

1) 19:56 UTC: a piece "for the main projects" went to the daily email-report chat,
   the only open chat whose folder is /home/user/projects. That folder is
   where Ultraplan itself sits; it is not a project.
2) 18:38 UTC: pieces about the Discord Bot opened a separate "[plan] discord-ai-crew"
   chat. The Discord Bot's chat IS Ultraplan.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from claude_discord import ultraplan_sorters as us
from claude_discord.ultraplan_sorters import HERE, SEND, Intake
from tests.test_ultraplan_sorters import ULTRAPLAN_ID, FakePoster, Sorter, _lane, _now, _server

MAIN_PROJECTS_PIECE = (
    "And then also for the main projects, no to, just just no. Just no to both of like."
)
BOT_PIECE = "Ok so we just built this discord bot how should we test for efficiency."


def _setup(tmp_path: Path) -> tuple[dict[str, str], str, str]:
    root = tmp_path / "projects"
    bot = root / "discord-ai-crew"
    email = root / "acme-email-system"
    for folder in (bot, email):
        folder.mkdir(parents=True)
    return {"email": str(email), "bot": str(bot)}, str(root), str(bot)


def test_is_here_folder_matches_paths_and_bare_folder_names(tmp_path: Path) -> None:
    here = {"/home/x/projects", "discord-ai-crew"}
    assert us.is_here_folder("/home/x/projects/", here)
    assert us.is_here_folder("/home/x/projects/discord-ai-crew", here)
    assert us.is_here_folder("/elsewhere/Discord-Ai-Crew", here)
    assert not us.is_here_folder("/home/x/projects/blue-harbor", here)
    assert not us.is_here_folder("here", here)


async def test_piece_for_ultraplans_own_folder_stays_here(tmp_path: Path) -> None:
    folders, root, _bot = _setup(tmp_path)
    sorter = Sorter(folders)
    sorter.override[1] = json.dumps(
        {"pieces": [{"project": "projects", "folder": root, "text": MAIN_PROJECTS_PIECE}]}
    )
    poster = FakePoster()

    async def here_folders() -> set[str]:
        return {root, "discord-ai-crew"}

    lane, said = _lane(tmp_path, sorter, poster, here_folders=here_folders)
    lane.take(Intake(1, MAIN_PROJECTS_PIECE, _now()))
    await lane.drain()
    assert [(p.kind, p.folder) for p in poster.posts] == [(HERE, "here")]
    assert said == [("→ the bot (here)", 1)]


async def test_piece_for_the_discord_bot_folder_stays_here_and_opens_no_chat(
    tmp_path: Path,
) -> None:
    folders, root, bot = _setup(tmp_path)
    sorter = Sorter(folders)
    sorter.override[1] = json.dumps(
        {"pieces": [{"project": "discord-ai-crew", "folder": bot, "text": BOT_PIECE}]}
    )
    poster = FakePoster()

    async def here_folders() -> set[str]:
        return {root, "discord-ai-crew"}

    lane, _said = _lane(tmp_path, sorter, poster, here_folders=here_folders)
    lane.take(Intake(1, BOT_PIECE, _now()))
    await lane.drain()
    assert [(p.kind, p.folder) for p in poster.posts] == [(HERE, "here")]


async def test_here_folders_are_not_offered_as_projects(tmp_path: Path) -> None:
    folders, root, bot = _setup(tmp_path)
    sorter = Sorter({**folders, "main": root})
    poster = FakePoster()

    async def here_folders() -> set[str]:
        return {root, "discord-ai-crew"}

    lane, _said = _lane(tmp_path, sorter, poster, here_folders=here_folders)
    lane.take(Intake(1, "The email one.", _now()))
    await lane.drain()
    listed = sorter.prompts[0].split("Projects (name = folder):")[1].split("Their earlier")[0]
    assert folders["email"] in listed
    assert f"= {root}\n" not in listed and bot not in listed
    assert root in listed  # named on the "here" line instead
    assert [(p.kind, p.folder) for p in poster.posts] == [(SEND, folders["email"])]


async def test_api_here_folders_are_ultraplans_folder_and_the_bot_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import AsyncMock, MagicMock

    from claude_discord.ext.ultraplan_sorters_api import UltraplanSorters

    monkeypatch.setenv("CCDB_ULTRAPLAN_THREAD_ID", str(ULTRAPLAN_ID))
    monkeypatch.delenv("CCDB_ULTRAPLAN_BOT_FOLDER", raising=False)
    server: Any = _server(tmp_path)
    server.session_repo.get = AsyncMock(
        return_value=MagicMock(working_dir=str(tmp_path / "projects"))
    )
    sorters = UltraplanSorters(server)
    here = await sorters._here_folders()
    assert os.path.normpath(str(tmp_path / "projects")) in here
    assert "discord-ai-crew" in here
    assert sorters.lane()._here_folders is not None
