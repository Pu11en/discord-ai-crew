"""A parked project channel comes back to PROJECTS when Ultraplan sends it words.

Bug 9 Dec 2026: quiet project channels sit in the 💤 PARKED group; the parking card
promised they move back by themselves once Ultraplan routes to that project, but
Atlas moved them by hand. ``CCDB_PARKED_CATEGORY_ID`` names the PARKED group (from the
layout backup); unset, nothing moves.
"""

from __future__ import annotations

import asyncio
import time
from itertools import count
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import discord
import pytest

from claude_discord import project_channels as pc
from claude_discord import ultraplan_sorters as us
from claude_discord.ext import ultraplan_rules_api
from claude_discord.ext import ultraplan_sorters_api as api

PROJECTS, PARKED = 900, 950
_ids = count(7000)


class Guild:
    """Two categories and the order things happened in."""

    def __init__(self, projects: list[str], parked: list[str]) -> None:
        self.log: list[str] = []
        self.projects = Category(self, PROJECTS, projects)
        self.parked = Category(self, PARKED, parked)

    def get_channel(self, cid: int) -> Any:
        return {PROJECTS: self.projects, PARKED: self.parked}.get(cid)


class Category:
    def __init__(self, guild: Guild, cid: int, names: list[str]) -> None:
        self.guild, self.id = guild, cid
        self.text_channels = [Channel(self, n) for n in names]

    async def create_text_channel(self, name: str, **_: Any) -> Channel:
        self.guild.log.append(f"create {name}")
        channel = Channel(self, name)
        self.text_channels.append(channel)
        return channel

    def named(self, name: str) -> Channel:
        return next(c for c in self.text_channels if c.name == name)


class Channel:
    def __init__(self, category: Category, name: str) -> None:
        self.id, self.name, self.category = next(_ids), name, category

    @property
    def category_id(self) -> int:
        return self.category.id

    async def edit(self, *, category: Category | None = None, **kw: Any) -> None:
        if category is not None:
            self.category.guild.log.append(f"move {self.name} to {category.id}")
            self.category.text_channels.remove(self)
            category.text_channels.append(self)
            self.category = category
        if "name" in kw:
            self.name = kw["name"]


BLUE_HARBOR = "/home/user/projects/blue-harbor"
EMAIL = "/home/user/projects/acme-email-system"


@pytest.fixture
def on(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("CCDB_PROJECT_CHANNELS", "on")
    monkeypatch.setenv("CCDB_PROJECTS_CATEGORY_ID", str(PROJECTS))
    monkeypatch.setenv("CCDB_PARKED_CATEGORY_ID", str(PARKED))
    monkeypatch.setenv("CCDB_PROJECT_ICONS_FILE", str(tmp_path / "none.json"))
    monkeypatch.setenv("CCDB_FOLDER_LABELS", "blue-harbor=vega,acme-email-system=castor")


def _guild() -> Guild:
    return Guild(["📂-acme-email-system-castor"], ["📂-blue-harbor-vega", "📂-sysmap-rigel"])


async def test_a_parked_channel_moves_back_under_projects(on: None) -> None:
    guild = _guild()
    chans = pc.ProjectChannels(guild)
    assert await chans.unpark(BLUE_HARBOR) is True
    moved = guild.projects.named("📂-blue-harbor-vega")
    assert moved.category_id == PROJECTS
    assert [c.name for c in guild.parked.text_channels] == ["📂-sysmap-rigel"]
    assert guild.log == [f"move 📂-blue-harbor-vega to {PROJECTS}"]


async def test_a_channel_already_under_projects_is_not_touched(on: None) -> None:
    guild = _guild()
    assert await pc.ProjectChannels(guild).unpark(EMAIL) is False
    assert guild.log == []


async def test_with_no_parked_group_set_nothing_moves(
    on: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CCDB_PARKED_CATEGORY_ID")
    guild = _guild()
    chans = pc.ProjectChannels(guild)
    assert await chans.unpark(BLUE_HARBOR) is False
    assert await pc.unpark(MagicMock(project_channels=chans), BLUE_HARBOR) is False
    assert guild.log == []


async def test_opening_a_chat_in_a_parked_project_reuses_its_channel(on: None) -> None:
    """Before: a second blue-harbor channel was made under PROJECTS."""
    guild = _guild()
    found = await pc.ProjectChannels(guild).channel_for(None, BLUE_HARBOR)
    assert found is guild.projects.named("📂-blue-harbor-vega")
    assert not [line for line in guild.log if line.startswith("create")]


async def test_a_failed_move_never_blocks_the_words(on: None) -> None:
    guild = _guild()

    async def refuse(**_: Any) -> None:
        raise RuntimeError("Missing Permissions")

    guild.parked.named("📂-blue-harbor-vega").edit = refuse  # type: ignore[method-assign]
    chans = pc.ProjectChannels(guild)
    assert await chans.unpark(BLUE_HARBOR) is False
    assert await pc.unpark(MagicMock(project_channels=chans), BLUE_HARBOR) is False


# -- before words are delivered ------------------------------------------------------


def _cog(guild: Guild) -> Any:
    cog = MagicMock()
    cog.project_channels = pc.ProjectChannels(guild)
    thread = MagicMock(spec=discord.Thread)
    thread.id = 4242
    cog.thread = thread

    async def deliver(target: Any, prompt: str, **kwargs: Any) -> None:
        guild.log.append("words delivered")
        sink = kwargs.get("posted_sink")
        if sink is not None:
            await sink(["5555"])

    cog.deliver_relayed_message = deliver
    return cog


def _server(cog: Any) -> Any:
    server = MagicMock()
    server.settings_repo = None
    server.session_repo = None
    server._ultraplan_opened = {}
    server.ultraplan_workers.enabled.return_value = False
    server.bot.cogs.get.return_value = cog
    server.bot.get_channel.side_effect = lambda cid: cog.thread if cid == 4242 else None
    return server


async def test_the_sorter_poster_moves_it_back_before_his_words_land(
    on: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    guild = _guild()
    cog = _cog(guild)
    poster = api.UltraplanSorters(_server(cog))
    monkeypatch.setattr(api, "ultraplan_thread_id", lambda: 777)
    monkeypatch.setattr(poster, "_target", AsyncMock(return_value=cog.thread))
    piece = us.Piece(1, 0, us.SEND, "blue-harbor", BLUE_HARBOR, "Vega, make the menu bigger")
    place = await poster.prepare(piece)
    await poster.post(piece, place)
    await asyncio.gather(*poster._turns, return_exceptions=True)
    assert guild.log[:2] == [f"move 📂-blue-harbor-vega to {PROJECTS}", "words delivered"]


async def test_the_fixed_rules_move_it_back_before_his_words_land(
    on: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    guild = _guild()
    cog = _cog(guild)
    work = ultraplan_rules_api.LiveWork(_server(cog))
    monkeypatch.setattr(ultraplan_rules_api, "find_main", AsyncMock(return_value=4242))
    assert await work.deliver(BLUE_HARBOR, "640 A", key=str(time.time_ns())) is True
    await asyncio.gather(*work._tasks, return_exceptions=True)
    assert guild.log[:2] == [f"move 📂-blue-harbor-vega to {PROJECTS}", "words delivered"]


async def test_words_to_a_project_under_projects_move_nothing(
    on: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    guild = _guild()
    cog = _cog(guild)
    poster = api.UltraplanSorters(_server(cog))
    monkeypatch.setattr(api, "ultraplan_thread_id", lambda: 777)
    monkeypatch.setattr(poster, "_target", AsyncMock(return_value=cog.thread))
    piece = us.Piece(1, 0, us.SEND, "acme email", EMAIL, "Castor, send it")
    await poster.post(piece, await poster.prepare(piece))
    await asyncio.gather(*poster._turns, return_exceptions=True)
    assert guild.log == ["words delivered"]
