"""A project that waits on Casey always has a project channel and a main chat.

Casey (5 Dec): "for them to be made and put on Discord so I can go to them like the
others; we will have more pop up".
"""

from __future__ import annotations

from itertools import count
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from claude_discord import project_channels as pc
from claude_discord import project_homes as ph
from claude_discord import ultraplan_status as us
from claude_discord.ext.ultraplan_status_api import UltraplanStatusRoutes
from tests.test_project_channels import CATEGORY, _Bot, _Category

DECK = "/home/user/projects/deck"
_tids = count(7000)


class _Store:
    def __init__(self) -> None:
        self.data: dict[str, str] = {}

    async def get(self, key: str, *, default: str | None = None) -> str | None:
        return self.data.get(key, default)

    async def set(self, key: str, value: str) -> None:
        self.data[key] = value

    async def get_all(self) -> dict[str, str]:
        return dict(self.data)


class _Repo:
    def __init__(self) -> None:
        self.rows: dict[int, SimpleNamespace] = {}

    async def get(self, tid: int) -> SimpleNamespace | None:
        return self.rows.get(tid)


class _Cog:
    def __init__(self, category: _Category, repo: _Repo) -> None:
        self.bot = _Bot(category)
        self.project_channels = pc.ProjectChannels(self.bot)
        self.repo = repo
        self.spawned: list[dict[str, Any]] = []

    async def spawn_session(self, channel: Any, prompt: str, **kw: Any) -> SimpleNamespace:
        tid = next(_tids)
        self.spawned.append({"channel": channel, "prompt": prompt, **kw})
        self.repo.rows[tid] = SimpleNamespace(lifecycle_state="open")
        return SimpleNamespace(id=tid)


@pytest.fixture
def on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CCDB_PROJECT_CHANNELS", "on")
    monkeypatch.setenv("CCDB_PROJECTS_CATEGORY_ID", str(CATEGORY))
    monkeypatch.setenv("CCDB_PROJECT_ROOTS", "/home/user/projects")
    monkeypatch.setenv("CCDB_FOLDER_LABELS", "off")


def _waiting(key: str = DECK, *, cards: int = 2, crew: str = "Menkar") -> us.ProjectStatus:
    p = us.ProjectStatus(name="Deck", key=key, crew=crew, cards=cards)
    if cards:
        p.needs.append(f"{cards} cards on the Deck")
    return p


def _homes(category: _Category, **kw: Any) -> tuple[ph.ProjectHomes, _Cog, _Store, _Repo]:
    repo, store = _Repo(), _Store()
    cog = _Cog(category, repo)
    homes = ph.ProjectHomes(
        cog=lambda: cog, store=store, repo=repo, opened=kw.pop("opened", {}), **kw
    )
    return homes, cog, store, repo


class TestWhichFolders:
    def test_projects_count(self, on: None) -> None:
        assert ph.is_project(DECK)

    def test_root_bot_home_and_hidden_never(self, on: None) -> None:
        assert not ph.is_project("/home/user/projects")
        assert not ph.is_project("/home/user/projects/")
        assert not ph.is_project("/home/user/projects/discord-ai-crew")
        assert not ph.is_project(str(Path.home()))
        assert not ph.is_project("/home/user/.local/state/ccdb/wt-1")

    def test_waits_on_him(self) -> None:
        assert ph.waits_on_him(_waiting())
        assert not ph.waits_on_him(_waiting(cards=0))
        p = _waiting(cards=0)
        p.builds_waiting.append("build paused: shop")
        assert ph.waits_on_him(p)


class TestNote:
    def test_cards(self) -> None:
        assert ph.note(_waiting()) == "Deck (Menkar): 2 cards waiting"

    def test_one_card_no_crew_and_a_build(self) -> None:
        p = _waiting(cards=1, crew="")
        p.builds_waiting.append("build paused: shop")
        assert ph.note(p) == "Deck: 1 card waiting · build paused: shop"


class TestCollectBuilds:
    def test_paused_build_waits_on_him(self) -> None:
        snap = us.collect(
            now=0,
            builds=[{"project_dir": DECK, "title": "shop", "state": "paused", "parts": []}],
        )
        (p,) = snap.projects
        assert p.builds_waiting == ["build paused: shop"]

    def test_running_build_does_not(self) -> None:
        snap = us.collect(
            now=0,
            builds=[{"project_dir": DECK, "title": "shop", "state": "running", "parts": []}],
        )
        assert snap.projects[0].builds_waiting == []

    def test_jog_links_when_a_build_waits(self) -> None:
        p = _waiting(cards=0)
        p.needs.append("build paused: shop")
        p.builds_waiting.append("build paused: shop")
        p.chat, p.channel = 21, 77
        assert us.project_block(p, 120).splitlines()[-1].endswith("· <#21> · <#77>")


class TestEnsure:
    async def test_makes_channel_and_main_chat_with_note(self, on: None) -> None:
        category = _Category(["🤖-discord-ai-crew"])
        opened: dict[str, int] = {}
        homes, cog, store, _ = _homes(category, opened=opened, owner=lambda: 42)
        snap = us.Snapshot(projects=[_waiting()])
        assert await homes.ensure(snap) == [DECK]
        assert category.created == ["📂-deck"]
        (spawn,) = cog.spawned
        assert spawn["channel"] is category.text_channels[-1]
        assert spawn["prompt"] == "Deck (Menkar): 2 cards waiting"
        assert spawn["working_dir"] == DECK
        assert spawn["auto_start"] is False
        assert spawn["invite_user_id"] == 42
        assert spawn["thread_name"] == "[plan] Deck"
        tid = snap.projects[0].chat
        assert tid is not None and opened[DECK] == tid
        assert store.data[ph.STORE_KEY.format(key=DECK)] == str(tid)

    async def test_once_per_project(self, on: None) -> None:
        category = _Category()
        homes, cog, _, _ = _homes(category)
        await homes.ensure(us.Snapshot(projects=[_waiting()]))
        again = us.Snapshot(projects=[_waiting()])
        assert await homes.ensure(again) == []
        assert len(cog.spawned) == 1 and len(category.created) == 1
        # The chat it made still shows as the project's chat on later reads.
        assert again.projects[0].chat is not None

    async def test_restart_reuses_the_stored_open_chat(self, on: None) -> None:
        category = _Category(["📂-deck"])
        homes, cog, store, repo = _homes(category)
        store.data[ph.STORE_KEY.format(key=DECK)] = "555"
        repo.rows[555] = SimpleNamespace(lifecycle_state="open")
        snap = us.Snapshot(projects=[_waiting()])
        assert await homes.ensure(snap) == []
        assert cog.spawned == [] and category.created == []
        assert snap.projects[0].chat == 555

    async def test_stored_chat_closed_makes_a_new_one(self, on: None) -> None:
        category = _Category(["📂-deck"])
        homes, cog, store, repo = _homes(category)
        store.data[ph.STORE_KEY.format(key=DECK)] = "555"
        repo.rows[555] = SimpleNamespace(lifecycle_state="closed")
        assert await homes.ensure(us.Snapshot(projects=[_waiting()])) == [DECK]
        assert len(cog.spawned) == 1 and category.created == []

    async def test_open_main_chat_but_no_channel_makes_only_the_channel(self, on: None) -> None:
        category = _Category()
        homes, cog, _, _ = _homes(category)
        p = _waiting()
        p.chat = 21
        assert await homes.ensure(us.Snapshot(projects=[p])) == [DECK]
        assert category.created == ["📂-deck"] and cog.spawned == []

    async def test_has_both_does_nothing(self, on: None) -> None:
        category = _Category(["📂-deck"])
        homes, cog, _, _ = _homes(category)
        p = _waiting()
        p.chat = 21
        assert await homes.ensure(us.Snapshot(projects=[p])) == []
        assert category.created == [] and cog.spawned == []

    async def test_not_waiting_or_not_a_project_is_skipped(self, on: None) -> None:
        category = _Category()
        homes, cog, _, _ = _homes(category)
        snap = us.Snapshot(
            projects=[
                _waiting(cards=0),
                _waiting("/home/user/projects"),
                _waiting("/home/user/projects/discord-ai-crew"),
            ]
        )
        assert await homes.ensure(snap) == []
        assert category.created == [] and cog.spawned == []

    async def test_off_does_nothing(self) -> None:
        category = _Category()
        homes, cog, _, _ = _homes(category)
        assert await homes.ensure(us.Snapshot(projects=[_waiting()])) == []
        assert cog.spawned == []

    async def test_failure_is_retried_later_not_every_pass(self, on: None) -> None:
        category = _Category(fail=True)
        now = [1000.0]
        homes, cog, _, _ = _homes(category, clock=lambda: now[0])
        assert await homes.ensure(us.Snapshot(projects=[_waiting()])) == []
        category.fail = False
        assert await homes.ensure(us.Snapshot(projects=[_waiting()])) == []
        now[0] += ph.RETRY_SECONDS + 1
        assert await homes.ensure(us.Snapshot(projects=[_waiting()])) == [DECK]
        assert len(cog.spawned) == 1


class TestStatusRead:
    async def test_links_point_at_the_new_chat_and_channel(
        self, on: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from tests.test_ultraplan_card_links import TestLiveRead

        server = TestLiveRead()._server(tmp_path, monkeypatch)
        deep = str(tmp_path / "blue-harbor")
        monkeypatch.setenv("CCDB_PROJECT_ROOTS", str(tmp_path))
        # Its own icon map, never the live data/project-icons.json (absent in a worktree).
        icons = tmp_path / "project-icons.json"
        icons.write_text('{"blue-harbor": "🎬"}', encoding="utf-8")
        monkeypatch.setenv("CCDB_PROJECT_ICONS_FILE", str(icons))
        category = _Category()
        repo = _Repo()
        cog = _Cog(category, repo)
        server.bot.cogs = {"ClaudeChatCog": cog}
        server.bot.owner_id = None
        server.session_repo = repo
        server.settings_repo = _Store()
        server._ultraplan_opened = {}
        with patch("claude_discord.ultraplan.find_main", AsyncMock(return_value=None)):
            routes = UltraplanStatusRoutes(server)
            snap = await routes.read()
            (p,) = snap.projects
            assert category.created == ["🎬-blue-harbor"]
            assert cog.spawned[0]["working_dir"] == deep
            chat, channel = p.chat, category.text_channels[0].id
            assert (p.channel, server._ultraplan_opened[deep]) == (channel, chat)
            assert f"· <#{chat}> · <#{channel}>" in us.project_blocks(snap)[0]
            # A second read (the board's next refresh) makes nothing new.
            snap2 = await routes.read()
        assert len(cog.spawned) == 1 and len(category.created) == 1
        assert snap2.projects[0].chat == chat
