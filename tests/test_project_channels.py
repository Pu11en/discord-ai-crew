"""Project channels: a project's chats open in its own channel under PROJECTS."""

from __future__ import annotations

import asyncio
import json
from itertools import count
from types import SimpleNamespace
from typing import Any

import pytest

from claude_discord import project_channels as pc

CATEGORY = 900
_ids = count(5000)


class _Category:
    def __init__(self, names: list[str] | None = None, fail: bool = False) -> None:
        self.id = CATEGORY
        self.fail = fail
        self.text_channels = [self._make(n) for n in names or []]
        self.created: list[str] = []

    def _make(self, name: str) -> SimpleNamespace:
        return SimpleNamespace(id=next(_ids), name=name, category_id=CATEGORY)

    async def create_text_channel(self, name: str, **_: Any) -> SimpleNamespace:
        if self.fail:
            raise RuntimeError("Missing Permissions")
        await asyncio.sleep(0)  # let a second caller race us
        channel = self._make(name)
        self.text_channels.append(channel)
        self.created.append(name)
        return channel


class _Bot:
    def __init__(self, category: _Category) -> None:
        self.category = category

    def get_channel(self, cid: int) -> Any:
        return self.category if cid == CATEGORY else None


@pytest.fixture
def on(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    icons = tmp_path / "icons.json"
    icons.write_text(json.dumps({"blue-harbor": "🎬", "discord-ai-crew": "🤖"}))
    monkeypatch.setenv("CCDB_PROJECT_CHANNELS", "on")
    monkeypatch.setenv("CCDB_PROJECTS_CATEGORY_ID", str(CATEGORY))
    monkeypatch.setenv("CCDB_PROJECT_ICONS_FILE", str(icons))


FALLBACK = SimpleNamespace(id=1, name="control-center", category_id=None)
BLUE_HARBOR = "/home/user/projects/blue-harbor"


class TestNames:
    def test_icon_from_the_map(self, on: None) -> None:
        assert pc.channel_name(BLUE_HARBOR) == "🎬-blue-harbor"
        assert pc.channel_name("/x/discord-ai-crew/") == "🤖-discord-ai-crew"

    def test_unknown_folder_gets_the_default_icon(self, on: None) -> None:
        assert pc.channel_name("/x/Acme Email_System") == "📂-acme-email-system"

    def test_missing_or_broken_icons_file_is_empty(self, tmp_path) -> None:
        assert pc.load_icons(str(tmp_path / "none.json")) == {}
        bad = tmp_path / "bad.json"
        bad.write_text("{nope")
        assert pc.load_icons(str(bad)) == {}

    def test_off_by_default_and_needs_a_category(self, monkeypatch) -> None:
        assert not pc.enabled()
        monkeypatch.setenv("CCDB_PROJECT_CHANNELS", "on")
        assert not pc.enabled()
        monkeypatch.setenv("CCDB_PROJECTS_CATEGORY_ID", "abc")
        assert not pc.enabled()


class TestChannelFor:
    async def test_first_chat_creates_the_channel_second_reuses_it(self, on: None) -> None:
        category = _Category(["📂-other"])
        added: list[int] = []
        chans = pc.ProjectChannels(_Bot(category), on_new_channel=added.append)
        first = await chans.channel_for(FALLBACK, BLUE_HARBOR)
        second = await chans.channel_for(FALLBACK, BLUE_HARBOR)
        assert first.name == "🎬-blue-harbor" and first.category_id == CATEGORY
        assert second is first
        assert category.created == ["🎬-blue-harbor"]
        assert first.id in added

    async def test_two_chats_at_once_make_one_channel(self, on: None) -> None:
        category = _Category()
        chans = pc.ProjectChannels(_Bot(category))
        a, b = await asyncio.gather(
            chans.channel_for(FALLBACK, BLUE_HARBOR), chans.channel_for(FALLBACK, BLUE_HARBOR)
        )
        assert a is b and category.created == ["🎬-blue-harbor"]

    async def test_a_channel_without_icon_or_with_another_icon_is_reused(self, on: None) -> None:
        category = _Category(["blue-harbor", "🛠-acme-gaming"])
        chans = pc.ProjectChannels(_Bot(category))
        assert (await chans.channel_for(FALLBACK, BLUE_HARBOR)) is category.text_channels[0]
        # a hand-picked icon for a folder the map doesn't name is left alone
        assert (await chans.channel_for(FALLBACK, "/p/acme-gaming")).name == "🛠-acme-gaming"
        assert category.created == []

    async def test_reused_channel_gets_its_icon_once(self, on: None) -> None:
        category = _Category(["blue-harbor", "🛠-discord-ai-crew", "loose-end"])
        renames: list[tuple[str, str]] = []
        for channel in category.text_channels:

            async def edit(*, name: str, channel=channel, **_: Any) -> None:
                renames.append((channel.name, name))
                channel.name = name

            channel.edit = edit
        chans = pc.ProjectChannels(_Bot(category))
        for _ in range(2):
            assert (await chans.channel_for(FALLBACK, BLUE_HARBOR)).name == "🎬-blue-harbor"
            bot = await chans.channel_for(FALLBACK, "/x/discord-ai-crew")
            assert bot.name == "🤖-discord-ai-crew"
            assert (await chans.channel_for(FALLBACK, "/x/loose-end")).name == "📂-loose-end"
        assert renames == [
            ("blue-harbor", "🎬-blue-harbor"),
            ("🛠-discord-ai-crew", "🤖-discord-ai-crew"),
            ("loose-end", "📂-loose-end"),
        ]
        assert category.created == []

    async def test_failed_rename_still_reuses_and_is_not_retried(self, on: None) -> None:
        category = _Category(["blue-harbor"])
        tries: list[str] = []

        async def edit(*, name: str, **_: Any) -> None:
            tries.append(name)
            raise RuntimeError("rate limited")

        category.text_channels[0].edit = edit
        chans = pc.ProjectChannels(_Bot(category))
        for _ in range(2):
            assert await chans.channel_for(FALLBACK, BLUE_HARBOR) is category.text_channels[0]
        assert tries == ["🎬-blue-harbor"] and category.created == []

    async def test_off_no_folder_or_hidden_folder_keep_the_old_channel(
        self, on: None, monkeypatch
    ) -> None:
        category = _Category()
        chans = pc.ProjectChannels(_Bot(category))
        assert await chans.channel_for(FALLBACK, None) is FALLBACK
        worktree = "/home/user/.local/state/ccdb/ultrabuild/x/project-channels"
        assert await chans.channel_for(FALLBACK, worktree) is FALLBACK
        monkeypatch.delenv("CCDB_PROJECT_CHANNELS")
        assert await chans.channel_for(FALLBACK, BLUE_HARBOR) is FALLBACK
        assert category.created == []

    async def test_discord_failure_falls_back(self, on: None) -> None:
        chans = pc.ProjectChannels(_Bot(_Category(fail=True)))
        assert await chans.channel_for(FALLBACK, BLUE_HARBOR) is FALLBACK


class TestCategoryScope:
    def test_threads_and_channels_in_projects_count(self, on: None) -> None:
        channel = SimpleNamespace(id=7, category_id=CATEGORY)
        thread = SimpleNamespace(id=8, parent_id=7, parent=channel)
        assert pc.in_projects_category(channel)
        assert pc.in_projects_category(thread)
        assert not pc.in_projects_category(FALLBACK)
        assert not pc.in_projects_category(SimpleNamespace(parent_id=1, parent=None))

    def test_off_means_nothing_counts(self) -> None:
        assert not pc.in_projects_category(SimpleNamespace(id=7, category_id=CATEGORY))


class TestChatCog:
    """New chats with a project folder open in its channel; old threads stay put."""

    def _cog(self, tmp_path, category: _Category):
        from unittest.mock import AsyncMock, MagicMock

        from claude_discord.cogs.claude_chat import ClaudeChatCog

        bot = _Bot(category)
        repo = MagicMock(ensure_working_dir=AsyncMock())
        cog = ClaudeChatCog(bot=bot, repo=repo, runner=MagicMock(), channel_ids={1})
        return cog

    @staticmethod
    def _with_threads(channel: SimpleNamespace) -> SimpleNamespace:
        from unittest.mock import AsyncMock, MagicMock

        thread = MagicMock(id=next(_ids), send=AsyncMock())
        thread.parent = channel
        thread.parent_id = channel.id
        channel.create_thread = AsyncMock(return_value=thread)
        return thread

    async def test_spawn_opens_in_the_project_channel_and_reuses_it(self, on, tmp_path) -> None:
        from unittest.mock import AsyncMock

        category = _Category()
        cog = self._cog(tmp_path, category)
        home = SimpleNamespace(id=1, name="control-center", create_thread=AsyncMock())

        async def create(name: str, **_: Any) -> SimpleNamespace:
            channel = category._make(name)
            self._with_threads(channel)
            category.text_channels.append(channel)
            category.created.append(name)
            return channel

        category.create_text_channel = create  # type: ignore[method-assign]
        for _ in range(2):
            thread = await cog.spawn_session(
                home, "", auto_start=False, working_dir=BLUE_HARBOR, project_channel=True
            )
            assert thread.parent.name == "🎬-blue-harbor"
        assert category.created == ["🎬-blue-harbor"]
        home.create_thread.assert_not_awaited()
        project_id = category.text_channels[0].id
        assert project_id in cog._channel_ids
        assert cog._is_no_mention_scope(thread)

    async def test_without_the_flag_or_switch_it_stays_where_it_was(
        self, on, tmp_path, monkeypatch
    ) -> None:
        category = _Category()
        cog = self._cog(tmp_path, category)
        home = SimpleNamespace(id=1, name="control-center")
        self._with_threads(home)
        await cog.spawn_session(home, "", auto_start=False, working_dir=BLUE_HARBOR)
        monkeypatch.delenv("CCDB_PROJECT_CHANNELS")
        await cog.spawn_session(
            home, "", auto_start=False, working_dir=BLUE_HARBOR, project_channel=True
        )
        assert home.create_thread.await_count == 2 and category.created == []

    async def test_threads_in_projects_need_no_mention_after_a_restart(self, on, tmp_path):
        from unittest.mock import MagicMock

        import discord

        cog = self._cog(tmp_path, _Category())
        parent = SimpleNamespace(id=4242, category_id=CATEGORY)
        thread = MagicMock(spec=discord.Thread)
        thread.parent_id = 4242
        thread.parent = parent
        assert cog._is_no_mention_scope(thread)
        old = MagicMock(spec=discord.Thread)
        old.parent_id = 1
        old.parent = SimpleNamespace(id=1, category_id=None)
        assert cog._is_no_mention_scope(old)  # control-center threads still answer

    async def test_typed_folder_request_in_control_center_opens_in_the_project(
        self, on, tmp_path
    ) -> None:
        from unittest.mock import AsyncMock, MagicMock

        category = _Category()
        project = category._make("🎬-blue-harbor")
        category.text_channels.append(project)
        thread = self._with_threads(project)
        thread.mention = "<#9>"
        cog = self._cog(tmp_path, category)
        cog.repo.save = AsyncMock()
        cog._run_claude = AsyncMock()  # type: ignore[method-assign]
        message = MagicMock(create_thread=AsyncMock(), reply=AsyncMock())
        message.author = SimpleNamespace(id=42, bot=False)
        message.channel = SimpleNamespace(id=1, name="control-center")
        bot_seed = MagicMock(author=SimpleNamespace(id=999, bot=True))
        thread.send = AsyncMock(return_value=bot_seed)
        await cog._start_folder_thread(message, BLUE_HARBOR, "cut the trailer")
        message.create_thread.assert_not_awaited()
        project.create_thread.assert_awaited_once()
        cog.repo.save.assert_awaited_once_with(thread.id, "", working_dir=BLUE_HARBOR)
        assert "<#9>" in message.reply.await_args.args[0]
        assert cog._run_claude.await_args.args[1] is thread
        # Check 2: the person who asked keeps the completion ping, never the bot.
        anchor = cog._run_claude.await_args.args[0]
        assert anchor is message
        assert cog._notify_target(anchor) == 42
        assert cog._run_claude.await_args.args[2] == "cut the trailer"


def test_the_example_icons_file_loads() -> None:
    from pathlib import Path

    example = Path(__file__).parent.parent / "examples" / "project-icons.json"
    icons = pc.load_icons(str(example))
    assert pc.channel_name("/p/blue-harbor", icons) == "🎬-blue-harbor"
    assert pc.channel_name("/p/discord-ai-crew", icons) == "🤖-discord-ai-crew"


class TestLauncherSeesProjectThreads:
    """Check 1: the launcher kept its own channel list and refused project threads."""

    @staticmethod
    def _launcher(tmp_path):
        from unittest.mock import AsyncMock, MagicMock

        from claude_discord.cogs.project_launcher import ProjectLauncherCog

        chat = SimpleNamespace(_allowed_user_ids={42}, _ensure_thread_members=AsyncMock())
        return ProjectLauncherCog(
            MagicMock(), MagicMock(), MagicMock(), chat, channel_id=100, channel_ids={100}
        )

    @staticmethod
    def _project_thread():
        from unittest.mock import MagicMock

        import discord

        thread = MagicMock(spec=discord.Thread)
        thread.id = 333
        thread.parent_id = 4242
        thread.parent = SimpleNamespace(id=4242, category_id=CATEGORY)
        thread.guild.id = 10
        thread.permissions_for.return_value.view_channel = True
        thread.is_private.return_value = False
        return thread

    @staticmethod
    def _interaction(channel):
        from unittest.mock import MagicMock

        import discord

        event = MagicMock(spec=discord.Interaction)
        event.user = MagicMock(spec=discord.Member)
        event.user.id = 42
        event.guild_id = 10
        event.channel = channel
        event.channel_id = channel.id
        return event

    async def test_permitted_and_resumable_in_a_project_channel(self, on, tmp_path) -> None:
        from unittest.mock import AsyncMock

        launcher = self._launcher(tmp_path)
        thread = self._project_thread()
        assert launcher.permitted(self._interaction(thread))
        launcher.bot.fetch_channel = AsyncMock(return_value=thread)
        launcher.bot.get_channel.return_value = None
        assert await launcher.visible_thread(333, self._interaction(thread)) is thread

    async def test_off_keeps_the_old_list(self, on, tmp_path, monkeypatch) -> None:
        from unittest.mock import AsyncMock

        monkeypatch.delenv("CCDB_PROJECT_CHANNELS")
        launcher = self._launcher(tmp_path)
        thread = self._project_thread()
        assert not launcher.permitted(self._interaction(thread))
        launcher.bot.fetch_channel = AsyncMock(return_value=thread)
        launcher.bot.get_channel.return_value = None
        assert await launcher.visible_thread(333, self._interaction(thread)) is None


class TestCategoryBoundary:
    """Check 1: CCDB_ALLOWED_CATEGORY_IDS without PROJECTS silently dropped replies."""

    def test_projects_category_is_inside_the_boundary_when_on(self, on, monkeypatch) -> None:
        from unittest.mock import MagicMock

        import discord

        from claude_discord.category_scope import category_allowed

        monkeypatch.setenv("CCDB_ALLOWED_CATEGORY_IDS", "123")
        thread = MagicMock(spec=discord.Thread)
        thread.parent = SimpleNamespace(category_id=CATEGORY)
        assert category_allowed(thread)
        assert category_allowed(SimpleNamespace(category_id=123))
        assert not category_allowed(SimpleNamespace(category_id=456))
        monkeypatch.delenv("CCDB_PROJECT_CHANNELS")
        assert not category_allowed(thread)

    async def test_a_reply_in_a_project_thread_reaches_the_session(self, on, monkeypatch):
        from unittest.mock import AsyncMock, MagicMock

        import discord

        from claude_discord.cogs.claude_chat import ClaudeChatCog

        monkeypatch.setenv("CCDB_ALLOWED_CATEGORY_IDS", "123")
        channel = MagicMock(spec=discord.Thread)
        channel.parent_id = 4242
        channel.parent = SimpleNamespace(id=4242, category_id=CATEGORY)
        cog = ClaudeChatCog(bot=MagicMock(), repo=MagicMock(), runner=MagicMock(), channel_ids={1})
        cog._ensure_thread_members = AsyncMock()  # type: ignore[method-assign]
        cog._handle_thread_reply = AsyncMock()  # type: ignore[method-assign]
        message = SimpleNamespace(
            author=SimpleNamespace(bot=False, id=42),
            type=discord.MessageType.default,
            channel=channel,
            content="go on",
        )
        cog._allowed_user_ids = {42}
        await ClaudeChatCog.on_message(cog, message)  # type: ignore[arg-type]
        cog._handle_thread_reply.assert_awaited_once()


PRODUCTS = 901


class _TwoCategoryBot:
    def __init__(self, projects: _Category, products: _Category) -> None:
        self.projects, self.products = projects, products

    def get_channel(self, cid: int) -> Any:
        return {CATEGORY: self.projects, PRODUCTS: self.products}.get(cid)


class TestProducts:
    """Casey, 9 Dec: a PRODUCTS group between DISCORD BOT and PROJECTS; its channels are
    project channels: answered, found (never a second one made under PROJECTS)."""

    @pytest.fixture
    def products_on(self, on: None, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CCDB_PRODUCTS_CATEGORY_ID", str(PRODUCTS))

    def _products(self, names: list[str]) -> _Category:
        cat = _Category(names)
        cat.id = PRODUCTS
        for ch in cat.text_channels:
            ch.category_id = PRODUCTS
        return cat

    async def test_a_product_channel_is_found_not_made_again(self, products_on: None) -> None:
        projects = _Category([])
        products = self._products(["📂-blockcraft-character-design"])
        chans = pc.ProjectChannels(_TwoCategoryBot(projects, products))
        got = await chans.channel_for(FALLBACK, "/home/user/projects/blockcraft-character-design")
        assert got is products.text_channels[0]
        assert projects.created == []
        assert await chans.existing("/home/user/projects/blockcraft-character-design") is got

    def test_product_channels_count_as_project_channels(self, products_on: None) -> None:
        chan = SimpleNamespace(id=7, name="x", category_id=PRODUCTS)
        assert pc.in_projects_category(chan)
        assert pc.project_category_ids() == {CATEGORY, PRODUCTS}

    def test_without_the_setting_products_is_not_a_project_group(self, on: None) -> None:
        chan = SimpleNamespace(id=7, name="x", category_id=PRODUCTS)
        assert not pc.in_projects_category(chan)

    def test_the_category_boundary_lets_products_in(
        self, products_on: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from claude_discord.category_scope import category_allowed

        monkeypatch.setenv("CCDB_ALLOWED_CATEGORY_IDS", "123")
        assert category_allowed(SimpleNamespace(category_id=PRODUCTS))
        assert not category_allowed(SimpleNamespace(category_id=555))
