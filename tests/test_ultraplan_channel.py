"""Ultraplan as a channel: Casey types straight into #ultraplan, no thread inside it.

``CCDB_ULTRAPLAN_CHANNEL_ID`` names the channel (off when unset). Every message
there reaches the one Ultraplan session, replies land in the channel, and the
session is keyed on the channel so a restart continues it. Other channels keep
opening threads exactly as before.
"""

from __future__ import annotations

import contextlib
import os
import tempfile
from unittest.mock import AsyncMock, MagicMock, patch

import discord
import pytest

from claude_code_core.session_repo import SessionRepository
from claude_discord.cogs.claude_chat import ClaudeChatCog
from claude_discord.database.models import init_db
from claude_discord.database.settings_repo import SettingsRepository
from claude_discord.ultraplan import (
    build_ultraplan_hint,
    channel_id,
    is_ultraplan,
    is_ultraplan_channel,
    load_sources,
    thread_id,
)

ULTRA_CHANNEL = 5150
OLD_THREAD = 9000
OTHER_CHANNEL = 111
RANT = "For the Discord bot, the Jog card is too long on my phone, cut it to four lines."


@pytest.fixture
def channel_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CCDB_ULTRAPLAN_CHANNEL_ID", str(ULTRA_CHANNEL))


@pytest.fixture
async def db_path():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    await init_db(path)
    yield path
    os.unlink(path)


def _cog(repo: object, *, settings_repo: object = None, bot: object = None) -> ClaudeChatCog:
    if bot is None:
        bot = MagicMock()
        bot.channel_id = OTHER_CHANNEL
        bot.user = MagicMock()
    runner = MagicMock()
    runner.clone = MagicMock(return_value=MagicMock())
    cog = ClaudeChatCog(
        bot=bot,
        repo=repo,  # type: ignore[arg-type]
        runner=runner,
        channel_ids={OTHER_CHANNEL},
        settings_repo=settings_repo,  # type: ignore[arg-type]
    )
    cog._run_claude = AsyncMock()  # type: ignore[method-assign]
    return cog


def _repo(record: object = None) -> MagicMock:
    repo = MagicMock()
    repo.get = AsyncMock(return_value=record)
    repo.save = AsyncMock()
    repo.ensure_working_dir = AsyncMock()
    return repo


def _message(channel_id: int, text: str = RANT) -> MagicMock:
    msg = MagicMock(spec=discord.Message)
    msg.id = 77
    msg.author = MagicMock()
    msg.author.bot = False
    msg.author.id = 42
    msg.type = discord.MessageType.default
    msg.content = text
    msg.attachments = []
    msg.mentions = []
    msg.role_mentions = []
    channel = MagicMock(spec=discord.TextChannel)
    channel.id = channel_id
    channel.category_id = None
    channel.category = None
    channel.name = "ultraplan" if channel_id == ULTRA_CHANNEL else "general"
    msg.channel = channel
    msg.create_thread = AsyncMock(return_value=MagicMock(spec=discord.Thread, id=8080))
    return msg


class TestSetting:
    def test_off_by_default(self) -> None:
        assert channel_id() is None
        assert not is_ultraplan_channel(ULTRA_CHANNEL)

    def test_names_the_channel_and_it_is_ultraplan(self, channel_on: None) -> None:
        assert channel_id() == ULTRA_CHANNEL
        assert is_ultraplan_channel(ULTRA_CHANNEL) and not is_ultraplan_channel(OTHER_CHANNEL)
        # The channel is the one Ultraplan chat: routing, hint and memory key on it.
        assert thread_id() == ULTRA_CHANNEL
        assert is_ultraplan(ULTRA_CHANNEL)

    def test_the_channel_wins_over_the_old_thread(
        self, channel_on: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CCDB_ULTRAPLAN_THREAD_ID", str(OLD_THREAD))
        assert thread_id() == ULTRA_CHANNEL
        assert not is_ultraplan(OLD_THREAD)

    def test_garbage_is_off(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CCDB_ULTRAPLAN_CHANNEL_ID", "ultraplan")
        assert channel_id() is None

    def test_the_hint_says_chat_not_thread(self, channel_on: None) -> None:
        hint = build_ultraplan_hint(thread_id=ULTRA_CHANNEL)
        assert "This thread" not in hint
        assert f'"from_thread": "{ULTRA_CHANNEL}"' in hint


class TestTypedInTheChannel:
    async def test_reaches_ultraplan_without_opening_a_thread(self, channel_on: None) -> None:
        cog = _cog(_repo())
        msg = _message(ULTRA_CHANNEL)
        with patch("claude_discord.category_scope.category_allowed", return_value=True):
            await cog.on_message(msg)

        msg.create_thread.assert_not_called()
        cog._run_claude.assert_awaited_once()
        _, where, prompt = cog._run_claude.await_args.args[:3]
        assert where is msg.channel  # replies, Jog and files land in the channel
        assert RANT in prompt
        assert cog._run_claude.await_args.kwargs["resume_latest"] is True

    async def test_his_words_are_kept_for_the_word_for_word_check(
        self, channel_on: None, db_path: str
    ) -> None:
        store = SettingsRepository(db_path)
        cog = _cog(_repo(), settings_repo=store)
        with patch("claude_discord.category_scope.category_allowed", return_value=True):
            await cog.on_message(_message(ULTRA_CHANNEL))
        assert await load_sources(store, ULTRA_CHANNEL) == [RANT]

    async def test_needs_no_mention_and_no_channel_list_entry(self, channel_on: None) -> None:
        cog = _cog(_repo())
        assert ULTRA_CHANNEL not in cog._channel_ids
        assert cog._is_no_mention_scope(_message(ULTRA_CHANNEL).channel)

    async def test_off_means_the_channel_is_ordinary(self) -> None:
        cog = _cog(_repo())
        cog._handle_mention = AsyncMock()  # type: ignore[method-assign]
        msg = _message(ULTRA_CHANNEL)
        with patch("claude_discord.category_scope.category_allowed", return_value=True):
            await cog.on_message(msg)
        cog._run_claude.assert_not_awaited()
        msg.create_thread.assert_not_called()


class TestOtherChannels:
    async def test_still_open_a_thread_exactly_as_today(self, channel_on: None) -> None:
        cog = _cog(_repo())
        msg = _message(OTHER_CHANNEL, "hello")
        with patch("claude_discord.category_scope.category_allowed", return_value=True):
            await cog.on_message(msg)
        msg.create_thread.assert_awaited_once()
        _, where, *_ = cog._run_claude.await_args.args
        assert where is msg.create_thread.return_value
        assert cog._run_claude.await_args.kwargs["session_id"] is None


class TestRestart:
    async def test_the_same_ultraplan_continues_after_a_restart(
        self, channel_on: None, db_path: str
    ) -> None:
        repo = SessionRepository(db_path)
        await repo.save(thread_id=ULTRA_CHANNEL, session_id="s-ultra", working_dir="/tmp/plan")

        # A fresh cog = the bot after a restart; the session lives in SQLite.
        cog = _cog(repo)
        with patch("claude_discord.category_scope.category_allowed", return_value=True):
            await cog.on_message(_message(ULTRA_CHANNEL))

        kwargs = cog._run_claude.await_args.kwargs
        assert kwargs["session_id"] == "s-ultra"
        assert kwargs["working_dir_override"] == "/tmp/plan"
        assert cog._run_claude.await_args.args[2] == RANT  # no handoff once it has a session


class TestNewestHistory:
    def _channel(self, count: int) -> MagicMock:
        from datetime import UTC, datetime, timedelta

        now = datetime.now(UTC)
        msgs = []
        for n in range(count):
            m = MagicMock(spec=discord.Message)
            m.id = n
            m.content = f"message {n}"
            m.author = MagicMock(bot=False, display_name="Casey")
            m.author.name = "Casey"
            m.created_at = now - timedelta(minutes=count - n)
            m.attachments = []
            m.embeds = []
            m.type = discord.MessageType.default
            msgs.append(m)

        def history(*, limit: int, after: object, oldest_first: bool):
            chosen = msgs[:limit] if oldest_first else list(reversed(msgs))[:limit]

            async def gen():
                for m in chosen:
                    yield m

            return gen()

        channel = MagicMock()
        channel.id = OLD_THREAD
        channel.history = history
        return channel

    async def test_newest_first_keeps_the_latest_messages_in_order(self) -> None:
        from claude_discord.discord_ui.thread_context import build_recent_transcript

        out = await build_recent_transcript(self._channel(100), limit=5, newest_first=True)
        assert out is not None
        assert "message 99" in out and "message 95" in out and "message 94" not in out
        assert out.index("message 95") < out.index("message 99")  # still oldest to newest

    async def test_default_is_unchanged(self) -> None:
        from claude_discord.discord_ui.thread_context import build_recent_transcript

        out = await build_recent_transcript(self._channel(100), limit=5)
        assert out is not None and "message 0" in out and "message 99" not in out


class TestJogStoryInTheChannel:
    async def _client(self, db_path: str, channel: MagicMock):
        from aiohttp.test_utils import TestClient, TestServer

        from claude_discord.database.notification_repo import NotificationRepository
        from claude_discord.ext.api_server import ApiServer

        notif = NotificationRepository(db_path)
        await notif.init_db()
        bot = MagicMock()
        bot.get_channel.side_effect = lambda cid: channel if cid == channel.id else None
        api = ApiServer(repo=notif, bot=bot, default_channel_id=1, host="127.0.0.1", port=0)
        api.settings_repo = SettingsRepository(db_path)
        client = TestClient(TestServer(api.app))
        await client.start_server()
        return client

    def _channel(self, cid: int) -> MagicMock:
        channel = MagicMock(spec=discord.TextChannel)
        channel.id = cid
        message = MagicMock()
        message.id = 4242
        message.pin = AsyncMock()
        message.edit = AsyncMock()
        channel.send = AsyncMock(return_value=message)
        channel.fetch_message = AsyncMock(return_value=message)
        return channel

    async def test_story_updates_work_with_default_settings(
        self, channel_on: None, db_path: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("CCDB_GOAL_CARD_PIN", raising=False)
        channel = self._channel(ULTRA_CHANNEL)
        client = await self._client(db_path, channel)
        try:
            body = {"purpose": "Split rants", "in_scope": "routing", "done_when": "all sent"}
            resp = await client.put(f"/api/threads/{ULTRA_CHANNEL}/goal", json=body)
            assert resp.status == 200, await resp.text()
            channel.send.assert_awaited_once()
        finally:
            await client.close()

    async def test_other_channels_are_still_refused(
        self, channel_on: None, db_path: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("CCDB_GOAL_CARD_PIN", raising=False)
        channel = self._channel(OTHER_CHANNEL)
        client = await self._client(db_path, channel)
        try:
            body = {"purpose": "x", "in_scope": "y", "done_when": "z"}
            resp = await client.put(f"/api/threads/{OTHER_CHANNEL}/goal", json=body)
            assert resp.status == 400
        finally:
            await client.close()


class _ScriptedRunner:
    """A CLI stand-in for a real turn: one reply, one session id, records each call."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str | None]] = []
        self.model = "opus"
        self.working_dir: str | None = None
        self.append_system_prompt = None
        self.images = None
        self.command = "claude"

    def clone(self, **kwargs: object) -> _ScriptedRunner:
        if kwargs.get("working_dir"):
            self.working_dir = str(kwargs["working_dir"])
        return self

    def describe_api(self) -> str:
        return "fake"

    async def interrupt(self) -> None:
        return None

    async def run(self, prompt: str, session_id: str | None = None):
        from claude_discord.claude.types import MessageType, StreamEvent

        self.calls.append((prompt, session_id))
        yield StreamEvent(message_type=MessageType.SYSTEM, session_id="s-chan")
        yield StreamEvent(message_type=MessageType.ASSISTANT, text="Sent to eBay, your words.")
        yield StreamEvent(
            message_type=MessageType.RESULT,
            is_complete=True,
            text="Sent to eBay, your words.",
            session_id="s-chan",
            duration_ms=1,
        )


def _live_channel(cid: int) -> MagicMock:
    channel = MagicMock(spec=discord.TextChannel)
    channel.id = cid
    channel.name = "ultraplan"
    channel.category_id = None
    channel.category = None
    channel.guild = MagicMock()
    channel.guild.me = MagicMock()
    sent: list[tuple[tuple, dict]] = []

    async def send(*args: object, **kwargs: object) -> MagicMock:
        message = MagicMock(spec=discord.Message)
        message.id = 9000 + len(sent)
        message.edit = AsyncMock()
        message.add_reaction = AsyncMock()
        message.remove_reaction = AsyncMock()
        sent.append((args, kwargs))
        return message

    channel.send = AsyncMock(side_effect=send)
    channel.typing = MagicMock()
    channel.sent = sent
    return channel


def _texts(channel: MagicMock) -> str:
    out = []
    for args, kwargs in channel.sent:
        out.extend(str(a) for a in args)
        if kwargs.get("content"):
            out.append(str(kwargs["content"]))
        embed = kwargs.get("embed")
        if embed is not None:
            out.append(f"{embed.title or ''} {embed.description or ''}")
    return "\n".join(out)


_UNSET_BOT_ATTRS = (
    "ask_repo",
    "capacity_repo",
    "file_activity",
    "handoff_repo",
    "inbox_repo",
    "lounge_repo",
    "resume_repo",
    "session_registry",
    "settings_repo",
    "thread_dashboard",
    "worktree_manager",
)


class TestARealTurnInTheChannel:
    async def test_reply_lands_in_the_channel_and_the_session_survives_a_restart(
        self, channel_on: None, db_path: str, tmp_path
    ) -> None:
        repo = SessionRepository(db_path)
        channel = _live_channel(ULTRA_CHANNEL)
        runner = _ScriptedRunner()
        cogs: list[ClaudeChatCog] = []

        def make_cog() -> ClaudeChatCog:
            bot = MagicMock()
            bot.channel_id = OTHER_CHANNEL
            bot.user = MagicMock()
            for name in _UNSET_BOT_ATTRS:
                setattr(bot, name, None)
            bot.cogs = {}
            cogs.append(
                ClaudeChatCog(
                    bot=bot,
                    repo=repo,  # type: ignore[arg-type]
                    runner=runner,  # type: ignore[arg-type]
                    channel_ids={OTHER_CHANNEL},
                )
            )
            return cogs[-1]

        msg = _message(ULTRA_CHANNEL)
        msg.channel = channel
        msg.add_reaction = AsyncMock()
        msg.remove_reaction = AsyncMock()
        with patch("claude_discord.category_scope.category_allowed", return_value=True):
            await make_cog().on_message(msg)

        msg.create_thread.assert_not_called()
        assert "Sent to eBay, your words." in _texts(channel)
        record = await repo.get(ULTRA_CHANNEL)
        assert record is not None and record.session_id == "s-chan"

        # The bot restarts: a new cog, the same database. The next message resumes.
        again = _message(ULTRA_CHANNEL, "And the Deck links too.")
        again.channel = channel
        again.add_reaction = AsyncMock()
        again.remove_reaction = AsyncMock()
        with patch("claude_discord.category_scope.category_allowed", return_value=True):
            await make_cog().on_message(again)
        assert runner.calls[-1] == ("And the Deck links too.", "s-chan")
        # The after-turn memory checks finish here, not after the test's database and
        # event loop are gone (they surfaced as "Event loop is closed" in the next test).
        import asyncio

        for cog in cogs:
            await asyncio.gather(*cog.context_nudger._tasks, return_exceptions=True)

    async def test_files_and_notices_go_to_the_channel(self) -> None:
        from claude_code_core.frontend import Notice, NoticeLevel, OutboundFile
        from claude_discord.surface import DiscordSurface

        channel = _live_channel(ULTRA_CHANNEL)
        surface = DiscordSurface(channel, allowed_user_ids=set())
        assert int(surface.thread_key) == ULTRA_CHANNEL  # hint, Jog story key on it
        await surface.send_notice(Notice(level=NoticeLevel.INFO, title="Jog", body="story"))
        await surface.deliver_files([OutboundFile(display_name="plan.txt", blob=b"hello")])
        assert channel.send.await_count == 2
        assert any(kwargs.get("files") or kwargs.get("file") for _, kwargs in channel.sent)


class TestRoutingFromTheChannel:
    async def test_the_channel_routes_pieces_like_the_thread_did(
        self, channel_on: None, db_path: str, tmp_path
    ) -> None:
        from aiohttp.test_utils import TestClient, TestServer

        from claude_discord.database.notification_repo import NotificationRepository
        from claude_discord.ext.api_server import ApiServer
        from claude_discord.ultraplan import remember_source

        folder = tmp_path / "ebay-bot"
        folder.mkdir()
        notif = NotificationRepository(db_path)
        await notif.init_db()
        store = SettingsRepository(db_path)
        repo = SessionRepository(db_path)
        await repo.save(thread_id=202, session_id="s-ebay", working_dir=str(folder))
        await repo.save(thread_id=ULTRA_CHANNEL, session_id="s-chan", working_dir=str(tmp_path))
        await remember_source(store, ULTRA_CHANNEL, RANT + " On eBay, brighten the photos.")

        ebay = MagicMock(spec=discord.Thread)
        ebay.id = 202
        cog = MagicMock()
        cog.deliver_relayed_message = AsyncMock()
        bot = MagicMock()
        bot.cogs = {"ClaudeChatCog": cog}
        bot.get_channel.side_effect = lambda cid: ebay if cid == 202 else None
        api = ApiServer(repo=notif, bot=bot, default_channel_id=OTHER_CHANNEL, session_repo=repo)
        api.settings_repo = store
        client = TestClient(TestServer(api.app))
        await client.start_server()
        try:
            piece = {
                "project": "eBay",
                "folder": str(folder),
                "text": "On eBay, brighten the photos.",
            }
            body = {"from_thread": str(ULTRA_CHANNEL), "pieces": [piece]}
            resp = await client.post("/api/ultraplan/route", json=body)
            assert resp.status == 202, await resp.text()
            out = await resp.json()
            assert out["pieces"][0]["action"] == "delivered"
            import asyncio

            await asyncio.sleep(0)
            delivered = cog.deliver_relayed_message.await_args
            assert delivered.args[0] is ebay
            assert f"<#{ULTRA_CHANNEL}>" in delivered.args[1]
            # The old thread id is no longer Ultraplan once the channel is set.
            body["from_thread"] = str(OLD_THREAD)
            assert (await client.post("/api/ultraplan/route", json=body)).status == 403
        finally:
            await client.close()


# -- the old thread's talk, through the real run queue and SQLite ---------------


class _TurnRunner(_ScriptedRunner):
    """Each turn follows the next script: "ok" stores a session, "fail" stores none."""

    def __init__(self, scripts: list[str], gate=None) -> None:
        super().__init__()
        self.scripts = list(scripts)
        self.gate = gate

    async def run(self, prompt: str, session_id: str | None = None):
        from claude_discord.claude.types import MessageType, StreamEvent

        self.calls.append((prompt, session_id))
        script = self.scripts.pop(0) if self.scripts else "ok"
        if self.gate is not None and len(self.calls) == 1:
            await self.gate.wait()  # the first turn is still running
        if script == "fail":
            yield StreamEvent(
                message_type=MessageType.RESULT, is_complete=True, error="boom", duration_ms=1
            )
            return
        yield StreamEvent(message_type=MessageType.SYSTEM, session_id="s-chan")
        yield StreamEvent(message_type=MessageType.ASSISTANT, text="Sent on.")
        yield StreamEvent(
            message_type=MessageType.RESULT,
            is_complete=True,
            text="Sent on.",
            session_id="s-chan",
            duration_ms=1,
        )


class _World:
    """A real ClaudeChatCog over SQLite, the #ultraplan channel and the old thread."""

    def __init__(self, repo: SessionRepository, runner: _TurnRunner) -> None:
        self.repo = repo
        self.runner = runner
        self.channel = _live_channel(ULTRA_CHANNEL)
        self.old = MagicMock(spec=discord.Thread)
        self.old.id = OLD_THREAD
        self.cogs: list[ClaudeChatCog] = []

    async def settle(self) -> None:
        """Let each cog's after-turn memory check finish before the database closes."""
        import asyncio

        for cog in self.cogs:
            await asyncio.gather(*cog.context_nudger._tasks, return_exceptions=True)

    def cog(self) -> ClaudeChatCog:
        """A new cog = the bot after a restart (same database)."""
        bot = MagicMock()
        bot.channel_id = OTHER_CHANNEL
        bot.user = MagicMock()
        for name in _UNSET_BOT_ATTRS:
            setattr(bot, name, None)
        bot.cogs = {}
        bot.get_channel.side_effect = lambda cid: self.old if cid == OLD_THREAD else None
        bot.fetch_channel = AsyncMock(side_effect=RuntimeError("Unknown Channel"))
        cog = ClaudeChatCog(
            bot=bot,
            repo=self.repo,  # type: ignore[arg-type]
            runner=self.runner,  # type: ignore[arg-type]
            channel_ids={OTHER_CHANNEL},
        )
        self.cogs.append(cog)
        return cog

    def message(self, text: str) -> MagicMock:
        msg = _message(ULTRA_CHANNEL, text)
        msg.channel = self.channel
        msg.add_reaction = AsyncMock()
        msg.remove_reaction = AsyncMock()
        return msg

    def prompts(self) -> list[str]:
        return [prompt for prompt, _ in self.runner.calls]


@pytest.fixture
async def world(channel_on: None, monkeypatch: pytest.MonkeyPatch, db_path: str):
    monkeypatch.setenv("CCDB_ULTRAPLAN_THREAD_ID", str(OLD_THREAD))
    repo = SessionRepository(db_path)
    await repo.save(thread_id=OLD_THREAD, session_id="s-old", working_dir="/tmp/plan")
    with patch("claude_discord.category_scope.category_allowed", return_value=True):
        worlds: list[_World] = []

        def make(scripts=(), gate=None) -> _World:  # noqa: ANN001
            worlds.append(_World(repo, _TurnRunner(list(scripts), gate)))
            return worlds[-1]

        yield make
        for made in worlds:
            await made.settle()


#: How many history loads are in progress (tests cancel only once one started).
_loading = [0]


@pytest.fixture(autouse=True)
def _reset_loading() -> None:
    _loading[0] = 0


async def _until(condition, timeout: float = 30.0) -> None:
    """Wait for *condition* on a loaded machine, without a fixed sleep."""
    import asyncio

    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while not condition():
        assert loop.time() < end, "condition never became true"
        await asyncio.sleep(0.01)


def _talk(text: str = "[Casey] earlier rant") -> AsyncMock:
    return AsyncMock(return_value=text)


class TestOldTalkComesOver:
    async def test_the_first_turn_gets_it_bounded_and_newest_then_never_again(self, world) -> None:
        w = world()
        talk = _talk()
        with patch("claude_discord.cogs.claude_chat.build_recent_transcript", talk):
            await w.cog().on_message(w.message(RANT))
            await w.cog().on_message(w.message("And the Deck links too."))  # after a restart

        first, second = w.prompts()
        assert "earlier rant" in first and "already handled" in first and first.endswith(RANT)
        assert second == "And the Deck links too."  # the channel has its own session now
        assert w.runner.calls[1][1] == "s-chan"
        assert talk.await_count == 1
        assert talk.await_args.args[0] is w.old
        bounds = talk.await_args.kwargs
        assert bounds["newest_first"] is True
        assert bounds["limit"] <= 60 and bounds["max_chars"] <= 8_000
        assert w.runner.working_dir == "/tmp/plan"  # keeps the old thread's folder (Deck)
        record = await w.repo.get(ULTRA_CHANNEL)
        assert record is not None and record.session_id == "s-chan"

    async def test_a_message_queued_behind_a_failed_first_turn_still_gets_it(self, world) -> None:
        import asyncio

        gate = asyncio.Event()
        w = world(["fail", "ok", "ok"], gate)
        cog = w.cog()
        talk = _talk()
        with patch("claude_discord.cogs.claude_chat.build_recent_transcript", talk):
            first = asyncio.create_task(cog.on_message(w.message(RANT)))
            await _until(lambda: len(w.runner.calls) == 1)  # the first turn is running
            second = asyncio.create_task(cog.on_message(w.message("second")))
            # The run slot is taken again: the second turn waits for the first to end.
            await _until(lambda: cog._thread_locks[ULTRA_CHANNEL].locked())
            assert len(w.runner.calls) == 1  # the second waits in the queue
            gate.set()  # the first turn now fails without a session
            await asyncio.gather(first, second)
            await cog.on_message(w.message("third"))

        first_p, second_p, third_p = w.prompts()
        assert "earlier rant" in first_p
        assert "earlier rant" in second_p and second_p.endswith("second")
        assert third_p == "third"  # used once a session is stored

    async def test_his_messages_run_in_his_order_while_history_loads(self, world) -> None:
        import asyncio

        w = world()
        cog = w.cog()

        async def slow_talk(*args: object, **kwargs: object) -> str:
            await asyncio.sleep(0.1)
            return "[Casey] earlier rant"

        with patch("claude_discord.cogs.claude_chat.build_recent_transcript", slow_talk):
            first = asyncio.create_task(cog.on_message(w.message(RANT)))
            await asyncio.sleep(0)
            second = asyncio.create_task(cog.on_message(w.message("second")))
            await asyncio.gather(first, second)

        first_p, second_p = w.prompts()
        assert first_p.endswith(RANT) and "earlier rant" in first_p
        assert second_p == "second"

    async def test_a_cancel_while_history_loads_leaves_nothing_stuck(self, world) -> None:
        import asyncio

        w = world()
        cog = w.cog()
        stuck = asyncio.Event()

        async def hanging_talk(*args: object, **kwargs: object) -> str:
            _loading[0] += 1
            await stuck.wait()
            return "never"

        with patch("claude_discord.cogs.claude_chat.build_recent_transcript", hanging_talk):
            task = asyncio.create_task(cog.on_message(w.message(RANT)))
            await _until(lambda: _loading[0] > 0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert w.runner.calls == []

        # The same bot retries: the slot is free and history loads again.
        talk = _talk()
        with patch("claude_discord.cogs.claude_chat.build_recent_transcript", talk):
            await asyncio.wait_for(cog.on_message(w.message("retry")), timeout=10)
        assert talk.await_count == 1
        assert "earlier rant" in w.prompts()[0] and w.prompts()[0].endswith("retry")

    async def test_a_restart_while_history_loads_carries_it_over_next_time(self, world) -> None:
        import asyncio

        w = world()
        stuck = asyncio.Event()

        async def hanging_talk(*args: object, **kwargs: object) -> str:
            _loading[0] += 1
            await stuck.wait()
            return "never"

        with patch("claude_discord.cogs.claude_chat.build_recent_transcript", hanging_talk):
            task = asyncio.create_task(w.cog().on_message(w.message(RANT)))
            await _until(lambda: _loading[0] > 0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        talk = _talk()
        with patch("claude_discord.cogs.claude_chat.build_recent_transcript", talk):
            await w.cog().on_message(w.message("next"))  # a new cog: the bot restarted
        assert "earlier rant" in w.prompts()[0] and w.prompts()[0].endswith("next")
        assert w.runner.working_dir == "/tmp/plan"

    async def test_no_old_thread_means_no_history(
        self, world, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("CCDB_ULTRAPLAN_THREAD_ID")
        w = world()
        talk = _talk()
        with patch("claude_discord.cogs.claude_chat.build_recent_transcript", talk):
            await w.cog().on_message(w.message(RANT))
        talk.assert_not_awaited()
        assert w.prompts() == [RANT]


class TestNeverAThreadInsideUltraplan:
    """A project with no chat never gets a thread opened inside #ultraplan."""

    def _real_cog(self, ultra: MagicMock) -> ClaudeChatCog:
        bot = MagicMock()
        bot.channel_id = ULTRA_CHANNEL
        bot.user = MagicMock()
        for name in _UNSET_BOT_ATTRS:
            setattr(bot, name, None)
        bot.cogs = {}
        bot.get_channel.side_effect = lambda cid: ultra if cid == ULTRA_CHANNEL else None
        runner = _ScriptedRunner()
        return ClaudeChatCog(bot=bot, repo=_repo(), runner=runner)  # type: ignore[arg-type]

    def _ultra(self) -> MagicMock:
        ultra = _live_channel(ULTRA_CHANNEL)
        ultra.create_thread = AsyncMock(return_value=MagicMock(spec=discord.Thread, id=8181))
        return ultra

    async def test_spawn_session_refuses_the_ultraplan_channel(self, channel_on: None) -> None:
        ultra = self._ultra()
        cog = self._real_cog(ultra)
        with pytest.raises(ValueError, match="Ultraplan"):
            await cog.spawn_session(ultra, "plan this", working_dir="/tmp")
        ultra.create_thread.assert_not_called()

    async def test_off_spawn_session_still_opens_threads_there(self) -> None:
        ultra = self._ultra()
        cog = self._real_cog(ultra)
        cog._run_claude = AsyncMock()  # type: ignore[method-assign]
        # Later setup steps may trip on a mock thread; the thread being opened is what counts.
        with (
            patch.object(cog, "_ensure_thread_members", AsyncMock(return_value=0)),
            contextlib.suppress(Exception),
        ):
            await cog.spawn_session(ultra, "plan this", working_dir="/tmp")
        ultra.create_thread.assert_awaited_once()

    async def test_route_with_ultraplan_as_the_default_channel_opens_no_thread(
        self, channel_on: None, db_path: str, tmp_path
    ) -> None:
        from aiohttp.test_utils import TestClient, TestServer

        from claude_discord.database.notification_repo import NotificationRepository
        from claude_discord.ext.api_server import ApiServer
        from claude_discord.ultraplan import remember_source

        folder = tmp_path / "new-shop"
        folder.mkdir()
        notif = NotificationRepository(db_path)
        await notif.init_db()
        store = SettingsRepository(db_path)
        repo = SessionRepository(db_path)
        await remember_source(store, ULTRA_CHANNEL, "For the shop, make a price list.")
        ultra = self._ultra()
        cog = self._real_cog(ultra)
        bot = cog.bot
        bot.cogs = {"ClaudeChatCog": cog}  # type: ignore[attr-defined]
        # The API's default channel is #ultraplan; project channels are off (default).
        api = ApiServer(repo=notif, bot=bot, default_channel_id=ULTRA_CHANNEL, session_repo=repo)
        api.settings_repo = store
        client = TestClient(TestServer(api.app))
        await client.start_server()
        try:
            piece = {
                "project": "Shop",
                "folder": str(folder),
                "text": "For the shop, make a price list.",
            }
            body = {"from_thread": str(ULTRA_CHANNEL), "request_id": "r1", "pieces": [piece]}
            resp = await client.post("/api/ultraplan/route", json=body)
            assert resp.status == 503
            assert "Ultraplan" in (await resp.json())["error"]
            ultra.create_thread.assert_not_called()
        finally:
            await client.close()


class TestShortcutsNeverJumpAheadOfUltraplan:
    """Every message typed in #ultraplan reaches Ultraplan, before any shortcut."""

    async def test_a_folder_session_request_stays_in_ultraplan(
        self, channel_on: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The launcher (control center) is the same channel; project channels off.
        monkeypatch.setenv("CCDB_LAUNCHER_CHANNEL_ID", str(ULTRA_CHANNEL))
        cog = _cog(_repo())
        cog.bot.cogs = {"ProjectLauncherCog": MagicMock()}  # type: ignore[attr-defined]
        cog._try_folder_session = AsyncMock(return_value=True)  # type: ignore[method-assign]
        msg = _message(ULTRA_CHANNEL, "make me a session about Harbor in the harbor folder")
        with patch("claude_discord.category_scope.category_allowed", return_value=True):
            await cog.on_message(msg)

        cog._try_folder_session.assert_not_awaited()
        msg.create_thread.assert_not_called()
        cog._run_claude.assert_awaited_once()
        assert cog._run_claude.await_args.args[1] is msg.channel

    async def test_a_homepc_lookup_stays_in_ultraplan(
        self, channel_on: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CCDB_AGENT_ROUTES", "homepc=777")
        peer = MagicMock()
        peer.send = AsyncMock()
        cog = _cog(_repo())
        cog.bot.cogs = {}  # type: ignore[attr-defined]
        cog.bot.get_channel.side_effect = lambda cid: peer if cid == 777 else None  # type: ignore[attr-defined]
        text = "Ask HomePC to search Casey's projects for the PhotoBoard picker"
        msg = _message(ULTRA_CHANNEL, text)
        with patch("claude_discord.category_scope.category_allowed", return_value=True):
            await cog.on_message(msg)

        peer.send.assert_not_called()
        cog._run_claude.assert_awaited_once()
        assert cog._run_claude.await_args.args[2] == text

    async def test_elsewhere_the_homepc_shortcut_still_works(
        self, channel_on: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CCDB_AGENT_ROUTES", "homepc=777")
        peer = MagicMock()
        peer.send = AsyncMock()
        cog = _cog(_repo())
        cog.bot.cogs = {}  # type: ignore[attr-defined]
        cog.bot.get_channel.side_effect = lambda cid: peer if cid == 777 else None  # type: ignore[attr-defined]
        msg = _message(
            OTHER_CHANNEL, "Ask HomePC to search Casey's projects for the PhotoBoard picker"
        )
        msg.channel.send = AsyncMock()
        with patch("claude_discord.category_scope.category_allowed", return_value=True):
            await cog.on_message(msg)
        peer.send.assert_awaited()
        cog._run_claude.assert_not_awaited()


class TestWhatsRunningInTheChannel:
    """'What's running?' typed in #ultraplan is answered live; all else reaches Ultraplan."""

    @pytest.fixture
    def status_on(self, channel_on: None, monkeypatch: pytest.MonkeyPatch):
        from claude_discord import ultraplan_status as us

        monkeypatch.setenv(us.ENV, "on")
        reads = {"n": 0}

        async def source() -> us.Snapshot:
            reads["n"] += 1
            return us.Snapshot(projects=[], cards=0)

        us.register(source)
        yield reads
        us.register(None)

    async def test_status_answered_in_the_channel_without_a_turn(self, status_on) -> None:
        cog = _cog(_repo())
        msg = _message(ULTRA_CHANNEL, "what's running?")
        msg.channel.send = AsyncMock()
        with patch("claude_discord.category_scope.category_allowed", return_value=True):
            await cog.on_message(msg)
        assert status_on["n"] == 1
        assert msg.channel.send.await_args.args[0] == (
            "Nothing running right now, and nothing waits on you."
        )
        cog._run_claude.assert_not_awaited()
        msg.create_thread.assert_not_called()

    async def test_other_words_still_go_to_ultraplan(self, status_on) -> None:
        cog = _cog(_repo())
        msg = _message(ULTRA_CHANNEL)
        with patch("claude_discord.category_scope.category_allowed", return_value=True):
            await cog.on_message(msg)
        assert status_on["n"] == 0
        cog._run_claude.assert_awaited_once()
        assert cog._run_claude.await_args.args[1] is msg.channel
