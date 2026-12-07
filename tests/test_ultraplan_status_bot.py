"""Ultraplan status wired into the bot: chat answer, Jog, pinned board, API route."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import discord
import pytest

from claude_code_core.frontend import NoticeLevel
from claude_discord import ultraplan_status as us
from claude_discord.cogs.claude_chat import ClaudeChatCog, ultraplan_status_answered
from claude_discord.cogs.event_processor import _jog_notice
from claude_discord.cogs.run_config import RunConfig
from claude_discord.ext.ultraplan_status_api import BoardKeeper, UltraplanStatusRoutes
from claude_discord.goal_card import GoalCard

ULTRAPLAN = 777001


def _snap(*projects: us.ProjectStatus, cards: int | None = None) -> us.Snapshot:
    return us.Snapshot(projects=list(projects), cards=cards)


GAMING = us.ProjectStatus(name="Acme gaming", key="/p/g", working=["worker on it"])
EMAIL = us.ProjectStatus(name="Acme email", key="/p/e", needs=["waits for your yes: Send?"])


@pytest.fixture
def live(monkeypatch: pytest.MonkeyPatch):
    """Status on, Ultraplan set, and a live source that counts its reads."""
    monkeypatch.setenv(us.ENV, "on")
    monkeypatch.setenv("CCDB_ULTRAPLAN_THREAD_ID", str(ULTRAPLAN))
    state = {"snap": _snap(EMAIL, GAMING, cards=4), "reads": 0}

    async def source() -> us.Snapshot:
        state["reads"] += 1
        return state["snap"]

    us.register(source)
    yield state
    us.register(None)


def _cog() -> ClaudeChatCog:
    bot = MagicMock()
    bot.channel_id = 999
    repo = MagicMock()
    repo.get = AsyncMock(return_value=None)
    runner = MagicMock()
    return ClaudeChatCog(bot=bot, repo=repo, runner=runner, channel_ids={ULTRAPLAN})


def _message(text: str, channel_id: int = ULTRAPLAN) -> MagicMock:
    msg = MagicMock(spec=discord.Message)
    msg.author = MagicMock()
    msg.author.bot = False
    msg.author.id = 42
    msg.type = discord.MessageType.default
    channel = MagicMock(spec=discord.TextChannel)
    channel.id = channel_id
    channel.send = AsyncMock()
    msg.channel = channel
    msg.content = text
    msg.attachments = []
    return msg


class TestWhatsRunning:
    async def test_answered_from_live_data_without_a_turn(self, live) -> None:
        cog = _cog()
        msg = _message("what's running?")
        with (
            patch.object(cog, "_handle_new_conversation", AsyncMock()) as new,
            patch.object(cog, "_handle_thread_reply", AsyncMock()) as reply,
        ):
            await cog.on_message(msg)
        new.assert_not_awaited()
        reply.assert_not_awaited()
        assert live["reads"] == 1
        text = msg.channel.send.await_args.args[0]
        assert text.splitlines() == [
            "🔴 **Acme email:** waits for your yes: Send?",
            "🟢 **Acme gaming:** worker on it",
        ]
        cog.runner.clone.assert_not_called()  # no model call

    async def test_reads_fresh_each_time(self, live) -> None:
        assert await ultraplan_status_answered(_message("status"))
        live["snap"] = _snap()
        msg = _message("what's running")
        assert await ultraplan_status_answered(msg)
        assert msg.channel.send.await_args.args[0] == (
            "Nothing running right now, and nothing waits on you."
        )
        assert live["reads"] == 2

    async def test_other_words_and_other_channels_go_on(self, live) -> None:
        assert not await ultraplan_status_answered(_message("fix the logo on blue harbor"))
        assert not await ultraplan_status_answered(_message("what's running?", channel_id=5))
        assert live["reads"] == 0

    async def test_off_by_default(self, live, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(us.ENV)
        assert not await ultraplan_status_answered(_message("what's running?"))

    async def test_unreadable_data_never_reaches_the_ai(self, live) -> None:
        async def broken() -> us.Snapshot:
            raise OSError("disk")

        us.register(broken)
        cog = _cog()
        msg = _message("what's running?")
        with (
            patch.object(cog, "_handle_new_conversation", AsyncMock()) as new,
            patch.object(cog, "_handle_thread_reply", AsyncMock()) as reply,
            patch.object(cog, "_is_no_mention_scope", return_value=True),
        ):
            await cog.on_message(msg)
        new.assert_not_awaited()
        reply.assert_not_awaited()
        msg.channel.send.assert_awaited_once()
        assert msg.channel.send.await_args.args[0] == us.UNREADABLE

    async def test_long_answer_sends_every_project(self, live) -> None:
        live["snap"] = _snap(
            *(
                us.ProjectStatus(name=f"P{i}", key=f"/p/{i}", working=["w" * 118, "v" * 118])
                for i in range(10)
            )
        )
        msg = _message("what's running?")
        assert await ultraplan_status_answered(msg)
        sent = [c.args[0] for c in msg.channel.send.await_args_list]
        assert len(sent) > 1 and all(len(t) <= us.MAX_MESSAGE for t in sent)
        assert len("\n".join(sent).splitlines()) == 10


def _config(tmp_path, thread_id: int) -> RunConfig:
    thread = MagicMock(spec=discord.Thread)
    thread.id = thread_id
    runner = MagicMock()
    runner.working_dir = str(tmp_path)
    return RunConfig(
        runner=runner,
        prompt="hi",
        thread=thread,
        backend_settings=SimpleNamespace(repo=MagicMock()),  # type: ignore[arg-type]
    )


class TestJog:
    @pytest.fixture(autouse=True)
    def jog(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("CCDB_JOG", "on")
        card = GoalCard("purpose", "scope", "done")
        with patch("claude_discord.goal_card.load_goal_card", AsyncMock(return_value=card)):
            yield

    async def test_ultraplan_jog_lists_every_busy_project(self, live, tmp_path) -> None:
        live["snap"] = _snap(
            EMAIL,
            GAMING,
            us.ProjectStatus(name="Blue Harbor", key="/p/d", working=["1 chat working"]),
            cards=4,
        )
        live["snap"].yeses = 1
        notice = await _jog_notice(_config(tmp_path, ULTRAPLAN), NoticeLevel.SUCCESS, ())
        assert notice is not None
        # Each project in plain words (Casey, 5 Dec): running first, then waiting on them.
        assert (
            "**Busy projects:**\n"
            "🟢 **Acme gaming**\nDoing now: worker on it\nNeeds you: nothing\n\n"
            "🟢 **Blue Harbor**\nDoing now: 1 chat working\nNeeds you: nothing\n\n"
            "🟡 **Acme email**\nNeeds you: waits for your yes: Send?"
        ) in (notice.body or "")
        assert "Nothing running" not in (notice.body or "")
        lines = (notice.body or "").split("\n\n")
        waiting = [line for line in lines if "Waiting on you" in line]
        # One waiting line, across all projects (not this chat's own tab).
        assert waiting == ["**Waiting on you: 1 yes, and 4 cards across all tabs**"]

    async def test_ultraplan_jog_says_nothing_waits_only_when_nothing_does(
        self, live, tmp_path
    ) -> None:
        live["snap"] = _snap(GAMING, cards=0)
        notice = await _jog_notice(_config(tmp_path, ULTRAPLAN), NoticeLevel.SUCCESS, ())
        assert notice is not None
        body = notice.body or ""
        assert body.count("Waiting on you") == 1
        assert "**Waiting on you: nothing right now**" in body

    async def test_ultraplan_jog_shows_a_status_line_when_nothing_runs(
        self, live, tmp_path
    ) -> None:
        """Casey (5 Dec): "the jog doesn't have the status circle color thing"."""
        live["snap"] = _snap(cards=0)
        notice = await _jog_notice(_config(tmp_path, ULTRAPLAN), NoticeLevel.SUCCESS, ())
        assert notice is not None
        body = notice.body or ""
        assert "⚪ **Nothing running right now**" in body
        assert "Busy projects" not in body

    async def test_waiting_projects_still_say_nothing_is_running(self, live, tmp_path) -> None:
        live["snap"] = _snap(EMAIL, cards=0)
        notice = await _jog_notice(_config(tmp_path, ULTRAPLAN), NoticeLevel.SUCCESS, ())
        body = (notice.body if notice else "") or ""
        assert (
            "⚪ **Nothing running right now**\n\n**Busy projects:**\n"
            "🟡 **Acme email**\nNeeds you: waits for your yes: Send?"
        ) in body

    async def test_unreadable_status_shows_no_status_line(self, live, tmp_path) -> None:
        """Never wrong: no live data, no claim that nothing runs."""
        live["snap"] = None
        notice = await _jog_notice(_config(tmp_path, ULTRAPLAN), NoticeLevel.SUCCESS, ())
        assert notice is not None and "Nothing running" not in (notice.body or "")

    async def test_other_chats_jog_unchanged(self, live, tmp_path) -> None:
        notice = await _jog_notice(_config(tmp_path, 4242), NoticeLevel.SUCCESS, ())
        assert notice is not None and "Busy projects" not in (notice.body or "")
        assert "Nothing running" not in (notice.body or "")
        assert live["reads"] == 0


class _Store:
    def __init__(self) -> None:
        self.data: dict[str, str] = {}

    async def get(self, key: str) -> str | None:
        return self.data.get(key)

    async def set(self, key: str, value: str) -> None:
        self.data[key] = value


class _Message:
    def __init__(self, channel: _Channel, mid: int, content: str) -> None:
        self.channel = channel
        self.id = mid
        self.content = content
        self.pinned = False
        self.edits = 0

    async def edit(self, *, content: str, allowed_mentions: object = None) -> None:
        self.content = content
        self.edits += 1

    async def pin(self, *, reason: str = "") -> None:
        self.channel.pin_calls += 1
        if self.channel.pin_fails:
            self.channel.pin_fails -= 1
            raise discord.HTTPException(MagicMock(status=500), "pin failed")
        self.pinned = True


class _Channel:
    """A Discord channel that keeps its messages, so deletes and pins are real."""

    def __init__(self) -> None:
        self.messages: dict[int, _Message] = {}
        self.sent = 0
        self.pin_calls = 0
        self.pin_fails = 0

    async def send(self, content: str, *, allowed_mentions: object = None) -> _Message:
        self.sent += 1
        message = _Message(self, 555 + self.sent, content)
        self.messages[message.id] = message
        return message

    async def fetch_message(self, mid: int) -> _Message:
        if mid not in self.messages:
            raise discord.NotFound(MagicMock(status=404), "gone")
        return self.messages[mid]


def _keeper(state: dict, channel: _Channel, store: _Store | None) -> BoardKeeper:
    async def read() -> us.Snapshot:
        return state["snap"]

    async def get_channel() -> _Channel:
        return channel

    clock = iter([1_800_000_000.0 + n * 60 for n in range(100)])
    return BoardKeeper(
        read=read, channel=get_channel, store=store, thread_id=ULTRAPLAN, clock=lambda: next(clock)
    )


KEY = us.BOARD_KEY.format(thread_id=ULTRAPLAN)


class TestBoard:
    async def test_posts_pins_then_edits_in_place(self) -> None:
        state = {"snap": _snap(EMAIL, GAMING)}
        channel, store = _Channel(), _Store()
        board = _keeper(state, channel, store)
        assert await board.refresh()
        (message,) = channel.messages.values()
        assert "🔴 **Needs you**\n• **Acme email:** waits for your yes: Send?" in message.content
        assert "🟢 **Working**\n• **Acme gaming:** worker on it" in message.content
        assert "✅ **Done**\n• nothing" in message.content
        assert message.pinned
        assert store.data[KEY] == str(message.id)

        # Nothing changed (only the time): no edit.
        assert not await board.refresh()
        assert message.edits == 0

        # Gaming finished: the same message is edited, nothing new is posted.
        state["snap"] = _snap(
            EMAIL, us.ProjectStatus(name="Acme gaming", key="/p/g", done=["done: video cut"])
        )
        assert await board.refresh()
        assert channel.sent == 1 and message.edits == 1
        assert "🟢 **Working**\n• nothing" in message.content
        assert "✅ **Done**\n• **Acme gaming:** done: video cut" in message.content

    async def test_restart_edits_the_saved_board(self) -> None:
        channel, store = _Channel(), _Store()
        old = await channel.send("📋 **What every project is doing** (updated 1:00 pm)\nold")
        old.pinned = True
        store.data[KEY] = str(old.id)
        board = _keeper({"snap": _snap(GAMING)}, channel, store)
        assert await board.refresh()
        assert channel.sent == 1 and old.edits == 1 and "Acme gaming" in old.content

    async def test_deleted_board_is_posted_again_even_when_nothing_changed(self) -> None:
        channel, store = _Channel(), _Store()
        board = _keeper({"snap": _snap(GAMING)}, channel, store)
        assert await board.refresh()
        first = int(store.data[KEY])
        del channel.messages[first]  # someone deleted the board; the data is the same
        assert await board.refresh()
        assert channel.sent == 2
        new = channel.messages[int(store.data[KEY])]
        assert new.pinned and "Acme gaming" in new.content

    async def test_failed_pin_is_tried_again(self) -> None:
        channel, store = _Channel(), _Store()
        channel.pin_fails = 1
        board = _keeper({"snap": _snap(GAMING)}, channel, store)
        assert await board.refresh()
        (message,) = channel.messages.values()
        assert not message.pinned
        assert not await board.refresh()  # nothing to edit, but the pin is tried again
        assert message.pinned and channel.pin_calls == 2
        assert not await board.refresh()
        assert channel.pin_calls == 2  # pinned now: no more tries

    async def test_restart_pins_an_unpinned_saved_board(self) -> None:
        channel, store = _Channel(), _Store()
        state = {"snap": _snap(GAMING)}
        first = _keeper(state, channel, store)
        channel.pin_fails = 1
        await first.refresh()
        board = _keeper(state, channel, store)  # after a restart
        await board.refresh()
        assert channel.sent == 1
        assert channel.messages[int(store.data[KEY])].pinned

    async def test_without_a_store_it_still_edits_its_own_board(self) -> None:
        channel = _Channel()
        state = {"snap": _snap(GAMING)}
        board = _keeper(state, channel, None)
        await board.refresh()
        state["snap"] = _snap(EMAIL)
        assert await board.refresh()
        assert channel.sent == 1


def _server(tmp_path) -> MagicMock:
    server = MagicMock()
    server.ultraplan_workers.enabled.return_value = True
    pool = server.ultraplan_workers.pool.return_value
    gaming = tmp_path / "Acme-gaming"
    gaming.mkdir()
    bot_dir = tmp_path / "discord-ai-crew"
    bot_dir.mkdir()
    pool.status.return_value = {
        "Acme gaming": {"folder": str(gaming), "sid": 9, "state": "working"}
    }
    pool.waiting_yeses.return_value = []
    pool.reports.return_value = []
    server.ultrabuild = None
    server._running_thread_ids.return_value = {9, 11, ULTRAPLAN}
    server._active_sessions.return_value = [
        SimpleNamespace(thread_id=9, working_dir=str(gaming), execution_state="running"),
        SimpleNamespace(thread_id=11, working_dir=str(bot_dir), execution_state="running"),
        SimpleNamespace(thread_id=ULTRAPLAN, working_dir=str(bot_dir), execution_state="running"),
    ]
    return server


class TestRoutes:
    async def test_read_uses_live_bot_state(self, live, tmp_path) -> None:
        routes = UltraplanStatusRoutes(_server(tmp_path))
        snap = await routes.read()
        assert us.answer_text(snap).splitlines() == [
            "🟢 **Acme gaming:** worker on it",
            "🟢 **Discord ai crew:** 1 chat working",  # Ultraplan itself and workers left out
        ]

    async def test_status_route_off_by_default(self, tmp_path, monkeypatch) -> None:
        monkeypatch.delenv(us.ENV, raising=False)
        routes = UltraplanStatusRoutes(_server(tmp_path))
        response = await routes.get_status(MagicMock())
        assert response.status == 404

    async def test_status_route_answers(self, live, tmp_path) -> None:
        import json

        routes = UltraplanStatusRoutes(_server(tmp_path))
        response = await routes.get_status(MagicMock())
        data = json.loads(response.text)
        assert data["answer"].startswith("🟢 **Acme gaming:** worker on it")
        assert data["jog"][0] == "Acme gaming: worker on it"
        assert "🟢 **Working**" in data["board"]


class TestWorkerNeedsYesWhileRunning:
    """Check 2: a running worker that asks for a yes is both working and needs you."""

    async def test_live_reader_keeps_working_and_needs_you(self, live, tmp_path) -> None:
        from claude_discord.ultraplan_workers import WorkerPool
        from tests.test_ultraplan_workers import FakeDeck, FakeSessions, Posts

        folder = tmp_path / "acme-email"
        folder.mkdir()
        sessions = FakeSessions()
        pool = WorkerPool(sessions, root=str(tmp_path / "state"), post=Posts(), deck=FakeDeck())
        await pool.feed(str(folder), "Acme email", "write the quote email")
        sid = sessions.started[0]["sid"]
        await pool.ask(sid, kind="yes", title="Send this email?", what="Hi Bob", to="Bob")
        assert sessions.is_running(sid)

        server = _server(tmp_path)
        server.ultraplan_workers.pool.return_value = pool
        server._running_thread_ids.return_value = {sid}
        server._active_sessions.return_value = [
            SimpleNamespace(thread_id=sid, working_dir=str(folder), execution_state="running")
        ]
        snap = await UltraplanStatusRoutes(server).read()
        (email,) = snap.projects
        assert email.needs and email.needs[0].startswith("waits for your yes: Send this email?")
        assert email.working == ["worker on it"]
        assert [p.name for p in snap.in_group(us.WORKING)] == ["Acme email"]
        assert us.jog_lines(snap) == ("Acme email: worker on it",)


class TestLongJog:
    """Check 2: every busy project's line reaches Discord (embed text stops at 4096)."""

    def _busy(self, n: int) -> us.Snapshot:
        facts = [f"building a very long build title number {k} " + "x" * 90 for k in range(4)]
        return us.Snapshot(
            projects=[
                us.ProjectStatus(name=f"Project {i:02d}", key=f"/p/{i}", working=list(facts))
                for i in range(n)
            ]
        )

    async def _delivered(self, live, tmp_path, monkeypatch, snap: us.Snapshot, **card) -> str:
        from claude_discord.surface import DiscordSurface

        live["snap"] = snap
        monkeypatch.setenv("CCDB_JOG", "on")
        goal = GoalCard("purpose " * 200, "scope", "done", about="a" * 900, now="n" * 900, **card)
        with patch("claude_discord.goal_card.load_goal_card", AsyncMock(return_value=goal)):
            notice = await _jog_notice(_config(tmp_path, ULTRAPLAN), NoticeLevel.SUCCESS, ())
        assert notice is not None
        thread = MagicMock(spec=discord.Thread)
        thread.send = AsyncMock(return_value=MagicMock(id=1))
        surface = DiscordSurface(thread, allowed_user_ids={42})
        await surface.send_notice(notice)
        return thread.send.await_args.kwargs["embed"].description

    async def test_ten_busy_projects_all_reach_discord(self, live, tmp_path, monkeypatch) -> None:
        text = await self._delivered(live, tmp_path, monkeypatch, self._busy(10), next="x" * 900)
        assert len(text) <= 4096
        for i in range(10):
            assert f"Project {i:02d}" in text

    async def test_very_many_busy_projects_say_how_many_are_left(
        self, live, tmp_path, monkeypatch
    ) -> None:
        text = await self._delivered(live, tmp_path, monkeypatch, self._busy(400))
        assert len(text) <= 4096
        assert "Project 00" in text
        shown = sum(f"Project {i:02d}: " in text for i in range(400))
        assert f"+{400 - shown} more busy" in text  # nothing left out silently


class TestJogFitsWhole:
    """Casey (check 3): the whole Jog is fitted to Discord's limit, helpers included."""

    async def _notice(self, live, tmp_path, monkeypatch, *, busy: int, helpers: int):
        from claude_discord import jog as jog_module

        facts = [f"building a very long build title number {k} " + "x" * 90 for k in range(4)]
        live["snap"] = us.Snapshot(
            projects=[
                us.ProjectStatus(name=f"Project {i:02d}", key=f"/p/{i}", working=list(facts))
                for i in range(busy)
            ],
            cards=7,
        )
        live["snap"].yeses = 2
        monkeypatch.setenv("CCDB_JOG", "on")
        story = "s" * 900
        goal = GoalCard(story, "scope", [story], about=story, now=story, next=story)
        names = tuple(f"helper {n:02d} " + "h" * 150 for n in range(helpers))
        with (
            patch("claude_discord.goal_card.load_goal_card", AsyncMock(return_value=goal)),
            patch(
                "claude_discord.cogs.event_processor._jog_helpers",
                AsyncMock(return_value=names),
            ),
        ):
            notice = await _jog_notice(_config(tmp_path, ULTRAPLAN), NoticeLevel.SUCCESS, ())
        assert notice is not None
        body = notice.body or ""
        assert len(body) <= jog_module.MAX_BODY
        return body

    async def test_thirty_helpers_ten_busy_long_story(self, live, tmp_path, monkeypatch) -> None:
        body = await self._notice(live, tmp_path, monkeypatch, busy=10, helpers=30)
        for i in range(10):
            assert f"Project {i:02d}" in body
        assert "**Waiting on you: 2 yeses, and 7 cards across all tabs**" in body
        assert "…" in body  # story fields trimmed, not dropped
        assert "**Where we are:** sss" in body
        shown = sum(f"helper {n:02d}" in body for n in range(30))
        if shown < 30:
            assert f"+{30 - shown} helpers" in body

    async def test_busy_alone_overflowing_says_how_many_more(
        self, live, tmp_path, monkeypatch
    ) -> None:
        body = await self._notice(live, tmp_path, monkeypatch, busy=600, helpers=30)
        shown = sum(f"Project {i:02d}: " in body for i in range(600))
        assert shown > 0
        assert f"+{600 - shown} more busy" in body
        assert "**Waiting on you: 2 yeses, and 7 cards across all tabs**" in body


async def test_jog_shortens_story_before_hiding_a_busy_project(live, tmp_path, monkeypatch) -> None:
    """Check: when a shorter story lets every busy project fit, none is hidden."""
    from claude_discord import jog as jog_module

    live["snap"] = us.Snapshot(
        projects=[
            us.ProjectStatus(name=f"Project {i:02d}" + "x" * 49, key=f"/p/{i}", working=["w"])
            for i in range(52)
        ],
        cards=7,
    )
    live["snap"].yeses = 2
    monkeypatch.setenv("CCDB_JOG", "on")
    goal = GoalCard(
        "p" * 300,
        "scope",
        "done when",
        done=["d" * 150],
        about="a" * 200,
        now="n" * 300,
        next="x" * 300,
    )
    with (
        patch("claude_discord.goal_card.load_goal_card", AsyncMock(return_value=goal)),
        patch("claude_discord.cogs.event_processor._jog_helpers", AsyncMock(return_value=())),
    ):
        notice = await _jog_notice(_config(tmp_path, ULTRAPLAN), NoticeLevel.SUCCESS, ())
    assert notice is not None
    body = notice.body or ""
    assert len(body) <= jog_module.MAX_BODY
    for i in range(52):
        assert f"Project {i:02d}" in body
    assert "more busy" not in body
    assert "**Waiting on you: 2 yeses, and 7 cards across all tabs**" in body


class _Settings:
    """Settings store with get_all (folder words) and get(default=) (goal cards)."""

    def __init__(self, data: dict[str, str]) -> None:
        self.data = data

    async def get(self, key: str, *, default: str | None = None) -> str | None:
        return self.data.get(key, default)

    async def get_all(self) -> dict[str, str]:
        return dict(self.data)


class TestProjectChatsInJog:
    """Casey (5 Dec): Blue Harbor worked on their words; Ultraplan's Jog showed nothing."""

    @pytest.fixture(autouse=True)
    def jog(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("CCDB_JOG", "on")
        us.forget_finished()
        yield
        us.forget_finished()

    async def test_done_lines_keep_their_own_dot(self, live, tmp_path) -> None:
        live["snap"] = _snap(
            us.ProjectStatus(name="Acme gaming", key="/p/g", working=["worker on it"]),
            us.ProjectStatus(
                name="Blue Harbor", key="/p/d", crew="Vega", finished=True, cards=2, done=["done"]
            ),
        )
        with patch("claude_discord.goal_card.load_goal_card", AsyncMock(return_value=None)):
            notice = await _jog_notice(_config(tmp_path, ULTRAPLAN), NoticeLevel.SUCCESS, ())
        body = (notice.body if notice else "") or ""
        assert (
            "**Busy projects:**\n🟢 **Acme gaming**\nDoing now: worker on it\n"
            "Needs you: nothing\n\n"
            "🟡 **Blue Harbor \\(Vega\\)**\nNeeds you: 2 cards on the Deck"
        ) in body
        assert "🟢 🟡" not in body

    def _server(self, tmp_path, *, open_chat: bool = True) -> MagicMock:
        deep = tmp_path / "blue-harbor"
        deep.mkdir()
        server = MagicMock()
        server.ultraplan_workers.enabled.return_value = False
        server.ultrabuild = None
        server._running_thread_ids.return_value = {21}
        server._active_sessions.return_value = [
            SimpleNamespace(
                thread_id=21,
                working_dir=str(deep),
                execution_state="running",
                description="📨 **From Ultraplan** (<#1>), Casey's own words",
            )
        ]
        card = GoalCard("p", "s", "d", now="researching the other channel")
        import dataclasses
        import json

        server.settings_repo = _Settings(
            {
                "folder_label:blue-harbor": "vega",
                "goal_card:21": json.dumps(dataclasses.asdict(card)),
            }
        )
        record = SimpleNamespace(lifecycle_state="open" if open_chat else "closed")
        server.session_repo.get = AsyncMock(return_value=record)
        return server, deep

    async def test_running_project_chat_shows_crew_and_now_line(self, live, tmp_path) -> None:
        server, _ = self._server(tmp_path)
        snap = await UltraplanStatusRoutes(server).read()
        assert us.jog_lines(snap) == ("Blue harbor (Vega): researching the other channel",)

    async def test_finished_piece_of_an_open_chat_shows_done(self, live, tmp_path) -> None:
        server, deep = self._server(tmp_path)
        server._running_thread_ids.return_value = set()
        us.note_finished(str(deep), chat=21, words="Found it.")
        snap = await UltraplanStatusRoutes(server).read()
        assert us.jog_lines(snap) == ("✅ Blue harbor (Vega): done",)

    async def test_finished_piece_of_a_closed_chat_is_left_out(self, live, tmp_path) -> None:
        server, deep = self._server(tmp_path, open_chat=False)
        server._running_thread_ids.return_value = set()
        us.note_finished(str(deep), chat=21, words="Found it.")
        snap = await UltraplanStatusRoutes(server).read()
        assert us.jog_lines(snap) == ()
