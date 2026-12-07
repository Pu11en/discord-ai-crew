# ruff: noqa: F811  (route fixtures imported from tests.test_ultraplan)
"""Ultraplan's small door, V2 (design/plan-mode-20261203/research/intake-door-simple-note.txt).

One test per works-when line, plus the last check's findings: a Discord error at
start then a live message, an interrupted catch-up, and the door's category rule.
A "restart" is a new cog sharing the same settings store (the handled list).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import discord
import pytest

from claude_discord import ultraplan_intake as ui
from claude_discord.cogs.claude_chat import ClaudeChatCog
from claude_discord.ultraplan import load_sources, missing_excerpts
from tests.test_ultraplan import (  # noqa: F401
    EBAY_PIECE,
    RANT,
    ULTRA,
    _Fx,
    db_path,
    folders,
    fx,
    on,
)

BOT = 999
CASEY = 42


@pytest.fixture
def intake_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CCDB_ULTRAPLAN_THREAD_ID", str(ULTRA))
    monkeypatch.setenv("CCDB_ULTRAPLAN_INTAKE", "on")


def live(thread: Thread, mid: int, text: str = "words.") -> MagicMock:
    """A new message of their, already in the thread's history (Discord has it)."""
    m = msg(mid, text, channel=as_thread(thread))
    thread.messages.append(m)
    return m


class Thread:
    """The Ultraplan thread: its history (newest first, as Discord gives it)."""

    def __init__(self) -> None:
        self.messages: list[Any] = []  # oldest first
        self.id = ULTRA
        self.sent: list[Any] = []

    def history(self, limit: int = 50):
        async def gen():
            for m in list(reversed(self.messages))[:limit]:
                yield m

        return gen()

    async def send(self, text: str, **kw: Any) -> Any:
        await asyncio.sleep(0.01)  # a network round trip
        m = msg(len(self.messages) + 500, text, author=BOT, bot=True, channel=as_thread(self))
        self.messages.append(m)
        self.sent.append((text, kw))
        return m


def msg(
    mid: int,
    text: str = "words.",
    *,
    author: int = CASEY,
    bot: bool = False,
    ticked: bool = False,
    reply_to: int | None = None,
    channel: Any = None,
) -> MagicMock:
    m = MagicMock(spec=discord.Message)
    m.id = mid
    m.content = text
    m.author = MagicMock(id=author, bot=bot)
    m.type = discord.MessageType.default
    m.attachments = []
    m.reactions = [MagicMock(emoji=ui.TICK, me=True)] if ticked else []
    m.reference = MagicMock(message_id=reply_to) if reply_to else None

    async def add_reaction(emoji: str) -> None:
        m.reactions = [*m.reactions, MagicMock(emoji=emoji, me=True)]

    m.add_reaction = AsyncMock(side_effect=add_reaction)
    m.reply = AsyncMock()
    m.edit = AsyncMock()
    if channel is None:
        channel = MagicMock(spec=discord.Thread)
        channel.id = ULTRA
    m.channel = channel
    return m


def as_thread(thread: Thread) -> MagicMock:
    """A discord.Thread-shaped wrapper so the cog takes the thread path."""
    t = MagicMock(spec=discord.Thread)
    t.id = ULTRA
    t.history = thread.history
    t.send = thread.send
    return t


def make_cog(
    thread: Thread | None = None, away: bool = False, store: dict[str, str] | None = None
) -> tuple[ClaudeChatCog, list[int]]:
    bot = MagicMock()
    bot.user = MagicMock(id=BOT)
    chan = as_thread(thread) if thread else MagicMock(spec=discord.Thread, id=ULTRA)
    bot.get_channel = MagicMock(return_value=chan)
    settings = MagicMock()
    store = {} if store is None else store  # the settings store (shared = a restart)
    if away:
        store[ui.AI_AWAY_KEY] = "away"
    settings.get = AsyncMock(side_effect=lambda key, **kw: store.get(key))
    settings.set = AsyncMock(side_effect=lambda key, value: store.__setitem__(key, value))
    settings.store = store
    repo = MagicMock()
    repo.get = AsyncMock(return_value=None)
    runner = MagicMock()
    runner.clone = MagicMock(return_value=MagicMock())
    cog = ClaudeChatCog(bot=bot, repo=repo, runner=runner, settings_repo=settings)  # type: ignore[arg-type]
    handled: list[int] = []

    async def handle(message: Any) -> None:
        handled.append(message.id)

    cog._handle_thread_reply = AsyncMock(side_effect=handle)  # type: ignore[method-assign]
    cog._ensure_thread_members = AsyncMock()  # type: ignore[method-assign]
    cog._run_claude = AsyncMock()  # type: ignore[method-assign]
    return cog, handled


class TestOffByDefault:
    def test_off(self) -> None:
        assert not ui.enabled()

    async def test_nothing_runs_when_off(self, monkeypatch) -> None:
        monkeypatch.setenv("CCDB_ULTRAPLAN_THREAD_ID", str(ULTRA))
        cog, _ = make_cog(Thread())
        assert not cog.ultraplan_intake.handles(msg(1))
        assert cog.ultraplan_intake.start_catch_up() is None
        cog.ultraplan_intake.start()
        assert cog.ultraplan_intake._loop_task is None

    async def test_api_404_when_off(self, fx: _Fx) -> None:
        resp = await fx.client.post("/api/ultraplan/intake", json={"source": "voice", "text": "x"})
        assert resp.status == 404


class TestTick:
    """Works-when 1: the ✅ within a second, no model call before it."""

    async def test_tick_within_a_second_before_any_model_call(self, intake_on) -> None:
        thread = Thread()
        cog, _ = make_cog(thread)
        m = live(thread, 77, RANT)
        order: list[str] = []
        real_tick = m.add_reaction.side_effect

        async def tick(emoji: str) -> None:
            order.append("tick")
            await real_tick(emoji)

        m.add_reaction = AsyncMock(side_effect=tick)
        cog._handle_thread_reply = AsyncMock(side_effect=lambda x: order.append("handle"))  # type: ignore[method-assign]
        started = time.monotonic()
        await cog.on_message(m)
        assert order == ["tick", "handle"]
        assert time.monotonic() - started < 1.0

    async def test_tick_comes_before_a_slow_channel_lookup(self, intake_on) -> None:
        thread = Thread()
        cog, handled = make_cog(thread)
        partial = MagicMock(spec=discord.PartialMessageable)
        partial.id = ULTRA
        m = msg(77, channel=partial)
        thread.messages.append(m)
        chan = cog.bot.get_channel.return_value
        cog.bot.get_channel = MagicMock(side_effect=lambda cid: None if cid == ULTRA else chan)
        ticked_at: list[float] = []
        m.add_reaction = AsyncMock(side_effect=lambda e: ticked_at.append(time.monotonic()))

        async def slow(cid: int) -> Any:
            await asyncio.sleep(1.2)
            return chan

        cog.bot.fetch_channel = AsyncMock(side_effect=slow)
        started = time.monotonic()
        await cog.on_message(m)
        assert ticked_at and ticked_at[0] - started < 1.0
        assert handled == [77]  # and it is handled once the chat is looked up


class TestCatchUp:
    async def test_sent_while_off_is_handled_once_after_start_then_ticked(self, intake_on):
        """Works-when 2."""
        thread = Thread()
        thread.messages = [msg(1, ticked=True), msg(2, "answer.", author=BOT, bot=True), msg(3)]
        store: dict[str, str] = {}
        cog, handled = make_cog(thread, store=store)
        assert await cog.ultraplan_intake.catch_up() == 1
        assert handled == [3] and ui.ticked(thread.messages[2])
        again, handled2 = make_cog(thread, store=store)  # a restart
        assert await again.ultraplan_intake.catch_up() == 0
        assert handled2 == []

    async def test_ticked_or_answered_never_handled_again(self, intake_on) -> None:
        """Works-when 3, also after a restart (the first run seeds the list)."""
        thread = Thread()
        thread.messages = [
            msg(1),  # answered by the bot after it
            msg(2, "answer.", author=BOT, bot=True),
            msg(3, ticked=True),
        ]
        store: dict[str, str] = {}
        cog, handled = make_cog(thread, store=store)
        assert await cog.ultraplan_intake.catch_up() == 0
        restarted, handled2 = make_cog(thread, store=store)
        assert await restarted.ultraplan_intake.catch_up() == 0
        live_again, handled3 = make_cog(thread, store=store)
        await live_again.on_message(thread.messages[2])  # the same message seen live again
        assert handled == handled2 == handled3 == []

    async def test_several_missed_are_handled_oldest_first(self, intake_on) -> None:
        """Works-when 4."""
        thread = Thread()
        thread.messages = [msg(10, "reply.", author=BOT, bot=True), msg(11), msg(12), msg(13)]
        cog, handled = make_cog(thread)
        await cog.ultraplan_intake.catch_up()
        assert handled == [11, 12, 13]

    async def test_missed_message_behind_a_later_bot_line_is_not_hidden(self, intake_on):
        """V2 drops the reply cutoff: once the list exists, any id not on it is handled."""
        thread = Thread()
        store: dict[str, str] = {}
        cog, handled = make_cog(thread, store=store)
        await cog.ultraplan_intake.catch_up()  # the list exists (empty)
        thread.messages = [msg(1), msg(2, "Nothing is running.", author=BOT, bot=True)]
        assert await cog.ultraplan_intake.catch_up() == 1
        assert handled == [1]

    async def test_live_message_waits_for_older_unhandled(self, intake_on) -> None:
        thread = Thread()
        thread.messages = [msg(1), msg(2)]
        cog, handled = make_cog(thread)
        gate = asyncio.Event()

        async def slow(message: Any) -> None:
            if message.id == 1:
                await gate.wait()
            handled.append(message.id)

        cog._handle_thread_reply = AsyncMock(side_effect=slow)  # type: ignore[method-assign]
        task = asyncio.create_task(cog.ultraplan_intake.catch_up())
        await asyncio.sleep(0.05)
        m3 = live(thread, 3)
        live_task = asyncio.create_task(cog.on_message(m3))
        await asyncio.sleep(0.05)
        assert ui.ticked(m3) and handled == []
        gate.set()
        await asyncio.gather(task, live_task)
        assert handled == [1, 2, 3]

    async def test_runs_every_minute_on_its_own(self, intake_on) -> None:
        thread = Thread()
        cog, handled = make_cog(thread)
        cog.ultraplan_intake.catch_up_every = 0.05
        cog.ultraplan_intake.start()
        await asyncio.sleep(0.1)
        thread.messages.append(msg(5))  # missed somehow (e.g. a gateway gap)
        for _ in range(100):
            if handled:
                break
            await asyncio.sleep(0.02)
        assert handled == [5]
        await cog.ultraplan_intake.stop()

    async def test_same_discord_message_twice_is_handled_once(self, intake_on) -> None:
        thread = Thread()
        cog, handled = make_cog(thread)
        m = live(thread, 9)
        await asyncio.gather(cog.on_message(m), cog.on_message(m))
        assert handled == [9]

    @pytest.mark.parametrize(("category", "taken"), [(456, False), (123, True)])
    async def test_category_boundary(self, intake_on, monkeypatch, category, taken) -> None:
        monkeypatch.setenv("CCDB_ALLOWED_CATEGORY_IDS", "123")
        thread = Thread()
        cog, handled = make_cog(thread)
        chan = cog.bot.get_channel.return_value
        chan.parent = MagicMock(category_id=category)
        m = live(thread, 7)
        m.channel.parent = MagicMock(category_id=category)
        await cog.on_message(m)
        await cog.ultraplan_intake.catch_up()
        assert (handled == [7]) is taken
        assert ui.ticked(m) is taken


class TestLastCheckFindings:
    """The three findings Casey named for V2."""

    async def test_discord_error_at_start_then_a_live_message(self, intake_on) -> None:
        thread = Thread()
        thread.messages = [msg(1)]
        cog, handled = make_cog(thread)
        chan = cog.bot.get_channel.return_value
        real = chan.history
        calls = {"n": 0}

        def history(limit: int = 50):
            calls["n"] += 1
            if calls["n"] == 1:
                raise discord.HTTPException(MagicMock(status=500), "down")
            return real(limit=limit)

        chan.history = history
        assert await cog.ultraplan_intake.catch_up() == 0  # the start run fails
        await cog.on_message(live(thread, 2))  # live 2 must not jump missed 1
        assert handled == [1, 2]

    async def test_interrupted_catch_up_goes_on_next_run_in_order(self, intake_on) -> None:
        thread = Thread()
        thread.messages = [msg(1), msg(2)]
        cog, handled = make_cog(thread)
        calls = {"n": 0}

        async def flaky(message: Any) -> None:
            calls["n"] += 1
            if calls["n"] == 1:
                thread.messages.append(msg(90, "error.", author=BOT, bot=True))
                raise RuntimeError("turn failed")
            handled.append(message.id)

        cog._handle_thread_reply = AsyncMock(side_effect=flaky)  # type: ignore[method-assign]
        assert await cog.ultraplan_intake.catch_up() == 0
        assert handled == []  # 2 did not jump 1
        await cog.on_message(live(thread, 3))  # a live message in between waits too
        assert handled == [1, 2, 3]

    async def test_door_obeys_the_category_rule(self, fx: _Fx, intake_on, monkeypatch) -> None:
        monkeypatch.setenv("CCDB_ALLOWED_CATEGORY_IDS", "123")
        thread = Thread()
        cog, handled = make_cog(thread)
        cog.bot.get_channel.return_value.parent = MagicMock(category_id=456)
        fx.cog.ultraplan_intake = cog.ultraplan_intake
        resp = await fx.client.post("/api/ultraplan/intake", json={"source": "voice", "text": "x"})
        assert resp.status == 403
        assert thread.sent == [] and handled == []


class TestAiAway:
    """Works-when 6."""

    async def test_tick_plus_line_then_handled_in_order_when_back(self, intake_on) -> None:
        thread = Thread()
        store: dict[str, str] = {}
        cog, handled = make_cog(thread, away=True, store=store)
        await cog.ultraplan_intake.catch_up()  # start
        m1 = live(thread, 1)
        await cog.on_message(m1)
        assert ui.ticked(m1) and handled == []
        m1.reply.assert_awaited_once()
        assert m1.reply.await_args.args[0] == "got it, will sort when the AI is back"
        thread.messages.append(msg(2, ui.AWAY_LINE, author=BOT, bot=True, reply_to=1))
        thread.messages.append(msg(4, "Nothing is running.", author=BOT, bot=True))
        store.pop(ui.AI_AWAY_KEY)  # the AI is back
        assert await cog.ultraplan_intake.catch_up() == 1
        assert handled == [1]
        m1.reply.assert_awaited_once()  # the away line was said once

    async def test_api_toggle_runs_catch_up_when_back(self, fx: _Fx, intake_on) -> None:
        glue = MagicMock()
        fx.cog.ultraplan_intake = glue
        resp = await fx.client.post("/api/ultraplan/intake/ai", json={"available": False})
        assert resp.status == 200 and await fx.store.get(ui.AI_AWAY_KEY) == "away"
        glue.start_catch_up.assert_not_called()
        await fx.client.post("/api/ultraplan/intake/ai", json={"available": True})
        assert not (await fx.store.get(ui.AI_AWAY_KEY) or "")
        glue.start_catch_up.assert_called_once()


class TestDoor:
    """Works-when 5."""

    async def test_posts_exact_words_labelled_then_same_path(self, fx: _Fx, intake_on) -> None:
        thread = Thread()
        cog, handled = make_cog(thread)
        fx.cog.ultraplan_intake = cog.ultraplan_intake
        words = "On eBay,  the photos come out dark.\nCan we brighten them?"
        resp = await fx.client.post(
            "/api/ultraplan/intake", json={"source": "voice", "text": words, "request_id": "v1"}
        )
        assert resp.status == 202
        body = await resp.json()
        text, kw = thread.sent[0]
        assert text == f"From voice: {words}"
        assert kw["allowed_mentions"].everyone is False
        assert ui.door_words(thread.messages[0], BOT) == words  # unchanged
        for _ in range(100):
            if handled:
                break
            await asyncio.sleep(0.02)
        assert handled == [int(body["message_id"])]
        assert ui.ticked(thread.messages[0])
        again = await fx.client.post(
            "/api/ultraplan/intake", json={"source": "voice", "text": words, "request_id": "v1"}
        )
        assert again.status == 200 and len(thread.sent) == 1
        await cog.ultraplan_intake.stop()

    async def test_door_words_pass_the_word_check(self, fx: _Fx, intake_on, folders) -> None:
        cog, _ = make_cog()
        cog._settings_repo = fx.store
        door_message = msg(9, f"From chatgpt: {RANT}", author=BOT, bot=True)
        await cog._remember_ultraplan_words(door_message, door_message.content)
        sources = await load_sources(fx.store, ULTRA)
        assert sources == [RANT]  # their words, without the label
        assert missing_excerpts(EBAY_PIECE, sources) == []
        ok = await fx.route([{"folder": folders["ebay-bot"], "text": EBAY_PIECE}])
        assert ok.status == 202, await ok.text()

    async def test_same_request_at_once_posts_once(self, fx: _Fx, intake_on) -> None:
        thread = Thread()
        cog, _ = make_cog(thread)
        fx.cog.ultraplan_intake = cog.ultraplan_intake
        body = {"source": "voice", "text": "hello there.", "request_id": "same"}
        a, b = await asyncio.gather(
            fx.client.post("/api/ultraplan/intake", json=body),
            fx.client.post("/api/ultraplan/intake", json=body),
        )
        assert sorted([a.status, b.status]) == [200, 202] and len(thread.sent) == 1
        await cog.ultraplan_intake.stop()

    @pytest.mark.parametrize(
        "body",
        [
            {"source": "pigeon", "text": "x"},
            {"source": "voice", "text": "  "},
            {"source": "voice", "text": "x" * 2000},
            {"source": "voice", "text": "x", "request_id": 5},
        ],
    )
    async def test_bad_input(self, fx: _Fx, intake_on, body: dict) -> None:
        cog, _ = make_cog(Thread())
        fx.cog.ultraplan_intake = cog.ultraplan_intake
        assert (await fx.client.post("/api/ultraplan/intake", json=body)).status == 400


def test_door_message_from_someone_else_is_not_a_door_message() -> None:
    assert ui.door_words(msg(1, "From voice: hi", author=7, bot=True), BOT) is None
    assert ui.door_words(msg(2, "From voice: hi", author=BOT, bot=True), BOT) == "hi"


class TestV2CheckFindings:
    """Check 1 of 0c0a7f7f."""

    async def test_live_message_never_jumps_ones_waiting_for_the_ai(
        self, fx: _Fx, intake_on
    ) -> None:
        thread = Thread()
        cog, handled = make_cog(thread)
        cog._settings_repo = fx.store  # the real settings store the AI route writes
        fx.cog.ultraplan_intake = cog.ultraplan_intake
        await cog.ultraplan_intake.catch_up()  # a clean start
        await fx.client.post("/api/ultraplan/intake/ai", json={"available": False})
        await cog.on_message(live(thread, 1))
        await cog.on_message(live(thread, 2))
        back = MagicMock()
        back.json = AsyncMock(return_value={"available": True})
        await fx.api.ultraplan_intake.set_ai(back)  # the route's handler: schedules a catch-up
        await cog.on_message(live(thread, 3))  # before that catch-up gets to run
        for _ in range(100):
            if len(handled) == 3:
                break
            await asyncio.sleep(0.02)
        assert handled == [1, 2, 3]
        await cog.ultraplan_intake.stop()

    async def test_missed_gateway_message_after_a_clean_scan_goes_first(self, intake_on):
        thread = Thread()
        cog, handled = make_cog(thread)
        await cog.ultraplan_intake.catch_up()  # a clean start
        thread.messages.append(msg(1))  # Discord has it; the bot never got the event
        await cog.on_message(live(thread, 2))
        assert handled == [1, 2]

    async def test_away_before_first_scan_then_restart_still_hands_it_on(self, intake_on):
        thread = Thread()
        store: dict[str, str] = {}
        first, handled = make_cog(thread, away=True, store=store)  # first activation
        m = live(thread, 1)
        await first.on_message(m)  # before any history scan
        assert ui.ticked(m) and handled == []
        thread.messages.append(msg(2, ui.AWAY_LINE, author=BOT, bot=True, reply_to=1))
        store.pop(ui.AI_AWAY_KEY)  # the AI is back, after a restart
        restarted, handled2 = make_cog(thread, store=store)
        assert await restarted.ultraplan_intake.catch_up() == 1
        assert handled2 == [1]

    async def test_already_ticked_live_message_before_first_scan_is_not_handled(
        self, intake_on
    ) -> None:
        thread = Thread()
        cog, handled = make_cog(thread)  # fresh store: no handled list yet
        m = msg(1, ticked=True, channel=as_thread(thread))
        thread.messages.append(m)
        await cog.on_message(m)
        assert handled == []


class TestV2Check2Finding:
    """Check 2 of a925ec71: a status question first after a restart."""

    async def test_status_question_first_after_restart_keeps_the_list(
        self, intake_on, monkeypatch
    ) -> None:
        from claude_discord.cogs.ultraplan_intake_glue import HANDLED_KEY

        monkeypatch.setenv("CCDB_ULTRAPLAN_STATUS", "on")
        thread = Thread()
        thread.messages = [msg(1, ticked=True)]
        store = {HANDLED_KEY: "[1]"}
        cog, handled = make_cog(thread, store=store)
        question = live(thread, 2, "what's running?")
        question.channel.send = AsyncMock()
        await cog.on_message(question)
        await cog.ultraplan_intake.catch_up()
        assert handled == []  # 1 is not replayed, 2 was answered by fixed words
        assert json.loads(store[HANDLED_KEY]) == [1, 2]

    async def test_status_question_on_first_activation_is_not_replayed(
        self, intake_on, monkeypatch
    ) -> None:
        from claude_discord.cogs.ultraplan_intake_glue import HANDLED_KEY

        monkeypatch.setenv("CCDB_ULTRAPLAN_STATUS", "on")
        thread = Thread()
        store: dict[str, str] = {}
        cog, handled = make_cog(thread, store=store)  # no list yet
        question = live(thread, 2, "what's running?")
        question.channel.send = AsyncMock()
        await cog.on_message(question)
        await cog.ultraplan_intake.catch_up()
        assert handled == [] and 2 in json.loads(store[HANDLED_KEY])


class TestLoadBeforeActing:
    """Ultraplan's rethink: the handled list is loaded before any live message is acted on."""

    async def test_status_reply_before_first_scan_never_hides_an_unread_message(
        self, intake_on, monkeypatch
    ) -> None:
        monkeypatch.setenv("CCDB_ULTRAPLAN_STATUS", "on")
        thread = Thread()
        thread.messages = [msg(1)]  # unread, sent while the bot was off
        store: dict[str, str] = {}
        cog, handled = make_cog(thread, store=store)
        # Thread.send appends the status answer to the history, as Discord would.
        await cog.on_message(live(thread, 2, "what's running?"))
        assert any(m.author.id == BOT for m in thread.messages)  # the status reply landed
        await cog.ultraplan_intake.catch_up()
        assert handled == [1]  # handed on once
        restarted, handled2 = make_cog(thread, store=store)
        await restarted.ultraplan_intake.catch_up()
        assert handled2 == []  # not again after a restart


class TestB3cbFindings:
    """Check 1 of b3cb0fba."""

    async def test_first_load_interrupted_after_the_tick_still_hands_it_on(self, intake_on):
        thread = Thread()
        store: dict[str, str] = {}
        cog, handled = make_cog(thread, store=store)  # first activation: no list yet
        cog.ultraplan_intake.load_wait = 0.05
        chan = cog.bot.get_channel.return_value
        real = chan.history

        def slow_history(limit: int = 50):
            async def gen():
                await asyncio.sleep(1)  # the first load takes far longer than the tick may wait
                async for m in real(limit=limit):
                    yield m

            return gen()

        chan.history = slow_history
        m = live(thread, 1)
        task = asyncio.create_task(cog.on_message(m))
        for _ in range(100):
            if ui.ticked(m):
                break
            await asyncio.sleep(0.01)
        assert ui.ticked(m)
        task.cancel()  # the bot stops before the load completes
        with contextlib.suppress(asyncio.CancelledError):
            await task
        await cog.ultraplan_intake.stop()
        restarted, handled2 = make_cog(thread, store=store)
        assert await restarted.ultraplan_intake.catch_up() == 1
        assert handled2 == [1]

    @pytest.mark.parametrize(("category", "taken"), [(123, True), (456, False)])
    async def test_tick_in_a_second_with_a_category_boundary_and_slow_lookup(
        self, intake_on, monkeypatch, category, taken
    ) -> None:
        monkeypatch.setenv("CCDB_ALLOWED_CATEGORY_IDS", "123")
        thread = Thread()
        cog, handled = make_cog(thread)
        chan = cog.bot.get_channel.return_value
        chan.parent = MagicMock(category_id=category)
        partial = MagicMock(spec=discord.PartialMessageable)
        partial.id = ULTRA
        m = msg(77, channel=partial)
        thread.messages.append(m)
        ticked_at: list[float] = []
        real_tick = m.add_reaction.side_effect

        async def tick(emoji: str) -> None:
            ticked_at.append(time.monotonic())
            await real_tick(emoji)

        m.add_reaction = AsyncMock(side_effect=tick)

        async def remove_reaction(emoji: str, user: Any) -> None:
            m.reactions = [r for r in m.reactions if str(r.emoji) != emoji]

        m.remove_reaction = AsyncMock(side_effect=remove_reaction)
        cog.bot.get_channel = MagicMock(side_effect=lambda cid: None if cid == ULTRA else chan)

        async def slow(cid: int) -> Any:
            await asyncio.sleep(1.2)
            return chan

        cog.bot.fetch_channel = AsyncMock(side_effect=slow)
        started = time.monotonic()
        await cog.on_message(m)
        assert ticked_at and ticked_at[0] - started < 1.0
        assert (handled == [77]) is taken
        assert ui.ticked(m) is taken  # outside the boundary the tick comes off again


class TestB42bFinding:
    """Check 2 of b42b1fe3: two early ticks during one slow first load."""

    async def test_two_early_ticks_both_survive_a_stop(self, fx: _Fx, intake_on) -> None:
        thread = Thread()
        cog, _ = make_cog(thread)
        cog._settings_repo = fx.store  # the real SQLite settings store
        cog.ultraplan_intake.load_wait = 0.05
        chan = cog.bot.get_channel.return_value
        real = chan.history

        def slow_history(limit: int = 50):
            async def gen():
                await asyncio.sleep(1)
                async for m in real(limit=limit):
                    yield m

            return gen()

        chan.history = slow_history
        m1, m2 = live(thread, 1), live(thread, 2)
        tasks = [asyncio.create_task(cog.on_message(m)) for m in (m1, m2)]
        for _ in range(100):
            if ui.ticked(m1) and ui.ticked(m2):
                break
            await asyncio.sleep(0.01)
        assert ui.ticked(m1) and ui.ticked(m2)
        for task in tasks:  # the bot stops before the load completes
            task.cancel()
        for task in tasks:
            with contextlib.suppress(asyncio.CancelledError):
                await task
        await cog.ultraplan_intake.stop()
        restarted, handled = make_cog(thread)
        restarted._settings_repo = fx.store
        await restarted.ultraplan_intake.catch_up()
        assert handled == [1, 2]


class TestMergeWithSortersAndFixedRules:
    """Merge check: with the door on, the fixed rules and the sorters still get
    Ultraplan messages (live and caught up), and a door message reaches them as
    their words, without the label."""

    async def test_live_message_goes_to_its_sorter(self, intake_on, monkeypatch) -> None:
        from claude_discord import ultraplan_sorters

        took: list[tuple[int, str]] = []
        monkeypatch.setattr(ultraplan_sorters, "enabled", lambda: True)
        monkeypatch.setattr(
            ultraplan_sorters, "_taker", lambda m: took.append((m.id, m.content)) or True
        )
        thread = Thread()
        cog, handled = make_cog(thread)
        m = live(thread, 77, RANT)
        await cog.on_message(m)
        assert took == [(77, RANT)]
        assert handled == []  # the Ultraplan session gets no turn for it
        assert ui.ticked(m)
        await cog.ultraplan_intake.stop()

    async def test_door_message_reaches_sorter_as_his_words(self, intake_on, monkeypatch) -> None:
        from claude_discord import ultraplan_sorters

        took: list[tuple[int, str]] = []
        monkeypatch.setattr(ultraplan_sorters, "enabled", lambda: True)
        monkeypatch.setattr(
            ultraplan_sorters, "_taker", lambda m: took.append((m.id, m.content)) or True
        )
        thread = Thread()
        cog, handled = make_cog(thread)
        door = msg(5, f"From voice: {RANT}", author=BOT, bot=True, channel=as_thread(thread))
        await cog.ultraplan_intake.handle(door)
        assert took == [(5, RANT)] and handled == []

    async def test_fixed_rule_message_skips_sorter_and_chat(self, intake_on, monkeypatch) -> None:
        from claude_discord import ultraplan_sorters
        from claude_discord.cogs import claude_chat

        took: list[int] = []
        monkeypatch.setattr(ultraplan_sorters, "enabled", lambda: True)
        monkeypatch.setattr(ultraplan_sorters, "_taker", lambda m: took.append(m.id) or True)
        ruled: list[int] = []

        async def rules(message: Any) -> bool:
            ruled.append(message.id)
            return True

        monkeypatch.setattr(claude_chat, "ultraplan_fixed_rules_answered", rules)
        thread = Thread()
        cog, handled = make_cog(thread)
        await cog.on_message(live(thread, 78, "stop"))
        assert ruled == [78] and took == [] and handled == []
        await cog.ultraplan_intake.stop()


class TestFixedRulesWhileAiAway:
    """Whole-build check: with the AI marked away, the fixed rules still act right
    away; only free-form words wait for the AI."""

    async def test_stop_everything_and_card_answer_work_while_ai_is_away(
        self, fx: _Fx, intake_on, monkeypatch, tmp_path
    ) -> None:
        from claude_discord import ultraplan_rules
        from claude_discord.ultraplan_rules import FixedRules
        from claude_discord.ultraplan_workers import WorkerPool
        from tests.test_ultraplan_rules import FakeCards
        from tests.test_ultraplan_rules_live import FakeSessions
        from tests.test_ultraplan_workers import Posts

        names = ("acme-email", "blue-harbor", "gaming", "bot")
        folders = []
        for name in names:
            (tmp_path / "work" / name).mkdir(parents=True)
            folders.append(str(tmp_path / "work" / name))
        sessions = FakeSessions()
        pool = WorkerPool(sessions, root=str(tmp_path / "state"), post=Posts())
        sessions.on_idle = pool.on_idle

        class Work:
            def projects(self) -> list[str]:
                return folders

            async def stop(self, folder: str | None) -> list[str]:
                return await pool.stop(folder)

            async def go_on(self, folder: str | None) -> list[str]:
                return await pool.go_on(folder)

            async def deliver(self, folder: str, words: str, *, key: str) -> bool:
                return True

        monkeypatch.setenv(ultraplan_rules.ENV, "on")
        cards = FakeCards({"q372": [folders[0]]})
        ultraplan_rules.register(FixedRules(cards, Work()))
        try:
            for folder, name in zip(folders, names, strict=True):
                await pool.feed(folder, name, "work on it")
            assert len(sessions.running) == 4
            thread = Thread()
            cog, handled = make_cog(thread)
            cog._settings_repo = fx.store  # the store the API marks the AI away in
            resp = await fx.client.post("/api/ultraplan/intake/ai", json={"available": False})
            assert resp.status == 200
            assert await cog.ultraplan_intake.ai_away()

            stop = live(thread, 101, "stop everything")
            await cog.on_message(stop)
            assert ui.ticked(stop)
            assert not sessions.running and len(sessions.paused) == 4
            stop.reply.assert_not_awaited()  # no "will sort when the AI is back"
            assert cog.ultraplan_intake._is_handled(101)

            answer = live(thread, 102, "372 B")
            await cog.on_message(answer)
            assert cards.answered == [("q372", folders[0], ("B",))]
            answer.reply.assert_not_awaited()
            assert cog.ultraplan_intake._is_handled(102)
            assert handled == []  # no Ultraplan turn for either

            words = live(thread, 103, RANT)  # free-form words still wait for the AI
            await cog.on_message(words)
            assert ui.ticked(words) and handled == []
            assert words.reply.await_args.args[0] == ui.AWAY_LINE
            assert not cog.ultraplan_intake._is_handled(103)
            await cog.ultraplan_intake.stop()
        finally:
            ultraplan_rules.register(None)
