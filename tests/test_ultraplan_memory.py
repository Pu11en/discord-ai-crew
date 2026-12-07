"""Ultraplan never moves to a new chat when its memory fills (hole 2, card q325 A).

Ultraplan is one fixed thread (``CCDB_ULTRAPLAN_THREAD_ID``). Auto part 2 opened a
NEW thread, which was not Ultraplan: no hint, and the route refused it. Instead
Ultraplan saves its notes, starts a fresh session in the SAME thread and reads them.
"""

# ruff: noqa: F811 — fixtures shared from test_ultraplan are named as arguments.
from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import discord
import pytest

from claude_code_core.context_nudge import handoff_prompt, starter_prompt
from claude_discord.cogs.context_nudge import ContextNudger
from claude_discord.ultraplan import remember_source
from tests.test_auto_handoff import _auto_chat
from tests.test_context_nudge_cog import _answer, _thread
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


def _turns(chat: MagicMock, *, write: bool | str = True) -> list[str]:
    """Record each turn run in the thread; the first one writes the notes file."""
    prompts: list[str] = []

    async def run(seed, thread, prompt, *, then=None):  # noqa: ANN001
        prompts.append(prompt)
        await _write(prompt)
        if then is not None:
            await then()

    async def _write(prompt: str) -> None:
        if write is not False and "Write a handoff file at " in prompt:
            path = Path(prompt.split("Write a handoff file at ")[1].split(" (create")[0])
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("## Goal\n" if write is True else str(write))

    chat.run_resumed_turn = AsyncMock(side_effect=run)
    chat.clear_thread = AsyncMock(return_value=True)  # kills runners: must not be used
    chat.repo.save = AsyncMock()

    async def fresh(seed, thread, prompt):  # noqa: ANN001
        prompts.append(prompt)

    chat.run_fresh_turn = AsyncMock(side_effect=fresh)
    chat._active_runners = {}
    return prompts


def _assert_reset(chat: MagicMock, times: int) -> None:
    """A fresh turn (reset inside the thread's queue) ran ``times`` times; never a kill."""
    chat.clear_thread.assert_not_awaited()
    chat.repo.save.assert_not_awaited()  # never reset outside the thread's lock
    assert chat.run_fresh_turn.await_count == times


@pytest.fixture
def ultra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CCDB_ULTRAPLAN_THREAD_ID", "42")  # _thread() is 42


class TestSameChat:
    @pytest.fixture(autouse=True)
    def _auto(self, monkeypatch: pytest.MonkeyPatch, ultra: None) -> None:
        monkeypatch.setenv("CCDB_AUTO_HANDOFF_PERCENT", "60")

    async def test_past_the_line_it_starts_fresh_in_the_same_thread(self, tmp_path) -> None:
        chat = _auto_chat(tmp_path)
        prompts = _turns(chat)
        thread = _thread("Ultraplan")
        with _answer("no") as surface_cls:
            await ContextNudger(chat)._check(thread)
        surface_cls.assert_not_called()
        chat.spawn_session.assert_not_called()
        chat.close_session.assert_not_called()
        assert len(prompts) == 2
        assert "same chat" in prompts[0] and "Next steps" in prompts[0]
        notes = tmp_path / "handoffs"
        assert any(notes.iterdir())
        _assert_reset(chat, 1)
        assert str(next(notes.iterdir())) in prompts[1] and "same chat" in prompts[1]
        posted = " ".join(str(c.args[0]) for c in thread.send.await_args_list)
        assert "Continued in" not in posted

    async def test_it_happens_again_each_time_it_fills(self, tmp_path) -> None:
        chat = _auto_chat(tmp_path)
        _turns(chat)
        nudger = ContextNudger(chat)
        await nudger._check(_thread("Ultraplan"))
        await nudger._check(_thread("Ultraplan"))
        _assert_reset(chat, 2)
        chat.spawn_session.assert_not_called()

    async def test_no_notes_means_no_fresh_start(self, tmp_path) -> None:
        chat = _auto_chat(tmp_path)
        prompts = _turns(chat, write=False)
        await ContextNudger(chat)._check(_thread("Ultraplan"))
        _assert_reset(chat, 0)
        chat.spawn_session.assert_not_called()
        assert len(prompts) == 1

    async def test_a_reply_running_meanwhile_does_not_block_the_fresh_start(self, tmp_path) -> None:
        """The fresh turn queues behind it (queue semantics) instead of skipping."""
        chat = _auto_chat(tmp_path)
        _turns(chat)
        chat._active_runners = {42: MagicMock()}
        await ContextNudger(chat)._check(_thread("Ultraplan"))
        _assert_reset(chat, 1)

    async def test_a_second_reset_that_writes_nothing_keeps_the_session(self, tmp_path) -> None:
        """Old notes on disk must not count as this reset's notes."""
        chat = _auto_chat(tmp_path)
        _turns(chat)
        nudger = ContextNudger(chat)
        await nudger._check(_thread("Ultraplan"))
        _turns(chat, write=False)
        await nudger._check(_thread("Ultraplan"))
        _assert_reset(chat, 0)  # _turns reset the mock; the second try did not reset

    async def test_a_stale_file_at_the_same_path_does_not_count(self, tmp_path) -> None:
        chat = _auto_chat(tmp_path)
        _turns(chat, write=False)
        with patch("claude_discord.cogs.context_nudge.handoff_path") as path_for:
            stale = tmp_path / "handoffs" / "same.md"
            stale.parent.mkdir()
            stale.write_text("## Goal\nyesterday\n")
            path_for.return_value = stale
            await ContextNudger(chat)._check(_thread("Ultraplan"))
        _assert_reset(chat, 0)

    async def test_empty_notes_do_not_count(self, tmp_path) -> None:
        chat = _auto_chat(tmp_path)
        _turns(chat, write="  \n")
        await ContextNudger(chat)._check(_thread("Ultraplan"))
        _assert_reset(chat, 0)

    async def test_each_reset_gets_its_own_notes_file(self, tmp_path) -> None:
        chat = _auto_chat(tmp_path)
        prompts = _turns(chat)
        nudger = ContextNudger(chat)
        await nudger._check(_thread("Ultraplan"))
        await nudger._check(_thread("Ultraplan"))
        notes = [p for p in prompts if "Write a handoff file at " in p]
        assert len(notes) == 2 and notes[0] != notes[1]

    async def test_other_threads_still_get_part_2(self, tmp_path) -> None:
        chat = _auto_chat(tmp_path)
        _turns(chat)
        thread = _thread("[plan] eBay bot")
        thread.id = 99
        await ContextNudger(chat)._check(thread)
        chat.spawn_session.assert_awaited_once()
        _assert_reset(chat, 0)


async def test_the_start_fresh_button_also_stays_in_the_same_chat(tmp_path, ultra) -> None:
    chat = _auto_chat(tmp_path)
    _turns(chat)
    with _answer("yes"):
        await ContextNudger(chat)._check(_thread("Ultraplan"))
    chat.spawn_session.assert_not_called()
    _assert_reset(chat, 1)


def test_prompts_say_same_chat() -> None:
    assert "same chat" in handoff_prompt(Path("/p/h.md"), same_chat=True)
    text = starter_prompt(Path("/p/h.md"), "", same_chat=True)
    assert "/p/h.md" in text and "same chat" in text


def _real_cog(  # noqa: ANN202
    monkeypatch: pytest.MonkeyPatch,
    repo,  # noqa: ANN001
    store,  # noqa: ANN001
    workdir: str,
    *,
    nudge: bool = False,
):
    """A real ClaudeChatCog and queue; the CLI is faked: it reports a session id the
    way the SYSTEM event does (the one it resumed, or a new one when fresh)."""
    import claude_discord.cogs.claude_chat as chat_mod
    from claude_discord.cogs.claude_chat import ClaudeChatCog

    bot = MagicMock()
    bot.user.id = 7
    runner = MagicMock()
    runner.working_dir = workdir
    cog = ClaudeChatCog(bot=bot, repo=repo, runner=runner, settings_repo=store)
    cog._get_dashboard = lambda: None  # type: ignore[method-assign]
    cog._get_current_model = AsyncMock(return_value=None)  # type: ignore[method-assign]
    cog._get_allowed_tools = AsyncMock(return_value=None)  # type: ignore[method-assign]
    cog._get_current_effort = AsyncMock(return_value=None)  # type: ignore[method-assign]
    cog._build_prompt_and_images = AsyncMock(  # type: ignore[method-assign]
        side_effect=lambda msg: (msg.content, [])
    )
    cog._build_runner_for_thread = AsyncMock(  # type: ignore[method-assign]
        side_effect=lambda **kwargs: MagicMock()
    )
    cog.spawn_session = AsyncMock()  # type: ignore[method-assign]
    cog.close_session = AsyncMock()  # type: ignore[method-assign]
    if not nudge:  # no stray after-turn checks outliving the test's database
        cog.context_nudger.skip_thread_ids.add(ULTRA)

    started: dict[str, asyncio.Event] = {}

    class Status:
        def __init__(self, message: object, **kwargs: object) -> None:
            self.name = f"queued:{getattr(message, 'content', '')}"

        async def set_queued(self) -> None:
            started.setdefault(self.name, asyncio.Event()).set()

    monkeypatch.setattr(chat_mod, "StatusManager", Status)
    seen: list[tuple[str, str | None]] = []
    hold: dict[str, asyncio.Event] = {}

    async def run(config) -> None:  # noqa: ANN001
        name = config.prompt.split("\n")[0][:40]
        seen.append((name, config.session_id))
        sid = config.session_id or f"fresh-{len(seen)}"
        await config.repo.save(config.thread.id, sid, working_dir=workdir)  # SYSTEM event
        started.setdefault(name, asyncio.Event()).set()
        if name in hold:
            await hold[name].wait()
        if "Write a handoff file at " in config.prompt:
            path = Path(config.prompt.split("Write a handoff file at ")[1].split(" (create")[0])
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("## Goal\nroute rants\n")

    monkeypatch.setattr(chat_mod, "run_claude_with_config", run)
    return cog, seen, started, hold


def _message(thread: MagicMock, text: str) -> MagicMock:
    import discord

    msg = MagicMock(spec=discord.Message)
    msg.channel = thread
    msg.content = text
    msg.attachments = []
    msg.author = MagicMock(id=12, bot=False)
    return msg


def _ultra_thread() -> MagicMock:
    thread = _thread("Ultraplan")
    thread.id = ULTRA
    thread.owner_id = 7
    thread.parent_id = 1
    posted = MagicMock()
    posted.edit = AsyncMock()
    thread.send = AsyncMock(return_value=posted)
    return thread


class TestResetInsideTheQueue:
    """Check H with a reply arriving during the reset: the fresh session really is
    fresh, and their reply is kept (it runs, in whichever session is current)."""

    async def test_a_reply_that_arrives_first_finishes_then_the_fresh_start(
        self, fx: _Fx, folders: dict[str, str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cog, seen, started, hold = _real_cog(monkeypatch, fx.repo, fx.store, folders["discord-bot"])
        thread = _ultra_thread()
        hold["their reply"] = asyncio.Event()
        reply = asyncio.create_task(cog._handle_thread_reply(_message(thread, "their reply")))
        await asyncio.wait_for(started.setdefault("their reply", asyncio.Event()).wait(), 1)
        fresh = asyncio.create_task(cog.run_fresh_turn(_message(thread, "x"), thread, "starter"))
        await asyncio.sleep(0.05)
        assert seen == [("their reply", "s-ultra")]  # the fresh start waits its turn
        hold["their reply"].set()
        await asyncio.wait_for(asyncio.gather(reply, fresh), 2)
        assert seen == [("their reply", "s-ultra"), ("starter", None)]
        record = await fx.repo.get(ULTRA)
        assert record is not None and record.session_id == "fresh-2"
        assert record.context_used == 0

    async def test_a_reply_that_arrives_during_the_fresh_start_joins_the_fresh_session(
        self, fx: _Fx, folders: dict[str, str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cog, seen, started, hold = _real_cog(monkeypatch, fx.repo, fx.store, folders["discord-bot"])
        thread = _ultra_thread()
        hold["starter"] = asyncio.Event()
        fresh = asyncio.create_task(cog.run_fresh_turn(_message(thread, "x"), thread, "starter"))
        await asyncio.wait_for(started.setdefault("starter", asyncio.Event()).wait(), 1)
        reply = asyncio.create_task(cog._handle_thread_reply(_message(thread, "their reply")))
        await asyncio.sleep(0.05)
        hold["starter"].set()
        await asyncio.wait_for(asyncio.gather(reply, fresh), 2)
        assert seen == [("starter", None), ("their reply", "fresh-1")]
        record = await fx.repo.get(ULTRA)
        assert record is not None and record.session_id == "fresh-1"

    async def test_a_reply_racing_the_reset_never_brings_the_old_session_back(
        self, fx: _Fx, folders: dict[str, str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Both start in the same instant: whichever wins the lock, the starter is fresh
        and the old session id is never the thread's session afterwards."""
        cog, seen, _started, _hold = _real_cog(
            monkeypatch, fx.repo, fx.store, folders["discord-bot"]
        )
        thread = _ultra_thread()
        await asyncio.wait_for(
            asyncio.gather(
                cog.run_fresh_turn(_message(thread, "x"), thread, "starter"),
                cog._handle_thread_reply(_message(thread, "their reply")),
            ),
            2,
        )
        assert ("starter", None) in seen and len(seen) == 2
        record = await fx.repo.get(ULTRA)
        assert record is not None and record.session_id != "s-ultra"


async def test_works_when_check_h_routing_still_works_after_the_fresh_start(
    fx: _Fx, folders: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """At the auto part-2 line Ultraplan opens no thread; a fresh session starts in the
    same thread with its notes, and the route still takes its pieces."""
    monkeypatch.setenv("CCDB_AUTO_HANDOFF_PERCENT", "60")
    await fx.repo.update_context_stats(ULTRA, context_window=200_000, context_used=130_000)
    cog, seen, _started, _hold = _real_cog(monkeypatch, fx.repo, fx.store, folders["discord-bot"])
    old = _ultra_thread()
    await cog.context_nudger._check(old)
    await asyncio.sleep(0)

    cog.spawn_session.assert_not_awaited()
    cog.close_session.assert_not_awaited()
    assert seen[0][0].startswith("This chat's memory") and seen[0][1] == "s-ultra"
    assert seen[1][1] is None  # then a fresh session, same thread
    assert seen[1][0].startswith("Your memory filled up")
    record = await fx.repo.get(ULTRA)
    assert record is not None and record.working_dir == folders["discord-bot"]
    assert record.session_id == "fresh-2" and record.context_used == 0

    await remember_source(fx.store, ULTRA, RANT)
    resp = await fx.route([{"project": "eBay", "folder": folders["ebay-bot"], "text": EBAY_PIECE}])
    assert resp.status == 202, await resp.text()


async def test_a_reply_during_note_saving_does_not_freeze_ultraplan(
    fx: _Fx, folders: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real path end to end: their turn fills the memory, the nudger saves notes, he
    replies DURING the save. Nothing freezes: the fresh start runs in the same thread,
    then their reply runs on the new session."""
    import claude_discord.cogs.claude_chat as chat_mod

    monkeypatch.setenv("CCDB_AUTO_HANDOFF_PERCENT", "60")
    cog, seen, started, hold = _real_cog(
        monkeypatch, fx.repo, fx.store, folders["discord-bot"], nudge=True
    )
    fake = chat_mod.run_claude_with_config

    async def run(config) -> None:  # noqa: ANN001
        await fake(config)
        if config.prompt == "fill it up":  # this turn pushes the memory past 60%
            await fx.repo.update_context_stats(ULTRA, context_window=200_000, context_used=130_000)

    monkeypatch.setattr(chat_mod, "run_claude_with_config", run)
    notes = "This chat's memory is getting full, so t"
    hold[notes] = asyncio.Event()
    thread = _ultra_thread()

    await asyncio.wait_for(cog._handle_thread_reply(_message(thread, "fill it up")), 2)
    await asyncio.wait_for(started.setdefault(notes, asyncio.Event()).wait(), 2)
    reply = asyncio.create_task(cog._handle_thread_reply(_message(thread, "their reply")))
    # Their reply is queued (waiting on the slot) while the notes are being saved.
    await asyncio.wait_for(started.setdefault("queued:their reply", asyncio.Event()).wait(), 30)
    for _ in range(20):
        await asyncio.sleep(0)
    hold[notes].set()
    # Generous bounds: they only catch a real freeze, not a slow, loaded machine.
    await asyncio.wait_for(reply, 30)
    await asyncio.wait_for(asyncio.gather(*list(cog.context_nudger._tasks)), 30)

    names = [name for name, _ in seen]
    assert names[0] == "fill it up" and names[1] == notes
    assert names[2].startswith("Your memory filled up") and seen[2][1] is None
    assert seen[3] == ("their reply", "fresh-3")  # on the new session, after the fresh start
    cog.spawn_session.assert_not_awaited()
    record = await fx.repo.get(ULTRA)
    assert record is not None and record.session_id == "fresh-3"


async def test_an_interrupted_fresh_start_hands_the_notes_to_the_next_turn(
    fx: _Fx, folders: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The bot stops right after the reset, before the fresh session starts. After a
    restart their next message still starts the new session from the saved notes; once
    that session exists, later messages are plain again."""
    cog, _seen, _started, _hold = _real_cog(monkeypatch, fx.repo, fx.store, folders["discord-bot"])
    thread = _ultra_thread()
    starter = starter_prompt(Path("/notes/ultraplan-1.md"), "", same_chat=True)
    cog._build_runner_for_thread = AsyncMock(  # type: ignore[method-assign]
        side_effect=RuntimeError("shutdown")
    )
    with pytest.raises(RuntimeError):
        await cog.run_fresh_turn(_message(thread, "x"), thread, starter)
    record = await fx.repo.get(ULTRA)
    assert record is not None and not record.session_id  # the reset happened

    cog2, seen, _s, _h = _real_cog(monkeypatch, fx.repo, fx.store, folders["discord-bot"])
    await asyncio.wait_for(cog2._handle_thread_reply(_message(thread, "their reply")), 2)
    prompt_of = {}

    import claude_discord.cogs.claude_chat as chat_mod

    fake = chat_mod.run_claude_with_config

    async def keep(config) -> None:  # noqa: ANN001
        prompt_of[config.prompt.splitlines()[-1]] = config.prompt
        await fake(config)

    monkeypatch.setattr(chat_mod, "run_claude_with_config", keep)
    first_name, first_session = seen[0]
    assert not first_session
    assert first_name.startswith("Your memory filled up")  # the starter leads
    await asyncio.wait_for(cog2._handle_thread_reply(_message(thread, "next one")), 2)
    assert seen[1] == ("next one", "fresh-1")
    assert prompt_of["next one"] == "next one"  # handed over once, then gone


async def test_the_starter_and_his_words_both_reach_the_new_session(
    fx: _Fx, folders: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    import claude_discord.cogs.claude_chat as chat_mod

    cog, _seen, _started, _hold = _real_cog(monkeypatch, fx.repo, fx.store, folders["discord-bot"])
    thread = _ultra_thread()
    starter = starter_prompt(Path("/notes/ultraplan-1.md"), "", same_chat=True)
    cog._build_runner_for_thread = AsyncMock(  # type: ignore[method-assign]
        side_effect=RuntimeError("shutdown")
    )
    with pytest.raises(RuntimeError):
        await cog.run_fresh_turn(_message(thread, "x"), thread, starter)
    cog2, _seen2, _s, _h = _real_cog(monkeypatch, fx.repo, fx.store, folders["discord-bot"])
    prompts: list[str] = []
    fake = chat_mod.run_claude_with_config

    async def keep(config) -> None:  # noqa: ANN001
        prompts.append(config.prompt)
        await fake(config)

    monkeypatch.setattr(chat_mod, "run_claude_with_config", keep)
    await asyncio.wait_for(cog2._handle_thread_reply(_message(thread, "their reply")), 2)
    assert "/notes/ultraplan-1.md" in prompts[0] and prompts[0].rstrip().endswith("their reply")


class _FlakyStore:
    """The real settings store, with the pending-starter key failing on demand."""

    def __init__(self, store, *, get_fails: int = 0, set_fails: bool = False) -> None:  # noqa: ANN001
        self._store = store
        self.get_fails = get_fails
        self.set_fails = set_fails

    def __getattr__(self, name: str):  # noqa: ANN204
        return getattr(self._store, name)

    async def get(self, key: str, *, default: str | None = None) -> str | None:
        if key.startswith("fresh_start_pending:") and self.get_fails:
            self.get_fails -= 1
            raise sqlite3.OperationalError("database is locked")
        return await self._store.get(key, default=default)

    async def set(self, key: str, value: str) -> None:
        if key.startswith("fresh_start_pending:") and self.set_fails:
            raise sqlite3.OperationalError("database is locked")
        await self._store.set(key, value)


async def _interrupted_fresh_start(cog, thread) -> str:  # noqa: ANN001
    starter = starter_prompt(Path("/notes/ultraplan-1.md"), "", same_chat=True)
    cog._build_runner_for_thread = AsyncMock(side_effect=RuntimeError("shutdown"))
    with pytest.raises(RuntimeError):
        await cog.run_fresh_turn(_message(thread, "x"), thread, starter)
    return starter


class TestRecoverySurvivesDatabaseErrors:
    async def test_a_failed_read_keeps_the_notes_pending(
        self, fx: _Fx, folders: dict[str, str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The key can't be read: no turn may start without it, and nothing is deleted."""
        cog, _seen, _s, _h = _real_cog(monkeypatch, fx.repo, fx.store, folders["discord-bot"])
        thread = _ultra_thread()
        await _interrupted_fresh_start(cog, thread)

        flaky = _FlakyStore(fx.store, get_fails=100)
        cog2, seen, _s2, _h2 = _real_cog(monkeypatch, fx.repo, flaky, folders["discord-bot"])
        await asyncio.wait_for(cog2._handle_thread_reply(_message(thread, "their reply")), 30)
        assert seen == []  # did not start a session without the notes
        assert await fx.store.get("fresh_start_pending:9000")  # still pending
        posted = " ".join(str(c.args[0]) for c in thread.send.await_args_list if c.args)
        assert "notes" in posted.lower()

        flaky.get_fails = 0  # the database is back
        await asyncio.wait_for(cog2._handle_thread_reply(_message(thread, "again")), 30)
        assert seen[0][0].startswith("Your memory filled up") and not seen[0][1]

    async def test_one_locked_read_is_retried(
        self, fx: _Fx, folders: dict[str, str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cog, _seen, _s, _h = _real_cog(monkeypatch, fx.repo, fx.store, folders["discord-bot"])
        thread = _ultra_thread()
        await _interrupted_fresh_start(cog, thread)
        flaky = _FlakyStore(fx.store, get_fails=1)
        cog2, seen, _s2, _h2 = _real_cog(monkeypatch, fx.repo, flaky, folders["discord-bot"])
        await asyncio.wait_for(cog2._handle_thread_reply(_message(thread, "their reply")), 30)
        assert seen[0][0].startswith("Your memory filled up") and not seen[0][1]
        await asyncio.wait_for(cog2._handle_thread_reply(_message(thread, "next one")), 30)
        assert seen[1] == ("next one", "fresh-1")

    async def test_a_failed_save_keeps_the_old_session(
        self, fx: _Fx, folders: dict[str, str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """No saved starter, no reset: the old session stays until it can be saved."""
        flaky = _FlakyStore(fx.store, set_fails=True)
        cog, seen, _s, _h = _real_cog(monkeypatch, fx.repo, flaky, folders["discord-bot"])
        thread = _ultra_thread()
        starter = starter_prompt(Path("/notes/ultraplan-1.md"), "", same_chat=True)
        with pytest.raises(sqlite3.OperationalError):
            await cog.run_fresh_turn(_message(thread, "x"), thread, starter)
        record = await fx.repo.get(ULTRA)
        assert record is not None and record.session_id == "s-ultra"
        assert seen == []


async def test_the_ultraplan_channel_also_starts_fresh_in_place(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Merge of ultraplan-channel: Ultraplan now lives in a channel, not a thread."""
    monkeypatch.setenv("CCDB_ULTRAPLAN_CHANNEL_ID", "42")
    monkeypatch.setenv("CCDB_AUTO_HANDOFF_PERCENT", "60")
    chat = _auto_chat(tmp_path)
    _turns(chat)
    channel = MagicMock(spec=discord.TextChannel)
    channel.id = 42
    channel.name = "ultraplan"
    channel.send = AsyncMock(return_value=MagicMock())
    nudger = ContextNudger(chat)
    nudger.after_turn(channel)
    await asyncio.gather(*nudger._tasks)
    chat.spawn_session.assert_not_called()
    _assert_reset(chat, 1)


async def test_other_channels_are_still_never_nudged(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CCDB_ULTRAPLAN_CHANNEL_ID", "42")
    monkeypatch.setenv("CCDB_AUTO_HANDOFF_PERCENT", "60")
    chat = _auto_chat(tmp_path)
    _turns(chat)
    channel = MagicMock(spec=discord.TextChannel)
    channel.id = 77
    nudger = ContextNudger(chat)
    nudger.after_turn(channel)
    assert not nudger._tasks
    _assert_reset(chat, 0)
