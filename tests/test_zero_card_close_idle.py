"""A zero-card chat is put away only after 2 quiet hours, by a sweep, never right after a turn.

Casey (7 Dec 2026, q1192 A): "A chat only gets put away after 2 hours with no word from you or
it". With ``CCDB_ZERO_CARD_IDLE_MINUTES`` set, the close after each turn is off and a sweep every
15 minutes closes only chats whose last activity is older than the setting.
"""

# ruff: noqa: F811 — fixtures shared from test_session_family are named as arguments.
from __future__ import annotations

import datetime as dt
import json
from unittest.mock import AsyncMock, MagicMock

import aiosqlite
import pytest

from claude_code_core.session_repo import SessionRepository
from claude_discord import zero_card_close
from claude_discord.cogs import _run_helper
from claude_discord.session_family import META_KEY
from claude_discord.zero_card_close import idle_minutes, run_sweep_once, start_sweep, sweep
from tests.test_session_family import db_path, store  # noqa: F401
from tests.test_zero_card_close import (  # noqa: F401
    CHAT_A,
    CHAT_B,
    OTHER,
    TestTurnHook,
    _chat,
    _closed,
    _tab,
    folders,
    lifecycle,
    repo,
)

HELPER_ID = 404


async def _used(repo: SessionRepository, tid: int, minutes_ago: int) -> None:
    """Set the chat's last word (their or its own) to ``minutes_ago`` minutes back."""
    async with aiosqlite.connect(repo.db_path) as db:
        await db.execute(
            "UPDATE sessions SET last_used_at = datetime('now', 'localtime', ?)"
            " WHERE thread_id = ?",
            (f"-{minutes_ago} minutes", tid),
        )
        await db.commit()


@pytest.fixture
def two_hours(monkeypatch: pytest.MonkeyPatch, folders, lifecycle) -> None:
    monkeypatch.setenv("CCDB_ZERO_CARD_CLOSE", "1")
    monkeypatch.setenv("CCDB_ZERO_CARD_IDLE_MINUTES", "120")
    monkeypatch.setenv("CCDB_DECK_HOME", str(folders.home))
    monkeypatch.setattr(zero_card_close, "_lifecycle", lifecycle)
    monkeypatch.setattr(_run_helper, "_wakeup_task_repo", None)


async def _sweep(store, repo, lifecycle, folders, **kwargs) -> list[int]:  # noqa: F811
    return await sweep(
        store, repo, lifecycle=lifecycle, home=folders.home, idle_minutes=120, **kwargs
    )


class TestSetting:
    def test_unset_is_none(self) -> None:
        assert idle_minutes() is None

    def test_set(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CCDB_ZERO_CARD_IDLE_MINUTES", "120")
        assert idle_minutes() == 120

    @pytest.mark.parametrize("value", ["", "0", "-5", "two hours"])
    def test_blank_zero_or_words_is_none(self, monkeypatch: pytest.MonkeyPatch, value) -> None:
        monkeypatch.setenv("CCDB_ZERO_CARD_IDLE_MINUTES", value)
        assert idle_minutes() is None


class TestTwoQuietHours:
    async def test_30_minutes_stays_open_121_minutes_closes(
        self, store, repo, lifecycle, folders, two_hours
    ) -> None:  # noqa: F811
        _tab(folders.home, folders.shop, ["answered"])
        await _chat(repo, CHAT_A, folders.shop)
        await _used(repo, CHAT_A, 30)
        assert await _sweep(store, repo, lifecycle, folders) == []
        assert not await _closed(repo, CHAT_A)
        await _used(repo, CHAT_A, 121)
        assert await _sweep(store, repo, lifecycle, folders) == [CHAT_A]
        assert await _closed(repo, CHAT_A)

    async def test_wrap_up_says_it_was_quiet_for_2_hours(
        self, store, repo, lifecycle, folders, two_hours
    ) -> None:  # noqa: F811
        _tab(folders.home, folders.shop, [])
        await _chat(repo, CHAT_A, folders.shop)
        await _used(repo, CHAT_A, 121)
        await _sweep(store, repo, lifecycle, folders)
        record = await repo.get(CHAT_A)
        assert record is not None
        assert record.wrap_up == (
            "Nothing is waiting on the Deck for made-up-shop and this chat was quiet for "
            "2 hours, so it put itself away. Talk here again any time and it reopens."
        )

    async def test_a_reply_just_now_counts_as_a_word(
        self, store, repo, lifecycle, folders, two_hours
    ) -> None:  # noqa: F811
        _tab(folders.home, folders.shop, [])
        await _chat(repo, CHAT_A, folders.shop)
        await _used(repo, CHAT_A, 300)
        await repo.save_last_reply(CHAT_A, "Here is the cheat sheet.")
        assert await _sweep(store, repo, lifecycle, folders) == []

    async def test_its_own_turn_ending_never_closes_it(
        self, store, repo, folders, two_hours
    ) -> None:  # noqa: F811
        _tab(folders.home, folders.shop, [])
        for tid in (CHAT_A, CHAT_B):
            await _chat(repo, tid, folders.shop)
        await _used(repo, CHAT_A, 30)
        await _used(repo, CHAT_B, 300)  # a quiet sister chat waits for the sweep too
        await _run_helper._zero_card_close(TestTurnHook()._config(repo, store, folders.shop))
        assert not await _closed(repo, CHAT_A) and not await _closed(repo, CHAT_B)

    async def test_every_project_is_swept(self, store, repo, lifecycle, folders, two_hours) -> None:  # noqa: F811
        _tab(folders.home, folders.shop, [])
        _tab(folders.home, folders.other, ["open"])
        await _chat(repo, CHAT_A, folders.shop)
        await _chat(repo, OTHER, folders.other)
        for tid in (CHAT_A, OTHER):
            await _used(repo, tid, 121)
        assert await _sweep(store, repo, lifecycle, folders) == [CHAT_A]
        assert not await _closed(repo, OTHER)


class TestNeverClosedBySweep:
    """Idle over 2 hours and still left open."""

    async def _quiet(self, repo, *tids_and_folders) -> None:  # noqa: F811
        for tid, folder in tids_and_folders:
            await _chat(repo, tid, folder)
            await _used(repo, tid, 300)

    async def test_open_cards(self, store, repo, lifecycle, folders, two_hours) -> None:  # noqa: F811
        _tab(folders.home, folders.shop, ["open"])
        await self._quiet(repo, (CHAT_A, folders.shop))
        assert await _sweep(store, repo, lifecycle, folders) == []

    async def test_running_turn(self, store, repo, lifecycle, folders, two_hours) -> None:  # noqa: F811
        _tab(folders.home, folders.shop, [])
        await self._quiet(repo, (CHAT_A, folders.shop), (CHAT_B, folders.shop))
        assert await _sweep(store, repo, lifecycle, folders, running={CHAT_B}) == [CHAT_A]

    async def test_scheduled_task(self, store, repo, lifecycle, folders, two_hours) -> None:  # noqa: F811
        _tab(folders.home, folders.shop, [])
        await self._quiet(repo, (CHAT_A, folders.shop), (CHAT_B, folders.shop))
        later = (dt.datetime.now().astimezone() + dt.timedelta(days=1)).timestamp()
        tasks = [{"enabled": True, "next_run_at": later, "thread_id": CHAT_B, "channel_id": None}]
        assert await _sweep(store, repo, lifecycle, folders, tasks=tasks) == [CHAT_A]

    async def test_ultraplan(
        self, store, repo, lifecycle, folders, two_hours, monkeypatch: pytest.MonkeyPatch
    ) -> None:  # noqa: F811
        monkeypatch.setenv("CCDB_ULTRAPLAN_THREAD_ID", str(CHAT_B))
        _tab(folders.home, folders.shop, [])
        await self._quiet(repo, (CHAT_A, folders.shop), (CHAT_B, folders.shop))
        assert await _sweep(store, repo, lifecycle, folders) == [CHAT_A]

    async def test_the_bots_own_folder(self, store, repo, lifecycle, folders, two_hours) -> None:  # noqa: F811
        _tab(folders.home, folders.bot, [])
        await self._quiet(repo, (CHAT_A, folders.bot), (CHAT_B, folders.bot))
        assert await _sweep(store, repo, lifecycle, folders) == []
        assert not await _closed(repo, CHAT_A) and not await _closed(repo, CHAT_B)

    async def test_helpers(self, store, repo, lifecycle, folders, two_hours) -> None:  # noqa: F811
        _tab(folders.home, folders.shop, [])
        await self._quiet(repo, (CHAT_A, folders.shop), (HELPER_ID, folders.shop))
        await store.set(
            META_KEY.format(thread_id=HELPER_ID),
            json.dumps({"parent_thread_id": str(CHAT_A), "role": "helper"}),
        )
        assert await _sweep(store, repo, lifecycle, folders) == [CHAT_A]


class TestUnset:
    async def test_without_the_setting_the_sweep_waits_for_nothing(
        self, store, repo, lifecycle, folders
    ) -> None:  # noqa: F811
        _tab(folders.home, folders.shop, [])
        await _chat(repo, CHAT_A, folders.shop)
        closed = await sweep(store, repo, lifecycle=lifecycle, home=folders.home, idle_minutes=None)
        assert closed == [CHAT_A]

    def test_no_sweep_is_started(self, monkeypatch: pytest.MonkeyPatch, folders) -> None:
        monkeypatch.setenv("CCDB_ZERO_CARD_CLOSE", "1")
        monkeypatch.setenv("CCDB_DECK_HOME", str(folders.home))
        assert start_sweep(MagicMock(), store=None, repo=None, running=set) is None


class TestTheTimer:
    async def test_one_tick_reads_running_chats_and_scheduled_tasks(
        self, store, repo, lifecycle, folders, two_hours
    ) -> None:  # noqa: F811
        _tab(folders.home, folders.shop, [])
        for tid in (CHAT_A, CHAT_B, OTHER):
            await _chat(repo, tid, folders.shop)
            await _used(repo, tid, 121)
        task_repo = MagicMock()
        task_repo.get_all = AsyncMock(
            return_value=[{"enabled": True, "thread_id": OTHER, "channel_id": None}]
        )
        closed = await run_sweep_once(
            store=store, repo=repo, running=lambda: {CHAT_B}, task_repo=task_repo
        )
        assert closed == [CHAT_A]

    async def test_a_failing_tick_never_raises(self, store, repo, folders, two_hours) -> None:  # noqa: F811
        broken = MagicMock()
        broken.open_rows = AsyncMock(side_effect=RuntimeError("boom"))
        assert await run_sweep_once(store=store, repo=broken, running=set) == []

    async def test_starts_every_15_minutes_when_switched_on(self, store, repo, two_hours) -> None:  # noqa: F811
        bot = MagicMock()
        bot.wait_until_ready = AsyncMock()
        loop = start_sweep(bot, store=store, repo=repo, running=set)
        try:
            assert loop is not None
            assert loop.minutes == 15
            assert loop.is_running()
        finally:
            if loop is not None:
                loop.cancel()

    def test_off_without_the_main_switch(self, monkeypatch: pytest.MonkeyPatch, folders) -> None:
        monkeypatch.setenv("CCDB_ZERO_CARD_IDLE_MINUTES", "120")
        monkeypatch.setenv("CCDB_DECK_HOME", str(folders.home))
        assert start_sweep(MagicMock(), store=None, repo=None, running=set) is None


class TestSetupWiring:
    async def test_setup_starts_the_sweep_with_running_chats_and_tasks(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from claude_discord.setup import setup_bridge
        from tests.test_setup import _make_bot, _make_runner

        seen: dict = {}

        def fake_start(bot, **kwargs):
            seen.update(kwargs, bot=bot)

        monkeypatch.setattr(zero_card_close, "start_sweep", fake_start)
        bot = _make_bot()
        result = await setup_bridge(
            bot,
            _make_runner(),
            session_db_path=str(tmp_path / "sessions.db"),
            enable_scheduler=True,
            task_db_path=str(tmp_path / "tasks.db"),
        )
        chat = next(
            c.args[0]
            for c in bot.add_cog.call_args_list
            if c.args[0].__class__.__name__ == "ClaudeChatCog"
        )
        assert seen["bot"] is bot
        assert seen["repo"] is result.session_repo
        assert seen["task_repo"] is result.task_repo
        assert seen["store"] is chat._settings_repo
        chat._active_runners[CHAT_B] = MagicMock()
        assert seen["running"]() == {CHAT_B}
