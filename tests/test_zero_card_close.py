"""A project whose Deck tab reaches zero open cards puts its idle chats away."""

# ruff: noqa: F811 — fixtures shared from test_session_family are named as arguments.
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from claude_code_core.session_repo import SessionRepository
from claude_discord import zero_card_close
from claude_discord.cogs import _run_helper
from claude_discord.concurrency import SessionRegistry
from claude_discord.deck_status import deck_key, project_root
from claude_discord.session_family import META_KEY, StoredWrapUpWriter
from claude_discord.session_lifecycle import SessionLifecycleService
from claude_discord.zero_card_close import close_if_empty, enabled, scheduled_today
from tests.test_session_family import db_path, store  # noqa: F401

CHAT_A, CHAT_B, OTHER, HELPER_ID = 101, 202, 303, 404


@pytest.fixture
def repo(db_path: str) -> SessionRepository:  # noqa: F811
    return SessionRepository(db_path)


@pytest.fixture
def folders(tmp_path: Path) -> SimpleNamespace:
    shop = tmp_path / "made-up-shop"
    other = tmp_path / "made-up-garden"
    bot = tmp_path / "discord-ai-crew"
    for f in (shop, other, bot):
        f.mkdir()
    return SimpleNamespace(home=tmp_path / "deck", shop=str(shop), other=str(other), bot=str(bot))


def _tab(home: Path, folder: str, statuses: list[str], *, info: bool = False) -> None:
    """A Deck tab for ``folder`` holding cards with these statuses."""
    session = home / "sessions" / deck_key(project_root(folder)) / "s1"
    session.mkdir(parents=True, exist_ok=True)
    opts = [{"text": "Got it"}] if info else [{"text": "A"}, {"text": "B"}]
    cards = [{"status": s, "options": opts} for s in statuses]
    (session / "state.json").write_text(json.dumps({"questions": cards}))


async def _chat(repo: SessionRepository, tid: int, folder: str) -> None:
    await repo.save(thread_id=tid, session_id=f"s-{tid}", working_dir=folder)


@pytest.fixture
def lifecycle(repo: SessionRepository, store) -> SessionLifecycleService:  # noqa: F811
    return SessionLifecycleService(repo, wrap_up_writer=StoredWrapUpWriter(store))


async def _closed(repo: SessionRepository, tid: int) -> bool:
    record = await repo.get(tid)
    assert record is not None
    return record.is_closed


class TestSwitch:
    def test_off_by_default(self) -> None:
        assert enabled() is False

    def test_on_when_set(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CCDB_ZERO_CARD_CLOSE", "1")
        assert enabled() is True


class TestZeroCards:
    async def test_two_idle_chats_close_with_a_wrap_up(
        self, store, repo, lifecycle, folders
    ) -> None:  # noqa: F811
        _tab(folders.home, folders.shop, ["answered", "answered"])
        await _chat(repo, CHAT_A, folders.shop)
        await _chat(repo, CHAT_B, folders.shop)
        await _chat(repo, OTHER, folders.other)
        closed = await close_if_empty(
            store, repo, folders.shop, lifecycle=lifecycle, home=folders.home
        )
        assert sorted(closed) == [CHAT_A, CHAT_B]
        for tid in (CHAT_A, CHAT_B):
            record = await repo.get(tid)
            assert record is not None and record.is_closed
            assert "Nothing is waiting on the Deck for made-up-shop" in (record.wrap_up or "")
        assert not await _closed(repo, OTHER)  # another project is left alone

    async def test_one_open_card_closes_nothing(self, store, repo, lifecycle, folders) -> None:  # noqa: F811
        _tab(folders.home, folders.shop, ["answered", "open"])
        await _chat(repo, CHAT_A, folders.shop)
        await _chat(repo, CHAT_B, folders.shop)
        closed = await close_if_empty(
            store, repo, folders.shop, lifecycle=lifecycle, home=folders.home
        )
        assert closed == []
        assert not await _closed(repo, CHAT_A) and not await _closed(repo, CHAT_B)

    async def test_got_it_cards_do_not_count(self, store, repo, lifecycle, folders) -> None:  # noqa: F811
        _tab(folders.home, folders.shop, ["open"], info=True)
        await _chat(repo, CHAT_A, folders.shop)
        closed = await close_if_empty(
            store, repo, folders.shop, lifecycle=lifecycle, home=folders.home
        )
        assert closed == [CHAT_A]

    async def test_no_deck_tab_closes_nothing(self, store, repo, lifecycle, folders) -> None:  # noqa: F811
        (folders.home / "sessions").mkdir(parents=True)
        await _chat(repo, CHAT_A, folders.shop)
        closed = await close_if_empty(
            store, repo, folders.shop, lifecycle=lifecycle, home=folders.home
        )
        assert closed == []

    async def test_reopens_as_usual(self, store, repo, lifecycle, folders) -> None:  # noqa: F811
        _tab(folders.home, folders.shop, [])
        await _chat(repo, CHAT_A, folders.shop)
        await close_if_empty(store, repo, folders.shop, lifecycle=lifecycle, home=folders.home)
        outcome = await lifecycle.reopen(CHAT_A)
        assert outcome.is_reopened


class TestStaysOpen:
    async def test_mid_turn_chat_stays_open(self, store, repo, lifecycle, folders) -> None:  # noqa: F811
        _tab(folders.home, folders.shop, [])
        await _chat(repo, CHAT_A, folders.shop)
        await _chat(repo, CHAT_B, folders.shop)
        closed = await close_if_empty(
            store, repo, folders.shop, lifecycle=lifecycle, home=folders.home, running={CHAT_B}
        )
        assert closed == [CHAT_A]
        assert not await _closed(repo, CHAT_B)

    async def test_scheduled_today_stays_open(self, store, repo, lifecycle, folders) -> None:  # noqa: F811
        _tab(folders.home, folders.shop, [])
        await _chat(repo, CHAT_A, folders.shop)
        await _chat(repo, CHAT_B, folders.shop)
        soon = dt.datetime.now().astimezone().replace(hour=23, minute=0).timestamp()
        tasks = [{"enabled": True, "next_run_at": soon, "thread_id": CHAT_B, "channel_id": 9}]
        closed = await close_if_empty(
            store, repo, folders.shop, lifecycle=lifecycle, home=folders.home, tasks=tasks
        )
        assert closed == [CHAT_A]
        assert not await _closed(repo, CHAT_B)

    def test_any_enabled_schedule_counts_off_does_not(self) -> None:
        # Combined-build finding (7 Dec): a daily report due tomorrow must keep its chat open,
        # or the scheduler skips the closed chat and the report never posts.
        now = dt.datetime(2026, 12, 7, 9, 0).astimezone()
        tomorrow = (now + dt.timedelta(days=1)).timestamp()
        tasks = [
            {"enabled": True, "next_run_at": tomorrow, "thread_id": 1, "channel_id": 2},
            {"enabled": False, "next_run_at": now.timestamp(), "thread_id": 3, "channel_id": 4},
            {"enabled": True, "next_run_at": now.timestamp(), "thread_id": None, "channel_id": 5},
        ]
        assert scheduled_today(tasks, now=now) == {1, 2, 5}

    async def test_daily_report_due_tomorrow_keeps_chat_open(
        self, store, repo, lifecycle, folders
    ) -> None:  # noqa: F811
        _tab(folders.home, folders.shop, [])
        await _chat(repo, CHAT_A, folders.shop)
        await _chat(repo, CHAT_B, folders.shop)
        tomorrow = (dt.datetime.now().astimezone() + dt.timedelta(days=1)).timestamp()
        tasks = [
            {"enabled": True, "next_run_at": tomorrow, "thread_id": CHAT_B, "channel_id": None}
        ]
        closed = await close_if_empty(
            store, repo, folders.shop, lifecycle=lifecycle, home=folders.home, tasks=tasks
        )
        assert closed == [CHAT_A]
        assert not await _closed(repo, CHAT_B)

    async def test_ultraplan_never_closes(
        self, store, repo, lifecycle, folders, monkeypatch: pytest.MonkeyPatch
    ) -> None:  # noqa: F811
        monkeypatch.setenv("CCDB_ULTRAPLAN_THREAD_ID", str(CHAT_B))
        _tab(folders.home, folders.shop, [])
        await _chat(repo, CHAT_A, folders.shop)
        await _chat(repo, CHAT_B, folders.shop)
        closed = await close_if_empty(
            store, repo, folders.shop, lifecycle=lifecycle, home=folders.home
        )
        assert closed == [CHAT_A]

    async def test_discord_bot_chats_never_close(self, store, repo, lifecycle, folders) -> None:  # noqa: F811
        _tab(folders.home, folders.bot, [])
        await _chat(repo, CHAT_A, folders.bot)
        await _chat(repo, CHAT_B, folders.bot)
        closed = await close_if_empty(
            store, repo, folders.bot, lifecycle=lifecycle, home=folders.home
        )
        assert closed == []
        assert not await _closed(repo, CHAT_A) and not await _closed(repo, CHAT_B)

    async def test_helpers_and_build_workers_stay_open(
        self, store, repo, lifecycle, folders
    ) -> None:  # noqa: F811
        _tab(folders.home, folders.shop, [])
        await _chat(repo, CHAT_A, folders.shop)
        await _chat(repo, HELPER_ID, folders.shop)
        await _chat(repo, CHAT_B, folders.shop)
        await store.set(
            META_KEY.format(thread_id=HELPER_ID),
            json.dumps({"parent_thread_id": str(CHAT_A), "role": "helper"}),
        )
        await store.set(f"voice_addressable:{CHAT_B}", "false")
        closed = await close_if_empty(
            store, repo, folders.shop, lifecycle=lifecycle, home=folders.home
        )
        assert closed == [CHAT_A]


class TestTurnHook:
    def _config(self, repo, store, folder: str, *, unattended: bool = False):  # noqa: F811
        return SimpleNamespace(
            repo=repo,
            unattended=unattended,
            runner=SimpleNamespace(working_dir=folder),
            registry=SessionRegistry(),
            surface=SimpleNamespace(thread_key=CHAT_A),
            backend_settings=SimpleNamespace(repo=store),
        )

    async def test_off_by_default_nothing_closes(
        self, store, repo, lifecycle, folders, monkeypatch: pytest.MonkeyPatch
    ) -> None:  # noqa: F811
        monkeypatch.setenv("CCDB_DECK_HOME", str(folders.home))
        monkeypatch.setattr(zero_card_close, "_lifecycle", lifecycle)
        _tab(folders.home, folders.shop, [])
        await _chat(repo, CHAT_A, folders.shop)
        await _run_helper._zero_card_close(self._config(repo, store, folders.shop))
        assert not await _closed(repo, CHAT_A)

    async def test_on_closes_after_the_turn(
        self, store, repo, lifecycle, folders, monkeypatch: pytest.MonkeyPatch
    ) -> None:  # noqa: F811
        monkeypatch.setenv("CCDB_ZERO_CARD_CLOSE", "1")
        monkeypatch.setenv("CCDB_DECK_HOME", str(folders.home))
        monkeypatch.setattr(zero_card_close, "_lifecycle", lifecycle)
        task_repo = MagicMock()

        async def get_all() -> list[dict]:
            return []

        task_repo.get_all = get_all
        monkeypatch.setattr(_run_helper, "_wakeup_task_repo", task_repo)
        _tab(folders.home, folders.shop, [])
        await _chat(repo, CHAT_A, folders.shop)
        await _run_helper._zero_card_close(self._config(repo, store, folders.shop))
        assert await _closed(repo, CHAT_A)

    async def test_failure_never_breaks_the_turn(
        self, store, repo, folders, monkeypatch: pytest.MonkeyPatch
    ) -> None:  # noqa: F811
        monkeypatch.setenv("CCDB_ZERO_CARD_CLOSE", "1")
        monkeypatch.setenv("CCDB_DECK_HOME", str(folders.home))
        broken = MagicMock()
        broken.close.side_effect = RuntimeError("boom")
        monkeypatch.setattr(zero_card_close, "_lifecycle", broken)
        _tab(folders.home, folders.shop, [])
        await _chat(repo, CHAT_A, folders.shop)
        await _run_helper._zero_card_close(self._config(repo, store, folders.shop))


class TestVisibleWrapUp:
    """The wrap-up line is posted in each closed chat through the bot's real close path."""

    async def test_turn_hook_posts_the_wrap_up_in_each_closed_chat(
        self, store, repo, folders, monkeypatch: pytest.MonkeyPatch
    ) -> None:  # noqa: F811
        from unittest.mock import AsyncMock

        import discord

        from claude_discord.lifecycle_adapters import build_lifecycle_service

        threads: dict[int, MagicMock] = {}
        for tid in (CHAT_A, CHAT_B):
            thread = MagicMock(spec=discord.Thread)
            thread.id, thread.name, thread.archived = tid, f"chat {tid}", False
            thread.send, thread.edit = AsyncMock(), AsyncMock()
            threads[tid] = thread
        bot = MagicMock()
        bot.get_channel.side_effect = threads.get
        chat = SimpleNamespace(_active_runners={}, _active_tasks={})
        lifecycle = build_lifecycle_service(bot, chat, repo, store)
        monkeypatch.setenv("CCDB_ZERO_CARD_CLOSE", "1")
        monkeypatch.setenv("CCDB_DECK_HOME", str(folders.home))
        monkeypatch.setattr(zero_card_close, "_lifecycle", lifecycle)
        monkeypatch.setattr(_run_helper, "_wakeup_task_repo", None)
        _tab(folders.home, folders.shop, ["answered"])
        await _chat(repo, CHAT_A, folders.shop)
        await _chat(repo, CHAT_B, folders.shop)
        config = TestTurnHook()._config(repo, store, folders.shop)
        await _run_helper._zero_card_close(config)
        for tid, thread in threads.items():
            assert await _closed(repo, tid)
            thread.send.assert_awaited_once()
            text = thread.send.await_args.args[0]
            assert "Nothing is waiting on the Deck for made-up-shop" in text
            thread.edit.assert_any_await(archived=True, locked=True)
