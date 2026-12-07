"""Auto part 2: past ~60% full, a session hands off to a linked thread by itself.

Casey (3 Dec 2026, card q121): at about 60% the session writes its handoff (goal,
done, next) and the bot opens "part 2" in the same folder, linked from the old
thread; he is a member, so it shows in their list; it carries on by itself. The
manual "Start fresh?" path does the work; no extra model call by the bot.
"""

# ruff: noqa: F811 — fixtures shared from test_session_family are named as arguments.
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import discord
import pytest

from claude_code_core.context_nudge import starter_prompt
from claude_discord.cogs.context_nudge import ContextNudger, auto_handoff_percent
from claude_discord.database.settings_repo import SettingsRepository
from claude_discord.folder_main import load_seat, take_seat
from claude_discord.session_family import add_child, child_ids, load_meta
from tests.test_context_nudge_cog import _answer, _chat, _thread
from tests.test_session_family import db_path, store  # noqa: F401

CASEY = 110000000000000042


def _writes_handoff(chat: MagicMock) -> list[str]:
    prompts: list[str] = []

    async def write_handoff(seed, thread, prompt):  # noqa: ANN001
        prompts.append(prompt)
        path = Path(prompt.split("Write a handoff file at ")[1].split(" (create")[0])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("## Goal\n")

    chat.run_resumed_turn = AsyncMock(side_effect=write_handoff)
    return prompts


def _auto_chat(tmp_path: Path, used: int = 610, store: object = None) -> MagicMock:
    chat = _chat(tmp_path, used=used)
    chat._settings_repo = store
    chat.close_session = AsyncMock()
    new = chat.spawn_session.return_value
    new.id = 43
    new.name = "[plan] eBay bot · part 2"
    new.edit = AsyncMock()
    return chat


class TestSetting:
    def test_off_by_default(self) -> None:
        assert auto_handoff_percent() is None

    @pytest.mark.parametrize(("raw", "want"), [("60", 60), (" 75 ", 75), ("0", None), ("x", None)])
    def test_reads_a_percent(self, monkeypatch: pytest.MonkeyPatch, raw: str, want) -> None:
        monkeypatch.setenv("CCDB_AUTO_HANDOFF_PERCENT", raw)
        assert auto_handoff_percent() == want

    def test_out_of_range_is_off(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CCDB_AUTO_HANDOFF_PERCENT", "100")
        assert auto_handoff_percent() is None


class TestAutoHandoff:
    @pytest.fixture(autouse=True)
    def _on(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CCDB_AUTO_HANDOFF_PERCENT", "60")

    async def test_past_the_line_it_hands_off_without_asking(self, tmp_path: Path) -> None:
        chat = _auto_chat(tmp_path)
        prompts = _writes_handoff(chat)
        thread = _thread("[plan] eBay bot")
        with _answer("no") as surface_cls:
            await ContextNudger(chat)._check(thread)
        surface_cls.assert_not_called()
        assert "Goal" in prompts[0] and "Next steps" in prompts[0]
        kwargs = chat.spawn_session.await_args.kwargs
        assert kwargs["thread_name"] == "[plan] eBay bot · part 2"
        assert kwargs["working_dir"] == str(tmp_path)
        starter = chat.spawn_session.await_args.args[1]
        assert "carry on" in starter and "ask before" not in starter
        assert "<#42>" in starter
        posted = " ".join(str(c.args[0]) for c in thread.send.await_args_list)
        assert "Continued in <#43>" in posted
        chat.close_session.assert_awaited_once_with(thread)

    async def test_below_the_line_nothing_happens(self, tmp_path: Path) -> None:
        chat = _auto_chat(tmp_path, used=550)
        _writes_handoff(chat)
        with _answer("yes") as surface_cls:
            await ContextNudger(chat)._check(_thread())
        surface_cls.assert_not_called()
        chat.spawn_session.assert_not_called()

    async def test_only_once_per_thread(self, tmp_path: Path) -> None:
        chat = _auto_chat(tmp_path)
        _writes_handoff(chat)
        nudger = ContextNudger(chat)
        await nudger._check(_thread())
        await nudger._check(_thread())
        assert chat.spawn_session.await_count == 1

    async def test_a_helper_is_asked_instead(self, tmp_path: Path, store) -> None:
        """A helper's part 2 would lose its main session and its close-on-done brief."""
        await store.set("thread_meta:42", json.dumps({"parent_thread_id": "7", "role": "helper"}))
        chat = _auto_chat(tmp_path, store=store)
        _writes_handoff(chat)
        with _answer("no") as surface_cls:
            await ContextNudger(chat)._check(_thread())
        surface_cls.assert_called_once()
        chat.spawn_session.assert_not_called()

    async def test_part_2_keeps_the_seat_and_the_helpers(self, tmp_path: Path, store) -> None:
        await take_seat(store, 42, str(tmp_path), since="2026-12-01 09:00:00")
        await store.set(
            "thread_meta:77",
            json.dumps({"parent_thread_id": "42", "role": "helper", "title": "helper"}),
        )
        await add_child(store, 42, 77)
        chat = _auto_chat(tmp_path, store=store)
        chat.repo.get = AsyncMock(
            side_effect=lambda tid: SimpleNamespace(
                context_used=610,
                context_window=1000,
                working_dir=str(tmp_path),
                session_id="s",
                backend=None,
                is_closed=False,
            )
        )
        _writes_handoff(chat)
        await ContextNudger(chat)._check(_thread())
        new_seat, old_seat = await load_seat(store, 43), await load_seat(store, 42)
        assert new_seat and old_seat and new_seat["since"] == "2026-12-01 09:00:00"
        assert old_seat["moved_to"] == "43"
        assert await child_ids(store, 43) == [77]
        assert (await load_meta(store, 77) or {})["parent_thread_id"] == "43"


class TestStarterPrompt:
    def test_manual_part_2_still_asks_first(self) -> None:
        assert "ask before" in starter_prompt(Path("/p/h.md"), "<#1>")

    def test_auto_part_2_carries_on(self) -> None:
        text = starter_prompt(Path("/p/h.md"), "<#1>", auto=True)
        assert "carry on" in text and "/p/h.md" in text


class TestWorksWhen:
    """Push a session past 60%: a linked part 2 opens in the same folder, shows in
    Casey's list (he is added as a member) and starts its first turn by itself."""

    async def test_end_to_end_through_the_real_spawn(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, db_path: str
    ) -> None:
        from claude_code_core.session_repo import SessionRepository
        from claude_discord.cogs.claude_chat import ClaudeChatCog

        monkeypatch.setenv("CCDB_AUTO_HANDOFF_PERCENT", "60")
        repo = SessionRepository(db_path)
        await repo.save(thread_id=42, session_id="s-42", working_dir=str(tmp_path))
        await repo.update_context_stats(42, context_window=200_000, context_used=125_000)

        new = MagicMock(spec=discord.Thread)
        new.id = 43
        new.name = "[plan] eBay bot · part 2"
        new.mention = "<#43>"
        new.send = AsyncMock(return_value=MagicMock())
        new.add_user = AsyncMock()
        new.edit = AsyncMock()
        new.parent = None
        channel = MagicMock(spec=discord.TextChannel)
        channel.create_thread = AsyncMock(return_value=new)
        old = _thread("[plan] eBay bot")
        old.parent = channel

        runner = MagicMock()
        runner.working_dir = str(tmp_path)
        chat = ClaudeChatCog(
            bot=MagicMock(),
            repo=repo,
            runner=runner,
            thread_member_ids={CASEY},
            settings_repo=SettingsRepository(db_path),
        )
        _writes_handoff(chat)  # type: ignore[arg-type]
        chat.close_session = AsyncMock()  # type: ignore[method-assign]
        started: list[str] = []

        async def run(seed, thread, prompt, **kwargs):  # noqa: ANN001, ANN003
            started.append(prompt)

        with patch.object(chat, "_run_claude", new=AsyncMock(side_effect=run)):
            await chat.context_nudger._check(old)
            await asyncio.sleep(0)

        name = channel.create_thread.await_args.kwargs["name"]
        assert name == "[plan] eBay bot · part 2"
        new.add_user.assert_awaited_once()
        assert new.add_user.await_args.args[0].id == CASEY
        assert (await repo.get(43)).working_dir == str(tmp_path)
        assert started and "carry on" in started[0] and "<#42>" in started[0]
        assert any("Continued in <#43>" in str(c.args[0]) for c in old.send.await_args_list)
        chat.close_session.assert_awaited_once_with(old)


class TestReviewFixes:
    """Found by the fresh reviewer: dead ends and races around the automatic handoff."""

    @pytest.fixture(autouse=True)
    def _on(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CCDB_AUTO_HANDOFF_PERCENT", "60")

    async def test_a_failed_auto_handoff_falls_back_to_asking(self, tmp_path: Path) -> None:
        chat = _auto_chat(tmp_path)
        chat.run_resumed_turn = AsyncMock()  # the file is never written
        nudger = ContextNudger(chat)
        await nudger._check(_thread())
        chat.spawn_session.assert_not_called()
        with _answer("no") as surface_cls:
            await nudger._check(_thread())
        surface_cls.assert_called_once()

    async def test_workflow_workers_are_asked_not_split(self, tmp_path: Path, store) -> None:
        await store.set("voice_addressable:42", "false")
        chat = _auto_chat(tmp_path, store=store)
        _writes_handoff(chat)
        with _answer("no") as surface_cls:
            await ContextNudger(chat)._check(_thread())
        surface_cls.assert_called_once()
        chat.spawn_session.assert_not_called()

    async def test_a_reply_running_in_the_old_thread_is_not_killed(self, tmp_path: Path) -> None:
        chat = _auto_chat(tmp_path)
        _writes_handoff(chat)
        chat._active_runners = {42: MagicMock()}  # the person's message, queued meanwhile
        thread = _thread()
        await ContextNudger(chat)._check(thread)
        chat.spawn_session.assert_awaited_once()
        chat.close_session.assert_not_awaited()
        posted = " ".join(str(c.args[0]) for c in thread.send.await_args_list)
        assert "stays open" in posted and "<#43>" in posted

    async def test_part_2_takes_over_before_its_first_turn(self, tmp_path: Path, store) -> None:
        """Its first turn must already see the seat, not the old thread as main."""
        await take_seat(store, 42, str(tmp_path), since="2026-12-01 09:00:00")
        chat = _auto_chat(tmp_path, store=store)
        _writes_handoff(chat)
        seen: list[object] = []

        async def spawn(channel, prompt, *, before_start=None, **kwargs):  # noqa: ANN001, ANN003
            new = chat.spawn_session.return_value
            await before_start(new)
            seat = await load_seat(store, new.id)  # what the first turn would read
            seen.append(seat and seat["since"])
            return new

        chat.spawn_session.side_effect = spawn
        await ContextNudger(chat)._check(_thread())
        assert seen == ["2026-12-01 09:00:00"]


async def test_an_error_during_the_auto_handoff_falls_back_to_asking(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("CCDB_AUTO_HANDOFF_PERCENT", "60")
    chat = _auto_chat(tmp_path)
    chat.run_resumed_turn = AsyncMock(side_effect=RuntimeError("backend down"))
    nudger = ContextNudger(chat)
    await nudger._check(_thread())
    with _answer("no") as surface_cls:
        await nudger._check(_thread())
    surface_cls.assert_called_once()
