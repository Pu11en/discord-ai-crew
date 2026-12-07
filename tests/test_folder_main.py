"""One main session per folder: oldest open seated session leads, others list under it."""

# ruff: noqa: F811 — fixtures shared from test_session_family are named as arguments.
from __future__ import annotations

import json

import pytest

from claude_code_core.memory_surface import MemorySurface
from claude_code_core.session_repo import CloseAuthority, SessionRepository
from claude_discord.cogs._run_helper import _build_system_context
from claude_discord.cogs.run_config import RunConfig
from claude_discord.database.settings_repo import SettingsRepository
from claude_discord.folder_main import (
    enabled,
    folder_hints,
    folder_main,
    inherit_seat,
    load_seat,
    take_seat,
)
from claude_discord.session_family import (
    MAX_OPEN_HELPERS,
    add_child,
    child_ids,
    list_children,
    load_meta,
)
from tests.test_session_family import (  # noqa: F401
    HELPER,
    PARENT,
    _Fixture,
    _runner,
    _settings,
    db_path,
    fx,
    store,
)

FOLDER = "/home/x/ebay-bot"
OLD, MID, NEW, HELPER_ID, ELSEWHERE = 101, 202, 303, 404, 505


async def _session(repo: SessionRepository, tid: int, folder: str = FOLDER, sid: str = "s") -> None:
    await repo.save(thread_id=tid, session_id=sid and f"{sid}-{tid}", working_dir=folder)


async def _turn(
    store, repo, tid: int, title: str = "chat", folder: str = FOLDER, since: str | None = None
) -> list[str]:
    """One chat turn's folder bookkeeping; ``since`` defaults to an order by id."""
    return await folder_hints(
        store=store,
        repo=repo,
        thread_id=tid,
        folder=folder,
        title=title,
        created_at=since or f"2000-01-01 00:{(tid // 100) % 60:02d}:00",
    )


async def _close(repo: SessionRepository, tid: int) -> None:
    await repo.request_close(tid, CloseAuthority.USER_INSTRUCTION)


@pytest.fixture
def repo(db_path: str) -> SessionRepository:  # noqa: F811
    return SessionRepository(db_path)


class TestSwitch:
    def test_off_by_default(self) -> None:
        assert enabled() is False

    def test_on_when_set(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CCDB_FOLDER_MAIN", "1")
        assert enabled() is True


class TestWhoIsMain:
    async def test_the_oldest_seated_session_is_main(self, store, repo) -> None:
        for tid in (NEW, OLD, MID):
            await _session(repo, tid)
            await _turn(store, repo, tid)
        assert await folder_main(store, repo, FOLDER) == OLD

    async def test_a_session_that_never_finished_a_turn_is_not_main(self, store, repo) -> None:
        await _session(repo, OLD, sid="")  # bound, but no turn yet
        await take_seat(store, OLD, FOLDER, since="2026-12-03 09:00:00")
        await _session(repo, NEW)
        await _turn(store, repo, NEW)
        assert await folder_main(store, repo, FOLDER) == NEW

    async def test_helpers_and_other_folders_never_lead(self, store, repo) -> None:
        await store.set(
            f"thread_meta:{HELPER_ID}",
            json.dumps({"parent_thread_id": str(NEW), "role": "helper", "title": "helper"}),
        )
        await _session(repo, HELPER_ID)
        assert await _turn(store, repo, HELPER_ID) == []
        assert await load_seat(store, HELPER_ID) is None
        await _session(repo, ELSEWHERE, folder="/home/x/other")
        await _turn(store, repo, ELSEWHERE, folder="/home/x/other")
        await _session(repo, NEW)
        await _turn(store, repo, NEW)
        assert await folder_main(store, repo, FOLDER) == NEW

    async def test_a_scheduled_run_has_no_seat_so_never_leads(self, store, repo) -> None:
        """Scheduled runs never reach the chat-turn hint path, so they take no seat."""
        await _session(repo, OLD)  # e.g. a scheduler thread: a stored session, no seat
        await _session(repo, NEW)
        await _turn(store, repo, NEW)
        assert await folder_main(store, repo, FOLDER) == NEW

    async def test_when_the_main_closes_the_next_oldest_takes_over(self, store, repo) -> None:
        for tid in (OLD, MID, NEW):
            await _session(repo, tid)
            await _turn(store, repo, tid)
        await _close(repo, OLD)
        assert await folder_main(store, repo, FOLDER) == MID
        hints = await _turn(store, repo, MID)
        assert NEW in await child_ids(store, MID)
        assert hints and f"<#{NEW}>" in hints[0] and "main session" in hints[0]

    async def test_a_part_2_inherits_the_mains_place(self, store, repo) -> None:
        for tid in (OLD, MID):
            await _session(repo, tid)
            await _turn(store, repo, tid)
        await inherit_seat(store, OLD, NEW, FOLDER)
        await _close(repo, OLD)
        await _session(repo, NEW)
        assert await folder_main(store, repo, FOLDER) == NEW


class TestHints:
    async def test_a_new_session_is_told_and_listed_under_the_main(self, store, repo) -> None:
        await _session(repo, OLD)
        await _turn(store, repo, OLD, title="[plan] eBay listing bot")
        await _session(repo, NEW, sid="")  # its first turn is running now
        hints = await _turn(store, repo, NEW, title="[plan] fix photos")
        assert len(hints) == 1
        assert f"<#{OLD}>" in hints[0] and "listed under it" in hints[0]
        assert await child_ids(store, OLD) == [NEW]
        # Its family record (thread_meta) is never written: a helper's spawn record
        # could be landing at the same moment, and must not be overwritten.
        assert await load_meta(store, NEW) is None
        listed = await list_children(store, repo, OLD)
        assert [m.title for m in listed] == ["[plan] fix photos"]

    async def test_the_main_sees_the_others(self, store, repo) -> None:
        await _session(repo, OLD)
        await _turn(store, repo, OLD)
        await _session(repo, NEW)
        await _turn(store, repo, NEW, title="fix photos")
        hints = await _turn(store, repo, OLD)
        assert len(hints) == 1 and f"<#{NEW}> fix photos" in hints[0]

    async def test_alone_in_a_folder_there_is_nothing_to_say(self, store, repo) -> None:
        await _session(repo, OLD)
        assert await _turn(store, repo, OLD) == []

    async def test_workers_and_reviewers_take_no_seat(self, store, repo) -> None:
        await store.set(f"voice_addressable:{OLD}", "false")
        await _session(repo, OLD)
        assert await _turn(store, repo, OLD) == []
        assert await load_seat(store, OLD) is None
        await _session(repo, NEW)
        await _turn(store, repo, NEW)
        assert await folder_main(store, repo, FOLDER) == NEW

    async def test_a_rename_keeps_the_place(self, store, repo) -> None:
        await _session(repo, OLD)
        await _turn(store, repo, OLD, title="first name")
        before = await load_seat(store, OLD)
        await _turn(store, repo, OLD, title="better name", since="2099-01-01 00:00:00")
        after = await load_seat(store, OLD)
        assert before and after and after["since"] == before["since"]
        assert after["title"] == "better name"

    async def test_an_existing_title_is_kept(self, store, repo) -> None:
        await store.set(f"thread_meta:{NEW}", json.dumps({"title": "Worker 1"}))
        await _session(repo, OLD)
        await _turn(store, repo, OLD)
        await _session(repo, NEW)
        await _turn(store, repo, NEW, title="other name")
        assert (await load_meta(store, NEW) or {})["title"] == "Worker 1"


class TestPerTurnInjection:
    """Through the real per-turn hint path, with two in-memory surfaces as threads."""

    @staticmethod
    def _surfaces() -> tuple[MemorySurface, MemorySurface]:
        return MemorySurface(external_id="memory:old"), MemorySurface(external_id="memory:new")

    async def _context(self, store, db_path: str, surface: MemorySurface) -> str:
        runner = _runner()
        runner.working_dir = FOLDER
        context = await _build_system_context(
            RunConfig(
                surface=surface,
                runner=runner,
                prompt="x",
                repo=SessionRepository(db_path),
                backend_settings=_settings(store),
                notify_user_id=110000000000000042,
            )
        )
        return context or ""

    async def _main_and_new(self, store, repo, *, new_sid: str = "") -> tuple[int, int]:
        old, new = (s.thread_key for s in self._surfaces())
        await _session(repo, old)
        await _turn(store, repo, old, since="2000-01-01 00:00:00")
        await _session(repo, new, sid=new_sid)
        return old, new

    async def test_off_by_default_adds_nothing(self, store, repo, db_path) -> None:
        old, _new = await self._main_and_new(store, repo)
        context = await self._context(store, db_path, self._surfaces()[1])
        assert "Main session in this folder" not in context
        assert await child_ids(store, old) == []

    async def test_on_the_first_turn_names_the_main(
        self, monkeypatch: pytest.MonkeyPatch, store, repo, db_path
    ) -> None:
        monkeypatch.setenv("CCDB_FOLDER_MAIN", "1")
        old, new = await self._main_and_new(store, repo)
        context = await self._context(store, db_path, self._surfaces()[1])
        assert "Main session in this folder" in context and f"<#{old}>" in context
        assert await child_ids(store, old) == [new]

    async def test_the_main_lists_it_with_its_helpers(
        self, monkeypatch: pytest.MonkeyPatch, store, repo, db_path
    ) -> None:
        monkeypatch.setenv("CCDB_FOLDER_MAIN", "1")
        old, new = await self._main_and_new(store, repo, new_sid="s")
        await _turn(store, repo, new, title="fix photos", since="2000-01-01 00:00:09")
        context = await self._context(store, db_path, self._surfaces()[0])
        assert "Other sessions in this folder" in context
        assert "## Your helper sessions" in context and f"<#{new}> fix photos" in context


async def test_add_child_is_still_deduplicated(store: SettingsRepository) -> None:  # noqa: F811
    await add_child(store, OLD, NEW)
    await add_child(store, OLD, NEW)
    assert await child_ids(store, OLD) == [NEW]


class TestHelperCap:
    """Folder sessions are listed with helpers but must not use up the helper limit."""

    async def test_folder_sessions_do_not_count_as_helpers(self, fx: _Fixture) -> None:
        settings, sessions = fx.api.settings_repo, fx.api.session_repo
        for tid in range(900, 900 + MAX_OPEN_HELPERS):
            await settings.set(f"thread_meta:{tid}", json.dumps({"title": f"chat {tid}"}))
            await add_child(settings, PARENT, tid)
            await sessions.save(thread_id=tid, session_id=f"s-{tid}")
        resp = await fx.client.post(
            "/api/spawn",
            json={"prompt": "Plan", "parent_thread_id": str(PARENT), **HELPER},
        )
        assert resp.status == 201


class TestPart2Seat:
    """Found by the second reviewer: part 2 must lead from its first turn."""

    async def test_part_2_leads_on_its_first_turn_while_the_old_is_still_open(
        self, store, repo
    ) -> None:
        for tid in (OLD, MID):
            await _session(repo, tid)
            await _turn(store, repo, tid)
        await inherit_seat(store, OLD, NEW, FOLDER)
        await _session(repo, NEW, sid="")  # first turn running, old thread not closed yet
        assert await folder_main(store, repo, FOLDER) == NEW
        assert await _turn(store, repo, NEW) != [] and MID in await child_ids(store, NEW)

    async def test_an_old_thread_left_open_never_leads_again(self, store, repo) -> None:
        await _session(repo, OLD)
        await _turn(store, repo, OLD)
        await inherit_seat(store, OLD, NEW, FOLDER)
        await _session(repo, NEW)
        await _turn(store, repo, OLD)  # it finishes a late reply
        assert await folder_main(store, repo, FOLDER) == NEW
