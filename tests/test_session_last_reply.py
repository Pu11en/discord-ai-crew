"""Each session keeps its latest reply, so proof in a finish card can be counted later.

The harness scoreboard counts a job "done with proof" only from text stored in
sessions.db. Before this, that was the close wrap-up alone, which almost no
session writes, so hands-off read 0 even when the bot's last reply showed the
tests, commit or PR.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import aiosqlite
import discord
import pytest

from claude_code_core.session_repo import MAX_LAST_REPLY_CHARS, SessionRepository
from claude_discord.claude.types import MessageType, StreamEvent
from claude_discord.cogs._run_helper import run_claude_in_thread
from claude_discord.database.models import init_db


async def _columns(db: Path) -> set[str]:
    async with aiosqlite.connect(db) as conn:
        cur = await conn.execute("PRAGMA table_info(sessions)")
        return {row[1] for row in await cur.fetchall()}


async def test_relay_schema_has_last_reply_columns(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    await init_db(str(db))
    assert {"last_reply", "last_reply_at"} <= await _columns(db)


async def test_core_schema_has_last_reply_columns(tmp_path: Path) -> None:
    from claude_code_core.models import init_db as core_init_db

    db = tmp_path / "s.db"
    await core_init_db(str(db))
    assert {"last_reply", "last_reply_at"} <= await _columns(db)


async def test_old_database_gains_columns_and_keeps_rows(tmp_path: Path) -> None:
    db = tmp_path / "old.db"
    async with aiosqlite.connect(db) as conn:
        await conn.execute(
            "CREATE TABLE sessions (thread_id INTEGER PRIMARY KEY, session_id TEXT NOT NULL,"
            " working_dir TEXT, model TEXT, created_at TEXT NOT NULL DEFAULT '',"
            " last_used_at TEXT NOT NULL DEFAULT '')"
        )
        await conn.execute("INSERT INTO sessions (thread_id, session_id) VALUES (7, 'abc')")
        await conn.commit()
    await init_db(str(db))
    record = await SessionRepository(str(db)).get(7)
    assert record is not None and record.session_id == "abc" and record.last_reply is None


async def test_save_last_reply_stores_latest_text_and_time(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    await init_db(str(db))
    repo = SessionRepository(str(db))
    await repo.save(1, "sess-1")
    await repo.save_last_reply(1, "first")
    await repo.save_last_reply(1, "Done. 12 passed, commit abc1234.")
    record = await repo.get(1)
    assert record is not None
    assert record.last_reply == "Done. 12 passed, commit abc1234."
    assert record.last_reply_at


async def test_save_last_reply_keeps_the_end_of_a_long_reply(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    await init_db(str(db))
    repo = SessionRepository(str(db))
    await repo.save(1, "sess-1")
    await repo.save_last_reply(1, "x" * (MAX_LAST_REPLY_CHARS * 2) + " PR #42")
    record = await repo.get(1)
    assert record is not None and record.last_reply is not None
    assert len(record.last_reply) == MAX_LAST_REPLY_CHARS
    assert record.last_reply.endswith("PR #42")  # proof usually sits at the end


async def test_blank_reply_does_not_erase_the_previous_one(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    await init_db(str(db))
    repo = SessionRepository(str(db))
    await repo.save(1, "sess-1")
    await repo.save_last_reply(1, "Done, commit abc1234.")
    await repo.save_last_reply(1, "   ")
    record = await repo.get(1)
    assert record is not None and record.last_reply == "Done, commit abc1234."


async def test_unknown_thread_is_a_no_op(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    await init_db(str(db))
    repo = SessionRepository(str(db))
    await repo.save_last_reply(404, "hello")
    assert await repo.get(404) is None


def _repo(save_last_reply: AsyncMock) -> MagicMock:
    repo = MagicMock()
    repo.save = AsyncMock()
    repo.save_if_current = AsyncMock(return_value=True)
    repo.save_last_reply = save_last_reply
    return repo


def _thread() -> MagicMock:
    t = MagicMock(spec=discord.Thread)
    t.id = 12345
    t.send = AsyncMock(return_value=MagicMock(spec=discord.Message))
    return t


def _events(final: str) -> list[StreamEvent]:
    return [
        StreamEvent(message_type=MessageType.SYSTEM, session_id="sess-1"),
        StreamEvent(message_type=MessageType.ASSISTANT, text=final),
        StreamEvent(
            message_type=MessageType.RESULT,
            is_complete=True,
            text=final,
            session_id="sess-1",
            cost_usd=0.01,
            duration_ms=500,
        ),
    ]


@pytest.mark.asyncio
async def test_finished_turn_stores_the_final_reply() -> None:
    repo = _repo(AsyncMock())
    runner = MagicMock()
    events = _events("Done. 14 passed. Commit abc1234.")

    async def gen(*args, **kwargs):
        for e in events:
            yield e

    runner.run = gen
    await run_claude_in_thread(_thread(), runner, repo, "test", None)
    repo.save_last_reply.assert_awaited_once_with(12345, "Done. 14 passed. Commit abc1234.")


@pytest.mark.asyncio
async def test_storing_the_reply_never_breaks_the_turn() -> None:
    repo = _repo(AsyncMock(side_effect=RuntimeError("database is locked")))
    runner = MagicMock()
    events = _events("All done.")

    async def gen(*args, **kwargs):
        for e in events:
            yield e

    runner.run = gen
    result = await run_claude_in_thread(_thread(), runner, repo, "test", None)
    assert result == "sess-1"
