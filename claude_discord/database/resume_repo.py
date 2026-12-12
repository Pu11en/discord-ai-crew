"""Repository for pending session resumes after bot restart.

A Claude Code session that is about to restart the bot writes a row to
``pending_resumes`` via :meth:`PendingResumeRepository.mark`.  On startup
the bot calls :meth:`get_pending` to collect rows that are still within the
TTL window, processes them (re-spawning Claude in those threads), then calls
:meth:`delete` to prevent duplicate resumes.

Safety guarantees
-----------------
* **Single-fire**: rows are deleted immediately after being read, so a
  second restart within the TTL window does not cause a double-resume.
* **TTL**: rows older than *ttl_minutes* (default 5) are silently ignored
  and pruned, preventing stale resumes from triggering after a long downtime.
* **UNIQUE constraint** on ``thread_id``: only one pending resume per thread
  can exist at a time; writing a second one overwrites the first.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sqlite3
from collections.abc import Collection
from dataclasses import dataclass

import aiosqlite

from claude_code_core.session_repo import DB_BUSY_TIMEOUT_SECONDS

logger = logging.getLogger(__name__)

DEFAULT_TTL_MINUTES = 5

#: How long one record write waits for a busy database (the session store's wait).
INFLIGHT_BUSY_TIMEOUT_SECONDS = DB_BUSY_TIMEOUT_SECONDS
#: Pauses before each retry of a record write that still found the database locked.
INFLIGHT_RETRY_DELAYS: tuple[float, ...] = (0.5, 1.0, 2.0)

_INFLIGHT_TABLE = """
CREATE TABLE IF NOT EXISTS inflight_turns (
    thread_id INTEGER PRIMARY KEY,
    started_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
)
"""


def crash_resume_enabled() -> bool:
    """``CCDB_CRASH_RESUME``: resume chats a crash cut off mid-reply (off by default)."""
    return os.environ.get("CCDB_CRASH_RESUME", "").strip().lower() in {"1", "true", "on", "yes"}


@dataclass
class PendingResume:
    """One row from the ``pending_resumes`` table."""

    id: int
    thread_id: int
    session_id: str | None
    reason: str
    resume_prompt: str | None
    created_at: str


class PendingResumeRepository:
    """Async CRUD for the ``pending_resumes`` table."""

    def __init__(self, db_path: str, ttl_minutes: int = DEFAULT_TTL_MINUTES) -> None:
        self._db_path = db_path
        self._ttl_minutes = ttl_minutes

    @property
    def db_path(self) -> str:
        """The SQLite file this repository writes (the session database)."""
        return self._db_path

    async def mark(
        self,
        thread_id: int,
        *,
        session_id: str | None = None,
        reason: str = "self_restart",
        resume_prompt: str | None = None,
    ) -> int:
        """Insert (or replace) a pending resume for *thread_id*.

        Returns the row id of the inserted/replaced row.
        The UNIQUE constraint on thread_id means only the latest mark survives.
        """
        async with aiosqlite.connect(self._db_path) as db:
            cursor = await db.execute(
                """
                INSERT OR REPLACE INTO pending_resumes
                    (thread_id, session_id, reason, resume_prompt)
                VALUES (?, ?, ?, ?)
                """,
                (thread_id, session_id, reason, resume_prompt),
            )
            await db.commit()
            row_id: int = cursor.lastrowid or 0
        safe_reason = reason.replace("\r", " ").replace("\n", " ")
        logger.info(
            "Marked thread %d for resume (reason=%s, row_id=%d)",
            thread_id,
            safe_reason,
            row_id,
        )
        return row_id

    async def get_pending(self) -> list[PendingResume]:
        """Return all pending resumes within the TTL window.

        Rows outside the TTL are pruned in the same call so they don't
        accumulate indefinitely.
        """
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row

            # Prune expired rows first
            await db.execute(
                """
                DELETE FROM pending_resumes
                WHERE created_at <= datetime('now', :ttl, 'localtime')
                """,
                {"ttl": f"-{self._ttl_minutes} minutes"},
            )
            await db.commit()

            cursor = await db.execute(
                """
                SELECT id, thread_id, session_id, reason, resume_prompt, created_at
                FROM pending_resumes
                ORDER BY created_at ASC
                """
            )
            rows = await cursor.fetchall()

        return [
            PendingResume(
                id=row["id"],
                thread_id=row["thread_id"],
                session_id=row["session_id"],
                reason=row["reason"],
                resume_prompt=row["resume_prompt"],
                created_at=row["created_at"],
            )
            for row in rows
        ]

    async def delete(self, row_id: int) -> None:
        """Delete a pending resume by its row id (call after processing)."""
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute("DELETE FROM pending_resumes WHERE id = ?", (row_id,))
            await db.commit()

    async def delete_by_thread(self, thread_id: int) -> None:
        """Delete a pending resume by thread id (alternative cleanup path)."""
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute("DELETE FROM pending_resumes WHERE thread_id = ?", (thread_id,))
            await db.commit()


class InflightTurnRepository:
    """Turns running right now, so a crash does not silently lose them.

    A clean shutdown marks running turns in ``pending_resumes`` itself; a process
    killed outright (crash, out of memory) runs no shutdown code. So each turn is
    recorded when it starts (:meth:`begin`) and forgotten when it ends (:meth:`end`);
    a row still there when the bot starts again is a turn that never finished
    (:meth:`take_leftovers`). Record writes never fail a turn: a locked database is
    retried a few times, anything else is logged and only that turn's crash resume
    is lost.
    """

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path

    async def begin(self, thread_id: int) -> None:
        """Record that a turn started in *thread_id*."""
        await self._write(
            "INSERT OR REPLACE INTO inflight_turns (thread_id) VALUES (?)", thread_id, "start"
        )

    async def end(self, thread_id: int) -> None:
        """Forget the turn in *thread_id*: it ended, however it ended."""
        await self._write("DELETE FROM inflight_turns WHERE thread_id = ?", thread_id, "end")

    async def take_leftovers(self, *, running: Collection[int] = ()) -> list[int]:
        """Return and delete the turns no one finished, except threads *running* now.

        Deleted in the same transaction, so a second start never sees them again.
        """
        async with aiosqlite.connect(self._db_path, timeout=INFLIGHT_BUSY_TIMEOUT_SECONDS) as db:
            await db.execute(_INFLIGHT_TABLE)
            cursor = await db.execute(
                "SELECT thread_id FROM inflight_turns ORDER BY started_at, thread_id"
            )
            left = [int(row[0]) for row in await cursor.fetchall() if row[0] not in running]
            await db.executemany(
                "DELETE FROM inflight_turns WHERE thread_id = ?", [(t,) for t in left]
            )
            await db.commit()
        return left

    async def _write(self, sql: str, thread_id: int, what: str) -> None:
        delays = (*INFLIGHT_RETRY_DELAYS, None)
        for delay in delays:
            try:
                async with aiosqlite.connect(
                    self._db_path, timeout=INFLIGHT_BUSY_TIMEOUT_SECONDS
                ) as db:
                    await db.execute(_INFLIGHT_TABLE)
                    await db.execute(sql, (thread_id,))
                    await db.commit()
                return
            except sqlite3.OperationalError as exc:
                locked = "locked" in str(exc) or "busy" in str(exc)
                if not locked or delay is None:
                    logger.warning(
                        "Could not record turn %s in thread %d", what, thread_id, exc_info=True
                    )
                    return
                logger.info(
                    "Turn %s record for thread %d: %s; retrying in %.1fs",
                    what,
                    thread_id,
                    exc,
                    delay,
                )
                await asyncio.sleep(delay)
            except Exception:
                logger.warning(
                    "Could not record turn %s in thread %d", what, thread_id, exc_info=True
                )
                return
