"""DecisionRepository: classified Discord Bot decisions and their build state (q886 A).

Same aiosqlite pattern as :class:`TaskRepository`: schema on ``init_db``, one short
connection per call. ``decisions`` holds classified records; ``decision_unclassified``
holds answered cards nobody has classified yet (for reconciliation).
"""

from __future__ import annotations

import logging
import time
from typing import Any

import aiosqlite

from ..decisions import (
    NEXT_STATE,
    DecisionError,
    check_card_id,
    check_kind,
    check_state,
    check_title,
    resolve_commit,
)

logger = logging.getLogger(__name__)

DECISION_SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
    card_id        TEXT PRIMARY KEY,
    title          TEXT NOT NULL,
    kind           TEXT NOT NULL,
    state          TEXT NOT NULL,
    evidence       TEXT,
    commit_sha     TEXT,
    check_evidence TEXT,
    created_at     REAL NOT NULL,
    updated_at     REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_decisions_kind_state ON decisions(kind, state);

CREATE TABLE IF NOT EXISTS decision_unclassified (
    card_id  TEXT PRIMARY KEY,
    title    TEXT NOT NULL,
    seen_at  REAL NOT NULL
);
"""


def _row(row: aiosqlite.Row) -> dict[str, Any]:
    d = dict(row)
    d["commit"] = d.pop("commit_sha")
    return d


class DecisionRepository:
    """Async store for classified decisions."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path

    async def init_db(self) -> None:
        async with aiosqlite.connect(self.db_path) as db:
            await db.executescript(DECISION_SCHEMA)
            await db.commit()
        logger.info("Decision DB initialized at %s", self.db_path)

    # ------------------------------------------------------------------ queries

    async def get(self, card_id: str) -> dict[str, Any] | None:
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cur = await db.execute("SELECT * FROM decisions WHERE card_id = ?", (card_id,))
            row = await cur.fetchone()
        return None if row is None else _row(row)

    async def list(self, *, state: str | None = None, kind: str = "build") -> list[dict[str, Any]]:
        """Records of *kind* (``"all"`` for every kind), optionally in one *state*.

        The default kind is ``build``: the backlog is build decisions only.
        """
        where: list[str] = []
        params: list[str] = []
        if kind != "all":
            where.append("kind = ?")
            params.append(check_kind(kind))
        if state is not None:
            where.append("state = ?")
            params.append(check_state(state))
        sql = "SELECT * FROM decisions"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY created_at, card_id"
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cur = await db.execute(sql, params)
            rows = await cur.fetchall()
        return [_row(r) for r in rows]

    async def unclassified(self) -> list[dict[str, Any]]:
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cur = await db.execute("SELECT * FROM decision_unclassified ORDER BY seen_at, card_id")
            rows = await cur.fetchall()
        return [dict(r) for r in rows]

    # ---------------------------------------------------------------- mutations

    async def add_if_absent(
        self, card_id: str, title: str, kind: str, state: str, evidence: str | None
    ) -> bool:
        """Insert a classified record unless the card is already stored. True if added."""
        check_card_id(card_id)
        title = check_title(title)
        check_kind(kind)
        check_state(state)
        now = time.time()
        async with aiosqlite.connect(self.db_path) as db:
            cur = await db.execute(
                """INSERT OR IGNORE INTO decisions
                   (card_id, title, kind, state, evidence, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (card_id, title, kind, state, evidence, now, now),
            )
            added = cur.rowcount == 1
            await db.execute("DELETE FROM decision_unclassified WHERE card_id = ?", (card_id,))
            await db.commit()
        return added

    async def import_seed(self, rows: list[dict[str, Any]]) -> dict[str, int]:
        """Add every seed row not stored yet (one transaction); stored rows keep their state."""
        now = time.time()
        values = [
            (
                check_card_id(r["card_id"]),
                check_title(r["title"]),
                check_kind(r["kind"]),
                check_state(r["state"]),
                r.get("evidence"),
                now,
                now,
            )
            for r in rows
        ]
        async with aiosqlite.connect(self.db_path) as db:
            before = db.total_changes
            await db.executemany(
                """INSERT OR IGNORE INTO decisions
                   (card_id, title, kind, state, evidence, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                values,
            )
            added = db.total_changes - before
            await db.executemany(
                "DELETE FROM decision_unclassified WHERE card_id = ?", [(v[0],) for v in values]
            )
            await db.commit()
        return {"added": added, "kept": len(rows) - added}

    async def note_unclassified(self, card_id: str, title: str) -> None:
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "INSERT OR IGNORE INTO decision_unclassified (card_id, title, seen_at)"
                " VALUES (?, ?, ?)",
                (check_card_id(card_id), title, time.time()),
            )
            await db.commit()

    async def classify(self, card_id: str, *, title: str | None, kind: str | None) -> None:
        """Change an existing record's title and/or kind; its state stays."""
        sets: list[str] = []
        params: list[object] = []
        if title is not None:
            sets.append("title = ?")
            params.append(check_title(title))
        if kind is not None:
            sets.append("kind = ?")
            params.append(check_kind(kind))
        if not sets:
            return
        sets.append("updated_at = ?")
        params.extend([time.time(), card_id])
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(f"UPDATE decisions SET {', '.join(sets)} WHERE card_id = ?", params)
            await db.commit()

    async def set_state(
        self,
        card_id: str,
        state: str,
        *,
        commit: str | None = None,
        evidence: str | None = None,
        project_root: str,
    ) -> dict[str, Any]:
        """Move *card_id* one step on (decided -> building -> built -> checked).

        ``built`` needs *commit* resolving to a commit object in *project_root*;
        ``checked`` needs that commit (given now or saved at built) and nonempty
        *evidence*. Any failure raises :class:`DecisionError` before a row changes.
        """
        check_state(state)
        current = await self.get(card_id)
        if current is None:
            raise DecisionError(f"no decision {card_id}; give title and kind to add it")
        if current["state"] == state and commit is None and evidence is None:
            return current
        if NEXT_STATE.get(current["state"]) != state:
            raise DecisionError(
                f"{card_id} is {current['state']}; the next state is "
                f"{NEXT_STATE.get(current['state'], 'none (already checked)')}"
            )
        full_commit = current["commit"]
        check_evidence = current["check_evidence"]
        if state in ("built", "checked"):
            given = (
                commit
                if commit is not None
                else (current["commit"] if state == "checked" else None)
            )
            if given is None:
                raise DecisionError(f"{state} needs a commit SHA in the project repo")
            full_commit = resolve_commit(given, project_root)
        if state == "checked":
            if not isinstance(evidence, str) or not evidence.strip():
                raise DecisionError("checked needs nonempty check evidence")
            check_evidence = evidence.strip()
        async with aiosqlite.connect(self.db_path) as db:
            cur = await db.execute(
                """UPDATE decisions SET state = ?, commit_sha = ?, check_evidence = ?,
                   updated_at = ? WHERE card_id = ? AND state = ?""",
                (state, full_commit, check_evidence, time.time(), card_id, current["state"]),
            )
            await db.commit()
            if cur.rowcount != 1:
                raise DecisionError(f"{card_id} changed meanwhile; read it again")
        updated = await self.get(card_id)
        assert updated is not None
        return updated
