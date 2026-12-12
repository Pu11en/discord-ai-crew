"""Time-saved score: one short weekly score from what the bot already keeps.

The owner (q293 A, q514 A): once a week, jobs done and how many needed them, how fast
Atlas answers, how often he corrected or repeated themselves and how long builds took,
each beside the week before the one-chat switch (28 Nov - 4 Dec 2026).

Read-only and standard library only, so the weekly task runs it with plain
``python3 scripts/time_saved.py [--week YYYY-MM-DD]``. Where each number comes from:

- **Jobs**: build parts in the saved builds (``ultrabuild:build:*`` in the sessions
  database) that passed or merged, in the week they ended. A job needed them when its
  build asked them about it (the build's ``ask:<part>:...`` ping).
- **Builds**: finished builds with at least one merged part, in the week they
  finished; hours from :func:`ultrabuild_lessons.metrics`.
- **Answers**: the sessions database's turns (``capacity_pending_turns``) in the
  Ultraplan chat and the chats it continued from (``continued_in:``) that carry their
  words, from their message to the finished answer. When the turn is Atlas handling a
  piece of one of their sorted messages, their message time is the one in the Ultraplan
  history (so the sorting time counts too); otherwise it is the turn's start.
- **Your words**: corrections and "said again" pieces in the Ultraplan history
  (:func:`ultraplan_history.latest`), in the week of the message. The history starts
  5 Dec 2026, so earlier weeks show "no record".

Times are the bot computer's local time; a week is 7 days from its first day.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sqlite3
import statistics
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import ultrabuild_lessons
from .deployment import DataLayout
from .ultraplan_history import FILE_NAME, latest

#: The week before the one-chat switch (5 Dec 2026): every number is shown beside it.
BEFORE = dt.date(2026, 11, 28)
DAYS = 7
#: ``claude_discord.ultraplan.ENV_THREAD_ID`` (that module needs discord.py).
ENV_THREAD_ID = "CCDB_ULTRAPLAN_THREAD_ID"
#: ``claude_discord.ultraplan_sorters.REPEAT``: a piece he had already said before.
REPEAT = "repeat"
_DONE_PARTS = frozenset({"passed", "merged"})
#: Prompts the bot writes into the chat itself are not their words: bracketed headers
#: (except their attached files and voice notes), results opening with a symbol
#: (helper results, passed-on words) and these openers.
_HIS_BRACKETS = ("[Attached files", "[SPOKEN BY")
_BOT_OPENERS = (
    "You are the new Ultraplan",
    "This session's memory",
    "This chat's memory",
    "Your memory filled",
    "Continuing from",
    "The bot restarted",
)


@dataclass
class Week:
    start: dt.date
    jobs: int = 0
    needed_you: int = 0
    answers: list[float] = field(default_factory=list)
    build_hours: list[float] = field(default_factory=list)
    messages: int = 0
    corrections: int = 0
    said_again: int = 0

    def holds(self, when: dt.datetime | None) -> bool:
        return when is not None and self.start <= when.date() < self.start + dt.timedelta(DAYS)


# -- reading ---------------------------------------------------------------------------


def _local(raw: object) -> dt.datetime | None:
    """A saved stamp as local wall-clock time (UTC stamps are converted)."""
    if not isinstance(raw, str) or not raw:
        return None
    try:
        when = dt.datetime.fromisoformat(raw)
    except ValueError:
        return None
    return when.astimezone().replace(tzinfo=None) if when.tzinfo else when


def _rows(db: Path, sql: str, params: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
    """Rows from the sessions database, opened read-only; nothing when it can't be read."""
    if not db.is_file():
        return []
    # With no -wal file beside it nothing is waiting to be checkpointed, so it is read
    # as immutable: SQLite then makes no -wal/-shm files next to the bot's database.
    wal = db.with_name(db.name + "-wal")
    query = "mode=ro" if wal.exists() else "mode=ro&immutable=1"
    try:
        con = sqlite3.connect(f"{db.resolve().as_uri()}?{query}", uri=True)
    except sqlite3.Error:
        return []
    try:
        return con.execute(sql, params).fetchall()
    except sqlite3.Error:
        return []
    finally:
        con.close()


def _builds(db: Path) -> Iterator[dict[str, Any]]:
    for (raw,) in _rows(db, "SELECT value FROM settings WHERE key LIKE 'ultrabuild:build:%'"):
        try:
            record = json.loads(raw)
        except (TypeError, ValueError):
            continue
        if isinstance(record, dict):
            yield record


def _parts(build: dict[str, Any]) -> list[dict[str, Any]]:
    return [p for p in build.get("parts") or [] if isinstance(p, dict)]


def _count_builds(weeks: list[Week], db: Path) -> None:
    for build in _builds(db):
        parts = _parts(build)
        asked = [a for a in build.get("alerted") or [] if isinstance(a, str)]
        for part in parts:
            if part.get("state") not in _DONE_PARTS:
                continue
            ended = (
                _local(part.get("ended_at"))
                or _local(build.get("finished_at"))
                or _local(build.get("created_at"))
            )
            for week in weeks:
                if week.holds(ended):
                    week.jobs += 1
                    if any(a.startswith(f"ask:{part.get('name')}:") for a in asked):
                        week.needed_you += 1
        minutes = ultrabuild_lessons.metrics(build).minutes
        created = _local(build.get("created_at"))
        if minutes is None or created is None:
            continue
        if not any(p.get("state") == "merged" for p in parts):
            continue  # finished with nothing merged: given up, not a build that took time
        finished = created + dt.timedelta(minutes=minutes)
        for week in weeks:
            if week.holds(finished):
                week.build_hours.append(minutes / 60)


def _chats(db: Path, ultraplan: int) -> set[int]:
    """The Ultraplan chat and every chat it continued from (its earlier parts)."""
    moved: dict[int, int] = {}
    for key, value in _rows(db, "SELECT key, value FROM settings WHERE key LIKE 'continued_in:%'"):
        try:
            moved[int(key.split(":", 1)[1])] = int(value)
        except (TypeError, ValueError):
            continue
    chats = {ultraplan}
    grew = True
    while grew:
        older = {old for old, new in moved.items() if new in chats} - chats
        chats |= older
        grew = bool(older)
    return chats


def his_words(prompt: str) -> bool:
    """Whether a turn's prompt carries the owner's words rather than the bot's own."""
    text = prompt.lstrip()
    if text.startswith(_HIS_BRACKETS):
        return True
    if text.startswith(_BOT_OPENERS):
        return False
    return text[:1].isalnum()


def _said(history: dict[int, dict[str, Any]]) -> dict[str, list[dt.datetime]]:
    """Each sorted piece's words -> when he said them (Atlas's prompt ends with them)."""
    out: dict[str, list[dt.datetime]] = {}
    for entry in history.values():
        said = entry.get("said_at")
        if not isinstance(said, int | float):
            continue
        for piece in entry.get("pieces") or []:
            if isinstance(piece, dict) and isinstance(piece.get("text"), str):
                out.setdefault(piece["text"], []).append(dt.datetime.fromtimestamp(said))
    return out


def _count_answers(
    weeks: list[Week], db: Path, ultraplan: int | None, history: dict[int, dict[str, Any]]
) -> None:
    if ultraplan is None:
        return
    chats = sorted(_chats(db, ultraplan))
    marks = ",".join("?" * len(chats))
    rows = _rows(
        db,
        "SELECT prompt_ref, created_at, accepted_at FROM capacity_pending_turns "
        f"WHERE frontend = 'discord' AND thread_id IN ({marks}) AND accepted_at IS NOT NULL",
        tuple(chats),
    )
    said = _said(history)
    for prompt, created, accepted in rows:
        start, done = _local(created), _local(accepted)
        if start is None or done is None or not isinstance(prompt, str) or not his_words(prompt):
            continue
        words = prompt.split("\n", 1)[1] if "\n" in prompt else ""
        earlier = [t for t in said.get(words, []) if t <= start]
        if earlier:
            start = max(earlier)
        seconds = (done - start).total_seconds()
        if seconds < 0:
            continue
        for week in weeks:
            if week.holds(start):
                week.answers.append(seconds)


def _count_words(weeks: list[Week], history: dict[int, dict[str, Any]]) -> None:
    for entry in history.values():
        said = entry.get("said_at")
        if not isinstance(said, int | float):
            continue
        when = dt.datetime.fromtimestamp(said)
        for week in weeks:
            if week.holds(when):
                week.messages += 1
                week.corrections += len(entry.get("corrections") or [])
                week.said_again += sum(
                    1
                    for p in entry.get("pieces") or []
                    if isinstance(p, dict) and p.get("kind") == REPEAT
                )


# -- the score -------------------------------------------------------------------------


def duration(seconds: float) -> str:
    """30 s, 1 min 20 s, 1 h 2 min."""
    total = round(seconds)
    if total < 60:
        return f"{total} s"
    minutes, secs = divmod(total, 60)
    if minutes < 60:
        return f"{minutes} min {secs} s" if secs else f"{minutes} min"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes} min" if minutes else f"{hours} h"


def _count(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def _day(day: dt.date) -> str:
    return f"{day.day} {day:%b}"


def _jobs(w: Week) -> str:
    return f"{w.jobs} done, {w.needed_you} needed you"


def _answers(w: Week) -> str:
    return f"median {duration(statistics.median(w.answers))}" if w.answers else "no record"


def _words(w: Week) -> str:
    if not w.messages:
        return "no record"
    return (
        f"{_count(w.corrections, 'correction')}, {w.said_again} said again "
        f"in {_count(w.messages, 'message')}"
    )


def _builds_line(w: Week) -> str:
    if not w.build_hours:
        return "none finished"
    return f"{round(statistics.mean(w.build_hours), 1):g} h on average"


def score(
    week: dt.date,
    *,
    sessions_db: Path,
    history: Path,
    ultraplan_thread: int | None,
    before: dt.date = BEFORE,
) -> list[str]:
    """The weekly score: a title and four lines, each beside the week before the switch."""
    this, earlier = Week(week), Week(before)
    weeks = [this, earlier]
    saved = latest(history)
    _count_builds(weeks, sessions_db)
    _count_answers(weeks, sessions_db, ultraplan_thread, saved)
    _count_words(weeks, saved)
    side = f"{_day(before)} week"
    return [
        f"⏱️ Time saved, week of {_day(week)}, beside the {side} (before the one-chat switch)",
        f"Jobs: {_jobs(this)} ({side}: {_jobs(earlier)})",
        f"Answers: {_answers(this)} ({side}: {_answers(earlier)})",
        f"Your words: {_words(this)} ({side}: {_words(earlier)})",
        f"Builds: {_builds_line(this)} ({side}: {_builds_line(earlier)})",
    ]


# -- command line ----------------------------------------------------------------------


def _checkouts() -> list[Path]:
    """Where the bot's data folder may be: here, this checkout and, from a git
    worktree, the main checkout it belongs to."""
    repo = Path(__file__).resolve().parents[1]
    out = [Path.cwd(), repo]
    git = repo / ".git"
    if git.is_file():  # a worktree: "gitdir: <main checkout>/.git/worktrees/<name>"
        gitdir = Path(git.read_text(encoding="utf-8").strip().removeprefix("gitdir:").strip())
        if gitdir.parent.name == "worktrees":
            out.append(gitdir.parent.parent.parent)
    return out


def default_sessions_db() -> Path:
    path = Path(DataLayout.from_env().sessions_db).expanduser()
    if path.is_absolute():
        return path
    found = [base / path for base in _checkouts() if (base / path).is_file()]
    return found[0] if found else path


def _thread_from_env() -> int | None:
    raw = os.environ.get(ENV_THREAD_ID, "").strip()
    return int(raw) if raw.isdigit() else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="time_saved", description="One short weekly time-saved score (read-only)."
    )
    parser.add_argument(
        "--week",
        type=dt.date.fromisoformat,
        help="first day of the week to score, YYYY-MM-DD (default: the 7 days before today)",
    )
    parser.add_argument("--sessions-db", type=Path, help="the bot's sessions database")
    parser.add_argument("--history", type=Path, help="the Ultraplan history file")
    parser.add_argument("--ultraplan-thread", type=int, help=f"default: {ENV_THREAD_ID}")
    args = parser.parse_args(argv)
    if args.history is None:
        from .ultraplan_workers import state_dir

        args.history = state_dir() / FILE_NAME
    db = args.sessions_db or default_sessions_db()
    if not db.is_file():
        print(f"time_saved: no sessions database at {db}", file=sys.stderr)
    lines = score(
        args.week or dt.date.today() - dt.timedelta(DAYS),
        sessions_db=db,
        history=args.history,
        ultraplan_thread=args.ultraplan_thread or _thread_from_env(),
    )
    print("\n".join(lines))
    return 0
