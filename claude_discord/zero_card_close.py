"""A project with nothing waiting on the Deck puts its chats away by itself.

The owner (7 Dec 2026): projects with nothing waiting should stop cluttering their
Discord. After a chat turn ends, the project's Deck tab is counted with
``deck_status.count_open_cards`` ("Got it" info cards never count). At zero, each
of the project's open chats that is idle is closed through the usual close path
(``SessionLifecycleService.close``) on the owner's standing instruction, so the
usual close note posts a short wrap-up line in the chat; the thread is
archived and reopens as usual the next time he talks there.

Never closed this way: a chat in the middle of a turn, a chat with a scheduled
task due today (the scheduler's own task list), helpers and build or workflow
workers (they finish their own job), Ultraplan, and every chat in the Discord
Bot's own folder. A project with no Deck tab at all has not "reached zero", so
nothing closes there.

This replaces the 5 Dec plan to wake a zero-card chat to put up new cards.

Off unless the instance sets ``CCDB_ZERO_CARD_CLOSE=1`` (it needs
``CCDB_DECK_HOME`` too: that is where the Deck keeps its tabs).

Quiet hours (The owner, 7 Dec 2026, q1192 A: "A chat only gets put away after 2 hours with no
word from you or it"): with ``CCDB_ZERO_CARD_IDLE_MINUTES`` set (the instance uses 120), the
close right after a turn is off. Instead a sweep every 15 minutes (:func:`start_sweep`) closes
a zero-card project's chats only when their last word, their or the chat's (the session row's
``last_used_at`` / ``last_reply_at``), is older than that. Unset keeps the old behaviour.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
import os
from collections.abc import Callable, Collection, Iterable
from pathlib import Path
from typing import Any

from discord.ext import tasks as discord_tasks

from .deck_status import count_open_cards, deck_key, project_name, project_root
from .folder_labels import bot_folder, folder_name
from .folder_main import _is_worker
from .session_family import is_helper, load_meta, save_close_note
from .session_lifecycle import CloseAuthorization, CloseState
from .ultraplan import is_ultraplan

logger = logging.getLogger(__name__)

ENV_FLAG = "CCDB_ZERO_CARD_CLOSE"
ENV_DECK_HOME = "CCDB_DECK_HOME"
ENV_IDLE = "CCDB_ZERO_CARD_IDLE_MINUTES"
SWEEP_MINUTES = 15
#: the owner asked for this themselves (7 Dec 2026); the close is recorded as their
#: standing instruction, so the usual close note (the wrap-up line) is posted.
#: A workflow close would archive silently, which hides the wrap-up.
ACTOR = "owner:zero-card-close standing instruction (7 Dec 2026)"

_TRUE = frozenset({"1", "true", "yes", "on"})

WRAP_UP = (
    "Nothing is waiting on the Deck for {project}, so this chat put itself away. "
    "Talk here again any time and it reopens."
)
WRAP_UP_QUIET = (
    "Nothing is waiting on the Deck for {project} and this chat was quiet for {quiet}, "
    "so it put itself away. Talk here again any time and it reopens."
)

#: The instance's lifecycle service, set once at startup (see :func:`configure`).
_lifecycle: Any = None


def enabled() -> bool:
    """Is closing zero-card projects' chats switched on for this instance?"""
    return os.environ.get(ENV_FLAG, "").strip().lower() in _TRUE


def idle_minutes() -> int | None:
    """Quiet minutes before a zero-card chat is put away, or None (close after each turn)."""
    value = os.environ.get(ENV_IDLE, "").strip()
    return int(value) if value.isdigit() and int(value) > 0 else None


def deck_home() -> Path | None:
    home = os.environ.get(ENV_DECK_HOME, "").strip()
    return Path(home).expanduser() if home else None


def configure(lifecycle: Any) -> None:
    """Remember the instance's one lifecycle service (called from setup)."""
    global _lifecycle  # noqa: PLW0603
    _lifecycle = lifecycle


def lifecycle() -> Any:
    return _lifecycle


def wrap_up_text(folder: str, idle: int | None = None) -> str:
    if idle is None:
        return WRAP_UP.format(project=project_name(folder))
    hours, rest = divmod(idle, 60)
    quiet = f"{idle} minutes" if rest or not hours else f"{hours} hour{'s' * (hours > 1)}"
    return WRAP_UP_QUIET.format(project=project_name(folder), quiet=quiet)


def is_quiet(row: Any, idle: int, now: dt.datetime) -> bool:
    """No word from them or the chat for ``idle`` minutes (the row's local-time stamps)."""
    stamps = [getattr(row, "last_used_at", None), getattr(row, "last_reply_at", None)]
    try:
        last = max(dt.datetime.fromisoformat(s) for s in stamps if isinstance(s, str) and s)
    except ValueError:  # no stamp, or one that does not read: not known to be quiet
        return False
    return now - last >= dt.timedelta(minutes=idle)


def tab_is_empty(home: Path, folder: str) -> bool:
    """The project has a Deck tab and not one card on it waits on them."""
    if not (home / "sessions" / deck_key(project_root(folder))).is_dir():
        return False
    return count_open_cards(home, folder) == 0


def is_bot_project(folder: str) -> bool:
    """A folder of the Discord Bot itself: its chats always stay open."""
    return folder_name(str(project_root(folder))) == bot_folder() or (
        folder_name(folder) == bot_folder()
    )


def scheduled_today(tasks: Iterable[dict[str, Any]], *, now: dt.datetime | None = None) -> set[int]:
    """Chats with any enabled scheduled task, whenever it is due.

    Named for its first rule (due today); since the 7 Dec combined-build check it protects every
    future run too: the scheduler skips closed chats, so closing one with a report due tomorrow
    would silently stop that report. ``now`` is kept for callers and tests.
    """
    del now
    busy: set[int] = set()
    for task in tasks:
        if not task.get("enabled"):
            continue
        for key in ("thread_id", "channel_id"):
            value = task.get(key)
            if isinstance(value, int):
                busy.add(value)
    return busy


async def chats_to_close(
    store: Any,
    repo: Any,
    folder: str,
    *,
    running: Collection[int] = (),
    scheduled: Collection[int] = (),
    idle: int | None = None,
    now: dt.datetime | None = None,
) -> list[int]:
    """The project's open chats that may be put away now (idle, nothing due today).

    With ``idle`` minutes, only chats quiet that long (see :func:`is_quiet`).
    """
    if is_bot_project(folder):
        return []
    root = project_root(folder)
    now = now or dt.datetime.now()
    chosen: list[int] = []
    for row in await repo.open_rows():
        tid = int(row.thread_id)
        working_dir = getattr(row, "working_dir", None)
        if not isinstance(working_dir, str) or project_root(working_dir) != root:
            continue
        if tid in running or tid in scheduled or is_ultraplan(tid):
            continue
        if idle is not None and not is_quiet(row, idle, now):
            continue
        if store is not None and (
            await _is_worker(store, tid) or is_helper(await load_meta(store, tid))
        ):
            continue
        chosen.append(tid)
    return chosen


async def close_if_empty(
    store: Any,
    repo: Any,
    folder: str,
    *,
    lifecycle: Any,
    home: Path,
    running: Collection[int] = (),
    tasks: Iterable[dict[str, Any]] = (),
    idle: int | None = None,
    now: dt.datetime | None = None,
) -> list[int]:
    """At zero open cards, close the project's idle chats; returns the ones closed."""
    if is_bot_project(folder):
        return []
    if not await asyncio.to_thread(tab_is_empty, home, folder):
        return []
    targets = await chats_to_close(
        store, repo, folder, running=running, scheduled=scheduled_today(tasks), idle=idle, now=now
    )
    authorization = CloseAuthorization.from_user_instruction(ACTOR)
    closed: list[int] = []
    for tid in targets:
        try:
            if store is not None:
                await save_close_note(store, tid, wrap_up_text(folder, idle))
            outcome = await lifecycle.close(tid, authorization)
        except Exception:
            logger.warning("zero-card close: could not close chat %s", tid, exc_info=True)
            continue
        if outcome.state in (CloseState.CLOSED, CloseState.PENDING):
            closed.append(tid)
            logger.info("zero-card close: closed chat %s (%s)", tid, project_name(folder))
    return closed


async def sweep(
    store: Any,
    repo: Any,
    *,
    lifecycle: Any,
    home: Path,
    idle_minutes: int | None,
    running: Collection[int] = (),
    tasks: Iterable[dict[str, Any]] = (),
    now: dt.datetime | None = None,
) -> list[int]:
    """Run :func:`close_if_empty` once for every project with an open chat."""
    task_list = list(tasks)
    folders: dict[Path, str] = {}
    for row in await repo.open_rows():
        working_dir = getattr(row, "working_dir", None)
        if isinstance(working_dir, str):
            folders.setdefault(project_root(working_dir), working_dir)
    closed: list[int] = []
    for folder in folders.values():
        closed += await close_if_empty(
            store,
            repo,
            folder,
            lifecycle=lifecycle,
            home=home,
            running=running,
            tasks=task_list,
            idle=idle_minutes,
            now=now,
        )
    return closed


async def run_sweep_once(
    *,
    store: Any,
    repo: Any,
    running: Callable[[], Collection[int]],
    task_repo: Any = None,
) -> list[int]:
    """One tick of the quiet-hours sweep. Never raises: a timer must not kill the bot."""
    home, idle = deck_home(), idle_minutes()
    if not enabled() or idle is None or home is None or _lifecycle is None:
        return []
    try:
        task_list = await task_repo.get_all() if task_repo is not None else []
        return await sweep(
            store,
            repo,
            lifecycle=_lifecycle,
            home=home,
            idle_minutes=idle,
            running=set(running()),
            tasks=task_list,
        )
    except Exception:
        logger.warning("zero-card sweep failed", exc_info=True)
        return []


def start_sweep(
    bot: Any,
    *,
    store: Any,
    repo: Any,
    running: Callable[[], Collection[int]],
    task_repo: Any = None,
) -> discord_tasks.Loop[Any] | None:
    """Start the 15-minute sweep when quiet hours are on (called from setup); else None."""
    if not enabled() or idle_minutes() is None or deck_home() is None or _lifecycle is None:
        return None

    @discord_tasks.loop(minutes=SWEEP_MINUTES)
    async def _tick() -> None:
        await run_sweep_once(store=store, repo=repo, running=running, task_repo=task_repo)

    @_tick.before_loop
    async def _ready() -> None:
        await bot.wait_until_ready()

    _tick.start()
    logger.info("zero-card sweep every %d minutes (quiet %d)", SWEEP_MINUTES, idle_minutes())
    return _tick
