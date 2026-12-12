"""Claude use on Jog: one short line with today's Claude use (The owner, 9 Dec, yes to 1371).

We ran out of Claude on 8 Dec (builds took 70% of a day). Off by default; an instance
turns it on with ``CCDB_JOG_CLAUDE_USE=on``. Then every Jog card carries one line:

    Claude: week 61% (today +18%) · 5-hour 34%

- The numbers are the Claude limits the bot saves from each run's ``rate_limit_event``
  (``usage_stats``: ``seven_day`` and ``five_hour``). A window whose reset time has
  passed is left out: its number is old.
- Today's share: the week reading at the first Jog of the day (the day starts at 6 am),
  kept in the settings table, taken from the latest reading.
- At 70% of either window the line turns into a bold warning,
  ``**⚠️ Claude at 72% of the week**``.
- When one project uses far more than normal (q410 C: its fresh tokens today over twice
  its middle day of the last 14), `` · Blue Harbor using a lot more than usual`` is added.
  That comes from Claude Code's session logs, read the way ``scripts/usage_baseline.py``
  reads them (its timestamp reader is imported, not copied; it measures per-turn
  context, not per-project daily totals, so the summing is here). Fifteen days of logs
  are several GB, so the read is incremental (each file's read offset is saved next to
  the databases) and runs in a background thread that a Jog render starts at most every
  10 minutes; the render uses the last result and never waits for it.

No paid calls and no polling: everything is read when a Jog is shown. Any failure leaves
the line out; the rest of the card is unchanged.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import glob
import importlib.util
import json
import logging
import os
import re
import statistics
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any

from claude_code_core.types import RateLimitInfo

from .database.repository import UsageStatsRepository
from .database.settings_repo import SettingsRepository
from .deck_status import project_name
from .deployment import DataLayout
from .jog import _plain

logger = logging.getLogger(__name__)

ENV = "CCDB_JOG_CLAUDE_USE"
#: Where Claude Code keeps its session logs (default ``~/.claude/projects``).
LOGS_ENV = "CCDB_CLAUDE_USE_LOGS"
_TRUE = frozenset({"1", "on", "true", "yes"})

WEEK, FIVE_HOUR = "seven_day", "five_hour"
#: At this share (percent, as shown) of either window the line becomes a warning.
WARN_AT = 70
#: the owner's day starts at 6 am: use before then counts to the day before.
DAY_START_HOUR = 6
#: Settings key holding the week reading at the first Jog of the day.
DAY_START_KEY = "claude_use_day_start"
#: A week reset moving by more than this means a new week window began.
_NEW_WEEK_S = 3600
#: Reading the limits must not hold up a reply.
LINE_TIMEOUT_S = 1.0

#: "Far above normal": today's fresh tokens over this many times the middle day.
FAR_ABOVE = 2.0
HISTORY_DAYS = 14
#: Days of use needed before a project has a "normal" to compare with.
MIN_NORMAL_DAYS = 3
#: Below this a project's day is too small to matter for the limits.
MIN_TODAY_TOKENS = 1_000_000
#: A Jog render starts a new log read at most this often.
REFRESH_S = 600.0
#: The log read's saved progress, next to the bot's databases.
STATE_FILE = "claude-use-history.json"
_BASELINE = Path(__file__).resolve().parent.parent / "scripts" / "usage_baseline.py"


def enabled(env: Mapping[str, str] | None = None) -> bool:
    values = os.environ if env is None else env
    return values.get(ENV, "").strip().lower() in _TRUE


def paths_from_env() -> tuple[str, Path, Path]:
    """The bot's sessions database, the session logs, and where the log read is saved."""
    layout = DataLayout.from_env()
    logs = os.environ.get(LOGS_ENV, "").strip() or str(Path.home() / ".claude" / "projects")
    return layout.sessions_db, Path(logs).expanduser(), Path(layout.root) / STATE_FILE


def day_key(now: datetime) -> str:
    """The day ``now`` counts to; the day starts at 6 am local time."""
    return (now.astimezone() - timedelta(hours=DAY_START_HOUR)).date().isoformat()


# -- the line -----------------------------------------------------------------------


def _pct(value: float) -> int:
    return round(value * 100)


def claude_line(
    *, week: float | None, today: float | None, five_hour: float | None, busy: str = ""
) -> str:
    """``Claude: week 61% (today +18%) · 5-hour 34%``, a window at 70%+ as a bold
    warning, plus `` · <busy> using a lot more than usual``; "" when nothing is known."""
    warnings: list[str] = []
    plain: list[str] = []
    if week is not None:
        shown = _pct(week)
        share = ""
        if today is not None:
            share = f" (today +{max(0, shown - _pct(week - today))}%)"
        if shown >= WARN_AT:
            warnings.append(f"**⚠️ Claude at {shown}% of the week**{share}")
        else:
            plain.append(f"week {shown}%{share}")
    if five_hour is not None:
        shown = _pct(five_hour)
        if shown >= WARN_AT:
            warnings.append(f"**⚠️ Claude at {shown}% of the 5-hour limit**")
        else:
            plain.append(f"5-hour {shown}%")
    if not warnings and not plain:
        return ""
    line = " · ".join(warnings + plain) if warnings else "Claude: " + " · ".join(plain)
    if busy:
        line += f" · {_plain(busy)} using a lot more than usual"
    return line


def project_label(folder: str, crews: Mapping[str, str] | None = None) -> str:
    """``blue-harbor`` → ``Blue Harbor``, with its crew name when it has one: ``Blue Harbor (Vega)``."""  # noqa: E501
    words = " ".join(word.capitalize() for word in re.split(r"[-_\s]+", folder) if word)
    crew = (crews or {}).get(folder.lower(), "").strip()
    return f"{words or folder} ({crew.capitalize()})" if crew else words or folder


# -- today's share of the week ------------------------------------------------------


@dataclass(frozen=True)
class DayStart:
    """The week reading at the first Jog of ``day``."""

    day: str
    week: float
    resets_at: int


async def load_day_start(repo: SettingsRepository) -> DayStart | None:
    raw = await repo.get(DAY_START_KEY)
    try:
        data = json.loads(raw or "")
        return DayStart(str(data["day"]), float(data["week"]), int(data["resets_at"]))
    except (TypeError, ValueError, KeyError):
        return None


async def save_day_start(repo: SettingsRepository, start: DayStart) -> None:
    await repo.set(DAY_START_KEY, json.dumps(asdict(start)))


async def _today_share(repo: SettingsRepository, week: RateLimitInfo, day: str) -> float:
    start = await load_day_start(repo)
    if start is None or start.day != day:  # the first Jog of the day keeps this reading
        await save_day_start(repo, DayStart(day, week.utilization, week.resets_at))
        return 0.0
    if start.resets_at and week.resets_at and abs(week.resets_at - start.resets_at) > _NEW_WEEK_S:
        # A new week began today: everything in it was used today.
        await save_day_start(repo, DayStart(day, 0.0, week.resets_at))
        return week.utilization
    return max(0.0, week.utilization - start.week)


async def jog_line(
    *,
    db_path: str,
    logs_root: Path | None,
    state_path: Path | None = None,
    crews: Mapping[str, str] | None = None,
    now: datetime | None = None,
) -> str:
    """The Claude line for a Jog card, or "" (no saved limits, or any failure).

    ``logs_root`` and ``state_path`` turn on the "using a lot more than usual" note.
    """
    try:
        return await asyncio.wait_for(
            _line(db_path, logs_root, state_path, crews, now), LINE_TIMEOUT_S
        )
    except Exception:
        logger.warning("Claude use: line left out", exc_info=True)
        return ""


async def _line(
    db_path: str,
    logs_root: Path | None,
    state_path: Path | None,
    crews: Mapping[str, str] | None,
    now: datetime | None,
) -> str:
    if not os.path.isfile(db_path):  # never make an empty database by reading
        return ""
    now = now or datetime.now().astimezone()
    stamp = now.timestamp()
    rows = await UsageStatsRepository(db_path).get_latest()
    live = {row.rate_limit_type: row for row in rows if not 0 < row.resets_at <= stamp}
    week, five_hour = live.get(WEEK), live.get(FIVE_HOUR)
    if week is None and five_hour is None:
        return ""
    today = None
    if week is not None:
        today = await _today_share(SettingsRepository(db_path), week, day_key(now))
    busy = ""
    if logs_root is not None and state_path is not None:
        names = _busy_projects(logs_root, state_path, now)
        busy = project_label(names[0], crews) if names else ""
    return claude_line(
        week=week.utilization if week else None,
        today=today,
        five_hour=five_hour.utilization if five_hour else None,
        busy=busy,
    )


# -- a project using far more than normal -------------------------------------------


@dataclass
class _History:
    """The last log read for one logs folder, and the read running now, if any."""

    day: str = ""
    busy: tuple[str, ...] = ()
    started: float = float("-inf")
    thread: threading.Thread | None = None


_HISTORIES: dict[tuple[str, str], _History] = {}
_LOCK = threading.Lock()


def _history(root: Path, state_path: Path) -> _History:
    return _HISTORIES.setdefault((str(root), str(state_path)), _History())


def _busy_projects(root: Path, state_path: Path, now: datetime) -> tuple[str, ...]:
    """Today's far-above-normal projects from the last read; starts a new read in the
    background when the last one is over :data:`REFRESH_S` old. Never waits for it."""
    with _LOCK:
        history = _history(root, state_path)
        running = history.thread is not None and history.thread.is_alive()
        if not running and time.monotonic() - history.started >= REFRESH_S:
            history.started = time.monotonic()
            history.thread = threading.Thread(
                target=_refresh_quietly,
                args=(root, state_path, now),
                name="claude-use-history",
                daemon=True,
            )
            history.thread.start()
        return history.busy if history.day == day_key(now) else ()


def _refresh_quietly(root: Path, state_path: Path, now: datetime) -> None:
    try:
        refresh_history(root, state_path, now)
    except Exception:
        logger.warning("Claude use: couldn't read the session logs", exc_info=True)


def wait_for_history(root: Path, state_path: Path, timeout: float) -> bool:
    """Wait for a running log read (tests, shutdown); True when none is left running."""
    thread = _history(root, state_path).thread
    if thread is not None:
        thread.join(timeout)
    return thread is None or not thread.is_alive()


def refresh_history(root: Path, state_path: Path, now: datetime) -> tuple[str, ...]:
    """Read what the session logs added since last time; return (and remember for the
    Jog) the folder names of projects far above their normal today, busiest first."""
    busy = _read_history(root, state_path, now)
    with _LOCK:
        history = _history(root, state_path)
        history.day, history.busy = day_key(now), busy
        history.started = time.monotonic()
    return busy


@functools.cache
def _baseline() -> ModuleType | None:
    """``scripts/usage_baseline.py`` (a repo checkout has it; an installed package not)."""
    if not _BASELINE.is_file():
        return None
    spec = importlib.util.spec_from_file_location("ccdb_usage_baseline", _BASELINE)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@functools.lru_cache(maxsize=4096)
def _project(cwd: str) -> str:
    return project_name(cwd)


def _read_history(root: Path, state_path: Path, now: datetime) -> tuple[str, ...]:
    baseline = _baseline()
    if baseline is None or not root.is_dir():
        return ()
    state = _load_state(state_path)
    cutoff = (now - timedelta(days=HISTORY_DAYS + 1)).timestamp()
    oldest = day_key(now - timedelta(days=HISTORY_DAYS + 1))
    kept: dict[str, dict[str, Any]] = {}
    for path in glob.glob(str(root / "**" / "*.jsonl"), recursive=True):
        try:
            info = os.stat(path)
        except OSError:
            continue
        if info.st_mtime < cutoff:
            continue
        saved = state.get(path)
        entry: dict[str, Any] = saved if saved is not None and _usable(saved) else _fresh_entry()
        if info.st_size < entry["at"]:  # written over: read it again from the top
            entry = _fresh_entry()
        if info.st_size > entry["at"]:
            _read_new(path, entry, baseline._ts, cutoff)
        entry["d"] = {day: n for day, n in entry["d"].items() if day >= oldest}
        kept[path] = entry
    _save_state(state_path, kept)
    return far_above_normal(_totals(kept.values()), day_key(now))


def _fresh_entry() -> dict[str, Any]:
    return {"at": 0, "p": None, "id": "", "d": {}}


def _usable(entry: Any) -> bool:
    return (
        isinstance(entry, dict)
        and isinstance(entry.get("at"), int)
        and isinstance(entry.get("p"), str | None)
        and isinstance(entry.get("id"), str)
        and isinstance(entry.get("d"), dict)
    )


def _read_new(
    path: str, entry: dict[str, Any], to_time: Callable[[str | None], float | None], cutoff: float
) -> None:
    """Add the fresh tokens of the complete lines after ``entry["at"]`` to its days."""
    with open(path, "rb") as fh:
        fh.seek(entry["at"])
        for raw in fh:
            if not raw.endswith(b"\n"):  # still being written: read it next time
                break
            entry["at"] += len(raw)
            wants_project = entry["p"] is None and b'"cwd"' in raw
            has_usage = b'"usage"' in raw and b'"assistant"' in raw
            if not (wants_project or has_usage):
                continue
            try:
                data = json.loads(raw)
            except ValueError:
                continue
            if not isinstance(data, dict):
                continue
            if wants_project and isinstance(data.get("cwd"), str):
                entry["p"] = _project(data["cwd"])
            message = data.get("message")
            if data.get("type") != "assistant" or not isinstance(message, dict):
                continue
            usage, mid = message.get("usage"), str(message.get("id") or "")
            # The CLI writes one line per content block, all with the same message id.
            if not isinstance(usage, dict) or (mid and mid == entry["id"]):
                continue
            entry["id"] = mid
            when = to_time(data.get("timestamp"))
            if when is None or when < cutoff:
                continue
            day = day_key(datetime.fromtimestamp(when).astimezone())
            entry["d"][day] = entry["d"].get(day, 0) + _fresh(usage)


def _fresh(usage: Mapping[str, Any]) -> int:
    """Fresh tokens: new input, cache writes and output; cheap cache re-reads left out."""
    keys = ("input_tokens", "cache_creation_input_tokens", "output_tokens")
    return sum(int(usage.get(key) or 0) for key in keys)


def _totals(entries: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, int]]:
    totals: dict[str, dict[str, int]] = {}
    for entry in entries:
        if not entry["p"]:
            continue
        days = totals.setdefault(entry["p"], {})
        for day, tokens in entry["d"].items():
            days[day] = days.get(day, 0) + tokens
    return totals


def far_above_normal(totals: Mapping[str, Mapping[str, int]], today: str) -> tuple[str, ...]:
    """Projects whose tokens ``today`` are over :data:`FAR_ABOVE` times their middle day
    of the last :data:`HISTORY_DAYS` (days they were used), busiest first."""
    first = (date.fromisoformat(today) - timedelta(days=HISTORY_DAYS)).isoformat()
    hot: list[tuple[int, str]] = []
    for project, days in totals.items():
        used = days.get(today, 0)
        normal = [n for day, n in days.items() if first <= day < today and n > 0]
        if len(normal) < MIN_NORMAL_DAYS or used < MIN_TODAY_TOKENS:
            continue
        if used > FAR_ABOVE * statistics.median(normal):
            hot.append((used, project))
    return tuple(project for _, project in sorted(hot, reverse=True))


def _load_state(path: Path) -> dict[str, dict[str, Any]]:
    try:
        data = json.loads(path.read_text())
        files = data["files"]
        if isinstance(files, dict):
            return files
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return {}


def _save_state(path: Path, files: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as fh:
            json.dump({"v": 1, "files": files}, fh, separators=(",", ":"))
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
