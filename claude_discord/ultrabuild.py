"""Ultrabuild: the one place that runs every build.

A build is one approved plan in one project. Its parts run at the same time as
fresh agent sessions, each in its own git worktree with a short exact brief. A
part only counts once a *separate* checker session has checked it against its
works-when list; then it merges back into the build's branch. Method: the
parallel parts of ccpm plus the per-piece review of dzhng's slices skills, the
pair that won the 3 Dec 2026 builder test.

This module holds the state machine and is free of Discord and git: the bot
side (:mod:`claude_discord.ext.ultrabuild_api`) supplies a :class:`BuildBridge`
(start, message and close sessions; post notices, Alerts and the Jog line) and
:mod:`claude_discord.ultrabuild_git` supplies a :class:`BuildGit`. Nothing here
calls a model; sessions report back over ``POST /api/builds/{id}/report``.

A part moves ``waiting → building → built → checking → passed → merged``. A
failed check goes ``check_failed → building`` (the findings go back to the same
part session) up to ``max_check_rounds``; a surprise, too many failed checks or
a failed merge stop only that part (``stopped``). Every session the build starts
or wakes uses one run of its budget; at the budget the build pauses.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import logging
import os
import re
import secrets
import shlex
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

from .ultrabuild_briefs import (
    builder_prompt,
    checker_prompt,
    final_failed_prompt,
    final_nudge_prompt,
    final_prompt,
    finished_prompt,
    fix_prompt,
    merge_prompt,
    nudge_prompt,
    paused_prompt,
    resume_part_prompt,
    stopped_prompt,
)
from .ultrabuild_lessons import DEFAULT_FILE as LESSONS_FILE
from .ultrabuild_lessons import active_lessons
from .ultrabuild_progress import progress_note

logger = logging.getLogger(__name__)

PART_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,39}$")
BUILD_ID_RE = re.compile(r"^[a-z0-9-]{1,60}$")
MAX_PARTS = 50
MAX_LIST_ITEMS = 40
MAX_ITEM_CHARS = 600
MAX_TITLE_CHARS = 120
MAX_NOTE_CHARS = 2000
MAX_EVENTS = 60
#: Goals about something the owner looks at: these parts build a try-it version first.
LOOKS_RE = re.compile(
    r"\b(pages?|cards?|messages?|screens?|deck|jog|alerts?|buttons?|pictures?|"
    r"screenshots?|website|site|form)\b",
    re.IGNORECASE,
)
SCREENSHOT_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")
DEFAULT_MAX_PARALLEL = 10
DEFAULT_MAX_CHECK_ROUNDS = 3
DEFAULT_PART_MINUTES = 240
#: How often the Deck's Builds note refreshes its minutes while nothing reports.
PROGRESS_REFRESH_SECONDS = 300

_BUILD_KEY = "ultrabuild:build:{build_id}"
_INDEX_KEY = "ultrabuild:index"
_DEDUPE_KEY = "ultrabuild:key:{key}"
MAX_INDEX = 200


class PartState(StrEnum):
    WAITING = "waiting"
    BUILDING = "building"
    BUILT = "built"
    CHECKING = "checking"
    CHECK_FAILED = "check_failed"
    PASSED = "passed"
    MERGING = "merging"
    MERGED = "merged"
    STOPPED = "stopped"


class BuildState(StrEnum):
    RUNNING = "running"
    PAUSED = "paused"
    FINISHED = "finished"
    STUCK = "stuck"


#: Parts holding a session or a worktree mid-flight: these count toward
#: ``max_parallel``. ``passed`` parts only wait for their (quick) merge.
ACTIVE = frozenset(
    {
        PartState.BUILDING,
        PartState.BUILT,
        PartState.CHECKING,
        PartState.CHECK_FAILED,
        PartState.MERGING,
    }
)


_ON = ("1", "on", "true", "yes")

#: Sent to each stopped build session when the owner says go on.
GO_ON_PROMPT = (
    "▶️ the owner stopped this build for a while and has now said go on. Your turn was cut off: "
    "read ULTRABUILD-PROGRESS.md and `git status`, then carry on exactly where you were."
)


def _env_int(name: str, default: int, *, low: int = 1, high: int = 1000) -> int:
    raw = os.getenv(name, "").strip()
    if not raw.isdigit():
        return default
    return max(low, min(high, int(raw)))


def _env_on(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in ("1", "on", "true", "yes")


@dataclass
class UltrabuildConfig:
    """Instance settings, all from the environment and off by default."""

    enabled: bool = False
    max_parallel: int = DEFAULT_MAX_PARALLEL
    max_check_rounds: int = DEFAULT_MAX_CHECK_ROUNDS
    worktree_root: str = ""
    builder_backend: str = "claude"
    builder_model: str = "opus"
    checker_backend: str = "claude"
    checker_model: str = "opus"
    alerts_channel_id: int | None = None
    #: A session that has not reported for this long gets one reminder; at
    #: ``stop_minutes`` (counted from the same start) its part stops (an alert,
    #: not an endless wait). ``stop_minutes`` not after the reminder = twice it.
    part_timeout_minutes: int = DEFAULT_PART_MINUTES
    #: Builders read the lessons file and a finished build adds 1-3 lessons to it
    #: (``ultrabuild_lessons``). Off unless CCDB_ULTRABUILD_LESSONS is on.
    lessons: bool = False
    lessons_file: str = ""
    #: Quiet builds (``CCDB_ULTRABUILD_QUIET=on``): part, checker and merge sessions
    #: run hidden (no Discord thread, transcript in the build folder) and progress
    #: shows as a Builds note on the project's Deck tab (``CCDB_DECK_HOME``).
    quiet: bool = False
    deck_home: str = ""
    stop_minutes: int = 0
    #: Builds with at least this many parts end with one whole-thing try by a
    #: checker on the merged build branch before they count as finished (0 = off).
    final_try_parts: int = 0
    #: When a part stops, the parts that wait for it (``after``) stop too.
    stop_dependants: bool = False
    #: Parts whose goal is something the owner looks at build a small try-it version
    #: first and may hand in a screenshot.
    try_first: bool = False

    def stop_after(self) -> int:
        """Minutes of silence after which a part stops (always after the reminder)."""
        if self.stop_minutes > self.part_timeout_minutes:
            return self.stop_minutes
        return self.part_timeout_minutes * 2

    @classmethod
    def from_env(cls) -> UltrabuildConfig:
        remind = _env_int(
            "CCDB_ULTRABUILD_REMIND_MINUTES",
            _env_int("CCDB_ULTRABUILD_PART_MINUTES", DEFAULT_PART_MINUTES, low=5, high=10080),
            low=5,
            high=10080,
        )
        stop = _env_int("CCDB_ULTRABUILD_STOP_MINUTES", 0, low=5, high=20160)
        alerts = os.getenv("CCDB_ALERTS_CHANNEL_ID", "").strip()
        root = os.path.expanduser(os.getenv("CCDB_ULTRABUILD_WORKTREE_ROOT", "").strip()) or str(
            Path.home() / ".local" / "state" / "ccdb" / "ultrabuild"
        )
        return cls(
            enabled=_env_on("CCDB_ULTRABUILD"),
            max_parallel=_env_int("CCDB_ULTRABUILD_MAX_PARALLEL", DEFAULT_MAX_PARALLEL, high=50),
            max_check_rounds=_env_int(
                "CCDB_ULTRABUILD_CHECK_ROUNDS", DEFAULT_MAX_CHECK_ROUNDS, high=10
            ),
            worktree_root=root,
            builder_backend=os.getenv("CCDB_ULTRABUILD_BACKEND", "").strip() or "claude",
            builder_model=os.getenv("CCDB_ULTRABUILD_MODEL", "").strip() or "opus",
            checker_backend=os.getenv("CCDB_ULTRABUILD_CHECKER_BACKEND", "").strip() or "claude",
            checker_model=os.getenv("CCDB_ULTRABUILD_CHECKER_MODEL", "").strip() or "opus",
            alerts_channel_id=int(alerts) if alerts.isdigit() else None,
            part_timeout_minutes=remind,
            stop_minutes=stop if stop > remind else remind * 2,
            final_try_parts=_env_int("CCDB_ULTRABUILD_FINAL_TRY_PARTS", 0, low=0, high=MAX_PARTS),
            stop_dependants=_env_on("CCDB_ULTRABUILD_STOP_DEPENDANTS"),
            try_first=_env_on("CCDB_ULTRABUILD_TRY_FIRST"),
            lessons=os.getenv("CCDB_ULTRABUILD_LESSONS", "").strip().lower() in _ON,
            lessons_file=os.path.expanduser(os.getenv("CCDB_ULTRABUILD_LESSONS_FILE", "").strip()),
            quiet=os.getenv("CCDB_ULTRABUILD_QUIET", "").strip().lower()
            in ("1", "on", "true", "yes"),
            deck_home=os.path.expanduser(os.getenv("CCDB_DECK_HOME", "").strip()),
        )


@dataclass
class Part:
    name: str
    goal: str
    works_when: list[str]
    cards: list[str] = field(default_factory=list)
    after: list[str] = field(default_factory=list)
    state: str = PartState.WAITING
    thread_id: int | None = None
    check_thread_id: int | None = None
    merge_thread_id: int | None = None
    branch: str = ""
    worktree: str = ""
    rounds: int = 0
    note: str = ""
    proof: str = ""
    surprise_cards: list[str] = field(default_factory=list)
    #: the owner's answer when a stopped part was resumed (goes into its next brief).
    answer: str = ""
    #: The commit the checker checked; that commit (not the branch tip) is merged.
    checked_sha: str = ""
    #: When the part entered its current session state, and whether the silent
    #: session was already reminded once.
    since: str = ""
    nudged: bool = False
    #: The stopped part this one waits for: it stopped with it, goes on with it.
    blocked_by: str = ""
    #: Something the owner looks at: build a small try-it version first.
    try_first: bool = False
    #: A screenshot of the try-it version (absolute path), when one exists.
    screenshot: str = ""
    #: Per-session report tokens: a report must carry its session's own token,
    #: so a builder cannot pass its own check. Never shown by ``public()``.
    token: str = ""
    check_token: str = ""
    merge_token: str = ""
    #: When the part first started building, and when it was done or stopped
    #: (its minutes on the Deck's Builds note and in ``GET /api/builds``).
    started_at: str = ""
    ended_at: str = ""


@dataclass
class Build:
    id: str
    title: str
    project_dir: str
    planning_thread_id: int
    parts: list[Part]
    base: str = ""
    key: str | None = None
    user_id: int | None = None
    channel_id: int | None = None
    max_parallel: int = DEFAULT_MAX_PARALLEL
    budget_runs: int | None = None
    runs_used: int = 0
    go_live: str = "ask"
    rules: str = ""
    state: str = BuildState.RUNNING
    branch: str = ""
    merge_worktree: str = ""
    created_at: str = ""
    #: When it finished, and every failed check over the whole build (part
    #: ``rounds`` reset on a resume): what the lessons scorer compares.
    finished_at: str = ""
    fix_rounds: int = 0
    alerted: list[str] = field(default_factory=list)
    events: list[str] = field(default_factory=list)
    #: The whole-thing try on the merged build branch: "" (not yet), "checking",
    #: "passed" or "failed"; its session works like a part's (token, reminder).
    final: str = ""
    final_thread_id: int | None = None
    final_token: str = ""
    final_since: str = ""
    final_nudged: bool = False
    final_note: str = ""
    final_proof: str = ""
    #: the owner said stop: paused by them (not by the budget), sessions stopped, work kept.
    held: bool = False
    #: The state it had when he said stop (go on puts it back: a build paused at its
    #: budget stays paused, its running sessions carry on).
    held_from: str = ""

    def part(self, name: str) -> Part | None:
        return next((p for p in self.parts if p.name == name), None)

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for p in self.parts:
            out[p.state] = out.get(p.state, 0) + 1
        return out

    def public(self) -> dict[str, Any]:
        data = asdict(self)
        data["counts"] = self.counts()
        data["planning_thread_id"] = str(self.planning_thread_id)
        data.pop("final_token", None)
        for part in data["parts"]:
            for secret in ("token", "check_token", "merge_token"):
                part.pop(secret, None)
        return data

    @classmethod
    def from_json(cls, raw: str) -> Build:
        data = json.loads(raw)
        parts = [Part(**p) for p in data.pop("parts")]
        return cls(parts=parts, **data)


class BuildBridge(Protocol):
    """What the engine needs from Discord and the session machinery."""

    async def start_session(
        self,
        *,
        build: Build,
        title: str,
        prompt: str,
        working_dir: str,
        backend: str,
        model: str,
    ) -> int: ...

    async def message_session(self, thread_id: int, prompt: str) -> None: ...

    async def close_session(self, thread_id: int, wrap_up: str) -> None: ...

    async def notice(self, thread_id: int, text: str) -> None: ...

    async def alert(self, text: str, *, user_id: int | None) -> bool: ...

    async def set_jog(self, thread_id: int, now: str) -> None: ...


@dataclass
class MergeResult:
    ok: bool
    detail: str = ""


class BuildGit(Protocol):
    def resolve_base(self, project_dir: str, base: str) -> str: ...

    def add_worktree(self, project_dir: str, branch: str, path: str, start: str) -> None: ...

    def merge(self, worktree: str, branch: str, ref: str) -> MergeResult: ...

    def is_merged(self, worktree: str, ref: str) -> bool: ...


class _Store(Protocol):
    async def get(self, key: str, *, default: str | None = None) -> str | None: ...

    async def set(self, key: str, value: str) -> None: ...


def _clean(value: object, limit: int) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(value.split())[:limit]


def _clean_list(value: object, *, name: str) -> tuple[list[str], str | None]:
    if value is None:
        return [], None
    if not isinstance(value, list) or len(value) > MAX_LIST_ITEMS:
        return [], f"{name} must be a list of at most {MAX_LIST_ITEMS} lines"
    out = [_clean(v, MAX_ITEM_CHARS) for v in value]
    if any(not v for v in out):
        return [], f"{name} lines must be non-empty text"
    return out, None


def _positive_int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value > 0:
        return value
    if isinstance(value, str) and value.isdigit() and int(value) > 0:
        return int(value)
    return None


def _has_cycle(parts: list[Part]) -> bool:
    deps = {p.name: set(p.after) for p in parts}
    done: set[str] = set()
    while deps:
        ready = [n for n, d in deps.items() if d <= done]
        if not ready:
            return True
        for n in ready:
            done.add(n)
            del deps[n]
    return False


def parse_build_request(data: object, config: UltrabuildConfig) -> tuple[Build | None, str | None]:
    """Validate a ``POST /api/builds`` body into a new :class:`Build`."""
    if not isinstance(data, dict):
        return None, "body must be a JSON object"
    title = _clean(data.get("title"), MAX_TITLE_CHARS)
    if not title:
        return None, "title is required (the plan's name in plain words)"
    project_dir = data.get("project_dir")
    if not isinstance(project_dir, str) or not os.path.isabs(project_dir):
        return None, "project_dir must be an absolute path"
    if not os.path.isdir(project_dir):
        return None, "project_dir does not exist"
    planning = _positive_int(data.get("planning_thread_id"))
    if planning is None:
        return None, "planning_thread_id is required (the session that answered the build card)"
    raw_parts = data.get("parts")
    if not isinstance(raw_parts, list) or not 1 <= len(raw_parts) <= MAX_PARTS:
        return None, f"parts must be a list of 1 to {MAX_PARTS} parts"
    parts: list[Part] = []
    for raw in raw_parts:
        if not isinstance(raw, dict):
            return None, "each part must be an object"
        name = raw.get("name")
        if not isinstance(name, str) or not PART_NAME_RE.match(name):
            return None, "part names are lowercase letters, digits and dashes (max 40)"
        if any(p.name == name for p in parts):
            return None, f"part name {name!r} is used twice"
        goal = _clean(raw.get("goal"), MAX_ITEM_CHARS)
        if not goal:
            return None, f"part {name!r} needs a goal"
        works_when, err = _clean_list(raw.get("works_when"), name="works_when")
        if err:
            return None, f"part {name!r}: {err}"
        if not works_when:
            return None, f"part {name!r} needs works_when lines: it is checked against them"
        cards, err = _clean_list(raw.get("cards"), name="cards")
        if err:
            return None, f"part {name!r}: {err}"
        after, err = _clean_list(raw.get("after"), name="after")
        if err:
            return None, f"part {name!r}: {err}"
        try_first = raw.get("try_first")
        if not isinstance(try_first, bool):
            try_first = config.try_first and bool(LOOKS_RE.search(goal))
        parts.append(
            Part(
                name=name,
                goal=goal,
                works_when=works_when,
                cards=cards,
                after=after,
                try_first=try_first,
            )
        )
    names = {p.name for p in parts}
    for p in parts:
        unknown = [a for a in p.after if a not in names or a == p.name]
        if unknown:
            return None, f"part {p.name!r} waits for unknown part(s): {', '.join(unknown)}"
    if _has_cycle(parts):
        return None, "the build order has a loop (parts wait for each other)"
    max_parallel = config.max_parallel
    if data.get("max_parallel") is not None:
        asked = _positive_int(data.get("max_parallel"))
        if asked is None:
            return None, "max_parallel must be a positive whole number"
        max_parallel = min(asked, config.max_parallel)
    budget = None
    if data.get("budget_runs") is not None:
        budget = _positive_int(data.get("budget_runs"))
        if budget is None:
            return None, "budget_runs must be a positive whole number or null (unlimited)"
    go_live = data.get("go_live", "ask")
    if go_live not in ("ask", "plan"):
        return None, 'go_live must be "ask" (client work, default) or "plan" (their own project)'
    key = data.get("key")
    if key is not None and (not isinstance(key, str) or not BUILD_ID_RE.match(key)):
        return None, "key must be lowercase letters, digits and dashes"
    base = data.get("base") or "HEAD"
    if not isinstance(base, str) or not re.match(r"^[A-Za-z0-9._/-]{1,100}$", base):
        return None, "base must be a branch name or commit"
    if base.startswith("-"):
        return None, "base must be a branch name or commit"
    build_id = f"{dt.datetime.now().strftime('%Y%m%d-%H%M')}-{secrets.token_hex(3)}"
    build = Build(
        id=build_id,
        key=key,
        title=title,
        project_dir=os.path.realpath(project_dir),
        planning_thread_id=planning,
        parts=parts,
        base=base,
        user_id=_positive_int(data.get("user_id")),
        channel_id=_positive_int(data.get("channel_id")),
        max_parallel=max_parallel,
        budget_runs=budget,
        go_live=go_live,
        rules=str(data.get("rules") or "")[:MAX_NOTE_CHARS],
        branch=f"ultrabuild/{build_id}/main",
        merge_worktree=os.path.join(config.worktree_root, build_id, "_merge"),
        created_at=dt.datetime.now().isoformat(timespec="seconds"),
    )
    for p in parts:
        p.branch = f"ultrabuild/{build_id}/part-{p.name}"
        p.worktree = os.path.join(config.worktree_root, build_id, p.name)
    return build, None


class UltrabuildEngine:
    """Runs builds: launches parts, routes reports, merges, pauses and alerts."""

    def __init__(
        self,
        store: _Store,
        bridge: BuildBridge,
        git: BuildGit,
        config: UltrabuildConfig,
    ) -> None:
        self.store = store
        self.bridge = bridge
        self.git = git
        self.config = config
        self.now = dt.datetime.now
        self._locks: dict[str, asyncio.Lock] = {}
        self._start_lock = asyncio.Lock()
        # One reminder timer per running build with a session out (see _arm).
        self._timers: dict[str, asyncio.TimerHandle] = {}
        # Quiet builds: one timer per running build that refreshes the Deck minutes.
        self._progress_timers: dict[str, asyncio.TimerHandle] = {}
        self._tasks: set[asyncio.Task[None]] = set()

    # -- storage ---------------------------------------------------------

    async def load(self, build_id: str) -> Build | None:
        if not BUILD_ID_RE.match(build_id):
            return None
        raw = await self.store.get(_BUILD_KEY.format(build_id=build_id))
        if not raw:
            return None
        try:
            return Build.from_json(raw)
        except (ValueError, TypeError, KeyError):
            logger.warning("ultrabuild: unreadable build record %s", build_id)
            return None

    async def _save(self, build: Build) -> None:
        build.events = build.events[-MAX_EVENTS:]
        await self.store.set(
            _BUILD_KEY.format(build_id=build.id), json.dumps(asdict(build), sort_keys=True)
        )

    async def list_builds(self) -> list[Build]:
        raw = await self.store.get(_INDEX_KEY)
        ids = json.loads(raw) if raw else []
        builds = [await self.load(i) for i in reversed(ids)]
        return [b for b in builds if b is not None]

    def _lock(self, build_id: str) -> asyncio.Lock:
        return self._locks.setdefault(build_id, asyncio.Lock())

    def close(self) -> None:
        """Cancel the reminder timers (tests, shutdown)."""
        for handle in [*self._timers.values(), *self._progress_timers.values()]:
            handle.cancel()
        self._timers.clear()
        self._progress_timers.clear()

    # -- API operations --------------------------------------------------

    async def start(self, data: object) -> tuple[int, dict[str, Any]]:
        build, error = parse_build_request(data, self.config)
        if build is None:
            return 400, {"error": error}
        async with self._start_lock:  # a repeated answer must not start it twice
            if build.key:
                existing = await self.store.get(_DEDUPE_KEY.format(key=build.key))
                old = await self.load(existing) if existing else None
                if old is not None:
                    return 200, {"status": "existing", "build": old.public()}
            try:
                base_sha = await asyncio.to_thread(
                    self.git.resolve_base, build.project_dir, build.base
                )
                await asyncio.to_thread(
                    self.git.add_worktree,
                    build.project_dir,
                    build.branch,
                    build.merge_worktree,
                    base_sha,
                )
            except Exception as exc:  # git refuses: not a repo, unknown base, ...
                return 400, {"error": f"could not set up the build branch: {exc}"}
            build.base = base_sha
            await self._save(build)
            raw = await self.store.get(_INDEX_KEY)
            ids = (json.loads(raw) if raw else [])[-(MAX_INDEX - 1) :] + [build.id]
            await self.store.set(_INDEX_KEY, json.dumps(ids))
            if build.key:
                await self.store.set(_DEDUPE_KEY.format(key=build.key), build.id)
        async with self._lock(build.id):
            n = len(build.parts)
            limit = "no usage limit" if build.budget_runs is None else f"{build.budget_runs} runs"
            await self._notice(
                build,
                f"**🏗️ Build started: {build.title}**\n"
                f"{n} part{'s' if n != 1 else ''}, up to {build.max_parallel} at once.\n"
                f"Each part is checked before it counts ({limit}).",
            )
            await self._advance(build)
        return 201, {"status": "started", "build": build.public()}

    async def report(self, build_id: str, data: object) -> tuple[int, dict[str, Any]]:
        if not isinstance(data, dict):
            return 400, {"error": "body must be a JSON object"}
        async with self._lock(build_id):
            build = await self.load(build_id)
            if build is None:
                return 404, {"error": "no such build"}
            kind = data.get("kind")
            if kind == "final":
                status, payload = await self._on_final(build, data)
                if status < 300:
                    await self._advance(build)
                    payload["build"] = build.public()
                return status, payload
            part = build.part(str(data.get("part") or ""))
            if part is None:
                return 404, {"error": "no such part in this build"}
            handler = {
                "built": self._on_built,
                "surprise": self._on_surprise,
                "check": self._on_check,
                "merged": self._on_merged,
            }.get(kind if isinstance(kind, str) else "")
            if handler is None:
                return 400, {
                    "error": 'kind must be "built", "surprise", "check", "merged" or "final"'
                }
            status, payload = await handler(build, part, data)
            if status < 300:
                await self._advance(build)
                payload["build"] = build.public()
            return status, payload

    async def resume(self, build_id: str, data: object) -> tuple[int, dict[str, Any]]:
        if not isinstance(data, dict):
            return 400, {"error": "body must be a JSON object"}
        async with self._lock(build_id):
            build = await self.load(build_id)
            if build is None:
                return 404, {"error": "no such build"}
            if "budget_runs" in data:
                raw = data["budget_runs"]
                budget = None if raw is None else _positive_int(raw)
                if raw is not None and budget is None:
                    return 400, {"error": "budget_runs must be a positive whole number or null"}
                build.budget_runs = budget
            note = _clean(data.get("note"), MAX_NOTE_CHARS)
            name = data.get("part")
            if name:
                part = build.part(str(name))
                if part is None:
                    return 404, {"error": "no such part in this build"}
                if part.state != PartState.STOPPED:
                    return 409, {"error": f"part {part.name} is {part.state}, not stopped"}
                if part.blocked_by:
                    return 409, {
                        "error": f"part {part.name} waits for {part.blocked_by}, which stopped: "
                        f"resume {part.blocked_by} and {part.name} goes on with it"
                    }
                if not self._budget_left(build):
                    return 409, {"error": "the build is at its usage budget; raise budget_runs"}
                if build.state in (BuildState.PAUSED, BuildState.STUCK):
                    build.state = BuildState.RUNNING
                await self._restart_part(build, part, note)
                self._unblock(build, part.name)
            elif build.final == "failed":  # fixed on the build branch: try the whole again
                build.final = ""
                build.final_note = ""
                build.final_thread_id = None
                build.alerted = [a for a in build.alerted if a != "final_failed"]
            if build.state in (BuildState.PAUSED, BuildState.STUCK):
                build.state = BuildState.RUNNING
                build.held = False
                build.held_from = ""
            if build.state == BuildState.RUNNING:
                build.alerted = [a for a in build.alerted if a not in ("paused", "stuck")]
            self._event(build, f"resumed{f' {name}' if name else ''}")
            await self._advance(build)
            return 200, {"status": build.state, "build": build.public()}

    def _live_sessions(self, build: Build) -> list[int]:
        """Every session a part (or the whole-thing try) is working in right now."""
        out = [tid for p in build.parts if (tid := self._session_of(build, p)[0]) is not None]
        if build.final == "checking" and build.final_thread_id is not None:
            out.append(build.final_thread_id)
        return out

    async def hold(self, project_dir: str | None) -> list[str]:
        """The owner said stop: pause every running build of *project_dir* (``None`` = all)
        and stop its sessions' turns. Worktrees, branches and sessions are kept, so
        :meth:`go_on` picks each one up where it was. Returns the paused builds' titles."""
        want = os.path.realpath(project_dir) if project_dir else None
        held: list[str] = []
        for listed in await self.list_builds():
            if want is not None and os.path.realpath(listed.project_dir) != want:
                continue
            async with self._lock(listed.id):
                build = await self.load(listed.id)
                if build is None or build.held or build.state == BuildState.FINISHED:
                    continue
                # A build paused at its budget can still have parts running: stopped too.
                if build.state == BuildState.PAUSED and not self._live_sessions(build):
                    continue
                build.held_from = build.state
                build.state = BuildState.PAUSED
                build.held = True
                self._event(build, "paused: the owner said stop (work kept)")
                stop = getattr(self.bridge, "stop_session", None)
                for thread_id in self._live_sessions(build):
                    if stop is None:
                        break
                    try:
                        await stop(thread_id)
                    except Exception:
                        logger.warning("ultrabuild: could not stop %s", thread_id, exc_info=True)
                await self._advance(build)
                held.append(build.title)
        return held

    async def go_on(self, project_dir: str | None) -> list[str]:
        """Pick up builds the owner stopped (``None`` = all): each stopped session is told to
        carry on where it was. Returns the builds' titles."""
        want = os.path.realpath(project_dir) if project_dir else None
        back: list[str] = []
        for listed in await self.list_builds():
            if want is not None and os.path.realpath(listed.project_dir) != want:
                continue
            async with self._lock(listed.id):
                build = await self.load(listed.id)
                if build is None or not build.held or build.state != BuildState.PAUSED:
                    continue
                build.held = False
                build.state = build.held_from or BuildState.RUNNING
                build.held_from = ""
                self._event(build, "going on: the owner said go on")
                for part in build.parts:
                    if self._session_of(build, part)[0] is not None:
                        self._mark(part)  # its silence clock starts again now
                if build.final == "checking" and build.final_since:
                    build.final_since = self.now().isoformat(timespec="seconds")
                for thread_id in self._live_sessions(build):
                    await self._message(thread_id, GO_ON_PROMPT)
                await self._advance(build)
                back.append(build.title)
        return back

    async def check_timeouts(self, build_id: str) -> None:
        """Remind a silent session once; stop its part after a second silent stretch."""
        async with self._lock(build_id):
            build = await self.load(build_id)
            if build is None or build.state != BuildState.RUNNING:
                return
            remind = dt.timedelta(minutes=self.config.part_timeout_minutes)
            stop_minutes = self.config.stop_after()
            stop = dt.timedelta(minutes=stop_minutes)
            now = self.now()
            for part in build.parts:
                thread, prompt = self._session_of(build, part)
                if thread is None or not part.since:
                    continue
                silent = now - dt.datetime.fromisoformat(part.since)
                if part.nudged:
                    if silent >= stop:
                        await self._stop_part(
                            build,
                            part,
                            f"its {part.state} session sent no report for "
                            f"{stop_minutes} minutes, even after a reminder",
                            [],
                        )
                    continue
                if silent < remind:
                    continue
                if not self._spend(build):
                    break
                part.nudged = True
                self._event(build, f"{part.name}: reminded its silent session")
                if not await self._message(thread, prompt):
                    await self._stop_part(build, part, "its session could not be reached", [])
            if build.state == BuildState.RUNNING:
                await self._final_timeout(build, now, remind, stop, stop_minutes)
            await self._advance(build)

    async def _final_timeout(
        self,
        build: Build,
        now: dt.datetime,
        remind: dt.timedelta,
        stop: dt.timedelta,
        stop_minutes: int,
    ) -> None:
        """The whole-thing checker gets the same reminder and stop as a part."""
        if build.final != "checking" or build.final_thread_id is None or not build.final_since:
            return
        silent = now - dt.datetime.fromisoformat(build.final_since)
        if build.final_nudged:
            if silent >= stop:
                await self._close(build.final_thread_id, "Whole-thing try stopped: no report.")
                build.final = "failed"
                build.final_since = ""
                build.final_thread_id = None
                build.final_note = (
                    f"its checker sent no report for {stop_minutes} minutes, even after a reminder"
                )
            return
        if silent < remind or not self._spend(build):
            return
        build.final_nudged = True
        self._event(build, "whole try: reminded its silent checker")
        if not await self._message(
            build.final_thread_id, final_nudge_prompt(build, self._report_url(build))
        ):
            build.final = "failed"
            build.final_since = ""
            build.final_thread_id = None
            build.final_note = "its checker could not be reached"

    # -- report handlers -------------------------------------------------

    @staticmethod
    def _owns(data: dict[str, Any], thread_id: int | None, token: str) -> bool:
        """The report comes from this session: its thread id and its own token."""
        sent = data.get("token")
        return (
            thread_id is not None
            and _positive_int(data.get("thread_id")) == thread_id
            and bool(token)
            and isinstance(sent, str)
            and secrets.compare_digest(sent, token)
        )

    async def _on_built(
        self, build: Build, part: Part, data: dict[str, Any]
    ) -> tuple[int, dict[str, Any]]:
        if not self._owns(data, part.thread_id, part.token):
            return 403, {"error": "only this part's own session reports it built"}
        if part.state != PartState.BUILDING:
            return 409, {"error": f"part {part.name} is {part.state}, not building"}
        shot = data.get("screenshot")
        if shot not in (None, ""):
            path = self._screenshot_path(build, shot)
            if path is None:
                return 400, {
                    "error": "screenshot must be an existing PNG/JPG/WEBP file (absolute path) "
                    "inside this build's folder"
                }
            part.screenshot = path
        part.state = PartState.BUILT
        part.since = ""
        part.proof = _clean(data.get("proof"), MAX_NOTE_CHARS)
        self._event(build, f"{part.name} built")
        return 200, {"status": "built", "next": "a separate checker checks it now"}

    async def _on_surprise(
        self, build: Build, part: Part, data: dict[str, Any]
    ) -> tuple[int, dict[str, Any]]:
        own = self._owns(data, part.thread_id, part.token) and part.state == PartState.BUILDING
        merge = (
            self._owns(data, part.merge_thread_id, part.merge_token)
            and part.state == PartState.MERGING
        )
        if not (own or merge):
            return 403, {"error": "only this part's working session reports a surprise"}
        cards, err = _clean_list(data.get("cards"), name="cards")
        if err:
            return 400, {"error": err}
        summary = _clean(data.get("summary"), MAX_NOTE_CHARS) or "(no summary)"
        await self._stop_part(build, part, summary, cards)
        return 200, {"status": "stopped", "next": "only this part stops; cards go on the Deck"}

    async def _on_check(
        self, build: Build, part: Part, data: dict[str, Any]
    ) -> tuple[int, dict[str, Any]]:
        if not self._owns(data, part.check_thread_id, part.check_token):
            return 403, {"error": "only this part's checker reports the check"}
        if part.state != PartState.CHECKING:
            return 409, {"error": f"part {part.name} is {part.state}, not checking"}
        verdict = data.get("verdict")
        findings = _clean(data.get("findings"), MAX_NOTE_CHARS)
        if verdict == "pass":
            proof = _clean(data.get("proof"), MAX_NOTE_CHARS)
            if not proof:
                return 400, {"error": "a pass needs proof: the commands run and their output"}
            part.state = PartState.PASSED
            part.since = ""
            part.proof = proof
            part.note = findings
            self._event(build, f"{part.name} passed its check")
            await self._close(part.check_thread_id, f"Checked {part.name}: pass. {proof}")
            await self._close(part.thread_id, f"{part.name} built and passed its check.")
            return 200, {"status": "passed"}
        if verdict != "fail":
            return 400, {"error": 'verdict must be "pass" or "fail"'}
        if not findings:
            return 400, {"error": "a fail needs findings: what does not work yet"}
        part.rounds += 1
        build.fix_rounds += 1
        part.note = findings
        part.since = ""
        await self._close(part.check_thread_id, f"Checked {part.name}: fail. {findings}")
        part.check_thread_id = None
        if part.rounds >= self.config.max_check_rounds:
            await self._stop_part(
                build, part, f"failed its check {part.rounds} times; last findings: {findings}", []
            )
            return 200, {"status": "stopped"}
        part.state = PartState.CHECK_FAILED
        self._event(build, f"{part.name} failed check {part.rounds}")
        return 200, {"status": "check_failed", "next": "the findings go back to the part"}

    async def _on_merged(
        self, build: Build, part: Part, data: dict[str, Any]
    ) -> tuple[int, dict[str, Any]]:
        if not self._owns(data, part.merge_thread_id, part.merge_token):
            return 403, {"error": "only this part's merge session reports the merge"}
        if part.state != PartState.MERGING:
            return 409, {"error": f"part {part.name} is {part.state}, not merging"}
        proof = _clean(data.get("proof"), MAX_NOTE_CHARS)
        if data.get("ok") is not True or not proof:
            reason = _clean(data.get("summary"), MAX_NOTE_CHARS) or "the merge could not be done"
            await self._stop_part(build, part, f"merge failed: {reason}", [])
            return 200, {"status": "stopped"}
        ref = part.checked_sha or part.branch
        try:
            landed = await asyncio.to_thread(self.git.is_merged, build.merge_worktree, ref)
        except Exception:
            landed = False
        if not landed:
            return 409, {"error": f"the checked commit {ref[:12]} is not on {build.branch} yet"}
        part.state = PartState.MERGED
        part.since = ""
        part.ended_at = self._stamp()
        part.proof = proof
        self._event(build, f"{part.name} merged (conflicts solved)")
        await self._close(part.merge_thread_id, f"Merged {part.name}. {proof}")
        return 200, {"status": "merged"}

    async def _on_final(self, build: Build, data: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """The whole-thing try on the merged build branch reports its verdict."""
        if not self._owns(data, build.final_thread_id, build.final_token):
            return 403, {"error": "only the whole-thing checker reports the whole try"}
        if build.final != "checking":
            return 409, {"error": "no whole-thing try is running for this build"}
        verdict = data.get("verdict")
        findings = _clean(data.get("findings"), MAX_NOTE_CHARS)
        proof = _clean(data.get("proof"), MAX_NOTE_CHARS)
        if verdict == "pass":
            if not proof:
                return 400, {"error": "a pass needs proof: the commands run and their output"}
            build.final = "passed"
            build.final_proof = proof
            build.final_since = ""
            self._event(build, "whole try passed")
            await self._close(build.final_thread_id, f"Whole-thing try: pass. {proof}")
            return 200, {"status": "passed"}
        if verdict != "fail":
            return 400, {"error": 'verdict must be "pass" or "fail"'}
        if not findings:
            return 400, {"error": "a fail needs findings: what does not work yet"}
        build.final = "failed"
        build.final_note = findings
        build.final_since = ""
        self._event(build, "whole try failed")
        await self._close(build.final_thread_id, f"Whole-thing try: fail. {findings}")
        build.final_thread_id = None
        return 200, {"status": "failed", "next": "the planning session is told what failed"}

    # -- the pump --------------------------------------------------------

    async def _advance(self, build: Build) -> None:
        """Move every part as far as it can go, then report the build's state.

        Always saves, even when a step fails half way, so sessions already
        started are never forgotten.
        """
        try:
            if build.state == BuildState.RUNNING:
                await self._merge_passed(build)
                for part in build.parts:
                    if build.state != BuildState.RUNNING:
                        break
                    if part.state == PartState.BUILT:
                        await self._start_check(build, part)
                    elif part.state == PartState.CHECK_FAILED:
                        await self._send_fix(build, part)
                await self._launch_ready(build)
            await self._settle(build)
        finally:
            await self._save(build)
            self._arm(build)
            self._arm_progress(build)

    async def _merge_passed(self, build: Build) -> None:
        if any(p.state == PartState.MERGING for p in build.parts):
            return  # one merge at a time in the shared merge worktree
        for part in build.parts:
            if part.state != PartState.PASSED:
                continue
            ref = part.checked_sha or part.branch
            try:
                result = await asyncio.to_thread(
                    self.git.merge, build.merge_worktree, part.branch, ref
                )
            except Exception as exc:
                result = MergeResult(ok=False, detail=str(exc))
            if result.ok:
                part.state = PartState.MERGED
                part.ended_at = self._stamp()
                self._event(build, f"{part.name} merged")
                continue
            if not self._spend(build):
                return
            part.state = PartState.MERGING
            part.note = _clean(result.detail, MAX_NOTE_CHARS)
            part.merge_token = secrets.token_urlsafe(12)
            self._mark(part)
            thread = await self._start(
                build,
                part,
                kind="merge",
                prompt=merge_prompt(build, part, self._report_url(build)),
                working_dir=build.merge_worktree,
                checker=False,
            )
            if thread is None:
                continue
            part.merge_thread_id = thread
            self._event(build, f"{part.name} merge conflict: merge session started")
            return

    async def _launch_ready(self, build: Build) -> None:
        merged = {p.name for p in build.parts if p.state == PartState.MERGED}
        for part in build.parts:
            active = sum(1 for p in build.parts if p.state in ACTIVE)
            if active >= build.max_parallel:
                return
            if part.state != PartState.WAITING or not set(part.after) <= merged:
                continue
            if not self._spend(build):
                return
            if not os.path.isdir(part.worktree):  # a resumed part keeps its worktree
                try:
                    start = await asyncio.to_thread(
                        self.git.resolve_base, build.merge_worktree, "HEAD"
                    )
                    await asyncio.to_thread(
                        self.git.add_worktree, build.project_dir, part.branch, part.worktree, start
                    )
                except Exception as exc:
                    build.runs_used -= 1  # nothing ran
                    await self._stop_part(build, part, f"could not make its worktree: {exc}", [])
                    continue
            part.state = PartState.BUILDING
            part.started_at = part.started_at or self._stamp()
            part.ended_at = ""
            part.token = secrets.token_urlsafe(12)
            self._mark(part)
            thread = await self._start(
                build,
                part,
                kind="build",
                prompt=builder_prompt(
                    build, part, self._report_url(build), lessons=self._lessons()
                ),
                working_dir=part.worktree,
                checker=False,
            )
            if thread is not None:
                part.thread_id = thread
                self._event(build, f"{part.name} started")

    async def _start_check(self, build: Build, part: Part) -> None:
        try:
            part.checked_sha = await asyncio.to_thread(self.git.resolve_base, part.worktree, "HEAD")
        except Exception as exc:
            await self._stop_part(build, part, f"could not read its commit: {exc}", [])
            return
        if not self._spend(build):
            return
        part.state = PartState.CHECKING
        part.check_token = secrets.token_urlsafe(12)
        self._mark(part)
        thread = await self._start(
            build,
            part,
            kind="check",
            prompt=checker_prompt(build, part, self._report_url(build)),
            working_dir=part.worktree,
            checker=True,
        )
        if thread is not None:
            part.check_thread_id = thread
            self._event(build, f"{part.name} check {part.rounds + 1} started")

    async def _send_fix(self, build: Build, part: Part) -> None:
        if part.thread_id is None or not self._spend(build):
            return
        part.state = PartState.BUILDING
        self._mark(part)
        if not await self._message(part.thread_id, fix_prompt(build, part)):
            await self._stop_part(build, part, "its session could not be reached for fixes", [])

    async def _restart_part(self, build: Build, part: Part, note: str) -> None:
        """A stopped part goes again after the owner answered its cards."""
        part.surprise_cards = []
        part.rounds = 0
        part.answer = note
        part.check_thread_id = None
        if part.merge_token:  # stopped while merging: merge again
            part.merge_thread_id = None
            part.merge_token = ""
            part.state = PartState.PASSED
            return
        if part.thread_id is None:  # its session never started: start one
            part.state = PartState.WAITING
            return
        self._spend(build)
        part.state = PartState.BUILDING
        part.ended_at = ""
        self._mark(part)
        if not await self._message(part.thread_id, resume_part_prompt(build, part, note)):
            part.thread_id = None
            part.state = PartState.WAITING  # start a fresh session in its worktree

    async def _stop_part(self, build: Build, part: Part, reason: str, cards: list[str]) -> None:
        part.state = PartState.STOPPED
        part.since = ""
        part.ended_at = self._stamp()
        part.note = reason
        part.surprise_cards = cards
        self._event(build, f"{part.name} stopped: {reason[:120]}")
        blocked = self._block_dependants(build, part) if self.config.stop_dependants else []
        also = f"Also stopped, they need it: {', '.join(blocked)}.\n" if blocked else ""
        if part.check_thread_id is not None:
            await self._close(part.check_thread_id, f"{part.name} stopped: {reason[:200]}")
            part.check_thread_id = None
        if part.merge_thread_id is not None:  # frees the shared merge worktree
            await self._close(part.merge_thread_id, f"merge of {part.name} stopped: {reason[:200]}")
        # The owner, 5 Dec: build messages only when a part needs them (or passes, or the build
        # finishes). A stop with no question for them is fixed by the planning chat quietly.
        if cards:
            await self._alert(
                build,
                f"**⚠️ {build.title}: {part.name} needs your answer**\n"
                f"Why: {reason[:200]}\n"
                f"{also}"
                "The other parts keep going.\n"
                "Your planning chat asks you there.",
            )
        await self._wake_planning(build, stopped_prompt(build, part))

    def _block_dependants(self, build: Build, root: Part) -> list[str]:
        """Stop every waiting part that needs ``root`` (directly or further down)."""
        needs = {root.name}
        blocked: list[str] = []
        grew = True
        while grew:
            grew = False
            for p in build.parts:
                if p.state == PartState.WAITING and needs & set(p.after):
                    p.state = PartState.STOPPED
                    p.blocked_by = root.name
                    p.note = f"waits for {root.name}, which stopped"
                    needs.add(p.name)
                    blocked.append(p.name)
                    grew = True
        for name in blocked:
            self._event(build, f"{name} stopped: waits for {root.name}")
        return blocked

    def _unblock(self, build: Build, root: str) -> None:
        """The parts stopped with ``root`` go on with it (they wait their turn)."""
        for p in build.parts:
            if p.state == PartState.STOPPED and p.blocked_by == root:
                p.state = PartState.WAITING
                p.blocked_by = ""
                p.note = ""

    def _final_due(self, build: Build) -> bool:
        need = self.config.final_try_parts
        return need > 0 and len(build.parts) >= need and build.final != "passed"

    async def _final_step(self, build: Build) -> None:
        """All parts merged: start the whole-thing try, or report that it failed."""
        if build.state != BuildState.RUNNING or build.final == "checking":
            return
        if build.final == "failed":
            build.state = BuildState.STUCK
            if await self._alert_once(
                build,
                "final_failed",
                f"🛑 Build {build.title}: the whole-thing try failed "
                f"({build.final_note[:200]}). All parts are merged; it needs a fix first.",
            ):
                await self._wake_planning(build, final_failed_prompt(build))
            return
        if not self._spend(build):
            return
        build.final = "checking"
        build.final_token = secrets.token_urlsafe(12)
        build.final_since = self.now().isoformat(timespec="seconds")
        build.final_nudged = False
        try:
            build.final_thread_id = await self.bridge.start_session(
                build=build,
                title=f"whole try ({build.title})"[:100],
                prompt=final_prompt(build, self._report_url(build)),
                working_dir=build.merge_worktree,
                backend=self.config.checker_backend,
                model=self.config.checker_model,
            )
        except Exception as exc:
            logger.warning("ultrabuild: could not start the whole try for %s", build.id)
            build.runs_used = max(0, build.runs_used - 1)
            build.final = "failed"
            build.final_since = ""
            build.final_note = f"could not start its session: {exc}"
            await self._final_step(build)
            return
        self._event(build, "whole try started on the build branch")

    async def _settle(self, build: Build) -> None:
        counts = build.counts()
        total = len(build.parts)
        merged = counts.get(PartState.MERGED, 0)
        all_merged = merged == total and build.state != BuildState.FINISHED
        if all_merged and self._final_due(build):
            await self._final_step(build)
        if all_merged and not self._final_due(build):
            build.state = BuildState.FINISHED
            build.finished_at = self.now().isoformat(timespec="seconds")
            self._event(build, "finished")
            await self._alert_once(
                build,
                "finished",
                f"**✅ Build finished: {build.title}**\n"
                f"All {total} parts are built and checked.\n"
                "Your planning chat puts it together now.",
            )
            await self._wake_planning(
                build, finished_prompt(build, lessons_cmd=self._lessons_cmd())
            )
        elif build.state == BuildState.PAUSED and not build.held:
            if await self._alert_once(
                build,
                "paused",
                f"**⏸️ Build paused: {build.title}**\n"
                f"It reached its usage limit ({build.runs_used} runs).\n"
                f"{merged} of {total} parts done.\n"
                "Your planning chat asks you how to go on.",
            ):
                await self._wake_planning(build, paused_prompt(build))
        elif build.state == BuildState.RUNNING:
            moving = (
                any(p.state in ACTIVE or p.state == PartState.PASSED for p in build.parts)
                or self._launchable(build)
                or build.final == "checking"
            )
            if not moving:
                build.state = BuildState.STUCK
                asks = [
                    p.name for p in build.parts if p.state == PartState.STOPPED and p.surprise_cards
                ]
                self._event(build, "stuck")
                if asks:  # never "waiting on your answers" when nothing asks them anything
                    await self._alert_once(
                        build,
                        "stuck",
                        f"**🛑 Build stuck: {build.title}**\n"
                        f"{merged} of {total} parts done.\n"
                        f"Waiting on your answers for: {', '.join(asks)}.",
                    )
        try:
            await self.bridge.set_jog(build.planning_thread_id, self.jog_line(build))
        except Exception:
            logger.warning("ultrabuild: Jog update failed for build %s", build.id, exc_info=True)
        await self._show_progress(build)

    def progress(self, build: Build) -> str:
        """How the build is going, in short plain lines (the Deck's Builds note)."""
        return progress_note(build, self.now())

    async def _show_progress(self, build: Build) -> None:
        show = getattr(self.bridge, "show_progress", None)  # optional for other bridges
        if show is None:
            return
        try:
            await show(build, self.progress(build))
        except Exception:
            logger.warning("ultrabuild: progress update failed for build %s", build.id)

    async def refresh_progress(self, build_id: str) -> None:
        """Refresh the minutes on the Deck while no session reports."""
        async with self._lock(build_id):
            build = await self.load(build_id)
            if build is None:
                return
            await self._show_progress(build)
            self._arm_progress(build)

    def _launchable(self, build: Build) -> bool:
        merged = {p.name for p in build.parts if p.state == PartState.MERGED}
        return any(
            p.state == PartState.WAITING and set(p.after) <= merged for p in build.parts
        ) and self._budget_left(build)

    def jog_line(self, build: Build) -> str:
        c = build.counts()
        total = len(build.parts)
        done = c.get(PartState.MERGED, 0)
        if build.state == BuildState.FINISHED:
            return f"Build {build.title} finished: all {total} parts built and checked."
        if build.state == BuildState.PAUSED and build.held:
            return f"Build {build.title} stopped by you, work kept: {done} of {total} parts done."
        if build.state == BuildState.PAUSED:
            return f"Build {build.title} paused at its usage limit: {done} of {total} parts done."
        if build.final == "checking":
            return f"Build {build.title} building: all {total} parts done, trying the whole thing."
        if build.final == "failed":
            return f"Build {build.title} stuck: all {total} parts done, the whole-thing try failed."
        busy = sum(c.get(s, 0) for s in (PartState.BUILDING, PartState.CHECK_FAILED))
        checking = sum(c.get(s, 0) for s in (PartState.BUILT, PartState.CHECKING))
        bits = [f"{done} of {total} parts done"]
        if busy:
            bits.append(f"{busy} building")
        if checking:
            bits.append(f"{checking} being checked")
        if c.get(PartState.STOPPED):
            bits.append(f"{c[PartState.STOPPED]} stopped with questions")
        verb = "stuck" if build.state == BuildState.STUCK else "building"
        return f"Build {build.title} {verb}: {', '.join(bits)}."

    # -- helpers ---------------------------------------------------------

    def _stamp(self) -> str:
        return self.now().isoformat(timespec="seconds")

    def _arm_progress(self, build: Build) -> None:
        """Quiet builds: refresh the Deck's minutes every few minutes while running."""
        old = self._progress_timers.pop(build.id, None)
        if old is not None:
            old.cancel()
        if not self.config.quiet or build.state != BuildState.RUNNING:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        def fire(build_id: str = build.id) -> None:
            task = loop.create_task(self.refresh_progress(build_id))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)

        self._progress_timers[build.id] = loop.call_later(PROGRESS_REFRESH_SECONDS, fire)

    def _session_of(self, build: Build, part: Part) -> tuple[int | None, str]:
        """The session a part is waiting on right now, and its reminder."""
        url = self._report_url(build)
        if part.state == PartState.BUILDING:
            return part.thread_id, nudge_prompt(build, part, "built", url)
        if part.state == PartState.CHECKING:
            return part.check_thread_id, nudge_prompt(build, part, "check", url)
        if part.state == PartState.MERGING:
            return part.merge_thread_id, nudge_prompt(build, part, "merged", url)
        return None, ""

    def _mark(self, part: Part) -> None:
        part.since = self.now().isoformat(timespec="seconds")
        part.nudged = False

    def _arm(self, build: Build) -> None:
        """One timer per build for its next silent-session check (none when idle)."""
        old = self._timers.pop(build.id, None)
        if old is not None:
            old.cancel()
        if build.state != BuildState.RUNNING:
            return
        remind = dt.timedelta(minutes=self.config.part_timeout_minutes)
        stop = dt.timedelta(minutes=self.config.stop_after())
        dues = [
            dt.datetime.fromisoformat(p.since) + (stop if p.nudged else remind)
            for p in build.parts
            if p.since and self._session_of(build, p)[0] is not None
        ]
        if build.final == "checking" and build.final_since and build.final_thread_id:
            dues.append(
                dt.datetime.fromisoformat(build.final_since)
                + (stop if build.final_nudged else remind)
            )
        if not dues:
            return
        due = min(dues)
        delay = max(1.0, (due - self.now()).total_seconds() + 1)
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        def fire(build_id: str = build.id) -> None:
            task = loop.create_task(self.check_timeouts(build_id))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)

        self._timers[build.id] = loop.call_later(delay, fire)

    async def _start(
        self,
        build: Build,
        part: Part,
        *,
        kind: str,
        prompt: str,
        working_dir: str,
        checker: bool,
    ) -> int | None:
        """Start a session; a failure stops only this part (never loses the build)."""
        try:
            return await self.bridge.start_session(
                build=build,
                title=f"{kind} {part.name} ({build.title})"[:100],
                prompt=prompt,
                working_dir=working_dir,
                backend=self.config.checker_backend if checker else self.config.builder_backend,
                model=self.config.checker_model if checker else self.config.builder_model,
            )
        except Exception as exc:
            logger.warning("ultrabuild: could not start %s session for %s", kind, part.name)
            build.runs_used = max(0, build.runs_used - 1)
            await self._stop_part(build, part, f"could not start its {kind} session: {exc}", [])
            return None

    async def _message(self, thread_id: int, prompt: str) -> bool:
        try:
            await self.bridge.message_session(thread_id, prompt)
            return True
        except Exception:
            logger.warning("ultrabuild: could not message thread %s", thread_id, exc_info=True)
            return False

    def _budget_left(self, build: Build) -> bool:
        return build.budget_runs is None or build.runs_used < build.budget_runs

    def _spend(self, build: Build) -> bool:
        """Take one run from the budget, or pause the build at its limit."""
        if self._budget_left(build):
            build.runs_used += 1
            return True
        if build.state == BuildState.RUNNING:
            build.state = BuildState.PAUSED
            self._event(build, "paused at the usage budget")
        return False

    async def _close(self, thread_id: int | None, wrap_up: str) -> None:
        if thread_id is None:
            return
        try:
            await self.bridge.close_session(thread_id, wrap_up[:MAX_NOTE_CHARS])
        except Exception:
            logger.warning("ultrabuild: could not close thread %s", thread_id, exc_info=True)

    async def _notice(self, build: Build, text: str) -> None:
        try:
            await self.bridge.notice(build.planning_thread_id, text)
        except Exception:
            logger.warning("ultrabuild: notice failed for build %s", build.id, exc_info=True)

    async def _wake_planning(self, build: Build, prompt: str) -> None:
        if not await self._message(build.planning_thread_id, prompt):
            await self._notice(build, prompt[:1500])

    async def _alert_once(self, build: Build, key: str, text: str) -> bool:
        """Alert once per key (finished, stuck, paused); True when it alerted now."""
        if key in build.alerted:
            return False
        build.alerted.append(key)
        await self._alert(build, text)
        return True

    async def _alert(self, build: Build, text: str) -> None:
        try:
            sent = await self.bridge.alert(text, user_id=build.user_id)
        except Exception:
            logger.warning("ultrabuild: alert failed for build %s", build.id, exc_info=True)
            sent = False
        if not sent:  # no Alerts channel: the planning thread still hears it
            await self._notice(build, text)

    def _event(self, build: Build, text: str) -> None:
        stamp = self.now().strftime("%H:%M")
        build.events.append(f"{stamp} {text}")

    def _lessons_path(self) -> Path:
        return Path(self.config.lessons_file) if self.config.lessons_file else LESSONS_FILE

    def _lessons(self) -> list[str]:
        """The lessons builders read, when lessons are on (an unreadable file: none)."""
        if not self.config.lessons:
            return []
        try:
            return active_lessons(self._lessons_path())
        except OSError:
            logger.warning("ultrabuild: lessons file unreadable", exc_info=True)
            return []

    def _lessons_cmd(self) -> str:
        if not self.config.lessons:
            return ""
        script = Path(__file__).resolve().parents[1] / "scripts" / "ultrabuild_lessons.py"
        return (
            f"python3 {shlex.quote(str(script))} --lessons {shlex.quote(str(self._lessons_path()))}"
        )

    @staticmethod
    def _screenshot_path(build: Build, value: object) -> str | None:
        """An existing picture file inside this build's folder, or None."""
        if not isinstance(value, str) or not os.path.isabs(value) or "\x00" in value:
            return None
        path = os.path.realpath(value)
        root = os.path.realpath(os.path.dirname(build.merge_worktree))
        if not path.lower().endswith(SCREENSHOT_SUFFIXES) or not os.path.isfile(path):
            return None
        if os.path.commonpath([path, root]) != root:
            return None
        return path

    def _report_url(self, build: Build) -> str:
        return f"$CCDB_API_URL/api/builds/{build.id}/report"
