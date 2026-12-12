"""Ultrabuild sessions with no Discord thread (``CCDB_ULTRABUILD_QUIET=on``).

Part, checker and merge sessions run as plain CLI runs: the same runner a chat
session uses (built by the bot's ``BackendFactory``), but nothing is posted to
Discord. Each session gets a made-up id in place of a thread id; the runner puts
it in the child's ``DISCORD_THREAD_ID``, so the brief's report command works
unchanged. Ids sit far below any real Discord id (snowflakes are 17+ digits), so
the two never mix.

A session keeps a plain transcript and a small record (backend, model, folder,
CLI session id) in the build's own folder, ``<worktree root>/<build>/sessions/``.
A message while a turn runs waits for it; a message afterwards resumes the same
conversation, also after a bot restart (the record is read back).
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import json
import logging
import os
import re
import secrets
import time
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .backend_settings import NO_EFFORT

logger = logging.getLogger(__name__)

#: Made-up ids are 15 digits: never a Discord snowflake, still a positive int.
ID_LOW = 10**14
ID_HIGH = 10**15

#: How many accepted piece ids a session remembers.
MAX_ACCEPTED = 500

#: ``make_runner(backend, model, session id, working dir)`` → a fresh runner.
RunnerMaker = Callable[[str, str, int, str], Any]


def is_headless_id(value: int) -> bool:
    return ID_LOW <= value < ID_HIGH


def _slug(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:50] or "session"


@dataclass
class _Session:
    id: int
    title: str
    backend: str
    model: str
    working_dir: str
    folder: str
    session_id: str | None = None
    #: Thinking level for every turn ("" = the CLI's own default); saved, so a
    #: session picked up again after a restart keeps it.
    effort: str = ""
    closed: bool = False
    queue: list[str] = field(default_factory=list)
    #: Every prompt handed to the CLI (a turn's prompt, words steered into it) that has
    #: no real successful result yet, in order. Saved with each change, never
    #: overwritten: a restart sends exactly these again.
    unanswered: list[str] = field(default_factory=list)
    #: Ids of pieces this session has taken in, saved in the same write as the words,
    #: so the same piece handed over again (a replay after a crash) is skipped.
    accepted: list[str] = field(default_factory=list)

    @property
    def log(self) -> Path:
        return Path(self.folder) / f"{_slug(self.title)}-{self.id}.md"

    @property
    def record(self) -> Path:
        return Path(self.folder) / f"{self.id}.json"


class HeadlessSessions:
    """Start, message and close hidden build sessions."""

    def __init__(
        self,
        make_runner: RunnerMaker,
        *,
        root: str,
        on_idle: Callable[[int], Awaitable[None]] | None = None,
        replay_unanswered: bool = True,
    ) -> None:
        self.make_runner = make_runner
        #: A new turn brings back every earlier prompt that never got a real result
        #: (Ultraplan workers). Off = a new turn starts clean, as build sessions do.
        self.replay_unanswered = replay_unanswered
        self.root = root
        #: Called when a session's turns run out (not when it is restarted).
        self.on_idle = on_idle
        self._sessions: dict[int, _Session] = {}
        self._tasks: dict[int, asyncio.Task[None]] = {}
        self._runners: dict[int, Any] = {}
        self._seen: dict[int, float] = {}
        self._errors: dict[int, str] = {}

    def owns(self, session: int) -> bool:
        return is_headless_id(session)

    def new_id(self) -> int:
        """A fresh session id, so a caller can save it before :meth:`start` runs."""
        sid = ID_LOW + secrets.randbelow(ID_HIGH - ID_LOW)
        while sid in self._sessions or self._load(sid) is not None:
            sid = ID_LOW + secrets.randbelow(ID_HIGH - ID_LOW)
        return sid

    async def start(
        self,
        *,
        folder: str,
        title: str,
        prompt: str,
        working_dir: str,
        backend: str,
        model: str,
        sid: int | None = None,
        piece: str | None = None,
        effort: str = "",
    ) -> int:
        """Start a session. With ``sid`` (from :meth:`new_id`) a start retried after a
        crash finds the session it already made and only hands ``piece`` over once."""
        if sid is not None and (self._sessions.get(sid) or self._load(sid)) is not None:
            await self.message(sid, prompt, piece=piece)
            return sid
        os.makedirs(folder, mode=0o700, exist_ok=True)
        if sid is None:
            sid = self.new_id()
        session = _Session(sid, title, backend, model, working_dir, folder, effort=effort)
        # Built now, so a runner that can't be made fails the start (the part stops)
        # instead of leaving a session that never reports.
        runner = self._runner_for(session)
        self._sessions[sid] = session
        stamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
        self._write(session, f"# {title}\n\nStarted {stamp} in {working_dir} ({backend}, {model}).")
        # The record's first write already holds the prompt (and the piece id).
        self._kick(session, prompt, runner, piece=piece)
        return sid

    async def message(self, sid: int, prompt: str, *, piece: str | None = None) -> None:
        """Hand ``prompt`` to the session; a ``piece`` id it has taken before is skipped."""
        session = self._sessions.get(sid) or self._load(sid)
        if session is None:
            raise RuntimeError(f"no hidden session {sid}")
        if session.closed:
            raise RuntimeError(f"hidden session {sid} is closed")
        if piece is not None and piece in session.accepted:
            return
        # A running turn whose runner can be steered takes the words in right away.
        runner = self._runners.get(sid)
        if self.is_running(sid) and runner is not None and hasattr(runner, "steer"):
            # On disk before it reaches the CLI: a kill now still resends it.
            session.unanswered.append(prompt)
            self._accept(session, piece)
            self._save(session)
            try:
                taken = bool(await runner.steer(prompt))
            except Exception:
                logger.warning("hidden session %s: steering failed", sid, exc_info=True)
                taken = False
            if taken:
                stamp = dt.datetime.now().strftime("%H:%M")
                self._write(session, f"## Message {stamp} (into the running job)\n\n{prompt}")
                return
            _drop_last(session.unanswered, prompt)
            session.queue.append(prompt)
            self._save(session)
            if not self.is_running(sid):
                self._kick(session, session.queue.pop(), None)
            return
        self._kick(session, prompt, None, piece=piece)

    def unanswered(self, sid: int) -> list[str]:
        session = self._sessions.get(sid) or self._load(sid)
        return list(session.unanswered) if session is not None else []

    async def resend_unanswered(self, sid: int) -> bool:
        """After a restart: send again, word for word, every prompt that never got a real
        result (then whatever waited behind it). ``False`` when there was none."""
        session = self._sessions.get(sid) or self._load(sid)
        if session is None or session.closed or not session.unanswered or self.is_running(sid):
            return False
        prompts, session.unanswered = list(session.unanswered), []
        session.queue[:0] = prompts[1:]
        self._kick(session, prompts[0], None)
        return True

    def is_running(self, sid: int) -> bool:
        task = self._tasks.get(sid)
        return task is not None and not task.done()

    def last_error(self, sid: int) -> str | None:
        """Why the session's latest turn failed (``None`` when it ended well)."""
        return self._errors.get(sid)

    def last_seen(self, sid: int) -> float | None:
        """When the session last said or did anything (``time.time()``), if known."""
        return self._seen.get(sid)

    async def restart(self, sid: int, prompt: str) -> None:
        """Stop the running turn (its CLI is killed) and resume the session with ``prompt``."""
        session = self._sessions.get(sid) or self._load(sid)
        if session is None:
            raise RuntimeError(f"no hidden session {sid}")
        task = self._tasks.get(sid)
        if task is not None and not task.done():
            runner = self._runners.get(sid)
            if runner is not None and hasattr(runner, "kill"):
                with contextlib.suppress(Exception):
                    await runner.kill()
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        # Words that were waiting for the stopped turn still come after the restart.
        session.closed = False
        if self.replay_unanswered and session.unanswered:
            # The stopped turn never got a result: its exact prompt goes again, in order.
            await self.resend_unanswered(sid)
            return
        self._kick(session, prompt, None)

    async def pause(self, sid: int) -> bool:
        """Stop the running turn (its CLI is killed) and keep its work: the prompt stays
        unanswered and waiting words stay queued, so :meth:`resend_unanswered` or the
        next message picks it back up. ``False`` when nothing was running."""
        task = self._tasks.get(sid)
        if task is None or task.done():
            return False
        runner = self._runners.get(sid)
        if runner is not None and hasattr(runner, "kill"):
            with contextlib.suppress(Exception):
                await runner.kill()
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task
        session = self._sessions.get(sid)
        if session is not None:
            self._write(session, "## Stopped by the owner (work kept)")
        return True

    async def close(self, sid: int, wrap_up: str) -> None:
        """No more turns; a running turn finishes by itself (its report may be in flight)."""
        session = self._sessions.get(sid) or self._load(sid)
        if session is None:
            return
        session.closed = True
        session.queue.clear()
        self._save(session)
        self._write(session, f"## Closed\n\n{wrap_up}")

    async def drain(self) -> None:
        """Wait until no turn runs (tests, shutdown)."""
        while self._tasks:
            await asyncio.gather(*list(self._tasks.values()), return_exceptions=True)

    # -- inside -----------------------------------------------------------

    def _accept(self, session: _Session, piece: str | None) -> None:
        if piece is not None and piece not in session.accepted:
            session.accepted = [*session.accepted, piece][-MAX_ACCEPTED:]

    def _kick(
        self, session: _Session, prompt: str, runner: Any, *, piece: str | None = None
    ) -> None:
        self._accept(session, piece)
        task = self._tasks.get(session.id)
        if task is not None and not task.done():
            session.queue.append(prompt)
            # On disk at once: words accepted for a busy turn survive a restart or kill.
            self._save(session)
            return
        if self.replay_unanswered and session.unanswered:
            # In their order: the oldest prompt still without a result runs first, then the
            # rest of them, then what already waited, and this new prompt last.
            owed, session.unanswered = session.unanswered, []
            session.queue = [*owed[1:], *session.queue, prompt]
            prompt = owed[0]
        session.unanswered = [prompt]
        self._save(session)
        self._tasks[session.id] = asyncio.create_task(self._loop(session, prompt, runner))

    async def _loop(self, session: _Session, prompt: str, runner: Any) -> None:
        next_prompt: str | None = prompt
        try:
            while next_prompt is not None and not session.closed:
                await self._turn(session, next_prompt, runner)
                runner = None
                next_prompt = session.queue.pop(0) if session.queue else None
                if next_prompt is not None:
                    # Off the queue and onto the unanswered list in one save.
                    session.unanswered.append(next_prompt)
                    self._save(session)
        except asyncio.CancelledError:
            if self._tasks.get(session.id) is asyncio.current_task():
                self._tasks.pop(session.id, None)
            raise
        if self._tasks.get(session.id) is asyncio.current_task():
            self._tasks.pop(session.id, None)
        if self.on_idle is not None:
            try:
                await self.on_idle(session.id)
            except Exception:
                logger.warning("hidden session %s: idle hook failed", session.id, exc_info=True)

    async def _turn(self, session: _Session, prompt: str, runner: Any) -> None:
        stamp = dt.datetime.now().strftime("%H:%M")
        self._write(session, f"## Message {stamp}\n\n{prompt}")
        self._errors.pop(session.id, None)
        # This turn's prompt was the last one put on the unanswered list; earlier ones
        # belong to turns that failed and stay until they get their own real result.
        mine = len(session.unanswered) - 1 if session.unanswered[-1:] == [prompt] else None
        try:
            if runner is None:
                runner = self._runner_for(session)
            self._runners[session.id] = runner
            result = _Outcome()
            async for event in runner.run(prompt, session_id=session.session_id):
                if event.session_id and event.session_id != session.session_id:
                    session.session_id = event.session_id
                    self._save(session)
                result.see(event)
                if event.error:
                    # The CLI exited non-zero or timed out: the turn failed.
                    self._errors[session.id] = str(event.error)
                line = _line(event)
                if line:
                    self._write(session, line)
        except Exception as exc:
            logger.warning("ultrabuild: hidden session %s failed a turn", session.id, exc_info=True)
            self._write(session, f"⚠️ The turn failed: {exc}")
            self._errors[session.id] = str(exc) or type(exc).__name__
        else:
            if result.answered:
                # A real, successful result: this turn's prompt and the words it took in
                # are answered. Anything else (error, empty, no result) stays unanswered.
                if mine is not None:
                    session.unanswered = session.unanswered[:mine]
            else:
                self._write(session, "⚠️ No real result: the prompt stays unanswered.")
        finally:
            if self._runners.get(session.id) is runner:
                self._runners.pop(session.id, None)
            # Steered words the CLI never took in come next (not resent twice).
            untaken: Callable[[], list[str]] | None = getattr(runner, "untaken", None)
            if untaken is not None:
                with contextlib.suppress(Exception):
                    taken_back = [str(words) for words in untaken()]
                    for words in taken_back:
                        _drop_last(session.unanswered, words)
                    session.queue[:0] = taken_back
            # Normal end or a cut-off turn: save what is left (a kill never gets here).
            self._save(session)

    def _runner_for(self, session: _Session) -> Any:
        """A fresh runner for ``session``, at the session's own thinking level."""
        runner = self.make_runner(session.backend, session.model, session.id, session.working_dir)
        if session.effort and hasattr(runner, "effort"):
            # NO_EFFORT: no flag at all, even when the factory carries an env effort.
            runner.effort = None if session.effort == NO_EFFORT else session.effort
        return runner

    def _save(self, session: _Session) -> None:
        data = asdict(session)
        try:
            tmp = session.record.with_suffix(".tmp")
            tmp.write_text(json.dumps(data))
            os.replace(tmp, session.record)
        except OSError:
            logger.warning("ultrabuild: could not save hidden session %s", session.id)

    def _load(self, sid: int) -> _Session | None:
        if not is_headless_id(sid):
            return None
        for record in Path(self.root).glob(f"*/sessions/{sid}.json"):
            try:
                data = json.loads(record.read_text())
                # Records from before the unanswered list: fold them in, nothing lost.
                old = [data.pop("inflight", None), *(data.pop("steered", None) or [])]
                session = _Session(**data)
                session.queue = [str(w) for w in session.queue or []]
                session.unanswered = [str(w) for w in session.unanswered or []] + [
                    str(w) for w in old if w
                ]
                session.accepted = [str(w) for w in session.accepted or []]
            except (OSError, ValueError, TypeError):
                continue
            if session.id == sid:
                self._sessions[sid] = session
                return session
        return None

    def _write(self, session: _Session, text: str) -> None:
        self._seen[session.id] = time.time()
        with contextlib.suppress(OSError), session.log.open("a", encoding="utf-8") as fh:
            fh.write(text.rstrip() + "\n\n")


class _Outcome:
    """Did a turn end in a real, successful result? Only a result event with no error,
    after some real output (text or a tool call), with no error anywhere in the turn."""

    def __init__(self) -> None:
        self.output = False
        self.result = False
        self.failed = False

    def see(self, event: Any) -> None:
        from .claude.types import MessageType

        if getattr(event, "is_partial", False):
            return
        if event.error:
            self.failed = True
            return
        kind = getattr(event, "message_type", None)
        if kind == MessageType.ASSISTANT and (
            (event.text or "").strip() or getattr(event, "tool_use", None) is not None
        ):
            self.output = True
        if kind == MessageType.RESULT or event.is_complete:
            self.result = True
            if (event.text or "").strip():
                self.output = True

    @property
    def answered(self) -> bool:
        return self.result and self.output and not self.failed


def _drop_last(items: list[str], value: str) -> None:
    """Remove the last ``value`` from ``items`` (if there)."""
    for n in range(len(items) - 1, -1, -1):
        if items[n] == value:
            del items[n]
            return


def _line(event: Any) -> str:
    """One readable transcript line for a stream event ('' to skip it)."""
    if getattr(event, "is_partial", False):
        return ""
    if event.error:
        return f"⚠️ {event.error}"
    tool = getattr(event, "tool_use", None)
    if tool is not None:
        return f"→ {tool.display_name}"
    if event.is_complete:
        return "— turn finished"
    return event.text or ""
