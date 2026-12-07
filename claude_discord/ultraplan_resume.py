"""After a restart or a crash every Ultraplan job picks back up, one line says which.

The owner (5 Dec 2026, card q340 A, part "resume-work"): he should never have to
notice a restart. Each kind of job keeps its "who is working on what" list on
disk *while* work runs, not only at shutdown, so a hard kill loses nothing:
project workers in ``workers.json`` (busy flag; queued words in each hidden
session's record), sorter hand-offs (a sorter's pieces on their way to the
workers) in the :class:`JobLedger` ``jobs.json``. On start, once Discord is ready,
the bot calls each kind's resumer once; Ultraplan gets one line:
``🔄 Back. Resumed: Acme email, Blue Harbor``. Nothing running means no line.

Sorter jobs (planner decision, 5 Dec: the sorters part owns them) use the hook:
``server.ultraplan_jobs.begin("sorter", key, label, payload)`` when a sort starts,
``.end(key)`` when it is done, and ``server.register_ultraplan_job("sorter", run)``
once at start-up; every sort still open after a restart or a kill is run again
and named in the same line.

A kind registers with :meth:`ResumeBoard.add` (``kind``, an async function that
resumes its open jobs and returns their plain names). One kind failing is logged
and named in the line; the others still resume. No model call.

Off unless ``CCDB_ULTRAPLAN_RESUME=on`` (and ``CCDB_ULTRAPLAN_THREAD_ID`` is set).
Research: design/plan-mode-20261203/research/one-chat-holes.md §6.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

ENV = "CCDB_ULTRAPLAN_RESUME"
_ON = frozenset({"1", "on", "true", "yes"})

#: Resumes one kind's open jobs; returns their plain names ("Acme email").
Resumer = Callable[[], Awaitable[list[str]]]
#: Runs one saved job again after a restart (raises if it could not).
JobRunner = Callable[["Job"], Awaitable[Any]]
#: Posts one line in Ultraplan.
Say = Callable[[str], Awaitable[Any]]


def enabled(env: Mapping[str, str] | None = None) -> bool:
    values = os.environ if env is None else env
    return values.get(ENV, "").strip().lower() in _ON


class Resumed(list[str]):
    """What a resumer picked back up, plus ``failed``: what it could not (yet)."""

    def __init__(self, names: list[str] | None = None, failed: list[str] | None = None) -> None:
        super().__init__(names or [])
        self.failed: list[str] = list(failed or [])


def resumed_line(names: list[str], failed: list[str] | None = None) -> str | None:
    """``🔄 Back. Resumed: A, B`` (each name once, in order); ``None`` when nothing to say."""
    unique = list(dict.fromkeys(n for n in names if n))
    failed = list(dict.fromkeys(failed or []))
    if not unique and not failed:
        return None
    parts = [f"Resumed: {', '.join(unique)}"] if unique else []
    if failed:
        parts.append(f"⚠️ could not resume: {', '.join(failed)}")
    return "🔄 Back. " + ". ".join(parts)


MAX_RECEIPTS = 200


@dataclass
class Job:
    kind: str
    key: str
    label: str
    payload: dict[str, Any] = field(default_factory=dict)
    at: float = 0.0


class JobLedger:
    """Who is working on what, on disk while the work runs (one JSON file, replaced
    atomically on every change), plus receipts so a retry after a restart is answered
    instead of done twice. One bot process writes it; calls never await in between."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._jobs: dict[str, Job] = {}
        self._receipts: dict[str, dict[str, Any]] = {}
        self._load()

    def begin(self, kind: str, key: str, label: str, payload: dict[str, Any]) -> None:
        self._jobs[key] = Job(kind, key, label, payload, time.time())
        self._save()

    def update(self, key: str, payload: dict[str, Any]) -> None:
        job = self._jobs.get(key)
        if job is not None:
            job.payload = payload
            self._save()

    def end(self, key: str) -> None:
        if self._jobs.pop(key, None) is not None:
            self._save()

    def finish(self, key: str, receipt: dict[str, Any]) -> None:
        """End the job and keep its receipt in ONE write: a crash leaves either the open
        job (replayed, each piece once) or the receipt (a retry gets it back)."""
        self._jobs.pop(key, None)
        self._receipts[key] = receipt
        while len(self._receipts) > MAX_RECEIPTS:
            self._receipts.pop(next(iter(self._receipts)))
        self._save()

    def open(self, kind: str) -> list[Job]:
        return sorted((j for j in self._jobs.values() if j.kind == kind), key=lambda j: j.at)

    def receipt(self, key: str) -> dict[str, Any] | None:
        return self._receipts.get(key)

    def set_receipt(self, key: str, result: dict[str, Any]) -> None:
        self._receipts[key] = result
        while len(self._receipts) > MAX_RECEIPTS:
            self._receipts.pop(next(iter(self._receipts)))
        self._save()

    def _save(self) -> None:
        data = {"jobs": [asdict(j) for j in self._jobs.values()], "receipts": self._receipts}
        try:
            self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data), encoding="utf-8")
            os.replace(tmp, self.path)
        except OSError:
            logger.warning("Ultraplan resume: could not save %s", self.path)

    def _load(self) -> None:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            jobs = [Job(**raw) for raw in data.get("jobs", [])]
            receipts = data.get("receipts", {})
        except (OSError, ValueError, TypeError, AttributeError):
            return
        self._jobs = {j.key: j for j in jobs}
        self._receipts = receipts if isinstance(receipts, dict) else {}


class ResumeBoard:
    """Every kind of Ultraplan job that can resume, run once per bot start."""

    def __init__(self, post: Say, *, grace: float = 1.0) -> None:
        self.post = post
        #: How long the line waits for saved jobs to fail at once (so it never claims one
        #: that broke right away); jobs still running then count as picked back up.
        self.grace = grace
        self._kinds: dict[str, Resumer] = {}
        self._jobs: dict[str, tuple[Callable[[], JobLedger], JobRunner]] = {}
        self._running: set[asyncio.Task[None]] = set()
        self._announced = False
        self._done = False

    def add(self, kind: str, resume: Resumer) -> None:
        self._kinds[kind] = resume

    def add_jobs(self, kind: str, ledger: Callable[[], JobLedger], run: JobRunner) -> None:
        """Register a kind of saved job (e.g. the sorters' ``"sorter"``): a job keeps
        itself in the ledger while it runs (:meth:`JobLedger.begin` … ``end``); after a
        restart or a kill each one still open is run again with ``run(job)``, side by
        side (one stuck job never holds up another or the line), ended once that
        returns, and named in the line by its label. One that fails stays saved."""
        self._jobs[kind] = (ledger, run)

    async def wait_jobs(self) -> None:
        """Wait until every resumed saved job has finished (tests, shutdown)."""
        while self._running:
            await asyncio.gather(*list(self._running), return_exceptions=True)

    async def _run_job(self, ledger: Callable[[], JobLedger], run: JobRunner, job: Job) -> None:
        try:
            await run(job)
        except Exception:
            logger.exception("Ultraplan resume: %s job %s failed", job.kind, job.key)
            if self._announced:
                await self._say(
                    f"⚠️ Could not resume: {job.label or job.kind} (kept for the next start)"
                )
            raise
        ledger().end(job.key)

    async def _say(self, line: str) -> None:
        try:
            await self.post(line)
        except Exception:
            logger.warning("Ultraplan resume: could not post %r", line, exc_info=True)

    async def run_once(self) -> list[str]:
        """Resume every kind's open jobs (once) and post the one line."""
        if self._done:
            return []
        self._done = True
        names: list[str] = []
        failed: list[str] = []
        for kind, resume in self._kinds.items():
            try:
                result = await resume()
            except Exception:
                logger.exception("Ultraplan resume: %s could not resume", kind)
                failed.append(kind)
                continue
            names.extend(result)
            failed.extend(getattr(result, "failed", []))
        # Every saved job starts now, each in its own task: none waits for another.
        started: list[tuple[Job, asyncio.Task[None]]] = []
        for kind, (ledger, run) in self._jobs.items():
            try:
                open_jobs = ledger().open(kind)
            except Exception:
                logger.exception("Ultraplan resume: %s jobs unreadable", kind)
                failed.append(kind)
                continue
            for job in open_jobs:
                task = asyncio.create_task(self._run_job(ledger, run, job))
                self._running.add(task)
                task.add_done_callback(self._running.discard)
                task.add_done_callback(lambda t: t.cancelled() or t.exception())
                started.append((job, task))
        if started and self.grace > 0:
            await asyncio.wait([t for _, t in started], timeout=self.grace)
        for job, task in started:
            broke = task.done() and not task.cancelled() and task.exception() is not None
            (failed if broke else names).append(job.label or job.kind)
        self._announced = True
        line = resumed_line(names, failed)
        if line is not None:
            await self._say(line)
        return list(dict.fromkeys(names))
