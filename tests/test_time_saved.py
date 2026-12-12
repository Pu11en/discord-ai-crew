"""Time-saved score: one short weekly score from what the bot already keeps.

Casey (q293 A, q514 A): jobs done and how many needed them, how fast Atlas answers,
how often he corrected or repeated themselves, how long builds took, each beside the
week before the one-chat switch (28 Nov - 4 Dec). The fixture files are written by
the bot's own writers (session database schema, capacity turns, saved builds and the
Ultraplan history) so the score reads exactly what the live bot keeps.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from claude_discord import time_saved as ts
from claude_discord.database.capacity_recovery_repo import (
    CapacityPendingTurnCreate,
    CapacityRecoveryRepository,
)
from claude_discord.database.models import init_db
from claude_discord.database.settings_repo import SettingsRepository
from claude_discord.ultrabuild import Build, Part
from claude_discord.ultraplan_history import RoutingHistory

ROOT = Path(__file__).resolve().parents[1]
ULTRAPLAN = 900_000_000_000_000_001
OLD_CHAT = 900_000_000_000_000_000  # the chat Ultraplan continued from
OTHER_CHAT = 900_000_000_000_000_002

WEEK = dt.date(2026, 12, 9)
BEFORE = dt.date(2026, 11, 28)


def _at(day: dt.date, hour: int, minute: int = 0, second: int = 0) -> dt.datetime:
    """A local wall-clock time (the bot's computer keeps local stamps)."""
    return dt.datetime.combine(day, dt.time(hour, minute, second))


def _stamp(when: dt.datetime) -> str:
    return when.isoformat(timespec="seconds")


class Fixture:
    def __init__(self, tmp: Path) -> None:
        self.db = tmp / "sessions.db"
        self.history_path = tmp / "history.jsonl"
        self.history = RoutingHistory(self.history_path)
        self._turns = 0
        self._builds = 0

    async def open(self) -> None:
        await init_db(str(self.db))
        self.settings = SettingsRepository(str(self.db))
        self.capacity = CapacityRecoveryRepository(str(self.db))
        await self.settings.set(f"continued_in:{OLD_CHAT}", str(ULTRAPLAN))

    async def turn(
        self,
        prompt: str,
        start: dt.datetime,
        seconds: float | None,
        *,
        thread: int = ULTRAPLAN,
    ) -> None:
        """One turn the bot ran; ``seconds`` until its answer (None: never answered)."""
        self._turns += 1
        begin = start.astimezone(dt.UTC)
        await self.capacity.create_pending(
            CapacityPendingTurnCreate(
                turn_key=f"discord:{thread}:{self._turns}",
                frontend="discord",
                thread_id=thread,
                session_id=None,
                prompt_ref=prompt,
                backend="claude",
                model=None,
                fallback_chain=[],
                next_attempt_at=begin,
                expires_at=begin + dt.timedelta(hours=6),
            ),
            now=begin,
        )
        if seconds is not None:
            await self.capacity.accept_once(
                f"discord:{thread}:{self._turns}",
                accepted_result_ref="reply",
                now=begin + dt.timedelta(seconds=seconds),
            )

    async def build(
        self,
        start: dt.datetime,
        hours: float,
        parts: int,
        *,
        asked: int = 0,
        stopped: int = 0,
    ) -> None:
        """A finished build: ``parts`` merged, ``asked`` of them stopped for them."""
        self._builds += 1
        bid = f"2026{start:%m%d}-{start:%H%M}-b{self._builds:05d}"
        done = start + dt.timedelta(hours=hours)
        merged = [
            Part(
                name=f"part-{i}", goal="g", works_when=["w"], state="merged", ended_at=_stamp(done)
            )
            for i in range(parts)
        ]
        held = [
            Part(
                name=f"held-{i}", goal="g", works_when=["w"], state="stopped", ended_at=_stamp(done)
            )
            for i in range(stopped)
        ]
        build = Build(
            id=bid,
            title="t",
            project_dir="/tmp/p",
            planning_thread_id=1,
            parts=merged + held,
            state="finished",
            created_at=_stamp(start),
            finished_at=_stamp(done),
            alerted=[f"ask:part-{i}:question" for i in range(asked)]
            + [f"ask:held-{i}:question" for i in range(stopped)]
            + ["finished"],
        )
        await self.settings.set(f"ultrabuild:build:{bid}", json.dumps(asdict(build)))

    def message(
        self,
        mid: int,
        said: dt.datetime,
        *,
        here: str | None = None,
        again: str | None = None,
    ) -> None:
        """One of their Ultraplan messages as the sorter saved it."""
        pieces = []
        if here is not None:
            pieces.append(
                SimpleNamespace(kind="here", project="here", folder="here", text=here, extra={})
            )
        if again is not None:
            pieces.append(
                SimpleNamespace(
                    kind="repeat", project="said again", folder="deck", text=again, extra={}
                )
            )
        self.history.note_sorted(
            intake_id=mid,
            said_at=said.timestamp(),
            text="words",
            pieces=pieces,
            line="→ x",
            failed=False,
        )

    def correction(self, mid: int, by: int) -> None:
        self.history.note_correction(mid, from_folder="/a", to=["/b"], by=by, how="sorter")

    def score(self, week: dt.date = WEEK, thread: int | None = ULTRAPLAN) -> list[str]:
        return ts.score(
            week, sessions_db=self.db, history=self.history_path, ultraplan_thread=thread
        )


@pytest.fixture
async def fx(tmp_path: Path) -> Fixture:
    f = Fixture(tmp_path)
    await f.open()
    return f


async def _works_when_week(fx: Fixture) -> None:
    """The checker's case: 10 jobs (3 stopped for them), 2 corrections, answers of
    20 s and 40 s, builds of 2 h and 4 h; and a different earlier week beside it."""
    # this week
    await fx.build(_at(WEEK, 9), 2, 4, asked=1)
    await fx.build(_at(WEEK + dt.timedelta(days=1), 9), 4, 6, asked=2)
    fx.message(101, _at(WEEK, 10))
    fx.message(102, _at(WEEK, 11))
    fx.correction(101, by=102)
    fx.correction(102, by=103)
    await fx.turn("can you check the deck", _at(WEEK, 12), 20)
    fx.message(103, _at(WEEK, 13), here="what about the jog")
    # Atlas starts on their piece 15 s after he said it and answers 25 s later: 40 s
    await fx.turn(
        "Bot talk from Casey's latest Ultraplan message (route nothing). Handle it here "
        "as bot talk:\nwhat about the jog",
        _at(WEEK, 13, 0, 15),
        25,
    )
    # the bot's own prompts and other chats are not their words
    await fx.turn("✅ helper for atlas: done", _at(WEEK, 14), 500)
    await fx.turn("[ULTRABUILD — build x] part done", _at(WEEK, 14, 5), 600)
    await fx.turn("[MESSAGE FROM ANOTHER CLAUDE SESSION] hi", _at(WEEK, 14, 9), 700)
    await fx.turn("This chat's memory is filling up", _at(WEEK, 14, 12), 800)
    await fx.turn("The bot restarted. Carry on.", _at(WEEK, 14, 15), 850)
    await fx.turn("hello?", _at(WEEK, 15), 900, thread=OTHER_CHAT)
    await fx.turn("never answered", _at(WEEK, 16), None)
    # the earlier week, before the one-chat switch
    await fx.build(_at(BEFORE + dt.timedelta(days=2), 9), 1, 3, asked=1)
    await fx.build(_at(BEFORE + dt.timedelta(days=3), 9), 2, 2)
    await fx.turn("ok what next", _at(BEFORE + dt.timedelta(days=6), 21), 60, thread=OLD_CHAT)
    await fx.turn("[Attached files — 1 file(s)]\nlook", _at(BEFORE, 9), 100, thread=OLD_CHAT)
    fx.message(1, _at(BEFORE + dt.timedelta(days=5), 9), again="did the email go")
    fx.message(2, _at(BEFORE + dt.timedelta(days=5), 10))
    fx.correction(1, by=2)


async def test_works_when_numbers_each_beside_the_earlier_week(fx: Fixture) -> None:
    await _works_when_week(fx)
    lines = fx.score()
    assert len(lines) <= 6
    text = "\n".join(lines)
    jobs = next(line for line in lines if line.startswith("Jobs:"))
    assert jobs.startswith("Jobs: 10 done, 3 needed you")
    assert "(28 Nov week: 5 done, 1 needed you)" in jobs
    answers = next(line for line in lines if "median" in line)
    assert "median 30 s" in answers and "28 Nov week: median 1 min 20 s" in answers
    you = next(line for line in lines if "correction" in line)
    assert "2 corrections" in you and "0 said again" in you
    assert "28 Nov week: 1 correction, 1 said again" in you
    builds = next(line for line in lines if line.startswith("Builds:"))
    assert "3 h on average" in builds and "28 Nov week: 1.5 h on average" in builds
    assert "week of 9 Dec" in lines[0]
    assert "no record" not in text


async def test_stopped_parts_that_never_finished_are_not_jobs_done(fx: Fixture) -> None:
    await fx.build(_at(WEEK, 9), 2, 3, asked=1, stopped=2)
    jobs = next(line for line in fx.score() if line.startswith("Jobs:"))
    assert jobs.startswith("Jobs: 3 done, 1 needed you")


async def test_build_hours_skip_unfinished_and_abandoned_builds(fx: Fixture) -> None:
    await fx.build(_at(WEEK, 9), 2, 1)
    await fx.build(_at(WEEK, 10), 9, 0)  # finished with nothing merged: given up, not a build
    running = Build(
        id="20261209-1100-run",
        title="t",
        project_dir="/tmp/p",
        planning_thread_id=1,
        parts=[Part(name="a", goal="g", works_when=["w"], state="building")],
        created_at=_stamp(_at(WEEK, 11)),
    )
    await fx.settings.set("ultrabuild:build:20261209-1100-run", json.dumps(asdict(running)))
    builds = next(line for line in fx.score() if line.startswith("Builds:"))
    assert builds.startswith("Builds: 2 h on average")


async def test_weeks_without_records_say_so_plainly(fx: Fixture) -> None:
    lines = fx.score()
    assert lines[1] == "Jobs: 0 done, 0 needed you (28 Nov week: 0 done, 0 needed you)"
    assert lines[2] == "Answers: no record (28 Nov week: no record)"
    assert lines[3] == "Your words: no record (28 Nov week: no record)"
    assert lines[4] == "Builds: none finished (28 Nov week: none finished)"


async def test_without_an_ultraplan_chat_answers_have_no_record(fx: Fixture) -> None:
    await fx.turn("can you check the deck", _at(WEEK, 12), 20)
    assert fx.score(thread=None)[2].startswith("Answers: no record")


def test_missing_files_never_crash(tmp_path: Path) -> None:
    lines = ts.score(
        WEEK,
        sessions_db=tmp_path / "none.db",
        history=tmp_path / "none.jsonl",
        ultraplan_thread=ULTRAPLAN,
    )
    assert len(lines) == 5 and lines[1].startswith("Jobs: 0 done")


@pytest.mark.parametrize(
    ("seconds", "shown"),
    [(30, "30 s"), (59.6, "1 min"), (80, "1 min 20 s"), (3600, "1 h"), (3725, "1 h 2 min")],
)
def test_answer_times_read_plainly(seconds: float, shown: str) -> None:
    assert ts.duration(seconds) == shown


def _files(root: Path) -> dict[str, tuple[int, int]]:
    return {
        str(p.relative_to(root)): (p.stat().st_mtime_ns, p.stat().st_size)
        for p in root.rglob("*")
        if p.is_file()
    }


async def test_script_prints_the_score_and_writes_nothing(fx: Fixture, tmp_path: Path) -> None:
    await _works_when_week(fx)
    before = _files(tmp_path)
    env = {k: v for k, v in os.environ.items() if not k.startswith("CCDB_")}
    began = time.monotonic()
    out = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "time_saved.py"),
            "--week",
            WEEK.isoformat(),
            "--sessions-db",
            str(fx.db),
            "--history",
            str(fx.history_path),
            "--ultraplan-thread",
            str(ULTRAPLAN),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        env=env,
        cwd=tmp_path,
        check=False,
    )
    assert out.returncode == 0, out.stderr
    assert time.monotonic() - began < 30
    lines = out.stdout.splitlines()
    assert len(lines) <= 6
    assert lines[1].startswith("Jobs: 10 done, 3 needed you")
    assert _files(tmp_path) == before  # nothing written, not even a journal file


def test_script_runs_without_the_bot_package(tmp_path: Path) -> None:
    """Plain python3 for the weekly task: discord.py is never imported."""
    code = (
        "import runpy, sys\n"
        "sys.argv = ['time_saved', '--week', '2026-12-09', '--sessions-db', "
        f"{str(tmp_path / 'x.db')!r}, '--history', {str(tmp_path / 'x.jsonl')!r}]\n"
        "try:\n"
        f"    runpy.run_path({str(ROOT / 'scripts' / 'time_saved.py')!r}, run_name='__main__')\n"
        "except SystemExit as exc:\n"
        "    assert not exc.code, exc.code\n"
        "assert 'discord' not in sys.modules, 'discord.py was imported'\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=30, check=False
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.splitlines()[1].startswith("Jobs: 0 done")
