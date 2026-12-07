"""Ultrabuild lessons: the builder writes short lessons, a scorer keeps or removes them."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from claude_discord import ultrabuild_lessons as ul
from claude_discord.ultrabuild import (
    PartState,
    UltrabuildConfig,
    UltrabuildEngine,
    parse_build_request,
)
from claude_discord.ultrabuild_briefs import builder_prompt, finished_prompt

from .test_ultrabuild import FakeBridge, FakeGit, MemStore, built, check, config, plan, tid

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "ultrabuild_lessons.py"
TASK = REPO / "scripts" / "ultrabuild-lessons-task.json"


def build(
    bid: str,
    created: str,
    finished: str | None,
    *,
    fix_rounds: int = 0,
    helped: bool = False,
) -> dict[str, Any]:
    """A build record as GET /api/builds/<id> returns it (only what the scorer reads)."""
    events = [f"{created[11:16]} form started"]
    if helped:
        events.append("12:00 form stopped: needs Casey's choice")
    events += ["13:00 form failed check 1"] * fix_rounds
    return {
        "id": bid,
        "created_at": created,
        "finished_at": finished or "",
        "state": "finished" if finished else "stuck",
        "fix_rounds": fix_rounds,
        "events": events,
        "alerted": [] if finished else ["stuck"],
        "parts": [{"name": "form", "rounds": 0, "answer": ""}],
    }


def lessons_file(tmp_path: Path) -> Path:
    return tmp_path / "LESSONS.md"


# -- writing lessons ----------------------------------------------------------


def test_add_writes_dated_lessons_and_caps_three_per_build(tmp_path: Path) -> None:
    path = lessons_file(tmp_path)
    for text in ("Run make verify early.", "Read the merge goal first.", "Keep briefs short."):
        assert ul.add_lesson(path, "b1", text, now="2026-12-04 18:40") is None
    err = ul.add_lesson(path, "b1", "A fourth one.", now="2026-12-04 18:41")
    assert err and "3" in err
    body = path.read_text()
    assert body.count("- 2026-12-04 18:40 [L") == 3
    assert "build b1]" in body and "## Active" in body
    assert "A fourth one" not in body
    active = ul.active_lessons(path)
    assert active == ["Run make verify early.", "Read the merge goal first.", "Keep briefs short."]


def test_add_refuses_empty_and_duplicate_and_cleans_text(tmp_path: Path) -> None:
    path = lessons_file(tmp_path)
    assert ul.add_lesson(path, "b1", "   ") is not None
    assert ul.add_lesson(path, "bad id!", "x") is not None
    assert ul.add_lesson(path, "b1", "Two\nlines   here" + "x" * 400) is None
    (only,) = ul.active_lessons(path)
    assert "\n" not in only and len(only) <= ul.MAX_LESSON_CHARS
    assert ul.add_lesson(path, "b2", only.upper()) is not None  # same lesson again


def test_remove_and_restore_undo_a_lesson_by_hand(tmp_path: Path) -> None:
    path = lessons_file(tmp_path)
    ul.add_lesson(path, "b1", "Run make verify early.", now="2026-12-04 18:40")
    (lesson,) = ul.read_lessons(path).active
    assert ul.remove_lesson(path, lesson.id, today="2026-12-05") is None
    assert ul.active_lessons(path) == []
    assert "removed 2026-12-05: undone by hand" in path.read_text()
    assert ul.restore_lesson(path, lesson.id) is None
    assert ul.active_lessons(path) == ["Run make verify early."]
    assert ul.remove_lesson(path, "Lnope") is not None


def test_hand_edits_and_unknown_lines_survive_a_rewrite(tmp_path: Path) -> None:
    path = lessons_file(tmp_path)
    ul.add_lesson(path, "b1", "Run make verify early.", now="2026-12-04 18:40")
    path.write_text(path.read_text().replace("## Active\n", "## Active\nCasey's own note\n"))
    ul.add_lesson(path, "b2", "Second.", now="2026-12-05 09:00")
    assert "Casey's own note" in path.read_text()
    assert len(ul.active_lessons(path)) == 2


# -- scoring --------------------------------------------------------------------


def test_metrics_read_help_fix_rounds_and_minutes() -> None:
    m = ul.metrics(build("b1", "2026-12-04T10:00:00", "2026-12-04T11:30:00", fix_rounds=2))
    assert m == ul.Metrics(helped=False, fix_rounds=2, minutes=90.0)
    stuck = ul.metrics(build("b2", "2026-12-04T10:00:00", None))
    assert stuck.helped and stuck.minutes is None
    assert ul.metrics(build("b3", "2026-12-04T10:00:00", "2026-12-04T11:00:00", helped=True)).helped
    # An older record without the counters falls back on its events.
    old = build("b4", "2026-12-04T23:00:00", None, fix_rounds=1)
    old.update(state="finished", finished_at="", alerted=[])
    old.pop("fix_rounds")
    old["events"].append("00:30 finished")
    assert ul.metrics(old) == ul.Metrics(helped=False, fix_rounds=1, minutes=90.0)


def _two_practice_builds(path: Path, *, better: bool) -> list[dict[str, Any]]:
    ul.add_lesson(path, "b1", "Run make verify before reporting.", now="2026-12-04 12:00")
    before = build("b1", "2026-12-04T10:00:00", "2026-12-04T11:40:00", fix_rounds=2)
    if better:
        after = [
            build("p1", "2026-12-05T10:00:00", "2026-12-05T11:00:00", fix_rounds=0),
            build("p2", "2026-12-06T10:00:00", "2026-12-06T11:10:00", fix_rounds=1),
        ]
    else:
        after = [
            build("p1", "2026-12-05T10:00:00", None, fix_rounds=3),
            build("p2", "2026-12-06T10:00:00", "2026-12-06T13:00:00", fix_rounds=4, helped=True),
        ]
    return [before, *after]


def test_after_two_better_practice_builds_the_lesson_is_kept(tmp_path: Path) -> None:
    path = lessons_file(tmp_path)
    builds = _two_practice_builds(path, better=True)
    line = ul.score(path, builds, today="2026-12-07")
    assert line == "**Builder lessons:** kept 1, removed 0."
    lessons = ul.read_lessons(path)
    assert not lessons.active and len(lessons.kept) == 1
    assert "kept 2026-12-07: fewer fix rounds" in path.read_text()
    # A kept lesson is still read by the builder.
    assert ul.active_lessons(path) == ["Run make verify before reporting."]


def test_after_two_worse_practice_builds_the_lesson_is_removed(tmp_path: Path) -> None:
    path = lessons_file(tmp_path)
    builds = _two_practice_builds(path, better=False)
    line = ul.score(path, builds, today="2026-12-07")
    assert line == "**Builder lessons:** kept 0, removed 1."
    assert ul.active_lessons(path) == []
    assert "removed 2026-12-07: builds needed the owner more" in path.read_text()
    # Undo is one command.
    (lesson,) = ul.read_lessons(path).removed
    ul.restore_lesson(path, lesson.id)
    assert ul.active_lessons(path) == ["Run make verify before reporting."]


def test_too_few_builds_waits_and_running_builds_do_not_count(tmp_path: Path) -> None:
    path = lessons_file(tmp_path)
    builds = _two_practice_builds(path, better=True)
    builds[-1]["state"] = "running"
    line = ul.score(path, builds, today="2026-12-07")
    assert line == "**Builder lessons:** nothing to judge yet, 1 waiting for more builds."
    assert len(ul.read_lessons(path).active) == 1
    assert ul.score(lessons_file(tmp_path / "none"), [], today="2026-12-07") == (
        "**Builder lessons:** none yet."
    )


def test_dry_run_changes_nothing(tmp_path: Path) -> None:
    path = lessons_file(tmp_path)
    builds = _two_practice_builds(path, better=False)
    before = path.read_text()
    assert "removed 1" in ul.score(path, builds, today="2026-12-07", dry_run=True)
    assert path.read_text() == before


# -- the script and the scheduled task ---------------------------------------------


def test_script_prints_one_plain_line_after_two_practice_builds(tmp_path: Path) -> None:
    path = lessons_file(tmp_path)
    builds = _two_practice_builds(path, better=False)
    data = tmp_path / "builds.json"
    data.write_text(json.dumps({"builds": builds}))
    out = subprocess.run(
        [sys.executable, str(SCRIPT), "--lessons", str(path), "score", "--builds", str(data)],
        capture_output=True,
        text=True,
        check=True,
        env={"PATH": "/usr/bin:/bin"},
    )
    assert out.stdout.splitlines() == ["**Builder lessons:** kept 0, removed 1."]
    assert ul.active_lessons(path) == []


def test_script_add_and_unreachable_api_say_so_plainly(tmp_path: Path) -> None:
    path = lessons_file(tmp_path)
    env = {
        "PATH": "/usr/bin:/bin",
        "CCDB_API_URL": "http://127.0.0.1:9",
        "CCDB_API_SECRET": "TOPSECRET123",
    }
    run = [sys.executable, str(SCRIPT), "--lessons", str(path)]
    ok = subprocess.run([*run, "add", "--build", "b1", "Keep it short."], env=env, check=False)
    assert ok.returncode == 0 and ul.active_lessons(path) == ["Keep it short."]
    bad = subprocess.run([*run, "score"], env=env, capture_output=True, text=True, check=False)
    assert bad.returncode == 1
    assert bad.stdout.strip().startswith("**Builder lessons:** couldn't read the builds")
    assert "TOPSECRET123" not in bad.stdout + bad.stderr


def test_scheduled_task_definition_runs_every_three_days_and_is_not_live() -> None:
    task = json.loads(TASK.read_text())
    assert task["interval_seconds"] == 3 * 24 * 3600
    assert task["run_immediately"] is False
    assert "scripts/ultrabuild_lessons.py score" in task["prompt"]
    assert "daily-reports" in task["channel_id"]  # a placeholder until registered
    assert set(task) >= {"name", "prompt", "interval_seconds", "channel_id"}


# -- the engine: lessons reach builders and the finished planning session -------------


def test_builder_brief_lists_lessons_and_finished_prompt_asks_for_new_ones(
    tmp_path: Path,
) -> None:
    b, _ = parse_build_request(plan(tmp_path), config(tmp_path))
    assert b is not None
    part = b.parts[0]
    assert "Lessons from earlier builds" not in builder_prompt(b, part, "u")
    brief = builder_prompt(b, part, "u", lessons=["Run make verify early."])
    assert "Lessons from earlier builds" in brief and "- Run make verify early." in brief
    assert "ultrabuild_lessons.py" not in finished_prompt(b)
    done = finished_prompt(b, lessons_cmd="python3 /x/scripts/ultrabuild_lessons.py")
    assert "1-3 short lessons" in done
    assert f"python3 /x/scripts/ultrabuild_lessons.py add --build {b.id}" in done


@pytest.mark.asyncio
async def test_engine_records_fix_rounds_and_finish_time_and_uses_lessons_when_on(
    tmp_path: Path,
) -> None:
    path = lessons_file(tmp_path)
    ul.add_lesson(path, "b0", "Run make verify early.")
    bridge = FakeBridge()
    cfg = config(tmp_path, lessons=True, lessons_file=str(path))
    engine = UltrabuildEngine(MemStore(), bridge, FakeGit(), cfg)
    one = plan(tmp_path, parts=[plan(tmp_path)["parts"][0]])
    _, out = await engine.start(one)
    bid = out["build"]["id"]
    assert "- Run make verify early." in bridge.sessions[0]["prompt"]
    form = tid(out["build"], "form")
    _, out = await built(engine, bid, "form", form)
    _, out = await check(engine, bid, "form", tid(out["build"], "form", "check_thread_id"), "fail")
    _, out = await built(engine, bid, "form", form)
    _, out = await check(engine, bid, "form", tid(out["build"], "form", "check_thread_id"))
    rec = await engine.load(bid)
    assert rec is not None and rec.state == "finished"
    assert rec.parts[0].state == PartState.MERGED
    assert rec.fix_rounds == 1 and rec.finished_at
    done = bridge.messages[-1][1]
    assert f"--lessons {path} add --build {bid}" in done and "1-3 short lessons" in done
    assert ul.metrics(rec.public()).fix_rounds == 1
    engine.close()


def test_lessons_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CCDB_ULTRABUILD_LESSONS", raising=False)
    assert UltrabuildConfig.from_env().lessons is False
    monkeypatch.setenv("CCDB_ULTRABUILD_LESSONS", "on")
    monkeypatch.setenv("CCDB_ULTRABUILD_LESSONS_FILE", "/tmp/x/LESSONS.md")
    cfg = UltrabuildConfig.from_env()
    assert cfg.lessons is True and cfg.lessons_file == "/tmp/x/LESSONS.md"
