"""Step trials (q489 A): a build skips one optional step and its numbers are compared.

A build posted with ``trial_off`` naming one step (try_first, final, lessons) skips it;
the finished prompt shows this build's first-check pass rate, failed checks, hours and
sessions next to the previous finished build of the same project.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from claude_discord import ultrabuild_lessons as ul
from claude_discord.ultrabuild import (
    UltrabuildConfig,
    UltrabuildEngine,
    parse_build_request,
    step_numbers,
)
from tests.test_ultrabuild import (
    FakeBridge,
    FakeGit,
    MemStore,
    built,
    check,
    config,
    plan,
    tid,
)


def _one_part(tmp_path: Path, **kw: Any) -> dict[str, Any]:
    looks = {"name": "page", "goal": "A page Casey looks at", "works_when": ["page shows"]}
    return plan(tmp_path, parts=[looks], **kw)


# -- parsing -------------------------------------------------------------------


def test_trial_off_is_kept_and_bad_names_are_rejected(tmp_path: Path) -> None:
    cfg = config(tmp_path, step_trials=True)
    for name in ("try_first", "final", "lessons"):
        build, err = parse_build_request(_one_part(tmp_path, trial_off=name), cfg)
        assert err is None and build is not None and build.trial_off == name
    build, err = parse_build_request(_one_part(tmp_path), cfg)
    assert build is not None and build.trial_off == ""
    for bad in ("speed", "try_first,final", "final lessons", ["final"], ["final", "lessons"], 3):
        build, err = parse_build_request(_one_part(tmp_path, trial_off=bad), cfg)
        assert build is None and err and "trial_off" in err


# -- the three switches ---------------------------------------------------------


@pytest.mark.asyncio
async def test_trial_off_try_first_drops_try_it_and_screenshot(tmp_path: Path) -> None:
    bridge = FakeBridge()
    engine = UltrabuildEngine(
        MemStore(), bridge, FakeGit(), config(tmp_path, try_first=True, step_trials=True)
    )
    await engine.start(_one_part(tmp_path))
    normal = bridge.sessions[-1]["prompt"]
    assert "Try-it first" in normal and "screenshot" in normal
    await engine.start(_one_part(tmp_path, trial_off="try_first"))
    trial = bridge.sessions[-1]["prompt"]
    assert "Try-it first" not in trial and "screenshot" not in trial
    engine.close()


async def _finish(engine: UltrabuildEngine, body: dict[str, Any]) -> str:
    _, out = await engine.start(body)
    build = out["build"]
    _, out = await built(engine, build["id"], "page", tid(build, "page"))
    _, out = await check(engine, build["id"], "page", tid(out["build"], "page", "check_thread_id"))
    merge = next(p for p in out["build"]["parts"] if p["name"] == "page")
    saved = await engine.load(build["id"])
    assert saved is not None
    part = saved.part("page")
    assert part is not None
    await engine.report(
        build["id"],
        {
            "part": "page",
            "kind": "merged",
            "thread_id": str(merge["merge_thread_id"]),
            "token": part.merge_token,
            "proof": "merged",
        },
    )
    return str(build["id"])


@pytest.mark.asyncio
async def test_trial_off_final_skips_the_whole_try(tmp_path: Path) -> None:
    bridge = FakeBridge()
    engine = UltrabuildEngine(
        MemStore(), bridge, FakeGit(), config(tmp_path, final_try_parts=1, step_trials=True)
    )
    build_id = await _finish(engine, _one_part(tmp_path, trial_off="final"))
    saved = await engine.load(build_id)
    assert saved is not None
    assert saved.state == "finished" and saved.final == ""
    assert not any(s["title"].startswith("whole try") for s in bridge.sessions)
    engine.close()


@pytest.mark.asyncio
async def test_trial_off_lessons_drops_lessons_in_and_out(tmp_path: Path) -> None:
    path = tmp_path / "LESSONS.md"
    ul.add_lesson(path, "b0", "Run make verify early.")
    bridge = FakeBridge()
    cfg = config(tmp_path, lessons=True, lessons_file=str(path), step_trials=True)
    engine = UltrabuildEngine(MemStore(), bridge, FakeGit(), cfg)
    build_id = await _finish(engine, _one_part(tmp_path, trial_off="lessons"))
    prompts = [s["prompt"] for s in bridge.sessions]
    assert prompts and not any("Run make verify early." in p for p in prompts)
    finished = [t for _, t in bridge.messages if "finished]" in t]
    assert finished and "add --build" not in finished[-1]
    assert build_id
    engine.close()


# -- the numbers ---------------------------------------------------------------


def _record(**kw: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "created_at": "2026-12-06T08:00:00",
        "finished_at": "2026-12-06T10:30:00",
        "state": "finished",
        "runs_used": 9,
        "parts": [{"failed_checks": 0}, {"failed_checks": 2}, {"failed_checks": 0}],
    }
    base.update(kw)
    return base


def test_step_numbers_and_unavailable_history() -> None:
    nums = step_numbers(_record())
    assert nums == {
        "first_check": "67%",
        "failed_checks": "2",
        "hours": "2.5",
        "sessions": "9",
    }
    old = step_numbers({"created_at": "2026-12-01T08:00:00", "parts": [{"name": "a"}]})
    assert old == dict.fromkeys(
        ("first_check", "failed_checks", "hours", "sessions"), "unavailable"
    )


@pytest.mark.asyncio
async def test_finished_prompt_compares_with_the_previous_build(tmp_path: Path) -> None:
    bridge = FakeBridge()
    store = MemStore()
    engine = UltrabuildEngine(store, bridge, FakeGit(), config(tmp_path, step_trials=True))
    first = await _finish(engine, _one_part(tmp_path))
    first_text = [t for _, t in bridge.messages if "finished]" in t][-1]
    assert "unavailable" in first_text  # no earlier build of this project
    # the earlier build is an old record without the new counters
    raw = json.loads(await store.get(f"ultrabuild:build:{first}") or "{}")
    for p in raw["parts"]:
        p.pop("failed_checks", None)
    await store.set(f"ultrabuild:build:{first}", json.dumps(raw))

    await _finish(engine, _one_part(tmp_path, trial_off="final"))
    text = [t for _, t in bridge.messages if "finished]" in t][-1]
    assert "skipped" in text and "final" in text
    line = next(ln for ln in text.splitlines() if ln.startswith("This build:"))
    assert "first-check pass 100%" in line and "failed checks 0" in line and "sessions" in line
    prev = next(ln for ln in text.splitlines() if ln.startswith("Previous build"))
    assert "failed checks unavailable" in prev and "first-check pass unavailable" in prev
    assert "sessions 2" in prev  # builder + checker
    engine.close()


# -- check 1 fixes ---------------------------------------------------------------


def test_flag_is_off_by_default_and_trial_off_is_refused_then(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CCDB_ULTRABUILD_STEP_TRIALS", raising=False)
    assert UltrabuildConfig.from_env().step_trials is False
    monkeypatch.setenv("CCDB_ULTRABUILD_STEP_TRIALS", "1")
    assert UltrabuildConfig.from_env().step_trials is True
    build, err = parse_build_request(_one_part(tmp_path, trial_off="final"), config(tmp_path))
    assert build is None and err and "CCDB_ULTRABUILD_STEP_TRIALS" in err
    build, err = parse_build_request(_one_part(tmp_path), config(tmp_path))
    assert build is not None and err is None


@pytest.mark.asyncio
async def test_flag_off_keeps_the_final_check_and_shows_no_numbers(tmp_path: Path) -> None:
    bridge = FakeBridge()
    engine = UltrabuildEngine(MemStore(), bridge, FakeGit(), config(tmp_path, final_try_parts=1))
    saved = await engine.load(await _finish(engine, _one_part(tmp_path)))
    assert saved is not None and saved.final == "checking"  # the whole try still runs
    engine.close()
    bridge = FakeBridge()
    engine = UltrabuildEngine(MemStore(), bridge, FakeGit(), config(tmp_path))
    await _finish(engine, _one_part(tmp_path))
    text = [t for _, t in bridge.messages if "finished]" in t][-1]
    assert "Step trial" not in text and "This build:" not in text
    engine.close()


@pytest.mark.asyncio
async def test_previous_build_is_the_most_recently_finished(tmp_path: Path) -> None:
    bridge = FakeBridge()
    store = MemStore()
    engine = UltrabuildEngine(store, bridge, FakeGit(), config(tmp_path, step_trials=True))
    a = await _finish(engine, _one_part(tmp_path, title="Build A"))
    b = await _finish(engine, _one_part(tmp_path, title="Build B"))
    for key, created, finished in (
        (a, "2026-12-06T08:00:00", "2026-12-06T11:00:00"),  # started first, finished last
        (b, "2026-12-06T08:00:00", "2026-12-06T10:00:00"),
    ):
        raw = json.loads(await store.get(f"ultrabuild:build:{key}") or "{}")
        raw["created_at"], raw["finished_at"] = created, finished
        await store.set(f"ultrabuild:build:{key}", json.dumps(raw))
    await _finish(engine, _one_part(tmp_path, title="Build C"))
    text = [t for _, t in bridge.messages if "finished]" in t][-1]
    prev = next(ln for ln in text.splitlines() if ln.startswith("Previous build"))
    assert "Build A" in prev and "hours 3.0" in prev
    engine.close()


def test_hours_reuse_the_lessons_metrics(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[Any] = []
    real = ul.metrics

    def spy(build: dict[str, Any]) -> Any:
        calls.append(build)
        return real(build)

    monkeypatch.setattr(ul, "metrics", spy)
    assert step_numbers(_record())["hours"] == "2.5"
    assert calls
    assert step_numbers(_record(state="running"))["hours"] == "unavailable"


def test_missing_finish_date_is_unavailable_even_with_a_legacy_event() -> None:
    old = _record(events=["10:30 finished"])
    del old["finished_at"]
    assert step_numbers(old)["hours"] == "unavailable"
