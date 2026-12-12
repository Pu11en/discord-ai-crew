"""Ultrabuild: whole-thing try, dependants stop, 60/120 reminders, try-it first."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import pytest

from claude_discord.ultrabuild import UltrabuildConfig, UltrabuildEngine
from tests.test_ultrabuild import (
    PLANNING,
    FakeBridge,
    FakeGit,
    MemStore,
    built,
    check,
    engine_for,
    plan,
    tid,
    tok,
)


@pytest.fixture
def parts() -> tuple[FakeBridge, FakeGit, MemStore]:
    return FakeBridge(), FakeGit(), MemStore()


def five_parts(tmp_path: Path) -> dict[str, Any]:
    """A practice build: db, then api and page on top of it, report on api; mail alone."""

    def part(name: str, after: list[str] | None = None) -> dict[str, Any]:
        return {
            "name": name,
            "goal": f"Make the {name}",
            "works_when": [f"{name} works"],
            "after": after or [],
        }

    return plan(
        tmp_path,
        parts=[
            part("db"),
            part("api", ["db"]),
            part("page", ["db"]),
            part("report", ["api"]),
            part("mail"),
        ],
    )


async def finish_part(engine: UltrabuildEngine, build_id: str, name: str) -> dict[str, Any]:
    build = (await engine.load(build_id)).public()  # type: ignore[union-attr]
    _, out = await built(engine, build_id, name, tid(build, name))
    _, out = await check(engine, build_id, name, tid(out["build"], name, "check_thread_id"))
    return out["build"]


async def final_report(
    engine: UltrabuildEngine, build_id: str, bridge: FakeBridge, verdict: str = "pass"
) -> tuple[int, dict[str, Any]]:
    saved = await engine.load(build_id)
    assert saved is not None
    session = bridge.by_title("whole try")[-1]
    return await engine.report(
        build_id,
        {
            "kind": "final",
            "thread_id": str(session["id"]),
            "token": saved.final_token,
            "verdict": verdict,
            "findings": "" if verdict == "pass" else "the page shows no bookings",
            "proof": "make test -> 40 passed; booked once end to end",
        },
    )


# -- works-when 1: 5 parts, one fails, dependants stop, final try runs ----------


@pytest.mark.asyncio
async def test_five_part_build_one_fails_dependants_stop_rest_finish_whole_try_runs(
    tmp_path: Path, parts: tuple[FakeBridge, FakeGit, MemStore]
) -> None:
    bridge, git, _ = parts
    engine = engine_for(tmp_path, parts, final_try_parts=4, stop_dependants=True)
    status, out = await engine.start(five_parts(tmp_path))
    assert status == 201
    build_id = out["build"]["id"]
    assert [s["title"].split()[1] for s in bridge.by_title("build ")] == ["db", "mail"]

    build = await finish_part(engine, build_id, "db")
    # api and page start once db is merged.
    assert {s["title"].split()[1] for s in bridge.by_title("build ")} == {
        "db",
        "mail",
        "api",
        "page",
    }
    # api is made to fail: a surprise stops it; report (after api) stops too.
    status, out = await engine.report(
        build_id,
        {
            "part": "api",
            "kind": "surprise",
            "thread_id": tid(build, "api"),
            "token": await tok(engine, build_id, "api"),
            "summary": "the api needs a paid key",
            "cards": ["Paid key: A buy it, B use the free one, C skip"],
        },
    )
    assert status == 200
    states = {p["name"]: p["state"] for p in out["build"]["parts"]}
    assert states == {
        "db": "merged",
        "api": "stopped",
        "page": "building",
        "report": "stopped",
        "mail": "building",
    }
    report = next(p for p in out["build"]["parts"] if p["name"] == "report")
    assert report["blocked_by"] == "api"
    # One alert and one wake for the stop, naming the dependant too.
    stop_alerts = [a for a, _ in bridge.alerts if "stopped" in a]
    assert len(stop_alerts) == 1 and "report" in stop_alerts[0]
    assert "report" in bridge.messages[-1][1]
    assert not bridge.by_title("build report")

    # The rest go on and finish; with stopped parts the build is stuck, no final try yet.
    await finish_part(engine, build_id, "page")
    build = await finish_part(engine, build_id, "mail")
    assert build["state"] == "stuck"
    assert not bridge.by_title("whole try")

    # Casey answers: api and its dependant go again, then everything merges.
    status, out = await engine.resume(build_id, {"part": "api", "note": "B use the free one"})
    assert status == 200
    report = next(p for p in out["build"]["parts"] if p["name"] == "report")
    assert report["state"] == "waiting" and report["blocked_by"] == ""
    await finish_part(engine, build_id, "api")
    build = await finish_part(engine, build_id, "report")
    assert len(git.merged) == 5

    # All merged: not finished yet, one whole-thing try runs on the merged build branch.
    assert build["state"] == "running"
    tries = bridge.by_title("whole try")
    assert len(tries) == 1
    assert tries[0]["working_dir"] == build["merge_worktree"]
    assert (tries[0]["backend"], tries[0]["model"]) == ("codex", "gpt-5")
    assert '"kind": "final"' in tries[0]["prompt"]
    assert "api works" in tries[0]["prompt"] and "mail works" in tries[0]["prompt"]
    assert "final_token" not in build  # the checker's token never shows in GET
    assert not any("finished" in a for a, _ in bridge.alerts)

    status, out = await final_report(engine, build_id, bridge)
    assert status == 200
    assert out["build"]["state"] == "finished"
    assert out["build"]["final"] == "passed"
    assert tries[0]["id"] in bridge.closed
    assert sum("finished" in a for a, _ in bridge.alerts) == 1
    assert "whole-thing try" in bridge.messages[-1][1]


@pytest.mark.asyncio
async def test_a_failed_whole_try_stops_the_build_and_resume_runs_it_again(
    tmp_path: Path, parts: tuple[FakeBridge, FakeGit, MemStore]
) -> None:
    bridge, _, _ = parts
    engine = engine_for(tmp_path, parts, final_try_parts=4, stop_dependants=True)
    _, out = await engine.start(five_parts(tmp_path))
    build_id = out["build"]["id"]
    for name in ("db", "mail", "api", "page", "report"):
        await finish_part(engine, build_id, name)
    # Only the final checker may report it, with its own token.
    status, _ = await engine.report(
        build_id, {"kind": "final", "thread_id": "1", "token": "x", "verdict": "pass", "proof": "p"}
    )
    assert status == 403
    status, out = await final_report(engine, build_id, bridge, "fail")
    assert status == 200
    assert out["build"]["state"] == "stuck" and out["build"]["final"] == "failed"
    assert not any("whole" in a.lower() for a, _ in bridge.alerts)  # fixable: no ping
    assert bridge.messages[-1][0] == PLANNING
    assert "the page shows no bookings" in bridge.messages[-1][1]
    status, out = await engine.resume(build_id, {"note": "fixed on the build branch"})
    assert status == 200 and out["build"]["state"] == "running"
    assert len(bridge.by_title("whole try")) == 2
    status, out = await final_report(engine, build_id, bridge)
    assert out["build"]["state"] == "finished"


@pytest.mark.asyncio
async def test_small_builds_and_the_default_skip_the_whole_try(
    tmp_path: Path, parts: tuple[FakeBridge, FakeGit, MemStore]
) -> None:
    bridge, _, _ = parts
    # Three parts with the setting on: below 4, no whole try.
    engine = engine_for(tmp_path, parts, final_try_parts=4)
    _, out = await engine.start(plan(tmp_path))
    for name in ("form", "texts", "admin"):
        build = await finish_part(engine, out["build"]["id"], name)
    assert build["state"] == "finished" and not bridge.by_title("whole try")
    # Five parts with the setting off (the default): no whole try either.
    engine2 = UltrabuildEngine(
        MemStore(),
        bridge,
        FakeGit(),
        UltrabuildConfig(enabled=True, worktree_root=str(tmp_path / "wt2")),
    )
    _, out = await engine2.start(five_parts(tmp_path))
    for name in ("db", "mail", "api", "page", "report"):
        build = await finish_part(engine2, out["build"]["id"], name)
    assert build["state"] == "finished" and not bridge.by_title("whole try")


@pytest.mark.asyncio
async def test_dependants_keep_waiting_when_the_setting_is_off(
    tmp_path: Path, parts: tuple[FakeBridge, FakeGit, MemStore]
) -> None:
    engine = engine_for(tmp_path, parts)
    _, out = await engine.start(five_parts(tmp_path))
    build_id = out["build"]["id"]
    _, out = await engine.report(
        build_id,
        {
            "part": "db",
            "kind": "surprise",
            "thread_id": tid(out["build"], "db"),
            "token": await tok(engine, build_id, "db"),
            "summary": "s",
            "cards": [],
        },
    )
    states = {p["name"]: p["state"] for p in out["build"]["parts"]}
    assert states["api"] == "waiting" and states["report"] == "waiting"


@pytest.mark.asyncio
async def test_a_blocked_dependant_cannot_be_resumed_on_its_own(
    tmp_path: Path, parts: tuple[FakeBridge, FakeGit, MemStore]
) -> None:
    engine = engine_for(tmp_path, parts, stop_dependants=True)
    _, out = await engine.start(five_parts(tmp_path))
    build_id = out["build"]["id"]
    _, out = await engine.report(
        build_id,
        {
            "part": "db",
            "kind": "surprise",
            "thread_id": tid(out["build"], "db"),
            "token": await tok(engine, build_id, "db"),
            "summary": "s",
            "cards": [],
        },
    )
    states = {p["name"]: p["state"] for p in out["build"]["parts"]}
    assert states == {
        "db": "stopped",
        "api": "stopped",
        "page": "stopped",
        "report": "stopped",
        "mail": "building",
    }
    status, err = await engine.resume(build_id, {"part": "report", "note": "go"})
    assert status == 409 and "db" in err["error"]


# -- works-when 2: reminder at 60, stop at 120, fake clock ------------------------


@pytest.mark.asyncio
async def test_a_silent_part_is_reminded_at_60_and_stopped_at_120(
    tmp_path: Path, parts: tuple[FakeBridge, FakeGit, MemStore]
) -> None:
    bridge, _, _ = parts
    engine = engine_for(tmp_path, parts, part_timeout_minutes=60, stop_minutes=120)
    start = dt.datetime(2026, 12, 4, 9, 0)
    engine.now = lambda: start
    _, out = await engine.start(plan(tmp_path, parts=plan(tmp_path)["parts"][:1]))
    build = out["build"]
    form = int(tid(build, "form"))
    handle = engine._timers[build["id"]]
    assert 60 * 60 <= handle.when() - __import__("asyncio").get_running_loop().time() <= 60 * 60 + 2

    engine.now = lambda: start + dt.timedelta(minutes=59)
    await engine.check_timeouts(build["id"])
    assert not bridge.messages
    engine.now = lambda: start + dt.timedelta(minutes=60)
    await engine.check_timeouts(build["id"])
    assert bridge.messages[-1][0] == form and "no report yet" in bridge.messages[-1][1]
    # The next check is due at 120 minutes from the start, not 60 after the reminder.
    loop = __import__("asyncio").get_running_loop()
    assert engine._timers[build["id"]].when() - loop.time() <= 60 * 60 + 2
    engine.now = lambda: start + dt.timedelta(minutes=119)
    await engine.check_timeouts(build["id"])
    saved = await engine.load(build["id"])
    assert saved is not None and saved.parts[0].state == "building"
    assert len(bridge.messages) == 1  # one reminder only
    engine.now = lambda: start + dt.timedelta(minutes=120)
    await engine.check_timeouts(build["id"])
    saved = await engine.load(build["id"])
    assert saved is not None and saved.parts[0].state == "stopped"
    assert "120 minutes" in saved.parts[0].note
    engine.close()


def test_reminder_and_stop_minutes_come_from_the_environment(monkeypatch: Any) -> None:
    for name in (
        "CCDB_ULTRABUILD_PART_MINUTES",
        "CCDB_ULTRABUILD_REMIND_MINUTES",
        "CCDB_ULTRABUILD_STOP_MINUTES",
        "CCDB_ULTRABUILD_FINAL_TRY_PARTS",
        "CCDB_ULTRABUILD_STOP_DEPENDANTS",
        "CCDB_ULTRABUILD_TRY_FIRST",
    ):
        monkeypatch.delenv(name, raising=False)
    cfg = UltrabuildConfig.from_env()
    # Off / unchanged by default (the instance turns them on).
    assert (cfg.part_timeout_minutes, cfg.stop_minutes) == (240, 480)
    assert (cfg.final_try_parts, cfg.stop_dependants, cfg.try_first) == (0, False, False)
    monkeypatch.setenv("CCDB_ULTRABUILD_REMIND_MINUTES", "60")
    monkeypatch.setenv("CCDB_ULTRABUILD_STOP_MINUTES", "120")
    monkeypatch.setenv("CCDB_ULTRABUILD_FINAL_TRY_PARTS", "4")
    monkeypatch.setenv("CCDB_ULTRABUILD_STOP_DEPENDANTS", "on")
    monkeypatch.setenv("CCDB_ULTRABUILD_TRY_FIRST", "on")
    cfg = UltrabuildConfig.from_env()
    assert (cfg.part_timeout_minutes, cfg.stop_minutes) == (60, 120)
    assert (cfg.final_try_parts, cfg.stop_dependants, cfg.try_first) == (4, True, True)
    # A stop time not after the reminder falls back to twice the reminder.
    monkeypatch.setenv("CCDB_ULTRABUILD_STOP_MINUTES", "30")
    assert UltrabuildConfig.from_env().stop_minutes == 120


# -- 4: something Casey looks at gets a try-it version and a screenshot ------------


def looks_plan(tmp_path: Path) -> dict[str, Any]:
    return plan(
        tmp_path,
        parts=[
            {
                "name": "page",
                "goal": "A booking page with a big button",
                "works_when": ["the page shows"],
            },
            {"name": "db", "goal": "Store bookings in SQLite", "works_when": ["rows saved"]},
        ],
    )


@pytest.mark.asyncio
async def test_a_part_casey_looks_at_builds_a_try_it_version_and_links_its_screenshot(
    tmp_path: Path, parts: tuple[FakeBridge, FakeGit, MemStore]
) -> None:
    bridge, _, _ = parts
    engine = engine_for(tmp_path, parts, try_first=True)
    _, out = await engine.start(looks_plan(tmp_path))
    build = out["build"]
    page_brief = bridge.by_title("build page")[0]["prompt"]
    db_brief = bridge.by_title("build db")[0]["prompt"]
    assert "small try-it version first" in page_brief and '"screenshot"' in page_brief
    assert "try-it" not in db_brief
    page = next(p for p in build["parts"] if p["name"] == "page")
    assert page["try_first"] is True

    shot_dir = Path(build["merge_worktree"]).parent / "screens"
    shot_dir.mkdir(parents=True)
    shot = shot_dir / "page.png"
    shot.write_bytes(b"\x89PNG\r\n\x1a\n")
    outside = tmp_path / "elsewhere.png"
    outside.write_bytes(b"\x89PNG\r\n\x1a\n")

    report = {
        "part": "page",
        "kind": "built",
        "thread_id": tid(build, "page"),
        "token": await tok(engine, build["id"], "page"),
        "proof": "abc make test ok",
    }
    status, err = await engine.report(build["id"], {**report, "screenshot": str(outside)})
    assert status == 400 and "screenshot" in err["error"]
    status, out = await engine.report(build["id"], {**report, "screenshot": str(shot)})
    assert status == 200
    _, out = await check(engine, build["id"], "page", tid(out["build"], "page", "check_thread_id"))
    await finish_part(engine, build["id"], "db")
    finished = bridge.messages[-1][1]
    assert "finished" in finished and str(shot) in finished


@pytest.mark.asyncio
async def test_try_it_first_is_off_by_default_and_a_plan_can_ask_for_it(
    tmp_path: Path, parts: tuple[FakeBridge, FakeGit, MemStore]
) -> None:
    bridge, _, _ = parts
    engine = engine_for(tmp_path, parts)
    body = looks_plan(tmp_path)
    body["parts"][1]["try_first"] = True
    _, out = await engine.start(body)
    assert "try-it" not in bridge.by_title("build page")[0]["prompt"]
    assert "small try-it version first" in bridge.by_title("build db")[0]["prompt"]
