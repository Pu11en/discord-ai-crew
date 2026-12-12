"""One part holds the build up for 2+ hours (CCDB_ULTRABUILD_HELD_UP, q483 D).

With parts already merged into the build branch and one unfinished part started over
two hours ago, the timeout pass wakes the planning chat once to merge the merged parts
into main now (local, full checks, no push, no restart) and tell Casey one line.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import pytest

from claude_discord.ultrabuild import UltrabuildConfig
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
)


@pytest.fixture
def parts() -> tuple[FakeBridge, FakeGit, MemStore]:
    return FakeBridge(), FakeGit(), MemStore()


async def _two_merged_one_slow(tmp_path: Path, parts: Any, **kw: Any) -> tuple[Any, str, Any]:
    bridge, _, _ = parts
    start = dt.datetime(2026, 12, 7, 8, 0, 0)
    engine = engine_for(tmp_path, parts, part_timeout_minutes=600, **kw)
    engine.now = lambda: start
    _, out = await engine.start(plan(tmp_path))
    build = out["build"]
    for name in ("form", "texts"):
        _, out = await built(engine, build["id"], name, tid(build, name))
        await check(engine, build["id"], name, tid(out["build"], name, "check_thread_id"))
    saved = await engine.load(build["id"])
    assert saved is not None
    states = {p.name: p.state for p in saved.parts}
    assert states == {"form": "merged", "texts": "merged", "admin": "building"}
    bridge.messages.clear()
    return engine, build["id"], start


def _planning(bridge: FakeBridge) -> list[str]:
    return [text for thread, text in bridge.messages if thread == PLANNING]


@pytest.mark.asyncio
async def test_held_up_two_hours_wakes_planning_once(tmp_path: Path, parts: Any) -> None:
    bridge = parts[0]
    engine, build_id, start = await _two_merged_one_slow(tmp_path, parts, held_up=True)
    assert build_id in engine._timers  # a timer waits for the two-hour mark

    engine.now = lambda: start + dt.timedelta(minutes=119)
    await engine.check_timeouts(build_id)
    assert not _planning(bridge)  # before two hours: nothing

    engine.now = lambda: start + dt.timedelta(minutes=121)
    await engine.check_timeouts(build_id)
    sent = _planning(bridge)
    assert len(sent) == 1
    text = sent[0]
    assert "form" in text and "texts" in text and "admin" in text
    assert "main" in text and "no push" in text.lower() and "no restart" in text.lower()
    assert "make verify" in text or "full checks" in text
    assert "one line" in text

    engine.now = lambda: start + dt.timedelta(minutes=240)
    await engine.check_timeouts(build_id)
    assert len(_planning(bridge)) == 1  # no duplicate
    saved = await engine.load(build_id)
    assert saved is not None and saved.state == "running"  # the slow part keeps building
    engine.close()


@pytest.mark.asyncio
async def test_held_up_flag_off_sends_nothing(tmp_path: Path, parts: Any) -> None:
    bridge = parts[0]
    engine, build_id, start = await _two_merged_one_slow(tmp_path, parts)
    engine.now = lambda: start + dt.timedelta(minutes=180)
    await engine.check_timeouts(build_id)
    assert not _planning(bridge)
    engine.close()


@pytest.mark.asyncio
async def test_no_merged_part_sends_nothing(tmp_path: Path, parts: Any) -> None:
    bridge = parts[0]
    start = dt.datetime(2026, 12, 7, 8, 0, 0)
    engine = engine_for(tmp_path, parts, part_timeout_minutes=600, held_up=True)
    engine.now = lambda: start
    _, out = await engine.start(plan(tmp_path))
    bridge.messages.clear()
    engine.now = lambda: start + dt.timedelta(minutes=180)
    await engine.check_timeouts(out["build"]["id"])
    assert not _planning(bridge)
    engine.close()


def test_held_up_flag_from_env(monkeypatch: Any) -> None:
    monkeypatch.delenv("CCDB_ULTRABUILD_HELD_UP", raising=False)
    assert UltrabuildConfig.from_env().held_up is False
    monkeypatch.setenv("CCDB_ULTRABUILD_HELD_UP", "on")
    assert UltrabuildConfig.from_env().held_up is True
