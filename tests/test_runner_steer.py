"""Steering a running Claude CLI: new words reach the live run, not the next turn."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

from claude_code_core.runner import ClaudeRunner

FAKE_CLI = r'''
import json, os, select, sys

def out(d):
    print(json.dumps(d), flush=True)

def echo(line):
    m = json.loads(line)
    m["isReplay"] = True
    out(m)
    return m["message"]["content"][-1]["text"]

_buf = b""


def read_line(wait=None):
    """One stdin line, unbuffered (Python's own buffer would hide it from select)."""
    global _buf
    while b"\n" not in _buf:
        ready, _, _ = select.select([0], [], [], wait)
        if not ready:
            return ""
        chunk = os.read(0, 65536)
        if not chunk:
            return ""
        _buf += chunk
    line, _buf = _buf.split(b"\n", 1)
    return line.decode()


def next_line(wait):
    return read_line(wait)

SID = "abc-123"
mode = os.environ["FAKE_STEER_MODE"]
assert "--replay-user-messages" in sys.argv or mode == "plain"
out({"type": "system", "subtype": "init", "session_id": SID})
texts = [echo(read_line())]
if mode == "midturn":
    more = next_line(3)
    if more:
        texts.append(echo(more))
    out({"type": "assistant", "message": {"content": [{"type": "text", "text": " ".join(texts)}]}})
    out({"type": "result", "subtype": "success", "result": " ".join(texts), "session_id": SID})
elif mode == "after":
    out({"type": "result", "subtype": "success", "result": texts[0], "session_id": SID})
    more = next_line(3)
    if more:
        t = echo(more)
        out({"type": "result", "subtype": "success", "result": t, "session_id": SID})
elif mode == "lost":
    next_line(3)
    out({"type": "result", "subtype": "success", "result": texts[0], "session_id": SID})
    next_line(30)
else:
    out({"type": "result", "subtype": "success", "result": texts[0], "session_id": SID})
'''


@pytest.fixture
def cli(tmp_path: Path) -> str:
    script = tmp_path / "fake_cli.py"
    script.write_text(FAKE_CLI)
    wrapper = tmp_path / "claude"
    wrapper.write_text(f'#!/bin/sh\nexec {sys.executable} {script} "$@"\n')
    wrapper.chmod(0o755)
    return str(wrapper)


async def test_words_steered_mid_turn_are_taken_in_by_the_same_run(
    cli: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_STEER_MODE", "midturn")
    runner = ClaudeRunner(command=cli, timeout_seconds=20)
    runner.steerable = True
    seen: list[str] = []
    steered = False
    async for event in runner.run("first words"):
        if event.session_id and not steered:
            steered = await runner.steer("BANANA")
        if event.text:
            seen.append(event.text)
    assert steered
    assert any("first words BANANA" in text for text in seen), seen


async def test_words_queued_after_the_result_still_get_their_own_result(
    cli: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_STEER_MODE", "after")
    runner = ClaudeRunner(command=cli, timeout_seconds=20)
    runner.steerable = True
    completes = 0
    seen: list[str] = []
    steered = False
    async for event in runner.run("first words"):
        if event.session_id and not steered:
            steered = await runner.steer("BANANA")
        if event.is_complete:
            completes += 1
        if event.text:
            seen.append(event.text)
    assert steered and completes == 2
    assert any("BANANA" in text for text in seen), seen


async def test_a_run_never_hangs_when_the_cli_does_not_echo(
    cli: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_STEER_MODE", "lost")
    monkeypatch.setattr("claude_code_core.runner.STEER_GRACE_SECONDS", 1.0)
    runner = ClaudeRunner(command=cli, timeout_seconds=60)
    runner.steerable = True
    steered = False

    async def go() -> int:
        nonlocal steered
        n = 0
        async for event in runner.run("first words"):
            if event.session_id and not steered:
                steered = await runner.steer("BANANA")
            n += event.is_complete
        return n

    assert await asyncio.wait_for(go(), 10) == 1


async def test_a_plain_runner_cannot_be_steered(cli: str, monkeypatch) -> None:
    monkeypatch.setenv("FAKE_STEER_MODE", "plain")
    runner = ClaudeRunner(command=cli, timeout_seconds=20)
    assert "--replay-user-messages" not in runner._build_args("x", None)
    async for event in runner.run("first words"):
        if event.session_id:
            assert await runner.steer("BANANA") is False


async def test_no_steering_without_a_live_process() -> None:
    runner = ClaudeRunner(command="claude")
    runner.steerable = True
    assert await runner.steer("hi") is False
