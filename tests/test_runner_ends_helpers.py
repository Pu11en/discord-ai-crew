"""A chat's run ends every helper process its CLI started (its MCP servers).

Found 7 Dec 2026: ``obs-mcp`` node processes outlived their chat. The CLI was
told to stop, the helper it had started did not notice its pipe closing, and it
was handed to the user's systemd: about 65 MB each, six a night.

Every process here is started by the test itself (a fake CLI and the helper that
fake starts); nothing else on the machine is signalled.

Fix round 1 (the second AI's NO-GO on 76e48082): the group's id must stay
reserved for the run until the last signal has been sent, and the group must be
known before the CLI can exit. See ``RunGroup`` in ``claude_code_core/proc_reap.py``.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from claude_code_core import proc_reap
from claude_code_core.runner import ClaudeRunner

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="run groups are Linux only")

#: A helper like an MCP server that never notices its CLI went away: it does not
#: read its stdin, so a closed pipe means nothing to it. It gives up by itself
#: after a minute, so a failing test cannot leave it behind for long.
FAKE_HELPER = r"""
import os, signal, sys, time

if os.environ.get("FAKE_HELPER_STUBBORN"):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
ready = os.environ["FAKE_HELPER_PID_FILE"] + sys.argv[1]
with open(ready + ".tmp", "w") as handle:
    handle.write(str(os.getpid()))
os.rename(ready + ".tmp", ready)
end = time.time() + 60
while time.time() < end:
    time.sleep(0.2)
"""

FAKE_CLI = r"""
import json, os, subprocess, sys, time

def out(d):
    print(json.dumps(d), flush=True)

def start(name, **kwargs):
    subprocess.Popen(
        [sys.executable, os.environ["FAKE_HELPER_SCRIPT"], name],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **kwargs,
    )
    ready = os.environ["FAKE_HELPER_PID_FILE"] + name
    while not os.path.exists(ready):
        time.sleep(0.02)

mode = os.environ["FAKE_HELPER_MODE"]
start("")
if mode == "detached":
    # What the CLI's shell tool does for a command: its own session.
    start(".detached", start_new_session=True)
if mode == "crash":
    sys.exit(1)
out({"type": "system", "subtype": "init", "session_id": "abc-123"})
if mode in ("normal", "detached", "stubborn"):
    out({"type": "result", "subtype": "success", "result": "done", "session_id": "abc-123"})
# Like the real CLI with stream-json input: stay up until told to stop.
time.sleep(60)
"""


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    with contextlib.suppress(OSError, IndexError):
        # Dead but not yet collected by whoever inherited it: gone for our purposes.
        stat = Path(f"/proc/{pid}/stat").read_text()
        return stat.rsplit(")", 1)[1].split()[0] != "Z"
    return True


def _gone(pid: int, within: float = 3.0) -> bool:
    deadline = time.monotonic() + within
    while time.monotonic() < deadline:
        if not _alive(pid):
            return True
        time.sleep(0.05)
    return False


class Fake:
    def __init__(self, cli: str, pid_file: Path) -> None:
        self.cli = cli
        self._pid_file = pid_file

    def helper_pid(self, name: str = "") -> int:
        return int(Path(str(self._pid_file) + name).read_text())


@pytest.fixture
def fake(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Fake]:
    helper = tmp_path / "fake_helper.py"
    helper.write_text(FAKE_HELPER)
    script = tmp_path / "fake_cli.py"
    script.write_text(FAKE_CLI)
    wrapper = tmp_path / "claude"
    wrapper.write_text(f'#!/bin/sh\nexec {sys.executable} {script} "$@"\n')
    wrapper.chmod(0o755)
    pid_file = tmp_path / "helper.pid"
    monkeypatch.setenv("FAKE_HELPER_SCRIPT", str(helper))
    monkeypatch.setenv("FAKE_HELPER_PID_FILE", str(pid_file))
    monkeypatch.setenv("FAKE_HELPER_MODE", "normal")
    yield Fake(str(wrapper), pid_file)
    # Only what this test's own fake started, by the pid it wrote down itself.
    for written in tmp_path.glob("helper.pid*"):
        with contextlib.suppress(OSError, ValueError):
            os.kill(int(written.read_text()), signal.SIGKILL)


async def _run(runner: ClaudeRunner) -> list[str | None]:
    return [event.error async for event in runner.run("hello")]


async def test_helper_is_gone_when_the_run_ends_normally(fake: Fake) -> None:
    errors = await _run(ClaudeRunner(command=fake.cli, timeout_seconds=20))
    assert not any(errors), errors
    assert _gone(fake.helper_pid()), "the helper the CLI started outlived the run"


async def test_helper_is_gone_when_the_cli_dies_with_an_error(
    fake: Fake, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_HELPER_MODE", "crash")
    errors = await _run(ClaudeRunner(command=fake.cli, timeout_seconds=20))
    assert any(error and "exited with code 1" in error for error in errors), errors
    assert _gone(fake.helper_pid())


async def test_helper_is_gone_when_the_run_times_out(
    fake: Fake, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_HELPER_MODE", "silent")
    errors = await _run(ClaudeRunner(command=fake.cli, timeout_seconds=2))
    assert any(error and "Timed out" in error for error in errors), errors
    assert _gone(fake.helper_pid())


async def test_helper_is_gone_when_the_run_is_stopped(
    fake: Fake, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_HELPER_MODE", "silent")
    runner = ClaudeRunner(command=fake.cli, timeout_seconds=20)
    async for event in runner.run("hello"):
        if event.session_id:
            await runner.interrupt()
    assert runner.stop_requested
    assert _gone(fake.helper_pid())


async def test_helper_that_ignores_the_polite_stop_is_forced(
    fake: Fake, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_HELPER_MODE", "stubborn")
    monkeypatch.setenv("FAKE_HELPER_STUBBORN", "1")
    monkeypatch.setattr(proc_reap, "GROUP_GRACE_SECONDS", 0.3)
    await _run(ClaudeRunner(command=fake.cli, timeout_seconds=20))
    assert _gone(fake.helper_pid())


async def test_only_the_runs_own_helpers_are_ended(
    fake: Fake, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A bystander of the bot, and a command the chat started on purpose through
    its shell tool (its own session), keep running."""
    monkeypatch.setenv("FAKE_HELPER_MODE", "detached")
    bystander = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        await _run(ClaudeRunner(command=fake.cli, timeout_seconds=20))
        assert _gone(fake.helper_pid())
        await asyncio.sleep(0.3)
        assert bystander.poll() is None, "a process the run did not start was ended"
        assert _alive(fake.helper_pid(".detached")), "a command in its own session was ended"
    finally:
        bystander.kill()
        bystander.wait()


async def test_helpers_are_ended_even_if_stopping_the_cli_fails() -> None:
    group = proc_reap.RunGroup.reserve()
    assert group is not None
    own = await asyncio.create_subprocess_exec(
        sys.executable, "-c", "import time; time.sleep(30)", **group.spawn_options
    )
    try:
        runner = ClaudeRunner()
        runner._process = MagicMock(returncode=None)
        runner._process.terminate.side_effect = ProcessLookupError
        runner._group = group
        with pytest.raises(ProcessLookupError):
            await runner.kill()
        assert await asyncio.wait_for(own.wait(), 5) == -signal.SIGTERM
        assert not group.held()
    finally:
        if own.returncode is None:
            own.kill()
            await own.wait()


# --- Fix round 1, finding 1: the group id is never signalled once it could be someone else's


def _reserved_for_us(pgid: int) -> bool:
    """Is *pgid* at this instant the id of a child of ours that nobody has collected?

    While that is true the kernel gives the id to no other process or group, so a
    signal sent to it can only reach the run's own group.
    """
    try:
        fields = Path(f"/proc/{pgid}/stat").read_text().rsplit(")", 1)[1].split()
    except OSError:
        return False
    return int(fields[1]) == os.getpid()


async def test_every_signal_goes_to_a_group_id_still_reserved_for_the_run(
    fake: Fake, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Asked of the kernel at the moment of each signal, not assumed: the polite
    stop and the forced one both go out while the id cannot have been reused."""
    monkeypatch.setenv("FAKE_HELPER_MODE", "stubborn")
    monkeypatch.setenv("FAKE_HELPER_STUBBORN", "1")
    monkeypatch.setattr(proc_reap, "GROUP_GRACE_SECONDS", 0.3)
    real_killpg = os.killpg
    sent: list[tuple[str, bool]] = []

    def spy(pgid: int, sig: int) -> None:
        sent.append((signal.Signals(sig).name if sig else "probe", _reserved_for_us(pgid)))
        real_killpg(pgid, sig)

    monkeypatch.setattr(proc_reap.os, "killpg", spy)
    await _run(ClaudeRunner(command=fake.cli, timeout_seconds=20))
    assert _gone(fake.helper_pid())
    assert [name for name, _ in sent if name != "probe"] == ["SIGTERM", "SIGKILL"], sent
    assert all(reserved for _, reserved in sent), f"signalled an id that was up for reuse: {sent}"


async def test_nothing_is_signalled_once_the_id_could_belong_to_another_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The second AI's replacement-group model, without forcing a real id reuse.

    An id can only pass to another group after our placeholder child has been
    collected. Collect it behind the group's back during the grace wait and let
    "someone else" own the number from then on: nothing more may be sent.
    """
    group = proc_reap.RunGroup.reserve()
    assert group is not None
    owner = ["the run's helpers"]
    sent: list[tuple[str, str]] = []
    looks = 0

    def members() -> bool:
        nonlocal looks
        looks += 1
        if looks == 3:  # a helper lingers; then, mid-wait, the id changes hands
            os.waitpid(group.pgid, 0)
            owner[0] = "an unrelated replacement group"
        return True

    monkeypatch.setattr(group, "_members", members)
    monkeypatch.setattr(
        proc_reap.os,
        "killpg",
        lambda _pgid, sig: sent.append((signal.Signals(sig).name, owner[0])),
    )
    await group.end(grace=0.3)
    assert owner[0] == "an unrelated replacement group"
    assert sent == [("SIGTERM", "the run's helpers")]


async def test_a_released_group_is_never_signalled_again(monkeypatch: pytest.MonkeyPatch) -> None:
    group = proc_reap.RunGroup.reserve()
    assert group is not None
    assert group.held() and _reserved_for_us(group.pgid)
    assert group.spawn_options == {"process_group": group.pgid}
    await group.end()
    assert not group.held() and not _reserved_for_us(group.pgid)
    assert group.spawn_options == {}  # a later child is never put in a group we let go of

    sent: list[tuple[int, int]] = []
    monkeypatch.setattr(proc_reap.os, "killpg", lambda pgid, sig: sent.append((pgid, sig)))
    monkeypatch.setattr(group, "_members", lambda: True)
    await group.end(grace=0.1)
    assert sent == []


async def test_ending_one_runs_group_leaves_another_runs_helpers_alone() -> None:
    """Two chats at once: each run has its own group."""
    first, second = proc_reap.RunGroup.reserve(), proc_reap.RunGroup.reserve()
    assert first is not None and second is not None and first.pgid != second.pgid
    sleeper = [sys.executable, "-c", "import time; time.sleep(30)"]
    mine = await asyncio.create_subprocess_exec(*sleeper, **first.spawn_options)
    theirs = await asyncio.create_subprocess_exec(*sleeper, **second.spawn_options)
    try:
        await first.end()
        assert await asyncio.wait_for(mine.wait(), 5) == -signal.SIGTERM
        await asyncio.sleep(0.2)
        assert theirs.returncode is None and second.held()
    finally:
        await second.end()
        await asyncio.wait_for(theirs.wait(), 5)


async def test_giving_up_the_wait_still_ends_the_helpers_and_frees_the_id() -> None:
    group = proc_reap.RunGroup.reserve()
    assert group is not None
    stubborn = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN);"
        " print('ready', flush=True); time.sleep(30)",
        stdout=asyncio.subprocess.PIPE,
        **group.spawn_options,
    )
    try:
        assert stubborn.stdout is not None
        await stubborn.stdout.readline()
        ending = asyncio.create_task(group.end(grace=30))
        await asyncio.sleep(0.3)
        ending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await ending
        assert await asyncio.wait_for(stubborn.wait(), 5) == -signal.SIGKILL
        assert not group.held()
    finally:
        if stubborn.returncode is None:
            stubborn.kill()
            await stubborn.wait()


# --- Fix round 1, finding 2: the group is known before the CLI can exit


async def test_helper_is_gone_when_the_cli_exits_before_the_bot_gets_its_handle(
    fake: Fake, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The CLI starts a helper and dies at once; the bot is handed the process
    only after it has exited and been collected (a busy event loop)."""
    monkeypatch.setenv("FAKE_HELPER_MODE", "crash")
    create = asyncio.create_subprocess_exec

    async def late_handle(*args: object, **kwargs: object) -> asyncio.subprocess.Process:
        process = await create(*args, **kwargs)  # type: ignore[arg-type]
        await process.wait()
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", late_handle)
    errors = await _run(ClaudeRunner(command=fake.cli, timeout_seconds=20))
    assert any(error and "exited with code 1" in error for error in errors), errors
    assert _gone(fake.helper_pid()), "the helper of a CLI that exited at once outlived the run"


async def test_a_cli_that_cannot_start_leaves_no_reservation_behind(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    reserved: list[proc_reap.RunGroup] = []
    reserve = proc_reap.RunGroup.reserve

    def remember() -> proc_reap.RunGroup | None:
        group = reserve()
        if group is not None:
            reserved.append(group)
        return group

    monkeypatch.setattr(proc_reap.RunGroup, "reserve", staticmethod(remember))
    runner = ClaudeRunner(command=str(tmp_path / "no-such-cli"), timeout_seconds=5)
    with pytest.raises(FileNotFoundError):
        await _run(runner)
    assert len(reserved) == 1
    assert not reserved[0].held()
    assert runner._group is None
