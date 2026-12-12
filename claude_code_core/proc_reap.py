"""Never leave a child process behind when its caller stops waiting.

``await proc.communicate()`` that is cancelled (a build stopped, the bot shutting
down, an ``asyncio.wait_for`` deadline) leaves the child running and its pipe
transport open. The transport is then closed by the garbage collector, often
after the event loop has gone, which raises "Event loop is closed" and leaves a
zombie. :func:`communicate_or_kill` kills and reaps the child first.

A CLI that starts helpers of its own (MCP servers) is a second case: stopping the
CLI does not stop a helper that never notices its pipe closing, and that helper
is then handed to the user's init and lives on. :class:`RunGroup` reserves a
process group for the run before the CLI starts, the CLI is started inside it,
and the group is ended once the CLI is gone (SIGTERM, short grace, SIGKILL: the
MCP Python SDK's ``terminate_posix_process_tree`` sequence).

What makes that safe is who owns the group's id. It is the pid of a placeholder
child of ours that we do not collect until the last signal has been sent, and
POSIX gives a pid to nobody else until its parent has waited for it. Signalling
the group before waiting for its leader is the same rule Go programs and
coreutils ``timeout`` rely on. A bare group number kept after its leader was
collected can be handed to an unrelated group; that is never done here.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

#: Upper bound on reaping a killed child. A grandchild that inherited the pipes
#: can keep them open after the child dies; the caller must not wait forever.
REAP_TIMEOUT_SECONDS = 5.0

#: How long a group's leftover members get to stop by themselves before SIGKILL.
GROUP_GRACE_SECONDS = 2.0

_GROUP_POLL_SECONDS = 0.05


class RunGroup:
    """A process group reserved for one run: its CLI and the helpers that starts.

    :meth:`reserve` it, start the CLI with :attr:`spawn_options`, and :meth:`end`
    it when the run is over. The group exists before the CLI does, so a CLI that
    exits at once cannot slip past it. A command the CLI deliberately moves to a
    session of its own (its shell tool does) has left the group and keeps running.

    Linux only (members are listed from ``/proc``, and joining a group whose
    leader has already exited is only checked there); elsewhere :meth:`reserve`
    returns ``None`` and nothing changes.
    """

    def __init__(self, anchor: subprocess.Popen[bytes]) -> None:
        #: A child that exits at once and stays uncollected until :meth:`release`.
        #: Its pid is the group's id, and nobody else can get that number meanwhile.
        self._anchor: subprocess.Popen[bytes] | None = anchor
        self.pgid = anchor.pid

    @classmethod
    def reserve(cls) -> RunGroup | None:
        """A fresh group in our own session, or ``None`` where that is not possible."""
        if sys.platform != "linux":
            return None
        try:
            anchor = subprocess.Popen(  # fixed argv, our own interpreter, empty environment
                [sys.executable, "-I", "-S", "-c", ""],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env={},
                process_group=0,
            )
        except (OSError, ValueError):
            logger.warning("Could not reserve a process group for this run", exc_info=True)
            return None
        return cls(anchor)

    @property
    def spawn_options(self) -> dict[str, Any]:
        """Splat into ``create_subprocess_exec`` to start a child inside the group."""
        return {"process_group": self.pgid} if self.held() else {}

    def held(self) -> bool:
        """``True`` while the group's id is still ours and nobody else's.

        Asked of the kernel each time: the placeholder must still be our own child
        that has not been collected (``WNOWAIT`` looks without collecting).
        """
        anchor = self._anchor
        if anchor is None or anchor.returncode is not None:
            return False
        try:
            os.waitid(os.P_PID, anchor.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
        except OSError:
            return False
        return True

    def _signal(self, sig: int) -> bool:
        """Signal the group, only while its id is :meth:`held`. No await in between."""
        if not self.held():
            return False
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(self.pgid, sig)
        return True

    def _members(self) -> bool:
        """Is anything but the placeholder still running in the group?"""
        try:
            names = os.listdir("/proc")
        except OSError:
            return True  # cannot look: assume so, the id is held either way
        for name in names:
            if not name.isdigit() or int(name) == self.pgid:
                continue
            try:
                fields = Path("/proc", name, "stat").read_text().rsplit(")", 1)[1].split()
                if fields[0] != "Z" and int(fields[2]) == self.pgid:
                    return True
            except (OSError, IndexError, ValueError):
                continue  # gone while we looked
        return False

    async def end(self, grace: float | None = None) -> None:
        """End every process still in the group, then let go of its id.

        Call it after the CLI has been stopped. Returns at once when nothing is
        left, which is the usual case. SIGTERM, then SIGKILL for whatever is still
        there after *grace* seconds (:data:`GROUP_GRACE_SECONDS`).
        """
        try:
            if not self._members() or not self._signal(signal.SIGTERM):
                return
            logger.info("Process group %d outlived its CLI; ending what it left running", self.pgid)
            loop = asyncio.get_running_loop()
            deadline = loop.time() + (GROUP_GRACE_SECONDS if grace is None else grace)
            try:
                while loop.time() < deadline:
                    await asyncio.sleep(_GROUP_POLL_SECONDS)
                    if not self._members():
                        return
            except BaseException:
                # Our caller stopped waiting: do not leave the group half-ended.
                self._signal(signal.SIGKILL)
                raise
            if self._signal(signal.SIGKILL):
                logger.warning("Process group %d ignored SIGTERM; sent SIGKILL", self.pgid)
        finally:
            self.release()

    def release(self) -> None:
        """Collect the placeholder. From here on the group is never signalled."""
        anchor, self._anchor = self._anchor, None
        if anchor is None:
            return
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            # Popen only signals a child it has not collected yet, so this cannot
            # reach anyone else either.
            anchor.kill()
            anchor.wait(timeout=REAP_TIMEOUT_SECONDS)


async def kill_and_reap(proc: asyncio.subprocess.Process) -> None:
    """Kill *proc* if it is still running and wait (bounded) for it and its pipes."""
    if proc.returncode is None:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
    with contextlib.suppress(Exception):
        await asyncio.wait_for(proc.communicate(), REAP_TIMEOUT_SECONDS)


async def communicate_or_kill(
    proc: asyncio.subprocess.Process, stdin_data: bytes | None = None
) -> tuple[bytes, bytes]:
    """``proc.communicate(stdin_data)``; if interrupted, kill and reap *proc*, then re-raise."""
    try:
        return await proc.communicate(stdin_data)
    except BaseException:
        await kill_and_reap(proc)
        raise
