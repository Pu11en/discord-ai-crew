"""Never leave a child process behind when its caller stops waiting.

``await proc.communicate()`` that is cancelled (a build stopped, the bot shutting
down, an ``asyncio.wait_for`` deadline) leaves the child running and its pipe
transport open. The transport is then closed by the garbage collector, often
after the event loop has gone, which raises "Event loop is closed" and leaves a
zombie. :func:`communicate_or_kill` kills and reaps the child first.
"""

from __future__ import annotations

import asyncio
import contextlib

#: Upper bound on reaping a killed child. A grandchild that inherited the pipes
#: can keep them open after the child dies; the caller must not wait forever.
REAP_TIMEOUT_SECONDS = 5.0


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
