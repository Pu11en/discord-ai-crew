"""Shared pytest fixtures for claude_discord tests.

These fixtures are automatically available to all test files in this directory.
Class-level fixtures with the same name take precedence (pytest scoping rules).
"""

from __future__ import annotations

import asyncio
import gc
import sys
import traceback
from collections.abc import Coroutine, Iterator
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import discord
import pytest

from claude_discord.claude.types import MessageType, StreamEvent

#: Every test starts from an unconfigured instance. A Discord/agent session
#: inherits the running bot's environment (CCDB_PROJECT_ROOTS, channel ids, the
#: category boundary), and a test that reads one of those passes on CI and fails
#: on the machine the bot runs on — 45 of them did. Sanitizing here makes a local
#: run mean the same thing as CI; a test that wants a value sets it with
#: monkeypatch.setenv.
_LEAKY_PREFIXES = (
    "CCDB_",
    "DISCORD_",
    "CLAUDE_",
    "ANTHROPIC_",
    "CODEX_",
    "ZAI_",
    "DEEPSEEK_",
    # The instance cogs read these; a session started by the bot inherits them.
    "EBIBOT_",
)
_KEPT = frozenset({"CLAUDE_CODE_ENTRYPOINT"})


#: How many tests may pass between full garbage collections (see _collect_garbage).
_FULL_SWEEP_EVERY = 200
_tests_since_full_sweep = [_FULL_SWEEP_EVERY]  # the first test does a full sweep


def _collect_garbage() -> None:
    """Collect this test's garbage cheaply; sweep everything every few hundred tests.

    A full ``gc.collect()`` after each of ~6,400 tests walked every imported
    module, class and test item each time and made the suite ~7x slower (about
    0.25s per test on CI). After each collection the surviving heap is frozen,
    so the next test's collection walks only objects created since — where its
    leaked cycles live. Every ``_FULL_SWEEP_EVERY`` tests the heap is unfrozen
    and fully collected, so garbage that outlived its test (and any leak in it)
    is still found. Nothing is ignored; only the walk is shorter.
    """
    _tests_since_full_sweep[0] += 1
    if _tests_since_full_sweep[0] >= _FULL_SWEEP_EVERY:
        _tests_since_full_sweep[0] = 0
        gc.unfreeze()
    gc.collect()
    gc.freeze()


@pytest.fixture(autouse=True)
def _async_failure_guard(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Attribute unhandled asyncio failures to the test that created them.

    Keep task references until teardown: otherwise a retained failed task can
    escape detection until process exit, after pytest has reported success.
    The task's _log_traceback flag is asyncio's own unhandled-exception marker;
    awaiting a failure or reading its exception clears it. Do not fail expected
    errors that the test/application actually retrieved.
    """
    tasks: list[asyncio.Task[Any]] = []
    errors: list[str] = []
    original_create = asyncio.BaseEventLoop.create_task
    original_handler = asyncio.BaseEventLoop.call_exception_handler

    def create_task(
        loop: asyncio.BaseEventLoop, coro: Coroutine[Any, Any, Any], **kwargs: Any
    ) -> asyncio.Task[Any]:
        task = original_create(loop, coro, **kwargs)
        tasks.append(task)
        return task

    def handle_exception(loop: asyncio.BaseEventLoop, context: dict[str, Any]) -> None:
        error = context.get("exception")
        detail = "".join(traceback.format_exception(error)) if error else repr(context)
        errors.append(f"{context.get('message', 'Asyncio failure')}: {detail}")
        original_handler(loop, context)

    monkeypatch.setattr(asyncio.BaseEventLoop, "create_task", create_task)
    monkeypatch.setattr(asyncio.BaseEventLoop, "call_exception_handler", handle_exception)
    yield
    for task in tasks:
        if task.done() and not task.cancelled() and getattr(task, "_log_traceback", False):
            error = task.exception()
            if error is not None:
                errors.append(f"{task.get_name()}: {''.join(traceback.format_exception(error))}")
    tasks.clear()
    # Flush fixture/mock cycles while pytest's warning/unraisable hooks are still
    # installed. The warning policy below does not suppress unrelated warnings.
    _collect_garbage()
    if errors:
        pytest.fail("Unexpected asynchronous failure(s):\n" + "\n".join(errors), pytrace=False)


@pytest.fixture(autouse=True)
def _unconfigured_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    for name in list(os.environ):
        if name.startswith(_LEAKY_PREFIXES) and name not in _KEPT:
            monkeypatch.delenv(name, raising=False)


if sys.platform == "win32" or sys.version_info[:2] == (3, 12):
    from asyncio import base_subprocess

    _original_try_finish = base_subprocess.BaseSubprocessTransport._try_finish

    def _try_finish_even_if_pipes_never_connected(self: base_subprocess.BaseSubprocessTransport):
        # CPython on Windows and on Python 3.12 (any platform): cancelling a task
        # mid-create_subprocess_exec can cancel the transport's _connect_pipes
        # before it runs, leaving pipe slots None forever, so _wait() never
        # resolves and pytest-asyncio's loop teardown hangs. Once closed and
        # exited, treat never-connected pipes as disconnected so the transport
        # can finish.
        if (
            self._closed  # type: ignore[attr-defined]
            and self._returncode is not None  # type: ignore[attr-defined]
            and not self._finished  # type: ignore[attr-defined]
            and all(p is None or p.disconnected for p in self._pipes.values())  # type: ignore[attr-defined]
        ):
            self._finished = True  # type: ignore[attr-defined]
            # Not self._call: that queues into _pending_calls, drained only by _connect_pipes.
            self._loop.call_soon(self._call_connection_lost, None)  # type: ignore[attr-defined]
            return
        _original_try_finish(self)

    base_subprocess.BaseSubprocessTransport._try_finish = _try_finish_even_if_pipes_never_connected  # type: ignore[method-assign]


@pytest.fixture(autouse=True)
def _isolate_operator_statusline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests must not execute commands from the operator's real settings file.

    Explicit paths and per-test patches still exercise statusline behavior.
    """
    from claude_discord.discord_ui import statusline

    original = statusline.read_statusline_command
    monkeypatch.setattr(
        statusline,
        "read_statusline_command",
        lambda settings_path=None: original(settings_path) if settings_path else None,
    )


@pytest.fixture(autouse=True)
def _isolate_capacity_recovery() -> Iterator[None]:
    """A coordinator installed by one test (e.g. setup_bridge) must not make the
    next test's scripted "429" wait thirty real seconds for a retry."""
    yield
    from claude_discord.cogs import _run_helper

    _run_helper.configure_capacity_recovery(None)


@pytest.fixture
def thread() -> MagicMock:
    """A MagicMock discord.Thread with send and id set."""
    t = MagicMock(spec=discord.Thread)
    t.id = 12345
    msg = MagicMock(spec=discord.Message)
    msg.edit = AsyncMock()
    t.send = AsyncMock(return_value=msg)
    return t


@pytest.fixture
def runner() -> MagicMock:
    """A MagicMock ClaudeRunner with interrupt() wired up.

    clone() returns the same mock so tests that set runner.run = ...
    keep working after _build_system_context triggers runner.clone().
    """
    r = MagicMock()
    r.interrupt = AsyncMock()
    r.clone = MagicMock(return_value=r)
    return r


@pytest.fixture
def repo() -> MagicMock:
    """A MagicMock SessionRepository with async save/get."""
    r = MagicMock()
    r.save = AsyncMock()
    r.get = AsyncMock(return_value=None)
    return r


@pytest.fixture(autouse=True)
def _patch_build_system_context(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Patch _build_system_context to return None by default.

    The always-on File Delivery injection causes runner.clone() on every run,
    which breaks tests using runner.run = async_gen on a plain MagicMock.
    Tests that need real system context should use @pytest.mark.real_system_context.
    """
    if "real_system_context" in {m.name for m in request.node.iter_markers()}:
        return
    monkeypatch.setattr(
        "claude_discord.cogs._run_helper._build_system_context",
        AsyncMock(return_value=None),
    )


def make_async_gen(events: list[StreamEvent]):
    """Return an async generator factory that yields the given events.

    Usage::

        runner.run = make_async_gen([event1, event2])
        async for e in runner.run("prompt"):
            ...
    """

    async def gen(*args, **kwargs):
        for e in events:
            yield e

    return gen


def simple_events(session_id: str = "sess-1") -> list[StreamEvent]:
    """Return a minimal sequence: SYSTEM + RESULT (no tool use)."""
    return [
        StreamEvent(message_type=MessageType.SYSTEM, session_id=session_id),
        StreamEvent(
            message_type=MessageType.RESULT,
            is_complete=True,
            text="Done.",
            session_id=session_id,
            cost_usd=0.01,
            duration_ms=500,
        ),
    ]


@pytest.fixture(autouse=True)
def _fresh_turn_updates():
    """Per-thread delivered-hint memory is process-wide; start every test empty."""
    from claude_discord import turn_updates

    turn_updates.reset()
    yield
    turn_updates.reset()
