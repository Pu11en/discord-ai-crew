"""Tests for the DeepSeek backend (DeepSeek Harness over the official SDK).

The SDK itself is never imported here: these tests drive the runner's own logic
— session identity, notification mapping, turn lifecycle, environment handling
— through a fake runtime, so they run without the optional extra installed.
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from claude_code_core import dsh_backend
from claude_code_core.dsh_backend import DshRunner
from claude_code_core.types import ImageData, MessageType, ToolCategory


@dataclass
class FakeNotification:
    method: str
    payload: dict[str, Any]


@dataclass
class FakeResult:
    session_id: str
    final_response: str = ""
    finish_reason: str | None = "completed"


@dataclass
class FakeSession:
    notifications: list[FakeNotification] = field(default_factory=list)
    result: FakeResult | None = None
    error: BaseException | None = None
    prompts: list[str] = field(default_factory=list)

    def run(self, prompt: str, *, on_notification=None) -> FakeResult:
        self.prompts.append(prompt)
        for notification in self.notifications:
            if on_notification is not None:
                on_notification(notification)
        if self.error is not None:
            raise self.error
        return self.result or FakeResult(session_id="fake")


@dataclass
class FakeClient:
    requests: list[tuple[str, dict[str, Any]]] = field(default_factory=list)

    def request(self, method: str, params: object = None, **_kwargs: object) -> None:
        self.requests.append((method, params if isinstance(params, dict) else {}))


class FakeRuntime:
    """Stands in for ``deepseek_harness.DeepSeekHarness``."""

    def __init__(self, session: FakeSession) -> None:
        self.session = session
        self.client = FakeClient()
        self.session_ids: list[str] = []

    def start_session(self, session_id: str) -> FakeSession:
        self.session_ids.append(session_id)
        return self.session

    def close(self) -> None:
        return None


@pytest.fixture(autouse=True)
def _clean_runtimes():
    dsh_backend.reset_runtimes()
    yield
    dsh_backend.reset_runtimes()


def _session_event(session_id: str, event: dict[str, Any]) -> FakeNotification:
    return FakeNotification(
        method="session.event",
        payload={"sessionId": session_id, "event": event},
    )


def _assistant_text(session_id: str, text: str) -> FakeNotification:
    return _session_event(
        session_id,
        {
            "type": "assistant/message",
            "data": {"message": {"content": [{"type": "text", "text": text}]}},
        },
    )


def _tool_call(session_id: str, name: str, arguments: object) -> FakeNotification:
    return _session_event(
        session_id,
        {
            "type": "tool/call",
            "data": {"callId": "call-1", "name": name, "arguments": arguments},
        },
    )


async def _collect(runner: DshRunner, prompt: str, session_id: str | None = None):
    return [event async for event in runner.run(prompt, session_id)]


# ── Session identity ────────────────────────────────────────


def test_unknown_session_id_is_replaced_with_a_fresh_one():
    runner = DshRunner()
    session_id, is_new = runner._session_for_turn(
        "session-stored-by-an-earlier-process", runner._runtime_key()
    )
    assert is_new is True
    assert session_id != "session-stored-by-an-earlier-process"


def test_a_session_this_process_started_is_continued():
    runner = DshRunner()
    first, _ = runner._session_for_turn(None, runner._runtime_key())
    again, is_new = runner._session_for_turn(first, runner._runtime_key())
    assert again == first
    assert is_new is False


def test_a_session_does_not_survive_a_runtime_switch():
    """`/model` mid-thread changes the runtime key, and a session id minted by
    one runtime is refused by another (lineage check) — so the switch must
    start a fresh session instead of erroring on every subsequent turn."""
    runner = DshRunner(model="deepseek-v4-flash", working_dir="/tmp/w")
    first, _ = runner._session_for_turn(None, runner._runtime_key())

    other = DshRunner(model="glm-5.2", working_dir="/tmp/w")
    again, is_new = other._session_for_turn(first, other._runtime_key())

    assert again != first
    assert is_new is True


def test_fresh_session_ids_never_repeat():
    runner = DshRunner()
    ids = {runner._session_for_turn(None, runner._runtime_key())[0] for _ in range(5)}
    assert len(ids) == 5


# ── Event mapping ───────────────────────────────────────────


def test_assistant_text_and_reasoning_become_events():
    runner = DshRunner()
    session_id = "session-a"
    notification = _session_event(
        session_id,
        {
            "type": "assistant/message",
            "data": {
                "message": {
                    "content": [
                        {"type": "reasoning", "text": "thinking hard"},
                        {"type": "text", "text": "the answer"},
                    ]
                }
            },
        },
    )
    events = runner._map_notification(notification, session_id)
    assert [e.text for e in events if e.text] == ["the answer"]
    assert [e.thinking for e in events if e.thinking] == ["thinking hard"]
    assert all(e.session_id == session_id for e in events)


def test_another_sessions_notifications_are_ignored():
    """A subagent session reports through the same subscription."""
    runner = DshRunner()
    events = runner._map_notification(_assistant_text("session-other", "hi"), "session-mine")
    assert events == []


def test_tool_calls_map_to_the_names_and_categories_the_ui_knows():
    runner = DshRunner()
    session_id = "session-a"
    events = runner._map_notification(
        _tool_call(session_id, "bash", json.dumps({"command": "ls -la"})),
        session_id,
    )
    (event,) = events
    assert event.tool_use is not None
    assert event.tool_use.tool_name == "Bash"
    assert event.tool_use.category is ToolCategory.COMMAND
    assert event.tool_use.tool_input == {"command": "ls -la"}
    assert event.tool_use.display_name == "Running: ls -la"


def test_read_tool_uses_the_claude_style_display_string():
    runner = DshRunner()
    session_id = "session-a"
    events = runner._map_notification(
        _tool_call(session_id, "read", json.dumps({"file_path": "/tmp/x.py"})),
        session_id,
    )
    assert events[0].tool_use is not None
    assert events[0].tool_use.category is ToolCategory.READ
    assert events[0].tool_use.display_name == "Reading: /tmp/x.py"


def test_unparsable_tool_arguments_do_not_break_the_event():
    runner = DshRunner()
    events = runner._map_notification(_tool_call("session-a", "bash", "not json"), "session-a")
    assert events[0].tool_use is not None
    assert events[0].tool_use.tool_input == {}


def test_unknown_tool_names_fall_back_to_other():
    runner = DshRunner()
    events = runner._map_notification(_tool_call("session-a", "mystery", "{}"), "session-a")
    assert events[0].tool_use is not None
    assert events[0].tool_use.category is ToolCategory.OTHER


def test_tool_results_carry_their_text():
    runner = DshRunner()
    session_id = "session-a"
    notification = _session_event(
        session_id,
        {
            "type": "tool/result",
            "data": {
                "message": {
                    "content": [
                        {
                            "type": "tool-result",
                            "toolCallId": "call-1",
                            "content": [{"type": "text", "text": "ccdb-tool-ok"}],
                        }
                    ]
                }
            },
        },
    )
    (event,) = runner._map_notification(notification, session_id)
    assert event.message_type is MessageType.USER
    assert event.tool_result_id == "call-1"
    assert event.tool_result_content == "ccdb-tool-ok"


def test_turn_end_error_becomes_a_completing_error_event():
    runner = DshRunner()
    session_id = "session-a"
    notification = _session_event(
        session_id,
        {
            "type": "turn/end",
            "data": {"reason": {"kind": "error", "error": {"message": "model exploded"}}},
        },
    )
    (event,) = runner._map_notification(notification, session_id)
    assert event.error == "model exploded"
    assert event.is_complete is True


def test_successful_turn_end_maps_to_nothing_until_the_turn_closes():
    runner = DshRunner()
    notification = _session_event(
        "session-a", {"type": "turn/end", "data": {"reason": {"kind": "completed"}}}
    )
    assert runner._map_notification(notification, "session-a") == []


def test_non_session_events_are_ignored():
    runner = DshRunner()
    notification = FakeNotification(method="session.status", payload={"sessionId": "session-a"})
    assert runner._map_notification(notification, "session-a") == []


# ── Turn lifecycle ──────────────────────────────────────────


async def test_run_streams_mapped_events_and_closes_the_turn(monkeypatch):
    runner = DshRunner(timeout_seconds=30)
    runtime = FakeRuntime(
        FakeSession(
            notifications=[_assistant_text("ignored", "x")],
            result=FakeResult(session_id="whatever", final_response="done"),
        )
    )
    monkeypatch.setattr(runner, "_ensure_runtime", lambda: runtime)
    # The session id is minted by the runner, so the fake must answer with it.
    session_id, _ = runner._session_for_turn(None, runner._runtime_key())
    runtime.session.notifications = [_assistant_text(session_id, "hello")]

    events = await _collect(runner, "hi", session_id)

    assert [e.text for e in events if e.text] == ["hello"]
    final = events[-1]
    assert final.is_complete is True
    assert final.error is None
    assert all(e.session_id == session_id for e in events)


async def test_every_event_carries_the_session_id_the_caller_must_store(monkeypatch):
    """The event processor drops session-less events, so this is load-bearing."""
    runner = DshRunner()
    monkeypatch.setattr(runner, "_ensure_runtime", lambda: FakeRuntime(FakeSession()))

    events = await _collect(runner, "hi")

    assert events, "a turn must always produce at least the closing event"
    assert all(e.session_id for e in events)
    assert len({e.session_id for e in events}) == 1


async def test_a_stored_id_from_another_process_starts_a_new_session(monkeypatch):
    runner = DshRunner()
    runtime = FakeRuntime(FakeSession())
    monkeypatch.setattr(runner, "_ensure_runtime", lambda: runtime)

    events = await _collect(runner, "hi", "session-written-by-a-previous-process")

    used = runtime.session_ids[0]
    assert used != "session-written-by-a-previous-process"
    assert events[-1].session_id == used


async def test_empty_prompt_fails_without_starting_a_runtime(monkeypatch):
    runner = DshRunner()

    def _explode() -> None:
        raise AssertionError("runtime must not start for an empty prompt")

    monkeypatch.setattr(runner, "_ensure_runtime", _explode)

    events = await _collect(runner, "   ")

    assert events[-1].error == "Empty prompt"
    assert events[-1].is_complete is True


async def test_runtime_startup_failure_is_reported_as_an_error_event(monkeypatch):
    runner = DshRunner()

    def _fail() -> None:
        raise RuntimeError("The DeepSeek backend needs the DeepSeek Harness SDK")

    monkeypatch.setattr(runner, "_ensure_runtime", _fail)

    events = await _collect(runner, "hi")

    assert events[-1].is_complete is True
    assert "DeepSeek Harness SDK" in (events[-1].error or "")


async def test_a_worker_that_raises_ends_the_turn_with_that_error(monkeypatch):
    runner = DshRunner()
    runtime = FakeRuntime(FakeSession(error=RuntimeError("runtime died")))
    monkeypatch.setattr(runner, "_ensure_runtime", lambda: runtime)

    events = await _collect(runner, "hi")

    assert "runtime died" in (events[-1].error or "")
    assert events[-1].is_complete is True


async def test_timeout_interrupts_and_reports(monkeypatch):
    """A timeout reports the error after the uncancellable worker finishes."""

    class HangingSession(FakeSession):
        def run(self, prompt: str, *, on_notification=None) -> FakeResult:
            import time

            time.sleep(0.5)
            return FakeResult(session_id="x")

    runner = DshRunner(timeout_seconds=1)
    runtime = FakeRuntime(HangingSession())
    monkeypatch.setattr(runner, "_ensure_runtime", lambda: runtime)
    runner.timeout_seconds = 0.05

    events = await _collect(runner, "hi")

    assert "Timed out" in (events[-1].error or "")
    # The SDK runtime has no cancel method; the timeout path waits for the
    # worker to return rather than sending a fictitious cancellation request.
    for _ in range(5):
        await asyncio.sleep(0)
    assert runtime.client.requests == []


async def test_interrupt_keeps_turn_active_until_worker_finishes(monkeypatch):
    """A Stop request cannot make an uncancellable worker look idle."""
    started = threading.Event()
    release = threading.Event()

    class BlockingSession(FakeSession):
        def run(self, prompt, *, on_notification=None):
            started.set()
            release.wait(timeout=10)
            return FakeResult(session_id="x")

    runner = DshRunner(timeout_seconds=30)
    runtime = FakeRuntime(BlockingSession())
    monkeypatch.setattr(runner, "_ensure_runtime", lambda: runtime)

    task = asyncio.create_task(_collect(runner, "hi"))
    for _ in range(200):  # the loop must be free for the turn to start
        if started.is_set():
            break
        await asyncio.sleep(0.05)
    assert started.is_set(), "the worker never started"

    try:
        await runner.interrupt()
        await asyncio.sleep(0.02)
        assert not task.done(), "the worker is still running, so the turn must stay active"
        assert runner.is_stopping is True
    finally:
        release.set()
        events = await asyncio.wait_for(task, timeout=5)

    assert runner.is_stopping is False
    assert any("still running" in (event.text or "") for event in events)
    assert "Stopped by the user" in (events[-1].error or "")
    assert runtime.client.requests == []  # measured: no cancel exists on the wire


async def test_cancelled_consumer_waits_for_worker_cleanup(monkeypatch):
    """Cancelling the stream must not free its run slot while the SDK is busy."""
    started, release = threading.Event(), threading.Event()

    class BlockingSession(FakeSession):
        def run(self, prompt, *, on_notification=None):
            started.set()
            release.wait(timeout=10)
            return FakeResult(session_id="x")

    runner = DshRunner()
    monkeypatch.setattr(runner, "_ensure_runtime", lambda: FakeRuntime(BlockingSession()))
    task = asyncio.create_task(_collect(runner, "hi"))
    try:
        assert await asyncio.to_thread(started.wait, 2)
        task.cancel()
        await asyncio.sleep(5.05)
        assert not task.done(), "cleanup must wait for the actual worker"
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task


async def test_interrupt_without_an_active_turn_is_a_noop(monkeypatch):
    runner = DshRunner()
    runtime = FakeRuntime(FakeSession())
    monkeypatch.setattr(runner, "_ensure_runtime", lambda: runtime)

    await runner.interrupt()

    assert runtime.client.requests == []


async def test_stop_during_runtime_startup_does_not_start_work(monkeypatch):
    started, release = threading.Event(), threading.Event()
    runtime = FakeRuntime(FakeSession())

    def ensure_runtime():
        started.set()
        release.wait(timeout=5)
        return runtime

    runner = DshRunner()
    monkeypatch.setattr(runner, "_ensure_runtime", ensure_runtime)
    task = asyncio.create_task(_collect(runner, "do not start this"))
    try:
        assert await asyncio.to_thread(started.wait, 2)
        await runner.interrupt()
    finally:
        release.set()
        events = await asyncio.wait_for(task, 2)

    assert runtime.session.prompts == []
    assert "Stopped by the user" in (events[-1].error or "")


async def test_images_are_warned_about_instead_of_silently_dropped(monkeypatch):
    """The bundled composition has no attachment store; dropping is a lie."""
    runner = DshRunner(images=[ImageData(data="iVBORw0KGgo=", media_type="image/png")])
    runtime = FakeRuntime(FakeSession())
    monkeypatch.setattr(runner, "_ensure_runtime", lambda: runtime)

    events = await _collect(runner, "look at this")

    warning = next(e for e in events if e.text and "image" in e.text.lower())
    assert warning.session_id is None  # the processor shows this as a notice
    assert "not sent to the model" in warning.text


# ── Standing instruction ────────────────────────────────────


def test_standing_instruction_prefixes_the_prompt():
    runner = DshRunner(append_system_prompt="Act, do not ask.")
    assert runner._with_standing_instruction("fix it") == "Act, do not ask.\n\nfix it"


def test_standing_instruction_is_absent_when_not_configured():
    runner = DshRunner()
    assert runner._with_standing_instruction("fix it") == "fix it"


def test_standing_instruction_binds_the_sessions_coordination_values():
    """A DSH runtime is a long-lived process shared by every thread on the same
    route and directory, so its environment cannot carry a per-thread
    ``DISCORD_THREAD_ID``. The per-turn instruction is the only channel that
    can, so the relay's shell variables are bound to literals before the model
    sees them — the copy-pasteable curl keeps working either way."""
    runner = DshRunner(
        api_port=9876,
        thread_id=110000000000000091,
        append_system_prompt=(
            'curl "$CCDB_API_URL/api/lounge" -d '
            "'{\"thread_id\": \"'$DISCORD_THREAD_ID'\"}'\n"
            'curl "$CCDB_API_URL/api/claims?resource=repo:x%23y'
            '&thread_id=$DISCORD_THREAD_ID"'
        ),
    )

    resolved = runner._with_standing_instruction("go")

    assert "$CCDB_API_URL" not in resolved
    assert "$DISCORD_THREAD_ID" not in resolved
    assert "http://127.0.0.1:9876/api/lounge" in resolved
    assert '\'{"thread_id": "110000000000000091"}\'' in resolved
    assert "thread_id=110000000000000091" in resolved


def test_standing_instruction_leaves_figures_alone_without_a_thread_or_api():
    """Nothing to bind means nothing changes — the prompt is passed through."""
    runner = DshRunner(append_system_prompt="run $CCDB_API_URL/api/health")
    assert runner._with_standing_instruction("go") == ("run $CCDB_API_URL/api/health\n\ngo")


async def test_standing_instruction_prefixes_every_turn(monkeypatch):
    """The per-turn system context (lounge, concurrency notice, file marker)
    is ephemeral and recomputed each message, so it must reach every turn —
    mirroring the Claude CLI, which re-appends on every run."""
    runner = DshRunner(append_system_prompt="Act, do not ask.")
    session = FakeSession()
    runtime = FakeRuntime(session)
    monkeypatch.setattr(runner, "_ensure_runtime", lambda: runtime)

    events = await _collect(runner, "first")
    session_id = events[-1].session_id
    assert session is not None
    await _collect(runner, "second", session_id)

    assert session.prompts == [
        "Act, do not ask.\n\nfirst",
        "Act, do not ask.\n\nsecond",
    ]


# ── Environment ─────────────────────────────────────────────


def test_build_env_hides_the_relays_own_credentials(monkeypatch):
    monkeypatch.setenv("DISCORD_BOT_TOKEN", "super-secret")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-deepseek")
    env = DshRunner()._build_env()
    assert "DISCORD_BOT_TOKEN" not in env
    assert env["DEEPSEEK_API_KEY"] == "sk-deepseek"


def test_runtime_env_carries_the_control_plane_address():
    """``child_env`` strips the control-plane credential from everything the
    relay inherits and requires each runner to inject it back explicitly."""
    env = DshRunner(api_port=9876, api_secret="s3cr3t")._runtime_env()
    assert env == {
        "CCDB_API_URL": "http://127.0.0.1:9876",
        "CCDB_API_SECRET": "s3cr3t",
    }


def test_runtime_env_is_empty_without_a_control_plane():
    assert DshRunner()._runtime_env() == {}


def test_build_env_injects_the_control_plane_after_stripping(monkeypatch):
    monkeypatch.setenv("CCDB_API_URL", "http://stale.example")
    monkeypatch.setenv("CCDB_API_SECRET", "stale")
    env = DshRunner(api_port=9876, api_secret="fresh")._build_env()
    assert env["CCDB_API_URL"] == "http://127.0.0.1:9876"
    assert env["CCDB_API_SECRET"] == "fresh"


def test_the_started_runtime_receives_the_control_plane_env(monkeypatch):
    starts: list[dict[str, object]] = []

    class Probe:
        def __init__(self, **kwargs: object) -> None:
            starts.append(kwargs)

        def start(self) -> None:
            return None

    monkeypatch.setattr(
        dsh_backend, "_require_sdk", lambda: type("S", (), {"DeepSeekHarness": Probe})
    )

    DshRunner(api_port=9876, api_secret="s3cr3t", working_dir="/tmp/w")._ensure_runtime()

    assert starts[0]["env"] == {
        "CCDB_API_URL": "http://127.0.0.1:9876",
        "CCDB_API_SECRET": "s3cr3t",
    }


def test_the_runtime_never_inherits_transport_credentials(monkeypatch):
    """The SDK copies os.environ wholesale, so startup is the only lever."""
    monkeypatch.setenv("DISCORD_BOT_TOKEN", "super-secret")
    seen: dict[str, str | None] = {}

    class Probe:
        def __init__(self, **_kwargs: object) -> None:
            seen["token"] = os.environ.get("DISCORD_BOT_TOKEN")

        def start(self) -> None:
            return None

    monkeypatch.setattr(
        dsh_backend, "_require_sdk", lambda: type("S", (), {"DeepSeekHarness": Probe})
    )

    runner = DshRunner()
    runner._ensure_runtime()

    assert seen["token"] is None
    assert os.environ["DISCORD_BOT_TOKEN"] == "super-secret"


# ── Protocol surface ────────────────────────────────────────


def test_clone_keeps_configuration_and_adds_no_turn_state():
    runner = DshRunner(
        model="deepseek-v4-pro",
        working_dir="/tmp/work",
        thread_id=42,
        effort="high",
        timeout_seconds=99,
        append_system_prompt="be brief",
    )
    clone = runner.clone()
    assert isinstance(clone, DshRunner)
    assert clone.model == "deepseek-v4-pro"
    assert clone.working_dir == "/tmp/work"
    assert clone.thread_id == 42
    assert clone.effort == "high"
    assert clone.timeout_seconds == 99
    assert clone.append_system_prompt == "be brief"
    assert clone._active_session is None


def test_clone_overrides_are_honoured():
    runner = DshRunner(model="deepseek-v4-flash", working_dir="/a")
    clone = runner.clone(model="deepseek-v4-pro", working_dir="/b")
    assert clone.model == "deepseek-v4-pro"
    assert clone.working_dir == "/b"


def test_clone_takes_the_per_turn_system_context():
    """``_run_helper`` passes ``append_system_prompt`` on essentially every
    turn; a clone that swallows it starves the model of the concurrency
    notice the other backends deliver."""
    runner = DshRunner(append_system_prompt="be brief")
    clone = runner.clone(append_system_prompt="turn context")
    assert clone.append_system_prompt == "turn context"
    # No override keeps the runner's own instruction.
    assert runner.clone().append_system_prompt == "be brief"


def test_describe_api_names_the_harness_route():
    runner = DshRunner(model="deepseek-v4-pro")
    assert runner.describe_api() == "DeepSeek Harness (deepseek-official/deepseek-v4-pro)"


def test_default_model_is_the_harness_default():
    assert DshRunner().model == dsh_backend.DEFAULT_MODEL


def test_shutdown_closes_every_runtime(monkeypatch):
    closed: list[bool] = []

    class Closable:
        def close(self) -> None:
            closed.append(True)

    with dsh_backend._RUNTIMES_LOCK:
        entry = dsh_backend._RuntimeEntry()
        entry.harness = Closable()
        dsh_backend._RUNTIMES[("m", "p", "/w")] = entry

    dsh_backend.shutdown_runtimes()

    assert closed == [True]
    assert dsh_backend._RUNTIMES == {}


def test_missing_sdk_reports_the_extra(monkeypatch):
    import importlib

    real_import = importlib.import_module

    def _no_sdk(name: str, *args: object, **kwargs: object):
        if name == dsh_backend.SDK_MODULE:
            raise ImportError("No module named 'deepseek_harness'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", _no_sdk)

    assert dsh_backend.dsh_sdk_available() is False
    with pytest.raises(RuntimeError, match="deepseek"):
        dsh_backend._require_sdk()


# ── Wiring ──────────────────────────────────────────────────


def test_create_backend_builds_the_dsh_runner():
    from claude_code_core.backend import create_backend

    runner = create_backend(backend="dsh", model="deepseek-v4-pro")
    assert isinstance(runner, DshRunner)
    assert runner.model == "deepseek-v4-pro"


def test_dsh_is_a_selectable_backend():
    from claude_discord.backend_settings import ALL_BACKENDS

    assert "dsh" in ALL_BACKENDS


def test_factory_defaults_name_a_model_and_a_command():
    from claude_discord.backend_factory import DEFAULT_COMMAND, DEFAULT_MODEL

    assert DEFAULT_MODEL["dsh"] == dsh_backend.DEFAULT_MODEL
    assert DEFAULT_COMMAND["dsh"] == "dsh"


def test_backend_names_map_to_the_embed_tag():
    from claude_discord.cogs.event_processor import _backend_name_from_runner

    assert _backend_name_from_runner(DshRunner()) == "dsh"


def test_model_suggestions_are_available_without_network():
    from claude_discord.cogs.backend_command import SUGGESTED_MODELS

    values = [value for value, _ in SUGGESTED_MODELS["dsh"]]
    assert dsh_backend.DEFAULT_MODEL in values
    assert "deepseek-v4-pro" in values


async def test_autocomplete_falls_back_when_discovery_is_off(monkeypatch):
    from claude_discord.model_catalog import dsh_model_choices

    monkeypatch.setenv("CCDB_MODEL_DISCOVERY", "0")
    fallback = [("deepseek-v4-flash", "fallback")]
    assert await dsh_model_choices(fallback=fallback) == fallback


def test_the_backend_only_starts_one_runtime_per_model_and_directory(monkeypatch):
    """A runtime is initialised with a fixed model route; it cannot be shared."""
    starts: list[dict[str, object]] = []

    class Probe:
        def __init__(self, **kwargs: object) -> None:
            starts.append(kwargs)

        def start(self) -> None:
            return None

    monkeypatch.setattr(
        dsh_backend, "_require_sdk", lambda: type("S", (), {"DeepSeekHarness": Probe})
    )

    runner = DshRunner(model="deepseek-v4-flash", working_dir="/tmp/w")
    first = runner._ensure_runtime()
    second = runner._ensure_runtime()
    other_model = DshRunner(model="deepseek-v4-pro", working_dir="/tmp/w")._ensure_runtime()

    assert first is second
    assert other_model is not first
    assert len(starts) == 2
    assert starts[0]["model"] == "deepseek-v4-flash"
    assert starts[0]["cwd"] == "/tmp/w"


def test_effort_is_forwarded_to_the_runtime(monkeypatch):
    starts: list[dict[str, object]] = []

    class Probe:
        def __init__(self, **kwargs: object) -> None:
            starts.append(kwargs)

        def start(self) -> None:
            return None

    monkeypatch.setattr(
        dsh_backend, "_require_sdk", lambda: type("S", (), {"DeepSeekHarness": Probe})
    )
    DshRunner(effort="high", working_dir="/tmp/w")._ensure_runtime()

    assert starts[0]["reasoning_effort"] == "high"


def test_a_changed_effort_starts_a_new_runtime(monkeypatch):
    """Effort is fixed at runtime creation; a change must not silently keep
    serving the old runtime's effort."""
    starts: list[dict[str, object]] = []

    class Probe:
        def __init__(self, **kwargs: object) -> None:
            starts.append(kwargs)

        def start(self) -> None:
            return None

    monkeypatch.setattr(
        dsh_backend, "_require_sdk", lambda: type("S", (), {"DeepSeekHarness": Probe})
    )

    runner = DshRunner(model="deepseek-v4-flash", working_dir="/tmp/w", effort="low")
    low = runner._ensure_runtime()
    runner.effort = "high"
    high = runner._ensure_runtime()

    assert low is not high
    assert [kwargs.get("reasoning_effort") for kwargs in starts] == ["low", "high"]


# ── Runtime home ─────────────────────────────────────────────


def _probe_sdk(monkeypatch, starts: list[dict[str, object]]) -> None:
    class Probe:
        def __init__(self, **kwargs: object) -> None:
            starts.append(kwargs)

        def start(self) -> None:
            return None

    monkeypatch.setattr(
        dsh_backend, "_require_sdk", lambda: type("S", (), {"DeepSeekHarness": Probe})
    )


def test_a_runtime_gets_a_home_with_no_configuration(monkeypatch, tmp_path):
    """The SDK refuses an implicit ``~/.dsh``, so ccdb must name a state
    directory itself — an unconfigured deployment would otherwise fail its
    very first turn."""
    starts: list[dict[str, object]] = []
    _probe_sdk(monkeypatch, starts)
    monkeypatch.delenv("DSH_HOME", raising=False)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))

    DshRunner(working_dir="/tmp/w")._ensure_runtime()

    home = Path(str(starts[0]["dsh_home"]))
    assert home == tmp_path / "state" / "ccdb" / "dsh"
    assert home.is_dir()


def test_env_dsh_home_wins_over_the_default(monkeypatch, tmp_path):
    starts: list[dict[str, object]] = []
    _probe_sdk(monkeypatch, starts)
    monkeypatch.setenv("DSH_HOME", str(tmp_path / "from-env"))

    DshRunner(working_dir="/tmp/w")._ensure_runtime()

    assert Path(str(starts[0]["dsh_home"])) == tmp_path / "from-env"


def test_explicit_dsh_home_beats_the_environment(monkeypatch, tmp_path):
    starts: list[dict[str, object]] = []
    _probe_sdk(monkeypatch, starts)
    monkeypatch.setenv("DSH_HOME", str(tmp_path / "from-env"))

    DshRunner(dsh_home=str(tmp_path / "explicit"), working_dir="/tmp/w")._ensure_runtime()

    assert Path(str(starts[0]["dsh_home"])) == tmp_path / "explicit"


# ── Provider routes ─────────────────────────────────────────


@pytest.mark.parametrize(
    ("model", "explicit", "expected_route", "expected_model"),
    [
        ("deepseek-v4-pro", None, "deepseek-official", "deepseek-v4-pro"),
        ("deepseek-v4-flash", None, "deepseek-official", "deepseek-v4-flash"),
        ("glm-5.2", None, "zai", "glm-5.2"),
        ("GLM-5-Turbo", None, "zai", "GLM-5-Turbo"),
        # An explicit route wins over the prefix, and is stripped from the id.
        ("glm-5.2", "deepseek-official", "deepseek-official", "glm-5.2"),
        ("zai/glm-5.2", None, "zai", "glm-5.2"),
        ("deepseek-official/deepseek-v4-pro", None, "deepseek-official", "deepseek-v4-pro"),
        # An unknown model still runs, on the harness's own adapter.
        ("something-new", None, "deepseek-official", "something-new"),
    ],
)
def test_provider_route_follows_the_model_name(model, explicit, expected_route, expected_model):
    from claude_code_core.dsh_backend import resolve_provider

    assert resolve_provider(model, explicit) == (expected_route, expected_model)


def test_runner_splits_the_route_out_of_the_model():
    runner = DshRunner(model="glm-5.2")
    assert runner.route == "zai"
    assert runner.model == "glm-5.2"
    assert runner.describe_api() == "DeepSeek Harness (zai/glm-5.2)"


def test_one_runtime_per_route_even_for_the_same_directory(monkeypatch, tmp_path):
    """A runtime is bound to one route at handshake, so routes never share one."""
    starts: list[dict[str, object]] = []

    class Probe:
        def __init__(self, **kwargs: object) -> None:
            starts.append(kwargs)

        def start(self) -> None:
            return None

    monkeypatch.setattr(
        dsh_backend, "_require_sdk", lambda: type("S", (), {"DeepSeekHarness": Probe})
    )
    patch = tmp_path / "providers.patch.yml"

    DshRunner(model="deepseek-v4-flash", working_dir="/tmp/w", patch_path=patch)._ensure_runtime()
    DshRunner(model="deepseek-v4-flash", working_dir="/tmp/w", patch_path=patch)._ensure_runtime()
    DshRunner(model="glm-5.2", working_dir="/tmp/w", patch_path=patch)._ensure_runtime()

    assert [s["provider"] for s in starts] == ["deepseek-official", "zai"]
    assert starts[0]["model"] == "deepseek-v4-flash"
    assert starts[1]["model"] == "glm-5.2"


def test_the_route_patch_file_is_passed_to_the_runtime(monkeypatch, tmp_path):
    (tmp_path / "providers.patch.yml").write_text("- id: llm-pi-ai\n", encoding="utf-8")
    seen: dict[str, object] = {}

    class Probe:
        def __init__(self, **kwargs: object) -> None:
            seen.update(kwargs)

        def start(self) -> None:
            return None

    monkeypatch.setattr(
        dsh_backend, "_require_sdk", lambda: type("S", (), {"DeepSeekHarness": Probe})
    )
    DshRunner(
        model="glm-5.2",
        working_dir="/tmp/w",
        patch_path=tmp_path / "providers.patch.yml",
    )._ensure_runtime()

    assert seen["patches"] == (str(tmp_path / "providers.patch.yml"),)


def test_patch_file_is_written_once_and_left_alone_afterwards(tmp_path):
    from claude_code_core.dsh_backend import DEFAULT_PATCH_CONTENT, ensure_patch_file

    target = tmp_path / "nested" / "providers.patch.yml"
    assert ensure_patch_file(target) == target
    assert target.read_text(encoding="utf-8") == DEFAULT_PATCH_CONTENT

    # An operator's own edit must survive; the file is config, not package state.
    target.write_text("- id: llm-pi-ai\n  config: {}\n", encoding="utf-8")
    ensure_patch_file(target)
    assert target.read_text(encoding="utf-8") == "- id: llm-pi-ai\n  config: {}\n"


def test_default_patch_names_the_zai_route_and_its_credential():
    """The shipped default is what makes GLM available without hand-written YAML."""
    assert "llm-pi-ai" in dsh_backend.DEFAULT_PATCH_CONTENT
    assert "zai:" in dsh_backend.DEFAULT_PATCH_CONTENT
    assert "ZAI_API_KEY" in dsh_backend.DEFAULT_PATCH_CONTENT


def test_unwritable_patch_location_does_not_break_the_backend(tmp_path):
    """A read-only config dir must degrade to DeepSeek-only, not to a crash."""
    from claude_code_core.dsh_backend import ensure_patch_file

    blocked = tmp_path / "file-not-dir"
    blocked.write_text("x", encoding="utf-8")
    assert ensure_patch_file(blocked / "providers.patch.yml") is None


def test_patch_path_env_override_is_read_when_used(monkeypatch, tmp_path):
    """A live config change must take effect without a restart."""
    from claude_code_core.dsh_backend import DEFAULT_PATCH_PATH, resolve_patch_path

    monkeypatch.delenv("CCDB_DSH_PATCH", raising=False)
    assert resolve_patch_path() == DEFAULT_PATCH_PATH

    custom = tmp_path / "routes.yml"
    monkeypatch.setenv("CCDB_DSH_PATCH", str(custom))
    assert resolve_patch_path() == custom


def test_max_tokens_notice_is_session_less_so_it_renders():
    """A truncated answer must not close with a clean "Done": the notice is
    session-less so the processor renders it as a visible warning."""
    events = DshRunner()._map_turn_end({"reason": {"kind": "max-tokens"}}, "ccdb-whatever")
    assert len(events) == 1
    assert events[0].message_type == MessageType.SYSTEM
    assert events[0].session_id is None
    assert "truncated" in (events[0].text or "")


# ── Context estimate (D10b) ─────────────────────────────────


class TestContextEstimate:
    """DSH exposes no usage, so the nudge runs on prompt + reply characters / 4."""

    def test_the_estimate_is_characters_over_four_rounded_up(self):
        assert dsh_backend.estimate_tokens("") == 0
        assert dsh_backend.estimate_tokens("abcd") == 1
        assert dsh_backend.estimate_tokens("abcde") == 2

    def test_the_window_follows_the_model_with_an_env_override(self, monkeypatch):
        monkeypatch.delenv("CCDB_DSH_CONTEXT_WINDOW", raising=False)
        assert dsh_backend.context_window_for("deepseek-v4-flash") == 128_000
        assert dsh_backend.context_window_for("glm-5.3") == 200_000
        assert dsh_backend.context_window_for("mystery") == dsh_backend.DEFAULT_CONTEXT_WINDOW
        monkeypatch.setenv("CCDB_DSH_CONTEXT_WINDOW", "64000")
        assert dsh_backend.context_window_for("deepseek-v4-flash") == 64_000
        monkeypatch.setenv("CCDB_DSH_CONTEXT_WINDOW", "lots")
        assert dsh_backend.context_window_for("deepseek-v4-flash") == 128_000

    async def test_the_closing_event_carries_an_accumulating_estimate(self, monkeypatch):
        runner = DshRunner(model="deepseek-v4-flash")
        runtime = FakeRuntime(FakeSession())
        monkeypatch.setattr(runner, "_ensure_runtime", lambda: runtime)
        session_id, _ = runner._session_for_turn(None, runner._runtime_key())
        runtime.session.notifications = [_assistant_text(session_id, "y" * 400)]

        first = (await _collect(runner, "x" * 100, session_id))[-1]
        runtime.session.notifications = [_assistant_text(session_id, "y" * 400)]
        second = (await _collect(runner, "x" * 100, session_id))[-1]

        assert first.is_complete and first.context_estimated is True
        assert first.context_window == 128_000
        prompt_tokens = dsh_backend.estimate_tokens(runner._with_standing_instruction("x" * 100))
        assert first.input_tokens == prompt_tokens + 100
        assert second.input_tokens == 2 * (prompt_tokens + 100)
        assert first.cache_read_tokens is None and first.cache_creation_tokens is None

    async def test_a_fresh_session_starts_its_estimate_at_zero(self, monkeypatch):
        runner = DshRunner(model="deepseek-v4-flash")
        monkeypatch.setattr(runner, "_ensure_runtime", lambda: FakeRuntime(FakeSession()))

        first = (await _collect(runner, "x" * 400))[-1]
        other = (await _collect(runner, "x" * 400))[-1]

        assert first.session_id != other.session_id
        assert first.input_tokens == other.input_tokens

    async def test_an_error_turn_still_reports_the_estimate(self, monkeypatch):
        runner = DshRunner(model="deepseek-v4-flash")
        session = FakeSession(error=RuntimeError("boom"))
        monkeypatch.setattr(runner, "_ensure_runtime", lambda: FakeRuntime(session))

        final = (await _collect(runner, "hello"))[-1]

        assert final.error and final.context_estimated is True
        assert final.context_window == 128_000
