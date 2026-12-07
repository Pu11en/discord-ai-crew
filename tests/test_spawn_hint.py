"""The spawn hint: a session asked for another session must be able to open it itself."""

from __future__ import annotations

from unittest.mock import MagicMock

from claude_code_core.memory_surface import MemorySurface
from claude_discord.cogs._run_helper import _build_system_context
from claude_discord.cogs.run_config import RunConfig
from claude_discord.spawn_hint import build_spawn_hint


def test_hint_names_the_endpoint_parent_person_and_folder():
    hint = build_spawn_hint(thread_id=555, actor_id=42, working_dir="/home/x/proj")
    assert "/api/spawn" in hint
    assert '"parent_thread_id": "555"' in hint
    assert '"user_id": "42"' in hint
    assert '"working_dir": "/home/x/proj"' in hint
    assert "$CCDB_API_SECRET" in hint


def test_folder_with_quotes_stays_valid_json():
    hint = build_spawn_hint(thread_id=1, actor_id=2, working_dir='/a/"b"')
    assert '"working_dir": "/a/\\"b\\""' in hint


def test_hint_only_applies_when_asked_and_opens_a_helper():
    hint = build_spawn_hint(thread_id=1, actor_id=2, working_dir="/w")
    assert "asks you to start" in hint
    assert '"empty": true' in hint
    # Session families: a sub-job is an opt-in ↳ helper that closes itself when done;
    # leaving the role out keeps a separate, long-lived session.
    assert "closes itself" in hint and "<the job in plain words>" in hint
    # Helpers add hands, they never park the conversation (Casey, 1 Dec 2026).
    assert "isn't waiting on" in hint and "keep talking here" in hint
    assert '"role": "helper"' in hint and '"done_when"' in hint


def test_hint_is_small_enough_to_inject_every_turn():
    assert len(build_spawn_hint(thread_id=1, actor_id=2, working_dir="/w")) < 1000


def _runner(api_port: int | None) -> MagicMock:
    runner = MagicMock()
    runner.working_dir = "/tmp/example"
    runner.model = "test-model"
    runner.api_port = api_port
    return runner


async def test_injected_with_control_plane_and_person():
    context = await _build_system_context(
        RunConfig(surface=MemorySurface(), runner=_runner(8080), prompt="x", notify_user_id=42)
    )
    assert context is not None
    assert "## Starting another session" in context
    assert '"working_dir": "/tmp/example"' in context


async def test_not_injected_without_control_plane():
    context = await _build_system_context(
        RunConfig(surface=MemorySurface(), runner=_runner(None), prompt="x", notify_user_id=42)
    )
    assert context is None or "Starting another session" not in context
