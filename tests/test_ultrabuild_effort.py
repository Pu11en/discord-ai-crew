"""Each build role runs at its own thinking level (CCDB_ULTRABUILD_ROLE_EFFORT).

Builders xhigh, checkers high, merge sessions the CLI default; each changeable by
env. No test starts a model: argv is only constructed, never run.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import aiosqlite
import pytest

from claude_code_core.runner import ClaudeRunner
from claude_discord.backend_factory import BackendFactory
from claude_discord.backend_settings import NO_EFFORT, BackendSettings
from claude_discord.database.settings_repo import SettingsRepository
from claude_discord.ext.ultrabuild_api import DiscordBuildBridge
from claude_discord.ultrabuild import Build, UltrabuildConfig
from claude_discord.ultrabuild_headless import HeadlessSessions
from tests.test_ultrabuild import (
    FakeBridge,
    FakeGit,
    MemStore,
    built,
    check,
    config,
    engine_for,
    plan,
    tid,
)

_EFFORT_ENV = (
    "CCDB_ULTRABUILD_ROLE_EFFORT",
    "CCDB_ULTRABUILD_BUILDER_EFFORT",
    "CCDB_ULTRABUILD_CHECKER_EFFORT",
    "CCDB_ULTRABUILD_MERGE_EFFORT",
)


@pytest.fixture
def parts() -> tuple[FakeBridge, FakeGit, MemStore]:
    return FakeBridge(), FakeGit(), MemStore()


def _clear(monkeypatch: Any) -> None:
    for name in _EFFORT_ENV:
        monkeypatch.delenv(name, raising=False)


def test_off_by_default_no_effort_for_any_role(monkeypatch: Any) -> None:
    _clear(monkeypatch)
    cfg = UltrabuildConfig.from_env()
    assert (cfg.builder_effort, cfg.checker_effort, cfg.merge_effort) == ("", "", "")


def test_flag_on_gives_role_defaults_and_env_overrides_each(monkeypatch: Any) -> None:
    _clear(monkeypatch)
    monkeypatch.setenv("CCDB_ULTRABUILD_ROLE_EFFORT", "on")
    cfg = UltrabuildConfig.from_env()
    # Merge: "none" clears any inherited level, so it really runs at the CLI default.
    assert (cfg.builder_effort, cfg.checker_effort, cfg.merge_effort) == (
        "xhigh",
        "high",
        NO_EFFORT,
    )
    monkeypatch.setenv("CCDB_ULTRABUILD_BUILDER_EFFORT", "high")
    monkeypatch.setenv("CCDB_ULTRABUILD_CHECKER_EFFORT", "medium")
    monkeypatch.setenv("CCDB_ULTRABUILD_MERGE_EFFORT", "low")
    cfg = UltrabuildConfig.from_env()
    assert (cfg.builder_effort, cfg.checker_effort, cfg.merge_effort) == ("high", "medium", "low")


async def _run_to_merge(tmp_path: Path, parts: Any, **kw: Any) -> FakeBridge:
    bridge, git, _ = parts
    engine = engine_for(tmp_path, parts, **kw)
    _, out = await engine.start(plan(tmp_path))
    build = out["build"]
    git.conflicts.add(tid(build, "form", "branch"))
    _, out = await built(engine, build["id"], "form", tid(build, "form"))
    await check(engine, build["id"], "form", tid(out["build"], "form", "check_thread_id"))
    return bridge


@pytest.mark.asyncio
async def test_fake_bridge_gets_each_roles_effort(tmp_path: Path, parts: Any) -> None:
    bridge = await _run_to_merge(
        tmp_path, parts, builder_effort="xhigh", checker_effort="high", merge_effort=NO_EFFORT
    )
    assert {s["effort"] for s in bridge.by_title("build ")} == {"xhigh"}
    assert {s["effort"] for s in bridge.by_title("check ")} == {"high"}
    merge = bridge.by_title("merge form")
    assert merge and merge[0]["effort"] == NO_EFFORT


@pytest.mark.asyncio
async def test_env_values_reach_the_fake_bridge(
    tmp_path: Path, parts: Any, monkeypatch: Any
) -> None:
    _clear(monkeypatch)
    monkeypatch.setenv("CCDB_ULTRABUILD_ROLE_EFFORT", "on")
    monkeypatch.setenv("CCDB_ULTRABUILD_BUILDER_EFFORT", "max")
    monkeypatch.setenv("CCDB_ULTRABUILD_CHECKER_EFFORT", "medium")
    monkeypatch.setenv("CCDB_ULTRABUILD_MERGE_EFFORT", "low")
    env = UltrabuildConfig.from_env()
    bridge = await _run_to_merge(
        tmp_path,
        parts,
        builder_effort=env.builder_effort,
        checker_effort=env.checker_effort,
        merge_effort=env.merge_effort,
    )
    assert {s["effort"] for s in bridge.by_title("build ")} == {"max"}
    assert {s["effort"] for s in bridge.by_title("check ")} == {"medium"}
    assert bridge.by_title("merge form")[0]["effort"] == "low"


# -- the real argv, hidden (headless) sessions -------------------------------------


def _factory(effort: str | None = None) -> BackendFactory:
    return BackendFactory(
        claude_command="claude",
        codex_command="codex",
        permission_mode="acceptEdits",
        working_dir=None,
        timeout_seconds=300,
        dangerously_skip_permissions=False,
        allowed_tools=None,
        append_system_prompt=None,
        effort=effort,
    )


def _server_with_factory(effort: str | None = None) -> MagicMock:
    cog = MagicMock()
    cog._factory = _factory(effort)
    server = MagicMock()
    server.bot.cogs.get.return_value = cog
    return server


def _build(tmp_path: Path) -> Build:
    return Build(
        id="b1",
        title="t",
        project_dir=str(tmp_path),
        planning_thread_id=900,
        parts=[],
        merge_worktree=str(tmp_path / "b1" / "_merge"),
    )


@pytest.mark.asyncio
async def test_hidden_builder_argv_has_effort_and_it_survives_a_restart(tmp_path: Path) -> None:
    server = _server_with_factory()
    bridge = DiscordBuildBridge(server, config(tmp_path, quiet=True))
    made: list[Any] = []
    real = bridge._make_runner

    def spy(backend: str, model: str, session: int, working_dir: str) -> Any:
        runner = real(backend, model, session, working_dir)
        made.append(runner)
        return runner

    assert bridge.headless is not None
    bridge.headless.make_runner = spy
    headless = bridge.headless
    headless._kick = lambda s, *a, **k: headless._save(s)  # saved, but no CLI run
    sid = await bridge.start_session(
        build=_build(tmp_path),
        title="build form (t)",
        prompt="go",
        working_dir=str(tmp_path),
        backend="claude",
        model="opus",
        effort="xhigh",
    )
    runner = made[-1]
    assert isinstance(runner, ClaudeRunner)
    args = runner._build_args("go", session_id=None)
    assert args[args.index("--effort") + 1] == "xhigh"

    # A bot restart: the saved record brings the effort back for the next turn.
    again = HeadlessSessions(spy, root=str(tmp_path), replay_unanswered=False)
    session = again._load(sid)
    assert session is not None and session.effort == "xhigh"
    rebuilt = again._runner_for(session)
    args = rebuilt._build_args("go", session_id=None)
    assert args[args.index("--effort") + 1] == "xhigh"


async def _hidden_argv(tmp_path: Path, effort: str, factory_effort: str | None) -> list[str]:
    server = _server_with_factory(factory_effort)
    bridge = DiscordBuildBridge(server, config(tmp_path, quiet=True))
    assert bridge.headless is not None
    bridge.headless._kick = MagicMock()
    made: list[Any] = []
    real = bridge._make_runner
    bridge.headless.make_runner = lambda *a: made.append(real(*a)) or made[-1]
    await bridge.start_session(
        build=_build(tmp_path),
        title="merge form (t)",
        prompt="go",
        working_dir=str(tmp_path),
        backend="claude",
        model="opus",
        effort=effort,
    )
    return made[-1]._build_args("go", session_id=None)


@pytest.mark.asyncio
async def test_hidden_merge_session_drops_an_inherited_effort(tmp_path: Path) -> None:
    assert "--effort" not in await _hidden_argv(tmp_path, NO_EFFORT, "xhigh")
    assert "--effort" not in await _hidden_argv(tmp_path, NO_EFFORT, None)


@pytest.mark.asyncio
async def test_hidden_flag_off_keeps_the_inherited_effort(tmp_path: Path) -> None:
    args = await _hidden_argv(tmp_path, "", "xhigh")
    assert args[args.index("--effort") + 1] == "xhigh"


# -- the real argv, visible (Discord thread) sessions -------------------------------


async def _settings() -> BackendSettings:
    db = Path(tempfile.mkdtemp()) / "settings.db"
    async with aiosqlite.connect(str(db)) as conn:
        await conn.execute("CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        await conn.commit()
    return BackendSettings(
        SettingsRepository(str(db)),
        env_backend="claude",
        env_model_for_claude="sonnet",
        env_model_for_codex="",
    )


async def _visible_argv(tmp_path: Path, effort: str, global_effort: str | None) -> list[str]:
    import discord

    from claude_discord.cogs.claude_chat import ClaudeChatCog

    settings = await _settings()
    if global_effort:
        await settings.set_effort("claude", global_effort)
    cog = ClaudeChatCog.__new__(ClaudeChatCog)
    cog._factory = _factory()  # type: ignore[attr-defined]
    cog._backend_settings = settings  # type: ignore[attr-defined]
    cog.runner = ClaudeRunner(command="claude", model="sonnet")  # type: ignore[attr-defined]
    thread = MagicMock()
    thread.id = 4242
    thread.name = "build form (t)"

    async def spawn_session(channel: Any, prompt: str, **kw: Any) -> Any:
        await settings.set_backend(kw["backend"], thread_id=thread.id)
        if kw.get("before_start") is not None:
            await kw["before_start"](thread)
        return thread

    cog.spawn_session = spawn_session  # type: ignore[method-assign]
    channel = MagicMock(spec=discord.TextChannel)
    server = MagicMock()
    server.bot.cogs.get.return_value = cog
    server.bot.get_channel.return_value = channel
    server._record_thread_metadata = AsyncMock()
    bridge = DiscordBuildBridge(server, config(tmp_path))
    build = _build(tmp_path)
    build.channel_id = 1
    await bridge.start_session(
        build=build,
        title="a session (t)",
        prompt="go",
        working_dir=str(tmp_path),
        backend="claude",
        model="opus",
        effort=effort,
    )
    runner = await cog._build_runner_for_thread(
        thread_id=thread.id,
        model_override=None,
        tools_override=None,
        fork_session=False,
        working_dir_override=None,
        effort_override=None,
    )
    return runner._build_args("go", session_id=None)  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_visible_builder_thread_argv_has_effort(tmp_path: Path) -> None:
    args = await _visible_argv(tmp_path, "xhigh", "medium")
    assert args[args.index("--effort") + 1] == "xhigh"


@pytest.mark.asyncio
async def test_visible_merge_thread_drops_a_global_effort(tmp_path: Path) -> None:
    assert "--effort" not in await _visible_argv(tmp_path, NO_EFFORT, "xhigh")


@pytest.mark.asyncio
async def test_visible_flag_off_keeps_the_global_effort(tmp_path: Path) -> None:
    args = await _visible_argv(tmp_path, "", "xhigh")
    assert args[args.index("--effort") + 1] == "xhigh"
