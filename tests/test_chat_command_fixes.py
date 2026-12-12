"""Chat command fixes (evening build, 7 Dec).

1. A Codex chat that already answered is freed within seconds, never a false
   "Timed out" (``CCDB_CODEX_DRAIN_BOUND``).
2. A manual /compact that succeeds runs once, no rerun (``CCDB_COMPACT_ONCE``).
3. Rewind on a chat that isn't Claude refuses and changes nothing
   (``CCDB_REWIND_CLAUDE_ONLY``).
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import discord
import pytest

from claude_code_core.codex_runner import CodexRunner
from claude_code_core.models import init_db
from claude_code_core.parser import parse_line
from claude_discord.claude.types import MessageType, StreamEvent
from claude_discord.cogs._run_helper import run_claude_with_config
from claude_discord.cogs.claude_chat import ClaudeChatCog
from claude_discord.cogs.run_config import RunConfig
from claude_discord.cogs.surface_commands import SurfaceCommandsCog
from claude_discord.command_surface import CommandSurface
from claude_discord.database.repository import SessionRepository

# ---------------------------------------------------------------------------
# 1. Codex: finished answer, process that never exits
# ---------------------------------------------------------------------------

_FAKE_CODEX = """\
import json, sys, time
sys.stdin.read()
for line in (
    {"type": "thread.started", "thread_id": "0199aaaa-bbbb-cccc-dddd-eeeeffff0000"},
    {"type": "item.completed",
     "item": {"id": "i0", "type": "agent_message", "text": "The finished answer."}},
    {"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": 5}},
):
    print(json.dumps(line), flush=True)
time.sleep(600)
"""


@pytest.fixture
def stuck_codex(tmp_path: Path) -> Path:
    """A fake Codex CLI: prints a whole turn, then never exits or closes stdout."""
    script = tmp_path / "fake_codex.py"
    script.write_text(_FAKE_CODEX, encoding="utf-8")
    launcher = tmp_path / "codex"
    launcher.write_text(f"#!{sys.executable}\nexec(open({str(script)!r}).read())\n")
    launcher.chmod(0o755)
    return launcher


async def _collect(runner: CodexRunner) -> tuple[list[StreamEvent], float]:
    started = time.monotonic()
    events = [event async for event in runner.run("hello")]
    return events, time.monotonic() - started


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


class TestCodexDrainBound:
    async def test_finished_answer_returns_fast_and_process_ends(
        self, stuck_codex: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CCDB_CODEX_DRAIN_BOUND", "on")
        runner = CodexRunner(command=str(stuck_codex), working_dir=str(tmp_path))

        events, elapsed = await _collect(runner)

        assert elapsed < 10, f"took {elapsed:.1f}s"
        assert any(e.text == "The finished answer." for e in events)
        assert any(e.is_complete and not e.error for e in events)
        assert not any("Timed out" in (e.error or "") for e in events)
        assert runner._process is not None
        assert runner._process.returncode is not None
        assert not _alive(runner._process.pid)

    async def test_flag_off_keeps_todays_wait(
        self, stuck_codex: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("CCDB_CODEX_DRAIN_BOUND", raising=False)
        runner = CodexRunner(command=str(stuck_codex), working_dir=str(tmp_path), timeout_seconds=1)

        events, _ = await _collect(runner)

        assert any("Timed out" in (e.error or "") for e in events)

    async def test_a_turn_still_running_keeps_the_full_timeout(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """No turn.completed yet: the bound does not apply, the turn timeout does."""
        monkeypatch.setenv("CCDB_CODEX_DRAIN_BOUND", "on")
        script = tmp_path / "slow.py"
        script.write_text(
            "import json, sys, time\nsys.stdin.read()\n"
            'print(json.dumps({"type": "turn.started"}), flush=True)\ntime.sleep(600)\n',
            encoding="utf-8",
        )
        launcher = tmp_path / "codex"
        launcher.write_text(f"#!{sys.executable}\nexec(open({str(script)!r}).read())\n")
        launcher.chmod(0o755)
        runner = CodexRunner(command=str(launcher), working_dir=str(tmp_path), timeout_seconds=1)

        events, _ = await _collect(runner)

        assert any("Timed out" in (e.error or "") for e in events)


# ---------------------------------------------------------------------------
# 2. /compact runs once
# ---------------------------------------------------------------------------


def _compact_thread() -> MagicMock:
    thread = MagicMock(spec=discord.Thread)
    message = MagicMock(spec=discord.Message)
    message.edit = AsyncMock()
    thread.send = AsyncMock(return_value=message)
    thread.id = 42
    return thread


def _compact_line(trigger: str) -> str:
    """The compact line exactly as the Claude program streams it (2.1.332, stream-json)."""
    return json.dumps(
        {
            "type": "system",
            "subtype": "compact_boundary",
            "session_id": "sess-c",
            "uuid": "5f0c2a8e-0000-4000-8000-000000000001",
            "compact_metadata": {"trigger": trigger, "pre_tokens": 48211},
        }
    )


def test_parser_reads_the_streamed_compact_label() -> None:
    event = parse_line(_compact_line("manual"))
    assert event is not None and event.is_compact
    assert event.compact_trigger == "manual"
    assert event.compact_pre_tokens == 48211


def _compact_runner(trigger: str) -> tuple[MagicMock, list[str]]:
    prompts: list[str] = []
    runner = MagicMock()
    runner.working_dir = None
    runner.images = None
    runner.interrupt = AsyncMock()

    async def run(prompt: str, *args: object, **kwargs: object):
        prompts.append(prompt)
        yield StreamEvent(message_type=MessageType.SYSTEM, session_id="sess-c")
        if len(prompts) == 1:
            compact = parse_line(_compact_line(trigger))
            assert compact is not None
            yield compact
        yield StreamEvent(
            message_type=MessageType.RESULT,
            is_complete=True,
            session_id="sess-c",
            cost_usd=0.0,
            duration_ms=10,
        )

    runner.run = run
    runner.clone = MagicMock(return_value=runner)
    return runner, prompts


class TestCompactOnce:
    async def test_manual_compact_runs_once(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CCDB_COMPACT_ONCE", "on")
        runner, prompts = _compact_runner("manual")
        config = RunConfig(
            thread=_compact_thread(),
            runner=runner,
            prompt="/compact",
            session_id="sess-c",
            chat_only=True,
        )

        await run_claude_with_config(config)

        assert prompts == ["/compact"]
        runner.interrupt.assert_not_awaited()

    async def test_automatic_compact_mid_turn_still_reruns(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CCDB_COMPACT_ONCE", "on")
        runner, prompts = _compact_runner("auto")
        config = RunConfig(
            thread=_compact_thread(), runner=runner, prompt="check X", session_id="sess-c"
        )

        await run_claude_with_config(config)

        assert len(prompts) == 2
        runner.interrupt.assert_awaited_once()

    async def test_flag_off_keeps_todays_rerun(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("CCDB_COMPACT_ONCE", raising=False)
        runner, prompts = _compact_runner("manual")
        config = RunConfig(
            thread=_compact_thread(),
            runner=runner,
            prompt="/compact",
            session_id="sess-c",
            chat_only=True,
        )

        await run_claude_with_config(config)

        assert len(prompts) == 2


# ---------------------------------------------------------------------------
# 3. Rewind refuses on a chat that isn't Claude
# ---------------------------------------------------------------------------

THREAD = 555


@pytest.fixture
async def sessions(tmp_path: Path) -> SessionRepository:
    path = str(tmp_path / "sessions.db")
    await init_db(path)
    repo = SessionRepository(path)
    await repo.save(THREAD, "0199aaaa-1111", working_dir=str(tmp_path), backend="codex")
    return repo


def _interaction() -> MagicMock:
    item = MagicMock(spec=discord.Interaction)
    item.user = SimpleNamespace(id=42)
    item.guild_id = 10
    thread = MagicMock(spec=discord.Thread)
    thread.id = THREAD
    thread.parent_id = 200
    item.channel = thread
    item.channel_id = THREAD
    item.response = MagicMock()
    item.response.send_message = AsyncMock()
    item.response.is_done = MagicMock(return_value=False)
    item.followup = MagicMock()
    item.followup.send = AsyncMock()
    return item


def _chat_cog(repo: SessionRepository) -> ClaudeChatCog:
    bot = MagicMock()
    bot.channel_id = 999
    runner = MagicMock()
    runner.clone = MagicMock(return_value=MagicMock())
    return ClaudeChatCog(bot=bot, repo=repo, runner=runner)


def _surface_cog(chat: ClaudeChatCog) -> SurfaceCommandsCog:
    return SurfaceCommandsCog(
        MagicMock(), surface=CommandSurface.for_control_centers(100), repo=chat.repo, chat=chat
    )


def _said(interaction: MagicMock) -> str:
    return interaction.response.send_message.call_args.args[0]


class TestRewindClaudeOnly:
    async def test_slash_rewind_refuses_on_codex_and_keeps_the_record(
        self, sessions: SessionRepository, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CCDB_REWIND_CLAUDE_ONLY", "on")
        before = await sessions.get(THREAD)
        cog = _chat_cog(sessions)
        interaction = _interaction()

        with patch("claude_discord.cogs.claude_chat.find_session_jsonl") as lookup:
            await cog.rewind_session.callback(cog, interaction)

        assert "Rewind works only in Claude chats" in _said(interaction)
        assert interaction.response.send_message.call_args.kwargs.get("ephemeral") is True
        assert "view" not in interaction.response.send_message.call_args.kwargs
        lookup.assert_not_called()
        assert await sessions.get(THREAD) == before

    async def test_session_menu_rewind_refuses_on_codex_and_keeps_the_record(
        self, sessions: SessionRepository, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CCDB_REWIND_CLAUDE_ONLY", "on")
        before = await sessions.get(THREAD)
        surface = _surface_cog(_chat_cog(sessions))
        interaction = _interaction()

        await surface.actions.rewind(interaction)

        assert "Rewind works only in Claude chats" in _said(interaction)
        assert await sessions.get(THREAD) == before

    @pytest.mark.parametrize("backend", ["claude", None])
    async def test_claude_thread_still_shows_the_turn_picker(
        self,
        sessions: SessionRepository,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        backend: str | None,
    ) -> None:
        monkeypatch.setenv("CCDB_REWIND_CLAUDE_ONLY", "on")
        if backend == "claude":
            await sessions.save(THREAD, "sess-claude", working_dir=str(tmp_path), backend="claude")
        else:
            await sessions.delete(THREAD)
            await sessions.save(THREAD, "sess-claude", working_dir=str(tmp_path))
        jsonl = tmp_path / "sess-claude.jsonl"
        jsonl.write_text(
            json.dumps({"type": "user", "uuid": "u1", "message": {"content": "first ask"}}) + "\n",
            encoding="utf-8",
        )
        turn = SimpleNamespace(uuid="u1", text="first ask", line_index=0, timestamp=None)
        cog = _chat_cog(sessions)
        interaction = _interaction()

        with (
            patch("claude_discord.cogs.claude_chat.find_session_jsonl", return_value=jsonl),
            patch("claude_discord.cogs.claude_chat.parse_user_turns", return_value=[turn]),
            patch("claude_discord.cogs.claude_chat.RewindSelectView") as picker,
        ):
            await cog.rewind_session.callback(cog, interaction)

        assert interaction.response.send_message.call_args.kwargs["view"] is picker.return_value
        assert "Rewind" in _said(interaction)

    async def test_flag_off_keeps_todays_behaviour(
        self, sessions: SessionRepository, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("CCDB_REWIND_CLAUDE_ONLY", raising=False)
        cog = _chat_cog(sessions)
        interaction = _interaction()

        with patch("claude_discord.cogs.claude_chat.find_session_jsonl", return_value=None):
            await cog.rewind_session.callback(cog, interaction)

        assert "No conversation history found" in _said(interaction)
