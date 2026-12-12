"""Claude Code CLI runner.

Spawns `claude -p --output-format stream-json` as an async subprocess
and yields StreamEvent objects.

Security note: We use create_subprocess_exec (not shell=True) to safely
pass user prompts as arguments without shell injection risk.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import signal
import sys
from collections.abc import AsyncGenerator
from pathlib import Path

from .api_provider import detect_api_provider
from .child_env import STRIPPED_ENV_KEYS, strip_transport_credentials
from .parser import parse_line
from .proc_reap import RunGroup
from .types import ImageData, MessageType, StreamEvent
from .win_subprocess import NO_WINDOW

# Re-export for backward compatibility
__all__ = ["ClaudeRunner", "ImageData"]

logger = logging.getLogger(__name__)

# Sentinel to distinguish "not provided" from None (which means "no tool restrictions").
_UNSET = object()


def _resolve_windows_cmd(cmd_path: Path) -> list[str] | None:
    """Resolve a Windows npm .cmd/.bat wrapper to ``[node, cli_js]``.

    npm installs a thin ``.cmd`` wrapper that references the real ``.js``
    entry-point via the ``%~dp0`` batch variable (the wrapper's own directory).
    ``create_subprocess_exec`` cannot execute ``.cmd`` files directly, so we
    read the wrapper, extract the ``.js`` path, and prepend the ``node``
    executable.

    Returns ``[node_exe, js_path]`` on success, ``None`` if the wrapper cannot
    be resolved (caller falls back to the original command).
    """
    try:
        content = cmd_path.read_text(encoding="utf-8", errors="ignore")
        match = re.search(r'"%~dp0\\([^"]+\.js)"', content)
        if match:
            cli_js = cmd_path.parent / match.group(1)
            if cli_js.exists():
                node = shutil.which("node") or "node"
                return [node, str(cli_js)]
    except OSError:
        pass

    cli_js = cmd_path.parent / "node_modules" / "@anthropic-ai" / "claude-code" / "cli.js"
    if cli_js.exists():
        node = shutil.which("node") or "node"
        return [node, str(cli_js)]

    logger.warning(
        "Windows .cmd wrapper %s could not be resolved to a Node.js script; "
        "Claude CLI will likely fail to start",
        cmd_path,
    )
    return None


#: After a result, how long a steerable run waits for the CLI to take in words it
#: was sent but has not echoed yet, before it gives up and ends the run.
STEER_GRACE_SECONDS = 60.0


def _is_replayed_user(line: str) -> bool:
    """The CLI echoing back a user message it took in (``--replay-user-messages``)."""
    try:
        data = json.loads(line)
    except ValueError:
        return False
    return isinstance(data, dict) and data.get("type") == "user" and data.get("isReplay") is True


class ClaudeRunner:
    """Manages Claude Code CLI subprocess execution."""

    def __init__(
        self,
        command: str = "claude",
        model: str = "sonnet",
        permission_mode: str = "acceptEdits",
        working_dir: str | None = None,
        timeout_seconds: int = 300,
        allowed_tools: list[str] | None = None,
        dangerously_skip_permissions: bool = False,
        include_partial_messages: bool = True,
        api_port: int | None = None,
        api_secret: str | None = None,
        thread_id: int | None = None,
        append_system_prompt: str | None = None,
        images: list[ImageData] | None = None,
        fork_session: bool = False,
        effort: str | None = None,
        tools: list[str] | None = None,
        strict_mcp_config: bool = False,
        provider: str | None = None,
    ) -> None:
        self.command = command
        if provider not in (None, "zai"):
            raise ValueError(f"Unknown Claude Code provider: {provider!r}")
        self.provider = provider
        self.model = model
        self.permission_mode = permission_mode
        self.working_dir = working_dir
        self.timeout_seconds = timeout_seconds
        self.allowed_tools = allowed_tools
        # ``tools`` is the *available* built-in set (``--tools``), which is an
        # enforcement; ``allowed_tools`` only pre-approves. None = CLI default.
        self.tools = tools
        self.strict_mcp_config = strict_mcp_config
        self.dangerously_skip_permissions = dangerously_skip_permissions
        self.include_partial_messages = include_partial_messages
        self.api_port = api_port
        self.api_secret = api_secret
        self.thread_id = thread_id
        self.append_system_prompt = append_system_prompt
        self.images = images
        self.fork_session = fork_session
        self.effort = effort
        #: Opt-in: new words may be written into the live run (:meth:`steer`).
        #: The CLI echoes each user message it takes in (``--replay-user-messages``),
        #: so the run knows whether words still wait for another result.
        self.steerable = False
        self._sent = 0
        self._replayed = 0
        self._steered: list[str] = []
        self._process: asyncio.subprocess.Process | None = None
        #: The process group reserved for this run: the CLI plus the helpers it
        #: starts (its MCP servers). Ended with the run, see :meth:`kill`.
        self._group: RunGroup | None = None
        #: True once this run was asked to stop (Stop button, a newer message, a
        #: compaction rerun): a cut-off request is then expected, not a failure.
        self.stop_requested = False

    async def run(
        self,
        prompt: str,
        session_id: str | None = None,
    ) -> AsyncGenerator[StreamEvent, None]:
        """Run Claude Code CLI and yield stream events.

        Uses create_subprocess_exec (not shell) to avoid injection risks.
        The prompt is passed as a direct argument to the claude binary.

        Args:
            prompt: The user's message/prompt.
            session_id: Optional session ID to resume.

        Yields:
            StreamEvent objects parsed from stream-json output.
        """
        self.stop_requested = False
        args = self._build_args(prompt, session_id)
        env = self._build_env()
        cwd = self.working_dir or os.getcwd()

        logger.info(
            "Starting Claude CLI: %s (cwd=%s, pid will follow)",
            " ".join(args[:6]) + " ...",
            cwd,
        )

        stdin_mode = asyncio.subprocess.PIPE
        self._sent = 0
        self._replayed = 0
        self._steered = []

        # Reserved before the CLI exists, so a CLI that exits at once is covered too.
        self._group = RunGroup.reserve()
        try:
            self._process = await asyncio.create_subprocess_exec(
                *args,
                stdin=stdin_mode,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=cwd,
                env=env,
                limit=10 * 1024 * 1024,
                **NO_WINDOW,
                **(self._group.spawn_options if self._group else {}),
            )
        except BaseException:
            await self._end_group()
            raise

        logger.info("Claude CLI started: pid=%s", self._process.pid)

        if self._process.stdin is not None:
            await self._send_stream_json_message(prompt)

        try:
            async for event in self._read_stream():
                yield event
        except TimeoutError:
            logger.warning("Claude CLI timed out after %ds", self.timeout_seconds)
            yield StreamEvent(
                raw={},
                message_type=MessageType.RESULT,
                is_complete=True,
                error=f"Timed out after {self.timeout_seconds} seconds",
            )
        finally:
            await self._cleanup()

    def clone(
        self,
        thread_id: int | None = None,
        model: str | None = None,
        append_system_prompt: str | None = None,
        allowed_tools: list[str] | None | object = _UNSET,
        fork_session: bool = False,
        working_dir: str | None | object = _UNSET,
        effort: str | None | object = _UNSET,
    ) -> ClaudeRunner:
        """Create a fresh runner with the same configuration but no active process."""
        return ClaudeRunner(
            command=self.command,
            model=model if model is not None else self.model,
            permission_mode=self.permission_mode,
            working_dir=(
                self.working_dir if working_dir is _UNSET else working_dir  # type: ignore[arg-type]
            ),
            timeout_seconds=self.timeout_seconds,
            allowed_tools=(
                self.allowed_tools if allowed_tools is _UNSET else allowed_tools  # type: ignore[arg-type]
            ),
            dangerously_skip_permissions=self.dangerously_skip_permissions,
            include_partial_messages=self.include_partial_messages,
            api_port=self.api_port,
            api_secret=self.api_secret,
            thread_id=thread_id if thread_id is not None else self.thread_id,
            append_system_prompt=(
                append_system_prompt
                if append_system_prompt is not None
                else self.append_system_prompt
            ),
            fork_session=fork_session,
            effort=(
                self.effort if effort is _UNSET else effort  # type: ignore[arg-type]
            ),
            tools=self.tools,
            strict_mcp_config=self.strict_mcp_config,
            provider=self.provider,
        )

    async def steer(self, text: str) -> bool:
        """Write ``text`` into the running CLI as a new user message.

        Only for a runner with ``steerable`` set and a live process. The CLI
        takes it in at its next step (after the running tool call), within the
        same run; the run keeps reading until every message it was sent has
        been taken in and answered. ``False`` means nothing was written.
        """
        process = self._process
        if (
            not self.steerable
            or process is None
            or process.returncode is not None
            or process.stdin is None
        ):
            return False
        message = {
            "type": "user",
            "message": {"role": "user", "content": [{"type": "text", "text": text}]},
        }
        try:
            process.stdin.write((json.dumps(message) + "\n").encode())
            await process.stdin.drain()
        except Exception:
            logger.warning("steer: failed to write to stdin", exc_info=True)
            return False
        self._sent += 1
        self._steered.append(text)
        return True

    def untaken(self) -> list[str]:
        """Steered words the CLI never took in (it echoes them in order)."""
        missing = self._sent - self._replayed
        return list(self._steered[-missing:]) if missing > 0 and self._steered else []

    async def inject_tool_result(self, request_id: str, data: dict) -> None:
        """Send a tool result or permission/elicitation response via stdin."""
        if self._process is None or self._process.stdin is None:
            logger.warning("inject_tool_result: no active process stdin, ignoring")
            return
        payload = {"request_id": request_id, **data}
        line = json.dumps(payload) + "\n"
        try:
            self._process.stdin.write(line.encode())
            await self._process.stdin.drain()
            logger.debug("Injected tool result for request %s", request_id)
        except Exception:
            logger.warning("inject_tool_result: failed to write to stdin", exc_info=True)

    async def _send_stream_json_message(self, prompt: str) -> None:
        """Write the initial user message to stdin in stream-json format."""
        assert self._process is not None and self._process.stdin is not None

        content: list[dict] = []
        for img in self.images or []:
            content.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": img.media_type,
                        "data": img.data,
                    },
                }
            )
            logger.debug("Added base64 image (%s, %d chars)", img.media_type, len(img.data))

        if prompt:
            content.append({"type": "text", "text": prompt})

        message = {
            "type": "user",
            "message": {"role": "user", "content": content},
        }
        line = json.dumps(message) + "\n"
        try:
            self._process.stdin.write(line.encode())
            await self._process.stdin.drain()
            self._sent += 1
            logger.debug("Sent stream-json user message (%d image(s))", len(content) - 1)
        except Exception:
            logger.warning("_send_stream_json_message: failed to write to stdin", exc_info=True)

    async def interrupt(self) -> None:
        """Interrupt the subprocess with SIGINT (graceful stop)."""
        self.stop_requested = True
        if self._process and self._process.returncode is None:
            if os.name == "nt":
                self._process.terminate()
            else:
                self._process.send_signal(signal.SIGINT)
            try:
                await asyncio.wait_for(self._process.wait(), timeout=10)
            except TimeoutError:
                await self.kill()

    async def kill(self) -> None:
        """Terminate the subprocess, force-killing if it doesn't stop in time.

        Then end whatever the CLI started and left running (an MCP server that
        never noticed its pipe closing), so no run leaves a process behind.
        """
        self.stop_requested = True
        try:
            if self._process and self._process.returncode is None:
                self._process.terminate()
                try:
                    await asyncio.wait_for(self._process.wait(), timeout=5)
                except TimeoutError:
                    self._process.kill()
                    await self._process.wait()
        finally:
            await self._end_group()

    async def _end_group(self) -> None:
        group, self._group = self._group, None
        if group is not None:
            await group.end()

    def _build_args(self, prompt: str, session_id: str | None) -> list[str]:
        """Build command-line arguments for claude CLI.

        All arguments are passed as a list to create_subprocess_exec,
        which does NOT invoke a shell, preventing injection.
        """
        args = [
            self.command,
            "-p",
            "--output-format",
            "stream-json",
            "--model",
            self.model,
            "--permission-mode",
            self.permission_mode,
            "--verbose",
        ]

        if self.include_partial_messages:
            args.append("--include-partial-messages")

        args.append("--include-hook-events")

        if self.dangerously_skip_permissions and self.permission_mode not in (
            "auto",
            "plan",
        ):
            args.append("--dangerously-skip-permissions")

        if self.allowed_tools:
            args.extend(["--allowedTools", ",".join(self.allowed_tools)])

        if self.tools is not None:
            args.extend(["--tools", ",".join(self.tools)])
        if self.strict_mcp_config:
            args.append("--strict-mcp-config")

        if session_id:
            if not re.match(r"^[a-f0-9\-]+$", session_id):
                raise ValueError(f"Invalid session_id format: {session_id!r}")
            args.extend(["--resume", session_id])
            if self.fork_session:
                args.append("--fork-session")

        if self.effort:
            args.extend(["--effort", self.effort])

        if self.append_system_prompt:
            args.extend(["--append-system-prompt", self.append_system_prompt])

        args.extend(["--input-format", "stream-json"])
        if self.steerable:
            args.append("--replay-user-messages")

        if sys.platform == "win32" and args[0].lower().endswith((".cmd", ".bat")):
            resolved = _resolve_windows_cmd(Path(args[0]))
            if resolved:
                args = resolved + args[1:]

        return args

    _STRIPPED_ENV_KEYS = STRIPPED_ENV_KEYS

    def _build_env(self) -> dict[str, str]:
        """Build environment variables for the subprocess.

        Strips CLAUDECODE (nesting detection) and known secret variables
        so that the CLI process cannot read them via Bash tool.
        """
        env = {k: v for k, v in os.environ.items() if k not in self._STRIPPED_ENV_KEYS}
        overlay_path = os.environ.get("CCDB_CLI_ENV_FILE")
        if overlay_path:
            try:
                for line in Path(overlay_path).read_text().splitlines():
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        key, value = line.split("=", 1)
                        env[key] = value
            except OSError:
                logger.debug("CLI env overlay file not found: %s", overlay_path)
        env = strip_transport_credentials(env)
        if self.api_port is not None:
            env["CCDB_API_URL"] = f"http://127.0.0.1:{self.api_port}"
        if self.api_secret is not None:
            env["CCDB_API_SECRET"] = self.api_secret
        if self.thread_id is not None:
            env["DISCORD_THREAD_ID"] = str(self.thread_id)
        env["CLAUDE_CODE_DISABLE_BACKGROUND_TASKS"] = "1"
        if self.provider == "zai":
            key = env.get("ZAI_API_KEY", "").strip()
            if not key:
                raise ValueError("GLM requires ZAI_API_KEY; Claude/Codex are unchanged")
            # Per-process routing only: never edit global Claude login/settings.
            for name in (
                "ANTHROPIC_API_KEY",
                "CLAUDE_CODE_OAUTH_TOKEN",
                "CLAUDE_CODE_USE_BEDROCK",
                "CLAUDE_CODE_USE_VERTEX",
                "CLAUDE_CODE_USE_FOUNDRY",
            ):
                env.pop(name, None)
            env["ANTHROPIC_AUTH_TOKEN"] = key
            env["ANTHROPIC_BASE_URL"] = "https://api.z.ai/api/anthropic"
            for alias in ("HAIKU", "SONNET", "OPUS"):
                env[f"ANTHROPIC_DEFAULT_{alias}_MODEL"] = self.model
            env["ANTHROPIC_MODEL"] = self.model
            env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
        return env

    def describe_api(self) -> str:
        """Return a short label for the API endpoint this runner targets.

        Derived from the final subprocess environment so CLI env overlays
        (e.g. an Azure Foundry switch) are reflected accurately.
        """
        if self.provider == "zai":
            return "Z.ai Coding Plan (Claude Code)"
        return detect_api_provider(self._build_env())

    async def _read_stream(self) -> AsyncGenerator[StreamEvent, None]:
        """Read and parse stdout line by line."""
        if self._process is None or self._process.stdout is None:
            raise RuntimeError("Process not started")

        line_count = 0
        waiting_for_steer = False
        while True:
            # Each line is progress, not a fresh total runtime budget. Long
            # active sessions may run indefinitely; silent streams cannot.
            timeout = self.timeout_seconds or None
            if waiting_for_steer:
                timeout = min(timeout or STEER_GRACE_SECONDS, STEER_GRACE_SECONDS)
            try:
                line = await asyncio.wait_for(self._process.stdout.readline(), timeout=timeout)
            except TimeoutError:
                if waiting_for_steer:
                    logger.warning(
                        "Claude CLI never took in %d steered message(s)",
                        self._sent - self._replayed,
                    )
                    return
                raise
            if not line:
                logger.info("Claude CLI stdout EOF after %d lines", line_count)
                break
            line_count += 1
            decoded = line.decode("utf-8", errors="replace")
            if line_count <= 3:
                logger.info("Claude CLI stdout line %d: %.100s", line_count, decoded.strip())
            if self.steerable and '"isReplay"' in decoded and _is_replayed_user(decoded):
                self._replayed += 1
                if self._replayed >= self._sent:
                    waiting_for_steer = False
                continue
            event = parse_line(decoded)
            if event:
                yield event
                if event.is_complete:
                    if self.steerable and self._replayed < self._sent and not event.error:
                        # Words were steered in but not taken in yet: the CLI
                        # answers them next, in this same process.
                        waiting_for_steer = True
                        continue
                    return

        if self._process.returncode is None:
            await asyncio.wait_for(self._process.wait(), timeout=10)

        if self._process.returncode is not None and self._process.returncode > 0:
            stderr_data = b""
            if self._process.stderr:
                stderr_data = await self._process.stderr.read()
            stderr_text = stderr_data.decode("utf-8", errors="replace").strip()
            logger.error(
                "Claude CLI exited with code %d: %s",
                self._process.returncode,
                stderr_text[:200],
            )
            yield StreamEvent(
                raw={},
                message_type=MessageType.RESULT,
                is_complete=True,
                error=f"CLI exited with code {self._process.returncode}",
            )

    async def _cleanup(self) -> None:
        """Ensure the subprocess is properly terminated after run() exits."""
        await self.kill()
