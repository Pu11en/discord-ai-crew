"""SchedulerCog — SQLite-backed periodic Claude Code task executor.

Design:
- Tasks are stored in ``scheduled_tasks`` DB table and registered via REST API
  (Claude Code calls POST /api/tasks from within a chat session).
- A single 30-second master loop checks for due tasks and spawns them.
- ``discord.ext.tasks`` is used only for the master loop — individual tasks
  are not @tasks.loop decorated (they are runtime-dynamic).
- Claude handles all domain logic (what to check, how to deduplicate).
  ccdb only manages scheduling.

See: Issue #90, CLAUDE.md §Key Design Decisions #7-9.
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import TYPE_CHECKING

import discord
from discord.ext import commands, tasks

from claude_code_core.frontend import ConversationSurface, Notice, NoticeLevel
from claude_code_core.turn_status import ends_with_question

from ..backend_settings import session_is_resumable
from ..frontend import DiscordFrontend
from ..thread_policy import may_post_unsolicited
from ._run_helper import run_claude_with_config
from .headless_backend import build_headless_runner
from .run_config import RunConfig

if TYPE_CHECKING:
    from claude_code_core.backend import SessionBackend
    from claude_code_core.frontend import SessionFrontend

    from ..backend_factory import BackendFactory
    from ..backend_settings import BackendSettings
    from ..database.repository import SessionRepository
    from ..database.task_repo import TaskRepository

logger = logging.getLogger(__name__)

_ON = frozenset({"1", "on", "true", "yes"})
#: Longest brief left in the channel after a tidy scheduled run.
BRIEF_CHARS = 600

# How often the master loop wakes up to check for due tasks.
MASTER_LOOP_INTERVAL_SECONDS = 30


class SchedulerCog(commands.Cog):
    """Cog that periodically runs Claude Code tasks stored in SQLite.

    Args:
        bot: The Discord bot instance.
        runner: Base ClaudeRunner to clone per task execution.
        repo: TaskRepository for reading/updating scheduled tasks.
    """

    def __init__(
        self,
        bot: commands.Bot,
        runner: SessionBackend,
        *,
        repo: TaskRepository,
        session_repo: SessionRepository | None = None,
        backend_factory: BackendFactory | None = None,
        backend_settings: BackendSettings | None = None,
        frontend: SessionFrontend | None = None,
    ) -> None:
        self.bot = bot
        self.runner = runner
        self.repo = repo
        self.session_repo = session_repo
        self.backend_factory = backend_factory
        self.backend_settings = backend_settings
        # Where scheduled runs are posted. Defaults to Discord so an existing
        # deployment needs no wiring; a Teams deployment passes its own and
        # this Cog does not change.
        self.frontend: SessionFrontend = frontend or DiscordFrontend(bot)
        # Track in-flight tasks to avoid double-running the same task_id.
        self._running: set[int] = set()

    async def cog_load(self) -> None:
        """Start the master loop when the Cog is loaded."""
        self._master_loop.start()
        logger.info("SchedulerCog loaded — master loop started")

    def cog_unload(self) -> None:
        """Cancel the master loop when the Cog is unloaded."""
        self._master_loop.cancel()
        logger.info("SchedulerCog unloaded — master loop stopped")

    @tasks.loop(seconds=MASTER_LOOP_INTERVAL_SECONDS)
    async def _master_loop(self) -> None:
        """Wake up every 30 s, find due tasks, and spawn them concurrently."""
        due = await self.repo.get_due()
        if not due:
            return

        logger.info("SchedulerCog: %d task(s) due", len(due))
        for task in due:
            task_id: int = task["id"]
            if task_id in self._running:
                logger.debug("Task %d still running — skipping", task_id)
                continue

            # Advance next_run_at *before* spawning to prevent duplicate runs
            # if the loop fires again before the task finishes.
            await self.repo.update_next_run(task_id, interval_seconds=task["interval_seconds"])

            asyncio.create_task(
                self._run_task(task),
                name=f"ccdb-scheduler-{task_id}",
            )

    @_master_loop.before_loop
    async def _before_master_loop(self) -> None:
        await self.bot.wait_until_ready()

    async def _run_task(self, task: dict) -> None:
        """Execute a single scheduled task in a Discord thread.

        When ``thread_id`` is set, posts into that existing thread (follow-up
        mode) and optionally resumes the previous session.  Otherwise, creates
        a new thread in the parent channel (original behavior).

        When ``one_shot`` is True, the task is disabled after execution.
        """
        task_id: int = task["id"]
        self._running.add(task_id)
        try:
            thread_id = task.get("thread_id")
            session_id: str | None = None
            working_dir: str | None = task.get("working_dir")
            surface: ConversationSurface | None = None

            if thread_id:
                # Follow-up mode: post into the existing conversation.
                surface = await self.frontend.resolve_surface(thread_id)
                if surface is None:
                    logger.warning(
                        "SchedulerCog: conversation %d not found for task %d (%s) — falling back",
                        thread_id,
                        task_id,
                        task["name"],
                    )
                else:
                    record = (
                        await self.session_repo.get(thread_id)
                        if self.session_repo is not None
                        else None
                    )
                    # A closed (or closing) session takes no new turns, and nor
                    # does a thread put away on Discord while its row still reads
                    # open. Checked before posting: a message would un-archive it.
                    native = getattr(surface, "native_thread", None)
                    thread_hidden = native is not None and not await may_post_unsolicited(native)
                    if (record is not None and not record.is_open) or thread_hidden:
                        logger.info(
                            "SchedulerCog: skipping task %d (%s); conversation %d is %s",
                            task_id,
                            task["name"],
                            thread_id,
                            "archived" if thread_hidden else getattr(record, "lifecycle_state", ""),
                        )
                        await self._mark_skipped(task)
                        return
                    await surface.send_notice(
                        Notice(level=NoticeLevel.INFO, body=f"🔄 **[Follow-up]** `{task['name']}`")
                    )
                    # Resume the previous session only if the current backend can.
                    if record is not None:
                        working_dir = record.working_dir
                        current = (
                            await self.backend_settings.current_backend(thread_id)
                            if self.backend_settings is not None
                            else None
                        )
                        if current is None or session_is_resumable(record.backend, current):
                            session_id = record.session_id
                            logger.info(
                                "SchedulerCog: resuming session %s in thread %d",
                                session_id,
                                thread_id,
                            )
                        else:
                            logger.info(
                                "SchedulerCog: %s cannot resume %s session %s in thread %d; "
                                "starting fresh",
                                current,
                                record.backend,
                                record.session_id,
                                thread_id,
                            )

            if surface is None:
                surface = await self._open_new_conversation(task)
                if surface is None:
                    return

            cloned = await build_headless_runner(
                self.runner,
                factory=self.backend_factory,
                settings=self.backend_settings,
                thread_id=surface.thread_key,
                working_dir=working_dir,
            )

            registry = getattr(self.bot, "session_registry", None)
            # The run returns the session id; the reply text comes through the sink.
            replies: list[str | None] = []

            async def keep_reply(text: str | None, _error: str | None) -> None:
                replies.append(text)

            await run_claude_with_config(
                RunConfig(
                    surface=surface,
                    runner=cloned,
                    repo=self.session_repo,
                    prompt=task["prompt"],
                    session_id=session_id,
                    registry=registry,
                    backend_settings=self.backend_settings,
                    unattended=True,
                    result_sink=keep_reply,
                )
            )
            reply = replies[-1] if replies else None

            if not thread_id:
                await self._tidy_after_run(task, surface, reply)

            # One-shot tasks auto-disable after execution
            if task.get("one_shot"):
                await self.repo.set_enabled(task_id, enabled=False)
                logger.info("SchedulerCog: one-shot task %d (%s) disabled", task_id, task["name"])

        except Exception:
            logger.exception("SchedulerCog: task %d (%s) failed", task_id, task["name"])
        finally:
            self._running.discard(task_id)

    async def _tidy_after_run(
        self, task: dict, surface: ConversationSurface, reply: str | None
    ) -> None:
        """Leave a short brief in the channel and put the run's thread away.

        The owner (4 Dec 2026): every nightly job left a thread in their sidebar. With
        ``CCDB_SCHEDULED_TIDY=on`` the channel message that started the thread
        becomes "<job>: <first lines of the result>" and the thread is archived.
        A run whose reply ends with a question (a client's yes) stays open.
        """
        if os.environ.get("CCDB_SCHEDULED_TIDY", "").strip().lower() not in _ON:
            return
        thread = getattr(surface, "native_thread", None)
        if not isinstance(thread, discord.Thread) or not isinstance(reply, str):
            return
        if ends_with_question(reply):
            return
        lines = [line.strip() for line in reply.strip().splitlines() if line.strip()]
        brief = "\n".join(lines[:4])[:BRIEF_CHARS]
        try:
            parent = thread.parent
            if isinstance(parent, discord.TextChannel) and brief:
                await parent.get_partial_message(thread.id).edit(
                    content=f"🔄 **{task['name']}**\n{brief}",
                    allowed_mentions=discord.AllowedMentions.none(),
                )
            await thread.edit(archived=True)
        except discord.HTTPException:
            logger.warning("SchedulerCog: could not tidy task %s's thread", task["name"])

    async def _mark_skipped(self, task: dict) -> None:
        """A skipped one-shot follow-up is spent, not retried.

        A recurring task keeps its schedule (``next_run_at`` was already
        advanced), so it runs again once the person reopens the thread.
        """
        if task.get("one_shot"):
            await self.repo.set_enabled(task["id"], enabled=False)

    async def _open_new_conversation(self, task: dict) -> ConversationSurface | None:
        """Start a fresh conversation under the task's parent channel.

        A missing or unusable parent is a configuration problem, not a
        transient one, so it is logged and the task is skipped — the master
        loop must survive one badly configured task.
        """
        try:
            return await self.frontend.create_surface(
                parent_id=str(task["channel_id"]),
                title=f"🔄 [Scheduled] {task['name']}",
            )
        except LookupError:
            logger.warning(
                "SchedulerCog: cannot open a conversation under %s for task %d (%s)",
                task["channel_id"],
                task["id"],
                task["name"],
            )
            return None
