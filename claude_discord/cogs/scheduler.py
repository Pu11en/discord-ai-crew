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
import contextlib
import logging
import os
from typing import TYPE_CHECKING, Any

import discord
from discord.ext import commands, tasks

from claude_code_core.frontend import ConversationSurface, Notice, NoticeLevel
from claude_code_core.session_repo import CloseAuthority
from claude_code_core.turn_status import ends_with_question

from ..backend_settings import session_is_resumable
from ..frontend import DiscordFrontend
from ..goal_card import GoalCard, save_goal_card
from ..hidden_helpers import post_plain
from ..session_lifecycle import CloseAuthorization
from ..thread_policy import may_post_unsolicited, thread_is_archived
from ._run_helper import run_claude_with_config
from .headless_backend import build_headless_runner
from .run_config import RunConfig

if TYPE_CHECKING:
    from collections.abc import Callable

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

#: The close a scheduled run gives the thread it opened for itself.
FINISH_WORKFLOW_ID = "scheduled-task"


def _reopen_on() -> bool:
    return os.environ.get("CCDB_SCHEDULED_REOPEN", "").strip().lower() in _ON


def scheduled_finish_on() -> bool:
    """Scheduled runs finish like any one-job chat (The owner, 7 Dec 2026).

    Behind ``CCDB_SCHEDULED_FINISH=on``: a run waits for its chat to be free,
    ends with a Jog line, closes the thread it opened for itself, and a job
    whose chat or channel is gone posts one Alerts line naming it.
    """
    return os.environ.get("CCDB_SCHEDULED_FINISH", "").strip().lower() in _ON


def _closed_by_discord(record: object) -> bool:
    """Closed only because Discord reported the chat archived.

    A daily run putting its chat away, Discord's week-long auto-archive and a
    hand archive all land here; a person's or a workflow's close does not (it
    stores its own authority and locks the chat), so it stays shut.
    """
    return getattr(record, "close_authority", None) == CloseAuthority.DISCORD_ARCHIVED.value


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
            finish = scheduled_finish_on()
            chat_gone = False

            if thread_id:
                # Follow-up mode: post into the existing conversation.
                surface = await self.frontend.resolve_surface(thread_id)
                if surface is None:
                    chat_gone = True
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
                    put_away = record is None or record.is_open or _closed_by_discord(record)
                    if thread_hidden and put_away and await self._reopen_put_away_thread(native):
                        thread_hidden = False
                        if (
                            record is not None
                            and not record.is_open
                            and self.session_repo is not None
                        ):
                            # Putting the chat away made Discord report an archive
                            # and the thread follower closed the session to match.
                            # That is not a close anyone asked for: bring it back.
                            record = await self.session_repo.reopen(thread_id) or record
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

            opened_here = surface is None
            if surface is None:
                surface = await self._open_new_conversation(task)
                if surface is None:
                    if finish:
                        await self._alert(task, ran=False, chat_gone=chat_gone)
                    return
                if finish and chat_gone:
                    await self._alert(task, ran=True, chat_gone=True)
                if finish:
                    await self._name_own_thread(task, surface)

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

            async with self._run_slot(surface, cloned, on=finish) as reply_waiting:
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
                talked_in = reply_waiting()
            reply = replies[-1] if replies else None

            if finish and opened_here and not talked_in:
                await self._close_own_thread(task, surface, reply)

            if not thread_id:
                await self._tidy_after_run(task, surface, reply)
            elif _reopen_on():
                # A daily report in a project's chat: a quiet run puts the chat
                # away again (no channel brief; the chat's first message is not ours).
                await self._tidy_after_run(task, surface, reply, brief=False)

            # One-shot tasks auto-disable after execution
            if task.get("one_shot"):
                await self.repo.set_enabled(task_id, enabled=False)
                logger.info("SchedulerCog: one-shot task %d (%s) disabled", task_id, task["name"])

        except Exception:
            logger.exception("SchedulerCog: task %d (%s) failed", task_id, task["name"])
        finally:
            self._running.discard(task_id)

    def _run_slot(
        self, surface: ConversationSurface, runner: SessionBackend, *, on: bool
    ) -> contextlib.AbstractAsyncContextManager[Callable[[], bool]]:
        """The chat's own run slot for this thread, so a job and a reply never overlap.

        Off (the flag, or no chat cog or Discord thread, e.g. Teams): runs as before.
        """
        chat: Any = self.bot.cogs.get("ClaudeChatCog") if on else None
        thread = getattr(surface, "native_thread", None)
        if chat is None or thread is None:
            return contextlib.nullcontext(lambda: False)
        return chat.hold_run_slot(thread, runner)

    async def _name_own_thread(self, task: dict, surface: ConversationSurface) -> None:
        """Give the thread this run opened a goal, so its Jog names the job.

        Without it the Jog read "Goal: none yet, let's plan one" under a daily job.
        """
        store = getattr(self.backend_settings, "repo", None)
        if store is None:
            return
        card = GoalCard(
            purpose=f"Run the scheduled {task['name']} job",
            in_scope="this one run",
            done_when="it reports what it did",
        )
        try:
            await save_goal_card(store, surface.thread_key, card)
        except Exception:
            logger.warning("SchedulerCog: could not save task %s's goal", task["name"])

    async def _close_own_thread(
        self, task: dict, surface: ConversationSurface, reply: str | None
    ) -> None:
        """Close the thread this run opened for itself, like a finished one-job chat.

        Only a thread the scheduler made for this run: never a main chat or
        Ultraplan (those come in through ``thread_id``). A reply that ends with a
        question (a client's yes) leaves it open, as does a reply he already sent.
        """
        if isinstance(reply, str) and ends_with_question(reply):
            return
        lifecycle = getattr(self.bot.cogs.get("ClaudeChatCog"), "lifecycle", None)
        if lifecycle is None:
            return
        try:
            await lifecycle.close(
                surface.thread_key,
                CloseAuthorization.from_workflow(FINISH_WORKFLOW_ID, close_on_done=True),
            )
        except Exception:
            logger.warning("SchedulerCog: could not close task %s's thread", task["name"])

    async def _alert(self, task: dict, *, ran: bool, chat_gone: bool) -> None:
        """One Alerts line when a job's chat or channel is gone, instead of a quiet log."""
        name = task["name"]
        if ran:
            text = f"⚠️ The **{name}** job's chat is gone, so it runs in a new thread instead."
        elif chat_gone:
            text = f"⚠️ The **{name}** job couldn't run: its chat and its channel are gone."
        else:
            text = f"⚠️ The **{name}** job couldn't run: its channel is gone."
        raw = os.environ.get("CCDB_ALERTS_CHANNEL_ID", "").strip()
        if not raw.isdigit():
            logger.warning("SchedulerCog: no alerts channel for: %s", text)
            return
        try:
            await post_plain(self.bot, int(raw), text)
        except Exception:
            logger.warning("SchedulerCog: could not post the alert for task %s", name)

    async def _reopen_put_away_thread(self, thread: object) -> bool:
        """Unarchive a daily task's chat that a quiet run put away.

        The owner (7 Dec 2026): the email report lives in the Acme email chat; a
        quiet day puts that chat away and the next morning's report opens it
        again instead of skipping. Behind ``CCDB_SCHEDULED_REOPEN=on``. A locked
        chat stays shut: someone closed it on purpose.
        """
        if not _reopen_on() or not isinstance(thread, discord.Thread):
            return False
        if not thread_is_archived(thread) or getattr(thread, "locked", False) is True:
            return False
        try:
            await thread.edit(archived=False)
        except discord.HTTPException:
            logger.warning("SchedulerCog: could not reopen thread %s", thread.id)
            return False
        return True

    async def _tidy_after_run(
        self,
        task: dict,
        surface: ConversationSurface,
        reply: str | None,
        *,
        brief: bool = True,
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
        summary = "\n".join(lines[:4])[:BRIEF_CHARS] if brief else ""
        try:
            parent = thread.parent
            if isinstance(parent, discord.TextChannel) and summary:
                await parent.get_partial_message(thread.id).edit(
                    content=f"🔄 **{task['name']}**\n{summary}",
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
