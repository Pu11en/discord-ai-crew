"""Claude Code chat Cog.

Handles the core message flow:
1. User sends message in the configured channel
2. Bot creates a thread (or continues in existing thread)
3. Claude Code CLI is invoked with stream-json output
4. Status reactions and tool embeds are posted in real-time
5. Final response is posted to the thread
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import inspect
import logging
import os
import sqlite3
import tempfile
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import discord
from aiohttp import ClientError, ClientSession, ClientTimeout
from discord import app_commands
from discord.ext import commands

from claude_code_core.backend import SessionBackend
from claude_code_core.context_nudge import context_label

from .. import morning_card
from ..agent_router import parse_agent_routes
from ..backend_factory import BackendFactory
from ..backend_settings import NO_EFFORT, BackendSettings, session_is_resumable
from ..capacity_recovery import CapacityRestartLoader
from ..claude.rewind import find_session_jsonl, parse_user_turns
from ..claude.types import ImageData
from ..concurrency import SessionRegistry
from ..cross_backend_handoff import ConversationHistoryReader, build_handoff_prompt
from ..database.ask_repo import PendingAskRepository
from ..database.capacity_recovery_repo import CapacityPendingTurn, CapacityRecoveryRepository
from ..database.lounge_repo import LoungeRepository
from ..database.repository import SessionRecord, SessionRepository
from ..database.resume_repo import (
    InflightTurnRepository,
    PendingResumeRepository,
    crash_resume_enabled,
)
from ..database.settings_repo import SettingsRepository
from ..discord_ui.chunker import chunk_message
from ..discord_ui.edit_budget import forget_budget
from ..discord_ui.embeds import stopped_embed
from ..discord_ui.file_sender import send_file_blobs
from ..discord_ui.status import StatusManager
from ..discord_ui.thread_context import DEFAULT_DAYS, build_recent_transcript
from ..discord_ui.thread_dashboard import ThreadState, ThreadStatusDashboard
from ..discord_ui.thread_renamer import suggest_title
from ..discord_ui.views import RewindSelectView, StopView
from ..handoff_authority import restrict_to_read_only
from ..handoff_config import HandoffConfig, legacy_sender_trusted
from ..handoff_executor import execute_ready_handoff_tasks
from ..handoff_sender import build_project_lookup_handoff_event, send_project_lookup_handoff
from ..handoff_triggers import parse_homepc_lookup_trigger
from ..project_channels import ProjectChannels, in_projects_category
from ..resume_prompt import build_restart_resume_prompt
from ..session_family import HIDDEN_ORIGIN, MAX_DISCORD_ID
from ..session_request import SessionRequest, mentions_a_session, read_session_request
from ..thread_mode import default_mode, mode_of, with_mode
from ..thread_policy import (
    THREAD_AUTO_ARCHIVE_MINUTES,
    may_post_unsolicited,
    thread_is_archived,
)
from ..ultraplan import build_handoff_prompt as build_ultraplan_handoff
from ..ultraplan import is_ultraplan_channel
from ..ultraplan import old_thread_id as old_ultraplan_thread_id
from ..ultraplan_back import post_back_line
from ..ultraplan_sorters import took_message
from ..ultraplan_switch import channel_project
from ..voice_tags import VoiceTagger
from ._run_helper import run_claude_with_config
from .context_nudge import ContextNudger
from .prompt_builder import build_prompt_and_images, wants_file_attachment
from .run_config import RunConfig
from .ultraplan_intake_glue import UltraplanIntake

if TYPE_CHECKING:
    from ..bot import ClaudeDiscordBot
    from ..command_surface import CommandSurface
    from ..database.handoff_repo import HandoffRepository
    from ..database.repository import UsageStatsRepository
    from ..session_lifecycle import SessionLifecycleService

logger = logging.getLogger(__name__)

#: Settings key: the starter of a fresh start (``run_fresh_turn``) whose new
#: session has not started yet; the next turn in the thread leads with it.
PENDING_STARTER_KEY = "fresh_start_pending:{thread_id}"
#: Waits between retries when that key can't be read (e.g. "database is locked").
PENDING_STARTER_RETRY_DELAYS = (0.2, 0.5)


async def ultraplan_status_answered(message: discord.Message) -> bool:
    """Answer "what's running?" in Ultraplan from live data, by fixed words.

    No model call and no chat memory: the answer is read fresh from the bot's
    state (``ultraplan_status``). Off unless ``CCDB_ULTRAPLAN_STATUS=on``. If the
    live data can't be read it says so in one fixed line; it never falls through to
    a model turn. A long answer goes out as several messages, every project kept.
    """
    from .. import ultraplan_status
    from ..ultraplan import is_ultraplan

    # CCDB_MORNING_CARD: the day's first Ultraplan message gets the morning card first.
    await morning_card.greet(message)
    if not ultraplan_status.enabled() or not is_ultraplan(getattr(message.channel, "id", None)):
        return False
    if not ultraplan_status.is_status_question(message.content or ""):
        return False
    snapshot = await ultraplan_status.snapshot()
    texts = (
        [ultraplan_status.UNREADABLE]
        if snapshot is None
        else ultraplan_status.answer_messages(snapshot)
    )
    for text in texts:
        await message.channel.send(text, allowed_mentions=discord.AllowedMentions.none())
    return True


async def ultraplan_fixed_rules_answered(message: discord.Message) -> bool:
    """Card answers, stop / go on / undo, and project-channel messages, by fixed rules.

    No model call (``ultraplan_rules``). Off unless ``CCDB_ULTRAPLAN_FIXED_RULES=on``.
    In Ultraplan, a message that is not a rule message falls through to the sorter.
    In a project's own channel (top level), the message goes to that project's worker.
    """
    from .. import ultraplan_rules
    from ..ultraplan import is_ultraplan

    await morning_card.greet(message)  # CCDB_MORNING_CARD: before any fixed-rule answer
    rules = ultraplan_rules.current()
    text = (message.content or "").strip()
    if rules is None or not text:
        return False
    channel = message.channel
    channel_id = getattr(channel, "id", None)
    key = str(message.id)
    if is_ultraplan(channel_id) or (
        channel_id is not None and channel_id == old_ultraplan_thread_id()
    ):
        handled = await rules.handle(text, key=key)
        if handled is None:
            return False
        for line in handled.lines:
            await channel.send(line, allowed_mentions=discord.AllowedMentions.none())
        return True
    if not isinstance(channel, discord.TextChannel) or not in_projects_category(channel):
        return False
    folder = ultraplan_rules.channel_folder(channel.name, rules.work.projects())
    if folder is None:
        return False
    if not await rules.channel_message(folder, text, key=key):
        return False
    with contextlib.suppress(Exception):
        await message.add_reaction("📨")
    return True


# How many messages to scan when recovering an ``auto_start=false`` seed.
# A seed is chunked at Discord's per-message limit, so this bounds the seed at
# roughly 40 x 2,000 characters — far more than any real prompt, while still
# refusing to walk an entire thread's history on a malformed one.
SEED_CONTEXT_MESSAGE_LIMIT = 40

# Upper bound on the startup Discord sweep, so a slow guild listing cannot hold
# the restart resumes behind it indefinitely.
_SWEEP_TIMEOUT_SECONDS = 120.0
#: Settings key: the member set the one-time thread-member backfill already reached.
_THREAD_MEMBERS_BACKFILL_KEY = "thread_members_backfilled_for"

# ---------------------------------------------------------------------------
# /help command metadata
#
# _HELP_CATEGORY maps every slash-command name to its display section.
# Use None to exclude a command from the embed (e.g. "help" itself).
# Commands missing from this dict fall through to "🔧 Advanced" at runtime,
# but the test_help_sync.py CI test will fail — forcing explicit categorisation.
# ---------------------------------------------------------------------------
_HELP_CATEGORY: dict[str, str | None] = {
    "help": None,  # the help command doesn't list itself
    "stop": "📌 Session",
    "session": "📌 Session",  # fork / rewind / compact / clear / context / goal in one view
    "close": "📌 Session",  # wrap up + archive through the lifecycle service; reopenable
    "new": "📌 Session",  # control center: Favorites / Recent / Browse / Create / Clone
    "cd": "📌 Session",  # /new with the folder typed instead of picked
    "cdnew": None,  # the same command under its older name; not advertised twice
    "settings": "🔧 Advanced",  # control center: what this computer supports
    "clear": "📌 Session",
    "rewind": "📌 Session",
    "compact": "📌 Session",
    "goal": "📌 Session",
    "fork": "📌 Session",
    "context": "📌 Session",
    "usage": "📌 Session",
    "sessions": "📌 Session",
    "search": "📌 Session",
    "resume": "📌 Session",
    "launcher": "📌 Session",
    "resume-info": "📌 Session",
    "sync-sessions": "📌 Session",
    "sync-settings": "📌 Session",
    "secret": "📌 Session",  # save a password privately via a pop-up
    "model": "🤖 Model",
    "switch": "🤖 Model",
    "backend": "🤖 Model",
    "engine-status": "🤖 Model",
    "ollama": "🤖 Model",  # manage the runtime behind the `local` backend
    "ask": "🤖 Model",  # one anonymized question to an external model
    "effort": "⚡ Effort",
    "tools-show": "🔧 Advanced",
    "tools-set": "🔧 Advanced",
    "tools-reset": "🔧 Advanced",
    "skill": "🔧 Advanced",
    "worktree-list": "🔧 Advanced",
    "worktree-cleanup": "🔧 Advanced",
    "upgrade": "🔧 Advanced",
}

# Section display order in the embed.
_HELP_SECTION_ORDER: list[str] = ["📌 Session", "🤖 Model", "⚡ Effort", "🔧 Advanced"]


def control_center_id() -> int | None:
    """This instance's control center channel, or None when it has none.

    Read per message rather than cached at construction: the launcher channel
    is configured by env, and changing it should not need a restart. A function
    rather than a cog attribute because both the message guard and the scope
    check need it, and neither should have to be given a cog to ask.
    """
    raw = os.getenv("CCDB_LAUNCHER_CHANNEL_ID", "").strip()
    return int(raw) if raw.isdigit() else None


def is_control_center(channel: Any) -> bool:
    """Whether *channel* is the control center itself, or a thread under it."""
    home = control_center_id()
    if home is None:
        return False
    root = channel.parent_id if isinstance(channel, discord.Thread) else channel.id
    return root == home


def rewind_refusal(record: SessionRecord) -> str | None:
    """The plain refusal when rewind can't work on this chat, else ``None``.

    Rewind trims Claude's own history file. On any other backend the lookup
    misses and falls through to the reset, silently wiping the chat; with
    ``CCDB_REWIND_CLAUDE_ONLY`` on it refuses instead and changes nothing.
    """
    if os.environ.get("CCDB_REWIND_CLAUDE_ONLY", "").strip().lower() not in {
        "1",
        "true",
        "on",
        "yes",
    }:
        return None
    if record.backend in (None, "", "claude"):
        return None
    return "⏪ Rewind works only in Claude chats. This chat was left as it is."


#: The Ultraplan channel's one-time handoff from its old thread stays small.
ULTRAPLAN_HANDOFF_MESSAGES = 60
ULTRAPLAN_HANDOFF_CHARS = 8_000


def relay_gone_named() -> bool:
    """``CCDB_RELAY_GONE_NAMED=on``: a relay to a deleted chat names it (The owner, 7 Dec)."""
    return os.getenv("CCDB_RELAY_GONE_NAMED", "").strip().lower() in {"1", "on", "true", "yes"}


def gone_chat_text(name: str | None, thread_id: int) -> str:
    """``chat "<name>" no longer exists …`` (its id when no name is known), on one line."""
    label = " ".join(str(name or "").split())
    which = f'"{label}"' if label else str(int(thread_id))
    return f"chat {which} no longer exists (deleted in Discord); the message was not delivered"


class ClaudeChatCog(commands.Cog):
    """Cog that handles Claude Code conversations via Discord threads."""

    def __init__(
        self,
        bot: ClaudeDiscordBot,
        repo: SessionRepository,
        runner: SessionBackend,
        max_concurrent: int = 10,
        allowed_user_ids: set[int] | None = None,
        registry: SessionRegistry | None = None,
        dashboard: ThreadStatusDashboard | None = None,
        ask_repo: PendingAskRepository | None = None,
        lounge_repo: LoungeRepository | None = None,
        resume_repo: PendingResumeRepository | None = None,
        settings_repo: SettingsRepository | None = None,
        handoff_repo: HandoffRepository | None = None,
        channel_ids: set[int] | None = None,
        mention_only_channel_ids: set[int] | None = None,
        inline_reply_channel_ids: set[int] | None = None,
        chat_only_channel_ids: set[int] | None = None,
        auto_rename_threads: bool = False,
        monitor_all_channels: bool = False,
        mention_anywhere: bool = True,
        thread_context_days: int = DEFAULT_DAYS,
        factory: BackendFactory | None = None,
        backend_settings: BackendSettings | None = None,
        conversation_history: ConversationHistoryReader | None = None,
        thread_member_ids: set[int] | None = None,
        thread_member_exclude_category_ids: set[int] | None = None,
        capacity_repo: CapacityRecoveryRepository | None = None,
        usage_repo: UsageStatsRepository | None = None,
    ) -> None:
        self.bot = bot
        self.repo = repo
        self.runner = runner
        # Pending turns that were waiting for model capacity when the bot
        # stopped; resumed once on the first on_ready (None disables it).
        self._capacity_repo = capacity_repo or getattr(bot, "capacity_repo", None)
        # Claude limits from each run's rate_limit_event (/usage, Jog's Claude line).
        self._usage_repo = usage_repo
        self._capacity_turns_loaded = False
        # Optional backend factory + settings: when both are present,
        # session spawns consult them to honour per-thread /backend overrides.
        # When either is None, we fall back to self.runner.clone() (legacy).
        self._factory = factory
        self._backend_settings = backend_settings
        self._conversation_history = conversation_history or ConversationHistoryReader()
        self._max_concurrent = max_concurrent
        self._allowed_user_ids = allowed_user_ids
        # When True, skip channel-ID filtering and accept all guild channels.
        self._monitor_all_channels = monitor_all_channels
        # Set of channel IDs to listen on.  When provided, overrides bot.channel_id.
        # Falls back to {bot.channel_id} for backward compatibility.
        if channel_ids is not None:
            self._channel_ids = channel_ids
        else:
            bid = getattr(bot, "channel_id", None)
            self._channel_ids: set[int] = {bid} if bid else set()
        # Channels carved out of the no-mention scope above (legacy knob: with
        # mention_anywhere on, simply *not listing* a channel has the same effect).
        self._mention_only_channel_ids: set[int] = mention_only_channel_ids or set()
        # CCDB_PROJECT_CHANNELS: a project's new chats open in its own channel,
        # which joins the no-mention channels as soon as it is found or made.
        self.project_channels = ProjectChannels(
            bot,
            on_new_channel=self._channel_ids.add,
            store=settings_repo or getattr(bot, "settings_repo", None),
        )
        # Project channels get their folder's star word once per start.
        self._project_tags_task: asyncio.Task[Any] | None = None
        # One "back after a restart" line in Ultraplan per start (not per reconnect).
        self._back_line_posted = False
        # When True, an @mention reaches the bot in any guild channel or thread,
        # not just the configured ones.  This is what makes channel_ids a list of
        # places that need no mention rather than a list of places ccdb exists in.
        self._mention_anywhere = mention_anywhere
        # How many days of a foreign thread's history to feed Claude when a
        # mention wakes it there.  0 disables the transcript.
        self._thread_context_days = thread_context_days
        # Channels where the bot replies directly (no thread created).
        self._inline_reply_channel_ids: set[int] = inline_reply_channel_ids or set()
        # Channels where only text responses are shown (no tool embeds, thinking, etc.).
        self._chat_only_channel_ids: set[int] = chat_only_channel_ids or set()
        # CCDB_ULTRAPLAN_CHANNEL_ID: the old thread's talk is carried over once.
        self._ultraplan_intake_lock = asyncio.Lock()
        # CCDB_ULTRAPLAN_INTAKE=on: quick ✅, catch-up after a start, a door for
        # other sources (off by default).
        self.ultraplan_intake = UltraplanIntake(self)
        self._registry = registry or getattr(bot, "session_registry", None)
        self._active_runners: dict[int, SessionBackend] = {}
        # Suggests a fresh session (with a handoff) when a thread gets long.
        self.context_nudger = ContextNudger(self)
        # Tracks the asyncio.Task running _run_claude for each thread.
        # Used by _handle_thread_reply to wait for an interrupted session
        # to fully clean up before starting the replacement session.
        self._active_tasks: dict[int, asyncio.Task] = {}
        # The surface each running turn posts through, so a thread Discord put
        # away mid-run can be silenced (mute_run) before its close lands.
        self._active_surfaces: dict[int, Any] = {}
        # Threads muted while their turn runs: the surface may be built after
        # the mute, and the turn's end must not ping into an archived thread.
        self._muted_runs: set[int] = set()
        self._thread_locks: dict[int, asyncio.Lock] = {}
        # Dashboard may be None until bot is ready; resolved lazily in _get_dashboard()
        self._dashboard = dashboard
        # For AskUserQuestion persistence across restarts
        self._ask_repo = ask_repo or getattr(bot, "ask_repo", None)
        # AI Lounge repo (optional — lounge disabled when None)
        self._lounge_repo = lounge_repo or getattr(bot, "lounge_repo", None)
        # Pending resume repo (optional — startup resume disabled when None)
        self._resume_repo = resume_repo or getattr(bot, "resume_repo", None)
        # Turns running right now, recorded so a crash does not leave chats silent
        # (CCDB_CRASH_RESUME); kept beside pending_resumes, off when resumes are off.
        resume_db = getattr(self._resume_repo, "db_path", None)
        self._inflight: InflightTurnRepository | None = (
            InflightTurnRepository(resume_db)
            if crash_resume_enabled() and isinstance(resume_db, str)
            else None
        )
        self._crash_turns_checked = False
        # Settings repo for dynamic model lookup (optional — falls back to runner.model)
        self._settings_repo = settings_repo or getattr(bot, "settings_repo", None)
        morning_card.use_store(self._settings_repo)  # its per-day key (CCDB_MORNING_CARD)
        self._handoff_repo = handoff_repo or getattr(bot, "handoff_repo", None)
        # When True, rename the thread after creation using a claude -p title suggestion
        self._auto_rename_threads = auto_rename_threads
        # Users auto-joined to every thread ccdb creates or works in, so a
        # second authorized operator sees the same threads as the owner.
        # Empty means the feature is off (channel-permissions-only visibility).
        self._thread_member_ids: set[int] = set(thread_member_ids or ())
        # An explicitly empty set (CCDB_THREAD_MEMBER_IDS=none) means nobody is
        # added to threads at all, so spawns don't invite the requester either.
        self._thread_auto_join_off = thread_member_ids is not None and not thread_member_ids
        # Category IDs whose threads are exempt from the auto-join above.
        self._thread_member_exclude_category_ids: set[int] = set(
            thread_member_exclude_category_ids or ()
        )
        self._thread_members_backfilled = False
        # (thread_id, user_id) pairs already joined this process — keeps the
        # per-message path free of redundant add_user calls.  Only successful
        # adds are recorded, so a transient failure is retried next time.
        self._thread_members_joined: set[tuple[int, int]] = set()
        # The shared close/reopen service (discord-command-surface). Set by
        # setup_bridge(); None leaves every close path a no-op here.
        self.lifecycle: SessionLifecycleService | None = None
        # The location coordinator; set by setup_bridge(). None keeps /help global.
        self.command_surface: CommandSurface | None = None

    async def _close_requested(self, thread_id: int) -> bool:
        """Whether this thread's session is closing or already closed.

        Read from the stored record rather than from the lifecycle service, so
        a close asked for by *any* entry point (`/close`, the Sessions browser,
        `POST /api/threads/{id}/close`) is visible here.
        """
        try:
            record = await self.repo.get(thread_id)
        except Exception:
            logger.debug("Could not read the session row for thread %s", thread_id, exc_info=True)
            return False
        return record is not None and not record.is_open

    async def _finish_turn(
        self,
        thread: discord.Thread | discord.TextChannel,
        *,
        dashboard: ThreadStatusDashboard | None,
        description: str,
        notify_user_id: int | None,
        muted: bool = False,
        reply: str | None = None,
    ) -> None:
        """End the turn's bookkeeping — and say nothing at all when it closed the session.

        Discord un-archives a thread the moment anything posts in it. So the
        reply-needed ping and the context nudge, harmless after any other turn,
        undo the archive of the turn that closed the session: the thread was
        archived, locked, and back in the sidebar a second later. `/close` while
        idle was always fine — it answers ephemerally and posts nothing. It is
        the close asked for *during* a turn, which is every close the agent
        carries out itself, that this exists for. A ``muted`` turn is the same
        case seen from Discord's side: its thread was archived or deleted while
        it ran, and the close may not have been recorded yet.
        """
        closing = muted or await self._close_requested(thread.id)
        # The close asked for during this turn waits for exactly this point: the
        # run slot is released, so the lifecycle sees the thread as idle.
        await self._complete_pending_close(thread.id)
        if closing:
            if dashboard is not None:
                await dashboard.remove(thread.id)
            return
        if dashboard is not None:
            # Every finished turn pings the person who wrote (The owner, 4 Dec: he needs the
            # phone notification each time; a quieter version that pinged only on a
            # question missed replies that asked them to do something).
            await dashboard.set_state(
                thread.id,
                ThreadState.WAITING_INPUT,
                description,
                thread=thread,
                notify_user_id=notify_user_id,
            )
        self.context_nudger.after_turn(thread)

    async def _complete_pending_close(self, thread_id: int) -> None:
        """Finish a `/close` that was requested while this thread's turn ran.

        The closing note is posted by the lifecycle's surface *before* it
        archives — a message sent afterwards would un-archive the thread.
        """
        if self.lifecycle is None:
            return
        try:
            await self.lifecycle.complete_pending_close(thread_id)
        except Exception:
            logger.exception("Could not complete the pending close for thread %s", thread_id)

    async def _reopen_for_message(self, thread: discord.Thread) -> None:
        """A person's message brings a closed session back before anything runs.

        Typing (or speaking) into a thread is the one thing that means "I want
        this open again", whoever closed it. The row reopens with its stored
        native session id and backend, the thread is un-archived and unlocked so
        the reply can land, and it gets a spoken tag again. A close EBI itself is
        still finishing (a person's or a workflow's) is left alone: its own
        wrap-up note is a message in the thread and must not undo it.
        """
        try:
            record = await self.repo.get(thread.id)
        except Exception:
            logger.warning("Could not read the session row for thread %s", thread.id, exc_info=True)
            return
        reopened = False
        if record is not None and not record.is_open and self.lifecycle is not None:
            try:
                reopened = await self.lifecycle.reopen_from_discord(thread.id)
            except Exception:
                logger.exception("Could not reopen the session for thread %s", thread.id)
        if record is not None and not record.is_open and not reopened:
            return
        if thread_is_archived(thread) or getattr(thread, "locked", False) is True:
            try:
                await thread.edit(archived=False, locked=False)
            except discord.HTTPException:
                logger.warning("Could not unarchive thread %s", thread.id, exc_info=True)
        if reopened:
            try:
                await VoiceTagger(self.bot, self._settings_repo, session_repo=self.repo).tag_thread(
                    thread
                )
            except Exception:
                logger.warning("Could not tag reopened thread %s", thread.id, exc_info=True)

    async def _close_from_discord(self, thread_id: int, reason: str) -> None:
        """Close a session whose thread Discord archived or deleted: recorded, never posted."""
        if self.lifecycle is None:
            return
        from ..session_lifecycle import CloseAuthorization

        try:
            await self.lifecycle.close(thread_id, CloseAuthorization.from_discord(reason))
        except Exception:
            logger.exception("Could not close the session for put-away thread %s", thread_id)

    async def _thread_for_restart(self, thread_id: int) -> Any | None:
        """The channel a restart may post into, or ``None`` when Discord put it away.

        An archived or deleted thread is a closed session, and a restart notice
        would un-archive it; so the session is closed to match (Discord's
        authority, no post) and nothing is resumed. Any other fetch failure is
        raised to the caller, whose existing handling applies.
        """
        raw = self.bot.get_channel(thread_id)
        if raw is None:
            try:
                raw = await self.bot.fetch_channel(thread_id)
            except discord.NotFound:
                logger.info("Restart: thread %s is gone; closing its session", thread_id)
                await self._close_from_discord(thread_id, "deleted")
                return None
        if isinstance(raw, discord.Thread) and thread_is_archived(raw):
            logger.info("Restart: thread %s is archived; closing its session", thread_id)
            await self._close_from_discord(thread_id, "archived")
            return None
        return raw

    @property
    def active_session_count(self) -> int:
        """Number of Claude sessions currently running in this cog."""
        return len(self._active_runners)

    @property
    def active_count(self) -> int:
        """Alias for active_session_count (satisfies DrainAware protocol)."""
        return self.active_session_count

    def _get_dashboard(self) -> ThreadStatusDashboard | None:
        """Return the dashboard, resolving it from the bot if not yet set."""
        if self._dashboard is None:
            self._dashboard = getattr(self.bot, "thread_dashboard", None)
            # The bot builds the dashboard in on_ready, after this cog loads; hand it
            # the session store so a closing thread also skips the reply-needed ping.
            if self._dashboard is not None and getattr(self._dashboard, "session_repo", 0) is None:
                self._dashboard.session_repo = self.repo
        return self._dashboard

    def _thread_join_excluded(self, thread: discord.Thread) -> bool:
        """Return whether *thread*'s category is exempt from the auto-join."""
        if not self._thread_member_exclude_category_ids:
            return False
        parent = getattr(thread, "parent", None)
        category_id = getattr(parent, "category_id", None)
        return category_id is not None and category_id in self._thread_member_exclude_category_ids

    async def _ensure_thread_members(self, thread: discord.Thread) -> int:
        """Best-effort add of every configured member to *thread*.

        Returns the number of successful ``add_user`` calls.  Failures are
        suppressed: this is visibility, never a reason to abort a run, and a
        missing permission on one category must not stop the others.  Only
        successful adds are cached, so a member the API refused is retried on
        the next activity in the thread instead of being silently left out.
        """
        if not self._thread_member_ids or self._thread_join_excluded(thread):
            return 0
        pending = [
            user_id
            for user_id in sorted(self._thread_member_ids)
            if (thread.id, user_id) not in self._thread_members_joined
        ]
        added = 0
        for user_id in pending:
            try:
                await thread.add_user(discord.Object(id=user_id))
            except Exception:
                logger.warning(
                    "Could not add user %d to thread %s — will retry on next activity",
                    user_id,
                    thread.id,
                    exc_info=True,
                )
            else:
                self._thread_members_joined.add((thread.id, user_id))
                added += 1
        return added

    async def _backfill_thread_members(self) -> None:
        """Join configured members to every thread ccdb can already see.

        Runs once after startup (see ``on_ready``) so enabling the feature
        reaches existing conversations instead of only new ones.  Active
        threads go first because that is the visibility the dashboard and the
        "reply needed" ping depend on; archived threads follow so a member is
        already present when one is unarchived (adding a member does not
        unarchive it).  A channel the bot cannot read is skipped, never fatal.

        It runs once per member set, not once per start: the set it reached is
        kept in settings, and a later start with the same set skips it (5-7 Dec:
        re-adding to 75-95 threads on every start caused 356 of 410 Discord
        rate-limit warnings).  Threads made since get members on spawn and on
        activity (:meth:`_ensure_thread_members`).
        """
        store = self._settings_repo
        wanted = ",".join(str(u) for u in sorted(self._thread_member_ids or ()))
        if store is not None:
            try:
                if await store.get(_THREAD_MEMBERS_BACKFILL_KEY) == wanted:
                    logger.info("Thread-member backfill: already done for this member set")
                    return
            except Exception:
                logger.warning("Thread-member backfill: could not read its record", exc_info=True)

        active: dict[int, discord.Thread] = {}
        for guild in getattr(self.bot, "guilds", []) or []:
            for thread in getattr(guild, "threads", []) or []:
                active[thread.id] = thread
            for channel in getattr(guild, "text_channels", []) or []:
                for thread in getattr(channel, "threads", []) or []:
                    active[thread.id] = thread

        added = 0
        for thread in active.values():
            added += await self._ensure_thread_members(thread)

        seen = set(active)
        archived = 0
        for guild in getattr(self.bot, "guilds", []) or []:
            channels = [
                *(getattr(guild, "text_channels", []) or []),
                *(getattr(guild, "forums", []) or []),
            ]
            for channel in channels:
                try:
                    async for thread in channel.archived_threads(limit=None):
                        if thread.id in seen:
                            continue
                        seen.add(thread.id)
                        archived += 1
                        added += await self._ensure_thread_members(thread)
                except Exception:
                    logger.debug(
                        "Could not enumerate archived threads in channel %s",
                        getattr(channel, "id", "?"),
                        exc_info=True,
                    )

        if active or archived:
            logger.info(
                "Thread-member backfill: %d add(s) across %d active and %d archived "
                "thread(s) for %d configured member(s)",
                added,
                len(active),
                archived,
                len(self._thread_member_ids),
            )
        if store is not None:
            try:
                await store.set(_THREAD_MEMBERS_BACKFILL_KEY, wanted)
            except Exception:
                logger.warning("Thread-member backfill: could not save its record", exc_info=True)

    async def _get_current_model(self) -> str | None:
        """Return the model override from settings_repo, or None to use runner default.

        When /model set has been used to change the global model, this returns
        the stored value. Returns None if no override is set or settings_repo
        is unavailable.
        """
        if self._settings_repo is None:
            return None
        from .session_manage import SETTING_CLAUDE_MODEL

        return await self._settings_repo.get(SETTING_CLAUDE_MODEL)

    async def _get_current_effort(self) -> str | None:
        """Return the effort override from settings_repo, or None to use runner default."""
        if self._settings_repo is None:
            return None
        from .session_manage import SETTING_CLAUDE_EFFORT

        return await self._settings_repo.get(SETTING_CLAUDE_EFFORT)

    async def _get_allowed_tools(self) -> list[str] | None:
        """Return the tool override from settings_repo, or None to use runner default.

        When /tools-set has been used to change the allowed tools, this returns
        the parsed list.  Returns None if no override is set or settings_repo
        is unavailable (meaning: inherit from the base runner).
        """
        if self._settings_repo is None:
            return None
        from .session_manage import SETTING_ALLOWED_TOOLS

        stored = await self._settings_repo.get(SETTING_ALLOWED_TOOLS)
        if stored is None:
            return None
        return [t.strip() for t in stored.split(",") if t.strip()]

    @commands.Cog.listener()
    async def on_thread_create(self, thread: discord.Thread) -> None:
        """Give a brand-new thread its spoken tag straight away.

        One hook for fourteen ``create_thread`` call sites. Tagging used to happen
        only inside ``GET /api/sessions`` and ``POST /api/spawn``, so a thread
        opened by voice was tagged at once while the control center, a typed
        message, ``/skill`` and ``/fork`` all waited for something to poll that
        endpoint — and the thing that polls it is the voice companion, so with
        voice switched off a thread was never tagged at all.

        The guard is the category boundary, not the channel list. `setup_bridge`
        adds `CCDB_LAUNCHER_SESSION_CHANNEL_ID` to that list but **not**
        `CCDB_LAUNCHER_CHANNEL_ID`; on this machine both name the same channel, so
        tagging control-center threads worked by coincidence. Point the control
        center at its own channel and every thread it opens would be silently
        untagged, with nothing saying so. An unset boundary means "tag everything
        here", which is the same default the rest of the bot uses.

        A failure here is swallowed on purpose: a missing tag is a nuisance, and
        an exception in this listener is not worth risking anything else that
        reacts to a new thread.
        """
        from ..category_scope import category_allowed

        if not category_allowed(thread):
            return
        await self._widen_hand_made_thread(thread)
        try:
            await VoiceTagger(self.bot, self._settings_repo, session_repo=self.repo).tag_thread(
                thread
            )
        except Exception:
            logger.warning("Could not tag new thread %s", thread.id, exc_info=True)

    async def _widen_hand_made_thread(self, thread: discord.Thread) -> None:
        """Give a thread a person made the seven-day auto-archive window.

        EBI asks for the maximum on every thread it creates, but a hand-made
        thread keeps Discord's default of one day, and an archived thread is a
        closed session — so it would close after a single quiet day. Only a
        thread known to be someone else's is touched; an unknown owner is left
        as Discord made it.
        """
        owner_id = getattr(thread, "owner_id", None)
        my_id = getattr(getattr(self.bot, "user", None), "id", None)
        if not isinstance(owner_id, int) or not isinstance(my_id, int) or owner_id == my_id:
            return
        window = getattr(thread, "auto_archive_duration", None)
        if not isinstance(window, int) or window >= THREAD_AUTO_ARCHIVE_MINUTES:
            return
        try:
            if await self.repo.get(thread.id) is not None:
                return
            await thread.edit(auto_archive_duration=THREAD_AUTO_ARCHIVE_MINUTES)
        except Exception:
            logger.warning("Could not widen the archive window of %s", thread.id, exc_info=True)

    @commands.Cog.listener()
    async def on_message(self, message: discord.Message) -> None:
        """Handle incoming messages."""
        from ..category_scope import category_allowed

        # CCDB_ULTRAPLAN_INTAKE=on: their Ultraplan message gets its ✅ before anything
        # else is awaited (the channel id is enough), then goes the usual way.
        intake = getattr(self, "ultraplan_intake", None)
        if (
            intake is not None
            and not message.author.bot
            and intake.handles(message)
            and intake.allowed(message)
        ):
            check_later = False
            if os.getenv("CCDB_ALLOWED_CATEGORY_IDS", "").strip():
                if isinstance(message.channel, discord.PartialMessageable):
                    check_later = True  # looked up after the ✅ (the lookup can be slow)
                elif not category_allowed(message.channel):
                    return
            await intake.receive(message, check_category=check_later)
            return

        if isinstance(message.channel, discord.PartialMessageable):
            # A message that un-archives a thread can arrive before Discord's
            # THREAD_UPDATE, when the thread is not cached: resolve it so the
            # reply reaches its session instead of being dropped.
            try:
                resolved = await self.bot.fetch_channel(message.channel.id)
            except discord.HTTPException:
                logger.warning(
                    "Could not resolve channel %s for a message", message.channel.id, exc_info=True
                )
                return
            message.channel = resolved  # type: ignore[assignment]

        if not category_allowed(message.channel):
            return
        # The control center is a chat channel too — typing there is the fastest
        # way to ask for something, and it used to be the one place a typed
        # message did nothing. The launcher's own control row must never be that
        # message, so the bot is still shut out here.
        if is_control_center(message.channel) and message.author.bot:
            return

        if message.author.bot:
            if await self._try_receive_handoff_message(message):
                return
            return

        # Ignore Discord system messages (thread renames, pins, call events, etc.)
        # Only MessageType.default and MessageType.reply are genuine user text.
        if message.type not in (discord.MessageType.default, discord.MessageType.reply):
            return

        # Authorization check — if allowed_user_ids is set, only those users
        # can invoke Claude.  When unset, channel-level Discord permissions
        # are the only gate (suitable for private servers).
        if self._allowed_user_ids is not None and message.author.id not in self._allowed_user_ids:
            return

        # Keep configured operators on every thread ccdb is active in — including
        # threads ccdb did not create itself. Cached per thread, so this is a
        # no-op after the first message in each.
        if isinstance(message.channel, discord.Thread):
            await self._ensure_thread_members(message.channel)

        # CCDB_VOICE_TRANSCRIBE: a voice message's transcript becomes their typed words.
        from ..long_message import read_long_message
        from ..voice_transcript import hear

        await read_long_message(message)  # Discord's message.txt: their long typed words
        await hear(message)

        # "What's running?" in Ultraplan (its channel or its thread) is Ultraplan's
        # own fixed-word answer from live data, so it goes first.
        if await ultraplan_status_answered(message):
            return

        # Card answers, stop / go on / undo, and messages in a project's own channel go
        # straight to the right place by fixed rules (CCDB_ULTRAPLAN_FIXED_RULES).
        if await ultraplan_fixed_rules_answered(message):
            return

        # CCDB_ULTRAPLAN_SORTERS: a free-form Ultraplan message gets its own sorter
        # right away, side by side with the others; no Ultraplan turn for it.
        if took_message(message):
            return

        # CCDB_ULTRAPLAN_CHANNEL_ID: every other message typed there goes to
        # Ultraplan, before any shortcut (a HomePC lookup, a folder session) can take it.
        channel = message.channel
        if isinstance(channel, discord.TextChannel) and is_ultraplan_channel(channel.id):
            await self._handle_ultraplan_channel(message, channel)
            return

        if await self._try_send_homepc_lookup_handoff(message):
            return

        # Inside a no-mention channel (or a thread under it) everything is for
        # Claude, and the session model applies: a channel message opens a
        # thread, a thread message continues that thread's session.
        if self._is_no_mention_scope(message.channel):
            if isinstance(message.channel, discord.Thread):
                await self._handle_thread_reply(message)
                return
            # "Make me a session about Harbor in the harbor folder" is a folder-bound
            # session asked for the way a person says it. Declining is free and
            # lands on the quick chat below, so this only ever wins outright.
            if is_control_center(message.channel) and await self._try_folder_session(message):
                return
            await self._handle_new_conversation(message)
            return

        # Everywhere else: answer only when summoned, and answer *there*.
        if self._is_summoned(message):
            await self._handle_mention(message)

    async def _try_send_homepc_lookup_handoff(self, message: discord.Message) -> bool:
        """Send a natural HomePC lookup request to its configured route."""
        trigger = parse_homepc_lookup_trigger(getattr(message, "content", ""))
        if trigger is None:
            return False

        # A configured handoff channel is the durable route: the job is
        # stored, visible in one thread, and survives the recipient being away.
        handoff_cog: Any = self.bot.cogs.get("AgentHandoffCog")
        if handoff_cog is not None and await self._send_handoff_via_cog(
            handoff_cog, message, trigger
        ):
            return True

        try:
            route = parse_agent_routes(os.getenv("CCDB_AGENT_ROUTES")).resolve(trigger.agent_id)
        except (KeyError, ValueError):
            return False

        sender_agent_id = os.getenv("CCDB_AGENT_ID", "").strip() or "ccdb"
        if route.remote_url is not None:
            return await self._send_remote_homepc_project_lookup(
                message=message,
                trigger=trigger,
                remote_url=route.remote_url,
                bearer_token=route.bearer_token,
                sender_agent_id=sender_agent_id,
            )

        if route.thread_id is None:
            return False

        destination = self.bot.get_channel(route.thread_id)
        if destination is None:
            try:
                destination = await self.bot.fetch_channel(route.thread_id)
            except Exception:
                logger.warning("Could not resolve HomePC handoff route %s", route.thread_id)
                return False
        if not hasattr(destination, "send"):
            logger.warning("HomePC handoff route %s cannot receive messages", route.thread_id)
            return False

        destination_sender: Any = destination
        await send_project_lookup_handoff(
            trigger,
            origin_message=message,
            destination=destination_sender,
            sender_agent_id=sender_agent_id,
        )
        with contextlib.suppress(Exception):
            await message.channel.send(f"✅ Asked HomePC to look for: {trigger.query}")
        return True

    async def _send_handoff_via_cog(self, handoff_cog: Any, message: Any, trigger: Any) -> bool:
        """Hand the lookup to a configured peer through ``AgentHandoffCog``."""
        try:
            event = build_project_lookup_handoff_event(
                trigger,
                origin_message=message,
                sender_agent_id=handoff_cog.config.local_agent_id,
            )
            await handoff_cog.send_task(event)
        except (ValueError, RuntimeError):
            logger.info("handoff channel could not take the lookup; trying routes", exc_info=True)
            return False
        with contextlib.suppress(Exception):
            await message.channel.send(f"✅ Asked HomePC to look for: {trigger.query}")
        return True

    async def _send_remote_homepc_project_lookup(
        self,
        *,
        message: discord.Message,
        trigger: Any,
        remote_url: str,
        bearer_token: str | None,
        sender_agent_id: str,
    ) -> bool:
        """Ask a remote ccdb bot to start a the owner project lookup worker."""
        channel = message.channel
        parent_id = getattr(channel, "parent_id", None)
        payload: dict[str, object] = {
            "text": trigger.query,
            "from_agent": sender_agent_id,
            "channel_id": int(parent_id if parent_id is not None else channel.id),
        }
        if parent_id is not None:
            payload["from_thread"] = int(channel.id)
        headers = {"Content-Type": "application/json"}
        if bearer_token:
            headers["Authorization"] = f"Bearer {bearer_token}"

        try:
            async with (
                ClientSession(timeout=ClientTimeout(total=10)) as session,
                session.post(remote_url, json=payload, headers=headers) as resp,
            ):
                body = await resp.json(content_type=None)
                if resp.status >= 400:
                    logger.warning("Remote HomePC project lookup failed: %s %s", resp.status, body)
                    return False
        except (ClientError, TimeoutError, ValueError):
            logger.warning("Could not reach remote HomePC project lookup route", exc_info=True)
            return False

        thread_id = body.get("thread_id") if isinstance(body, dict) else None
        suffix = f" — worker thread {thread_id}" if thread_id else ""
        with contextlib.suppress(Exception):
            await message.channel.send(f"✅ Asked HomePC to look for: {trigger.query}{suffix}")
        return True

    @staticmethod
    def _handoff_config() -> HandoffConfig | None:
        """The strict per-instance handoff configuration, or None when incomplete."""
        try:
            return HandoffConfig.from_env()
        except ValueError:
            logger.warning("Ignoring malformed handoff configuration", exc_info=True)
            return None

    @staticmethod
    def _handoff_sender_trusted(message: Any) -> bool:
        """Only an allowlisted bot account may hand a job to this bot.

        The rule lives in :func:`claude_discord.handoff_config.legacy_sender_trusted`
        and is fail-closed: no ``CCDB_HANDOFF_TRUSTED_BOT_IDS`` means no sender.
        An instance with a complete ``HandoffConfig`` receives packets through
        ``AgentHandoffCog`` instead, which verifies guild, channel and identity.
        """
        return legacy_sender_trusted(message)

    async def _try_receive_handoff_message(self, message: discord.Message) -> bool:
        """Receive a trusted handoff packet from another Discord bot."""
        if self._handoff_repo is None:
            return False
        # A complete handoff configuration hands the dedicated channel to
        # AgentHandoffCog, whose checks are stricter; this path keeps the
        # narrow project-lookup route working everywhere else.
        config = ClaudeChatCog._handoff_config()
        if config is not None and config.in_handoff_scope(message.channel):
            return False
        if not ClaudeChatCog._handoff_sender_trusted(message):
            return False
        from ..handoff_inbox import handle_handoff_message

        # Never guess who we are: a default recipient id is one every peer
        # (and every attacker) knows. setup_bridge() logs once at startup
        # when this leaves the legacy path disabled.
        local_agent_id = os.getenv("CCDB_AGENT_ID", "").strip()
        if not local_agent_id:
            logger.debug("Ignoring handoff packet: CCDB_AGENT_ID is not set")
            return False
        try:
            result = await handle_handoff_message(
                message,
                repo=self._handoff_repo,
                local_agent_id=local_agent_id,
            )
            if result is None:
                return False
            parent_channel = self._handoff_worker_parent_channel(message)
            if parent_channel is not None:
                await execute_ready_handoff_tasks(
                    repo=self._handoff_repo,
                    chat=self,
                    parent_channel=parent_channel,
                    local_agent_id=local_agent_id,
                )
            return True
        except Exception:
            logger.warning("Could not receive handoff message", exc_info=True)
            return True

    def _notify_target(self, message: Any) -> int | None:
        """Who to @mention when the session needs a person: never the bot itself."""
        author = getattr(message, "author", None)
        author_id = getattr(author, "id", None)
        if isinstance(author_id, int) and not getattr(author, "bot", False):
            return author_id
        allowed = self._allowed_user_ids or set()
        if len(allowed) == 1:
            return next(iter(allowed))
        owner = os.getenv("DISCORD_OWNER_ID", "").strip()
        return int(owner) if owner.isdigit() else None

    def _finish_ping_target(self, message: Any, thread: Any) -> int | None:
        """Who the end-of-turn ping goes to: the person, never the bot.

        Turns are often started by messages the bot posts (an Ultraplan door message,
        the sorters' bot-talk line, a "From Ultraplan" relay in a project chat); then
        the ping goes to the owner, not the bot (The owner, 5 Dec: every reply to their
        message must buzz their phone). A person's own message pings that person.
        """
        return self._notify_target(message)

    def _handoff_worker_parent_channel(self, message: discord.Message) -> Any | None:
        channel = message.channel
        parent = getattr(channel, "parent", None)
        if parent is not None and hasattr(parent, "create_thread"):
            return parent
        if hasattr(channel, "create_thread"):
            return channel
        return None

    def handoff_capacity_available(self) -> bool:
        """Whether a handoff may start a turn now; otherwise it stays queued."""
        return self.active_session_count < self._max_concurrent

    async def run_handoff_turn(
        self,
        thread: Any,
        prompt: str,
        *,
        working_dir: str | None,
        result_sink: Callable[[str | None, str | None], Awaitable[None]],
        resume: bool = False,
        backend: str | None = None,
        model: str | None = None,
        read_only: bool = False,
    ) -> None:
        """Run one handoff turn inside an existing thread, without waiting for it.

        The job thread already shows the packet, so the turn runs there rather
        than in a new session thread. ``resume`` continues the thread's stored
        session (an explicitly selected existing session); otherwise the turn
        starts fresh. The working directory and harness are pinned before the
        run so a restart cannot fall back to another project or model.
        ``read_only`` restricts the worker's tool set in argv (not just in the
        prompt); it raises before anything is posted when the backend cannot
        honour that, so the executor fails the job visibly instead of running
        it unrestricted.
        """
        if read_only:
            await self._require_read_only_capable_backend(int(thread.id), backend)
        seed_message = await thread.send(f"🤝 Handoff turn ({'resume' if resume else 'fresh'})")
        if working_dir is not None:
            await self.repo.ensure_working_dir(int(thread.id), working_dir)
        settings = self._backend_settings
        if backend and settings is not None:
            await settings.set_backend(backend, thread_id=int(thread.id))
            if model:
                await settings.set_model(backend, model, thread_id=int(thread.id))
        session_id: str | None = None
        if resume:
            record = await self.repo.get(int(thread.id))
            session_id = record.session_id if record else None
            if record is not None and session_id:
                session_id = await self._session_id_for_current_backend(thread, record)
        asyncio.create_task(
            self._run_claude(
                seed_message,
                thread,
                prompt,
                session_id=session_id,
                working_dir_override=working_dir,
                result_sink=result_sink,
                lounge=False,
                read_only=read_only,
            )
        )

    async def _require_read_only_capable_backend(
        self, thread_id: int | None, backend: str | None
    ) -> None:
        """Raise unless the backend this run will use can restrict its tools.

        Only ``ClaudeRunner`` exposes the available-tool set (``--tools``); a
        read-only handoff on any other backend would run with every tool and
        a prompt asking nicely, which is not enforcement.
        """
        settings = self._backend_settings
        if settings is not None:
            chosen = backend or await settings.current_backend(thread_id)
        else:
            chosen = "claude" if hasattr(self.runner, "tools") else "unknown"
        if chosen != "claude":
            raise RuntimeError(
                f"read-only handoff refused: backend {chosen!r} cannot restrict its tool set"
            )

    def _is_no_mention_scope(self, channel: discord.abc.MessageableChannel) -> bool:
        """Return whether *channel* is one ccdb was invited to speak in freely.

        A "no-mention" scope is a configured channel (or any thread under it):
        everything posted there is for Claude, so no @mention is required.
        ``monitor_all_channels`` widens this to the whole guild; a channel
        listed in ``mention_only_channel_ids`` is carved back out of it.
        """
        root = channel.parent_id if isinstance(channel, discord.Thread) else channel.id
        if is_ultraplan_channel(root):
            return True  # CCDB_ULTRAPLAN_CHANNEL_ID: he types straight in, no mention
        if root in self._mention_only_channel_ids:
            return False
        if root in self._channel_ids:
            return True
        if root == control_center_id():
            return True
        if in_projects_category(channel):
            return True
        return self._monitor_all_channels and getattr(channel, "guild", None) is not None

    def _is_summoned(self, message: discord.Message) -> bool:
        """Return whether this message explicitly @mentions the bot.

        Outside the no-mention channels this is the *only* way in — including in
        threads ccdb created itself.  Owning a thread is not standing consent:
        people keep talking in these threads to each other, and a run they did
        not ask for is noise at best.  Every run out here is summoned by name.
        """
        if not self._mention_anywhere:
            return False
        # A mention only carries a channel policy inside a guild — stay out of DMs.
        if getattr(message, "guild", None) is None:
            return False
        return self.bot.user is not None and self.bot.user in message.mentions

    async def _build_runner_for_thread(
        self,
        *,
        thread_id: int,
        model_override: str | None,
        tools_override: list[str] | None,
        fork_session: bool,
        working_dir_override: str | None,
        effort_override: str | None,
    ) -> SessionBackend:
        """Build a runner for a session, honouring per-thread backend/model overrides.

        When the cog has a BackendFactory + BackendSettings (the 3.x path), the
        backend and model are resolved from BackendSettings — thread > global >
        env. Per-call overrides (model_override, tools_override, ...) still win
        over stored settings.

        When either dependency is missing (legacy embedded setups, tests), we
        fall back to ``self.runner.clone()`` so existing behaviour is preserved.
        """
        from ..claude.runner import _UNSET

        if self._factory is None or self._backend_settings is None:
            return self.runner.clone(
                thread_id=thread_id,
                model=model_override,
                allowed_tools=tools_override if tools_override is not None else _UNSET,
                fork_session=fork_session,
                working_dir=working_dir_override if working_dir_override is not None else _UNSET,
                effort=effort_override if effort_override is not None else _UNSET,
            )

        backend = await self._backend_settings.current_backend(thread_id)

        # Model resolution order:
        # 1. Explicit /model command value for THIS backend (thread > global).
        #    Env fallback is NOT considered yet — see step 3.
        # 2. Legacy ``claude_model`` setting value (passed in as
        #    ``model_override``) — left over from the removed /model-set command.
        #    Honoured only when the current backend is claude. Passing a
        #    Claude model id to Codex would cause `codex exec` to fail
        #    with an unknown model error.
        # 3. Env-derived per-backend default, then the factory's backend default
        #    (sonnet for claude, CLI default for codex). Returned as None here
        #    so factory.build() picks the right one.
        explicit_model = await self._backend_settings.explicit_model(backend, thread_id)
        model: str | None
        if explicit_model:
            model = explicit_model
        elif model_override and backend == "claude":
            model = model_override
        else:
            # Fall back to env-set default (current_model() exposes it),
            # or None for the factory to choose.
            model = await self._backend_settings.current_model(backend, thread_id)

        runner = self._factory.build(
            backend=backend,
            model=model,
            thread_id=thread_id,
        )

        # Apply per-call overrides that the factory does not know about.
        # Both ClaudeRunner and CodexRunner allow attribute assignment for
        # these fields; effort/fork are gated by hasattr.
        if tools_override is not None:
            runner.allowed_tools = tools_override
        if working_dir_override is not None:
            runner.working_dir = working_dir_override

        # Effort resolution is per-backend:
        #   1. BackendSettings effort for THIS backend (thread > global) — set
        #      via the backend-aware /effort command. Works for both backends.
        #   2. Legacy ``claude_effort`` setting value (``effort_override``),
        #      left over from the removed /effort-set command — Claude only;
        #      Codex effort levels differ ("max" is not a Codex level).
        effective_effort = await self._backend_settings.current_effort(backend, thread_id)
        if effective_effort is None and backend == "claude":
            effective_effort = effort_override
        if effective_effort is not None and hasattr(runner, "effort"):
            # NO_EFFORT clears an env effort too, so the CLI uses its own default.
            no_flag = effective_effort == NO_EFFORT
            runner.effort = None if no_flag else effective_effort  # type: ignore[attr-defined]

        if fork_session and hasattr(runner, "fork_session"):
            runner.fork_session = True  # type: ignore[attr-defined]

        return runner

    async def _location_help(self, interaction: discord.Interaction) -> discord.Embed | None:
        """The location-aware help embed, or ``None`` when the full list applies."""
        if self.command_surface is None:
            return None
        from ..command_surface import SurfaceLocation, help_sections
        from .surface_commands import locate

        location = await locate(self.command_surface, self.repo, interaction)
        sections = help_sections(location)
        if not sections:
            return None
        here = (
            "this computer's control center"
            if location is SurfaceLocation.CONTROL_CENTER
            else "a session thread"
        )
        embed = discord.Embed(
            title="🤖 Help — what works here",
            description=f"You are in {here}. Everything below works from right here.",
            color=0x5865F2,
        )
        for name, lines in sections:
            embed.add_field(name=name, value="\n".join(lines), inline=False)
        return embed

    @app_commands.command(name="help", description="Show available commands and how to use the bot")
    async def help_command(self, interaction: discord.Interaction) -> None:
        """Display a categorised embed of all slash commands.

        Command names and descriptions are read dynamically from the live
        command tree so they can never drift from the actual definitions.
        Category assignments live in _HELP_CATEGORY; CI (test_help_sync.py)
        ensures every registered command is listed there.

        In a configured control center or a managed session thread the embed
        is location-aware (discord-command-surface): only the buttons and the
        commands that work *there*. Everywhere else the full list remains.
        """
        located = await self._location_help(interaction)
        if located is not None:
            await interaction.response.send_message(embed=located, ephemeral=True)
            return

        sections: dict[str, list[str]] = {s: [] for s in _HELP_SECTION_ORDER}

        for cmd in sorted(interaction.client.tree.get_commands(), key=lambda c: c.name):  # type: ignore[attr-defined]
            section = _HELP_CATEGORY.get(cmd.name, "🔧 Advanced")
            if section is None:
                continue  # excluded (e.g. the help command itself)
            sections.setdefault(section, []).append(f"`/{cmd.name}` — {cmd.description}")

        embed = discord.Embed(
            title="🤖 Claude & Codex Bot — Help",
            description=(
                "**Getting started**: type a message in the configured channel.\n"
                "A new thread is created and your selected AI backend begins working.\n\n"
                "**In a thread**: reply to continue the conversation, "
                "or use the slash commands below."
            ),
            color=0x5865F2,  # Discord blurple
        )
        for section_name in _HELP_SECTION_ORDER:
            lines = sections.get(section_name, [])
            if lines:
                embed.add_field(name=section_name, value="\n".join(lines), inline=False)

        await interaction.response.send_message(embed=embed, ephemeral=True)

    @app_commands.command(name="stop", description="Stop the active session (session is preserved)")
    async def stop_session(self, interaction: discord.Interaction) -> None:
        """Stop the active Claude run without clearing the session.

        Unlike /clear, this preserves the session ID so the user can
        resume by sending a new message.
        """
        if not isinstance(interaction.channel, discord.Thread):
            await interaction.response.send_message(
                "This command can only be used in a Claude chat thread.", ephemeral=True
            )
            return

        if not await self.stop_turn(interaction.channel.id):
            await interaction.response.send_message(
                "No active session is running in this thread.", ephemeral=True
            )
            return
        runner = self._active_runners.get(interaction.channel.id)
        stopping = getattr(runner, "is_stopping", False) is True
        await interaction.response.send_message(embed=stopped_embed(stopping=stopping))

    # ------------------------------------------------------------------
    # Shared session services — one implementation behind the slash
    # commands above/below and the /session action view, so a button and a
    # command cannot drift apart. None of these touch an interaction.
    # ------------------------------------------------------------------

    async def _say_back_after_restart(self) -> None:
        """One line in Ultraplan the first time the bot is ready after a start."""
        if self._back_line_posted:
            return
        self._back_line_posted = True
        owner = os.getenv("DISCORD_OWNER_ID", "").strip()
        with contextlib.suppress(Exception):
            await post_back_line(
                self.bot, owner_id=int(owner) if owner.isdigit() else None, now=datetime.now()
            )

    async def stop_turn(self, thread_id: int) -> bool:
        """Interrupt the running turn in ``thread_id``; ``False`` when nothing runs.

        The session row is left alone on purpose: stop is resumable, close is
        the operation that archives.
        """
        runner = self._active_runners.get(thread_id)
        if not runner:
            return False
        await runner.interrupt()
        with contextlib.suppress(Exception):
            self.bot.dispatch("session_stopped", thread_id)
        # _active_runners cleanup is handled by _run_claude's finally block.
        return True

    async def mute_run(self, thread_id: int) -> bool:
        """Silence the running turn in ``thread_id``; ``False`` when nothing runs.

        Discord un-archives a thread the moment anything is posted in it, so a
        turn whose thread was put away must not post another line — not its
        reply, not its "reply needed" ping. The run itself is left alone.
        """
        if thread_id not in self._active_runners:
            return False
        self._muted_runs.add(thread_id)
        await self._mute_surface(self._active_surfaces.get(thread_id))
        return True

    async def stop_thread_run(self, thread_id: int) -> bool:
        """Mute, then stop, the running turn in ``thread_id``; ``False`` when nothing runs.

        For a thread Discord archived or deleted mid-turn: nothing may keep
        working out of sight. The session's close completes when the stopped
        turn ends (``_finish_turn`` -> ``complete_pending_close``).
        """
        if not await self.mute_run(thread_id):
            return False
        await self.stop_turn(thread_id)
        return True

    @staticmethod
    async def _mute_surface(surface: Any) -> None:
        """Call the surface's ``mute`` when it has one (sync or async)."""
        mute = getattr(surface, "mute", None)
        if not callable(mute):
            return
        try:
            result = mute()
            if inspect.isawaitable(result):
                await result
        except Exception:
            logger.warning("Could not mute the running surface", exc_info=True)

    async def compact_thread(
        self, thread: discord.Thread, record: SessionRecord, seed_message: discord.Message
    ) -> None:
        """Ask the CLI to compact the conversation (chat-only output)."""
        await self._run_claude(
            user_message=seed_message,
            thread=thread,
            prompt="/compact",
            session_id=record.session_id,
            working_dir_override=record.working_dir,
            chat_only=True,
        )

    @staticmethod
    def goal_label(condition: str | None) -> str:
        """The seed-message text for a goal request."""
        if not condition:
            return "◎ Checking goal status..."
        if condition.strip().lower() in ("clear", "stop", "off", "reset", "none", "cancel"):
            return "◎ Clearing goal..."
        return f"◎ Setting goal: {condition[:80]}"

    async def run_goal(
        self,
        thread: discord.Thread,
        record: SessionRecord,
        condition: str | None,
        seed_message: discord.Message,
    ) -> None:
        """View, set, or clear the session's completion condition via `/goal`."""
        prompt = f"/goal {condition}" if condition else "/goal"
        await self._run_claude(
            user_message=seed_message,
            thread=thread,
            prompt=prompt,
            session_id=record.session_id,
            working_dir_override=record.working_dir,
        )

    async def clear_thread(self, thread_id: int) -> bool:
        """Reset the conversation identity; the thread and its bound folder remain.

        The next message starts a fresh session in the same folder. ``False``
        when no session is bound to the thread.
        """
        record = await self.repo.get(thread_id)
        if record is None:
            return False
        runner = self._active_runners.pop(thread_id, None)
        if runner:
            await runner.kill()
        await self.repo.save(thread_id, "", working_dir=record.working_dir)
        return True

    def rewind_view(self, thread_id: int, record: SessionRecord) -> RewindSelectView | None:
        """The turn picker for a rewind, or ``None`` when there is no history to rewind."""
        jsonl_path = find_session_jsonl(record.session_id, record.working_dir)
        turns = parse_user_turns(jsonl_path) if jsonl_path is not None else []
        if not turns or jsonl_path is None:
            return None
        return RewindSelectView(
            turns=turns,
            jsonl_path=jsonl_path,
            active_runners=self._active_runners,
            thread_id=thread_id,
        )

    async def fork_thread(self, thread: discord.Thread, record: SessionRecord) -> discord.Thread:
        """A separate thread that continues this conversation; the original is untouched.

        "Separate" has to mean a separate transcript, not just a separate
        thread. Two threads resuming one session id append to one file and read
        each other's turns back as their own history, so the fork gets its own
        copy of the transcript up front and ``--fork-session`` stops being the
        only thing standing between the two conversations.
        """
        from claude_code_core.rewind import copy_session_jsonl

        parent_channel = getattr(thread, "parent", None)
        if not isinstance(parent_channel, discord.TextChannel):
            raise ValueError("Cannot create a fork: unable to find the parent channel.")
        forked_id = copy_session_jsonl(record.session_id, record.working_dir)
        return await self.spawn_session(
            channel=parent_channel,
            prompt=(
                "This thread is a fork of the previous conversation. "
                "Continue from where we left off."
            ),
            thread_name=f"🔀 Fork of {thread.name}"[:100],
            session_id=forked_id or record.session_id,
            fork=forked_id is None,
            working_dir=record.working_dir,
        )

    @app_commands.command(
        name="compact",
        description="Manually compact (summarize) the conversation to free context space",
    )
    async def compact_session(self, interaction: discord.Interaction) -> None:
        """Trigger manual context compaction via the CLI's /compact command."""
        if not isinstance(interaction.channel, discord.Thread):
            await interaction.response.send_message(
                "This command can only be used in a Claude chat thread.", ephemeral=True
            )
            return

        thread_id = interaction.channel.id
        record = await self.repo.get(thread_id)
        if record is None:
            await interaction.response.send_message(
                "No active session found for this thread.", ephemeral=True
            )
            return

        if thread_id in self._active_runners:
            await interaction.response.send_message(
                "A session is currently running. Wait for it to finish before compacting.",
                ephemeral=True,
            )
            return

        await interaction.response.defer()

        seed_message = await interaction.followup.send("🗜️ Compacting conversation...", wait=True)

        await self.compact_thread(interaction.channel, record, seed_message)

    @app_commands.command(
        name="goal",
        description="Set a completion condition — Claude keeps working until it's met",
    )
    @app_commands.describe(condition="Goal condition (omit to check status, 'clear' to cancel)")
    async def goal_session(
        self,
        interaction: discord.Interaction,
        condition: str | None = None,
    ) -> None:
        """Set, check, or clear a goal via the CLI's /goal command."""
        if not isinstance(interaction.channel, discord.Thread):
            await interaction.response.send_message(
                "This command can only be used in a Claude chat thread.", ephemeral=True
            )
            return

        thread_id = interaction.channel.id
        record = await self.repo.get(thread_id)
        if record is None:
            await interaction.response.send_message(
                "No active session found for this thread.", ephemeral=True
            )
            return

        if thread_id in self._active_runners:
            await interaction.response.send_message(
                "A session is currently running. Use /stop to interrupt it first.",
                ephemeral=True,
            )
            return

        await interaction.response.defer()

        seed_message = await interaction.followup.send(self.goal_label(condition), wait=True)

        await self.run_goal(interaction.channel, record, condition, seed_message)

    @app_commands.command(name="clear", description="Reset the Claude Code session for this thread")
    async def clear_session(self, interaction: discord.Interaction) -> None:
        """Reset the session for the current thread; the thread and its folder remain."""
        if not isinstance(interaction.channel, discord.Thread):
            await interaction.response.send_message(
                "This command can only be used in a Claude chat thread.", ephemeral=True
            )
            return

        if await self.clear_thread(interaction.channel.id):
            await interaction.response.send_message(
                "\U0001f504 Session cleared. Next message will start a fresh session "
                "in the same folder."
            )
        else:
            await interaction.response.send_message(
                "No active session found for this thread.", ephemeral=True
            )

    async def close_session(self, channel: discord.abc.Messageable) -> None:
        """End *channel*'s session: stop its run, forget it, archive the thread."""
        channel_id = getattr(channel, "id", 0)
        runner = self._active_runners.pop(channel_id, None)
        if runner:
            await runner.kill()
        await self.repo.delete(channel_id)
        # Drop the thread's edit budget: the registry would otherwise keep one
        # entry per thread forever, each holding a timer, and a queued edit would
        # repaint a display this session has already finished with.
        await forget_budget(channel_id)
        with contextlib.suppress(discord.HTTPException):
            await channel.send("🗑️ Session closed. The build keeps going in its own thread.")
        if isinstance(channel, discord.Thread):
            with contextlib.suppress(discord.HTTPException):
                await channel.edit(archived=True)

    @app_commands.command(
        name="rewind",
        description="Go back to an earlier point in the conversation",
    )
    async def rewind_session(self, interaction: discord.Interaction) -> None:
        """Rewind the conversation to a selected earlier turn.

        Reads the session JSONL history, shows a select menu of past user
        messages, and truncates the JSONL at the chosen point so that
        ``--resume`` picks up from just before that message.

        Unlike /clear, the session record is **kept** — only the JSONL is
        trimmed — so you can continue the conversation from the rewound state
        rather than starting a completely fresh session.

        Working files created by Claude are always preserved.
        """
        if not isinstance(interaction.channel, discord.Thread):
            await interaction.response.send_message(
                "This command can only be used in a Claude chat thread.", ephemeral=True
            )
            return

        thread_id = interaction.channel.id
        record = await self.repo.get(thread_id)
        if record is None:
            await interaction.response.send_message(
                "No active session found for this thread.", ephemeral=True
            )
            return

        refusal = rewind_refusal(record)
        if refusal is not None:
            await interaction.response.send_message(refusal, ephemeral=True)
            return

        view = self.rewind_view(thread_id, record)
        if view is None:
            # No history to rewind through — fall back to a full reset (same as /clear).
            await self.clear_thread(thread_id)
            await interaction.response.send_message(
                "⏪ No conversation history found to rewind. "
                "Session has been reset — send a new message to start fresh."
            )
            return

        # Show the turn-selection menu.  The runner will be stopped inside the
        # view callback once the user confirms a specific turn to rewind to.
        ctx_note = ""
        if record.context_window and record.context_used is not None:
            pct = record.context_used / record.context_window * 100
            ctx_note = f" (context {context_label(pct, record.backend)} full)"

        await interaction.response.send_message(
            f"⏪ **Rewind**{ctx_note} — select a turn to go back to before:",
            view=view,
        )

    @app_commands.command(
        name="fork",
        description="Branch this conversation into a new thread",
    )
    async def fork_session(self, interaction: discord.Interaction) -> None:
        """Create a new thread that continues this conversation from the current point.

        The new thread starts a fresh Claude process that resumes the **same session**
        via ``--resume``, giving you a copy of the conversation history so you can
        explore a different direction without affecting the original thread.

        Useful when you want to try an alternative approach while keeping the current
        thread intact.
        """
        if not isinstance(interaction.channel, discord.Thread):
            await interaction.response.send_message(
                "This command can only be used in a Claude chat thread.", ephemeral=True
            )
            return

        record = await self.repo.get(interaction.channel.id)
        if record is None:
            await interaction.response.send_message(
                "No active session found for this thread. "
                "Start a conversation first, then use /fork to branch it.",
                ephemeral=True,
            )
            return

        parent_channel = getattr(interaction.channel, "parent", None)
        if not isinstance(parent_channel, discord.TextChannel):
            await interaction.response.send_message(
                "Cannot create a fork: unable to find the parent channel.", ephemeral=True
            )
            return

        # Defer so we have time to create the thread before Discord's 3-second limit.
        await interaction.response.defer(ephemeral=False)

        new_thread = await self.fork_thread(interaction.channel, record)

        await interaction.followup.send(
            f"🔀 Forked! Continue in {new_thread.mention} — this thread is unchanged."
        )

    async def _handle_mention(self, message: discord.Message) -> None:
        """Answer an @mention **in the place it was written** — never in a new thread.

        This is deliberately not the session flow.  A mention outside the
        no-mention channels is someone in a conversation turning to Claude for
        an answer, so spinning off a thread would move the answer away from the
        discussion that prompted it and leave a session running somewhere nobody
        is reading.  Instead ccdb reads the recent history of that exact channel
        or thread, answers there, and goes quiet again until the next mention.
        """
        channel = message.channel
        if not isinstance(channel, (discord.Thread, discord.TextChannel)):
            return  # voice/DM/forum-root: nothing sensible to reply into
        prompt, images = await self._build_prompt_and_images(message)

        if self._thread_context_days > 0:
            transcript = await build_recent_transcript(
                channel,
                days=self._thread_context_days,
                exclude_message_id=message.id,
            )
            if transcript:
                prompt = f"{transcript}\n\n---\n\n{prompt}"

        # Nothing to send — ignore silently (e.g. unsupported attachment only).
        if not prompt and not images:
            return

        # Resume whatever session already belongs to this place, so a follow-up
        # mention continues the same work rather than starting from scratch.
        record = await self.repo.get(channel.id)
        session_id = record.session_id if record else None
        if record is not None and session_id:
            session_id = await self._session_id_for_current_backend(channel, record)

        root_id = channel.parent_id if isinstance(channel, discord.Thread) else channel.id
        await self._run_claude(
            message,
            channel,
            prompt,
            session_id=session_id,
            images=images,
            working_dir_override=record.working_dir if record else None,
            chat_only=(root_id or 0) in self._chat_only_channel_ids,
            resume_latest=True,
        )

    async def _read_session_request(self, message: discord.Message) -> SessionRequest | None:
        """Ask whether this message is "open a session in <folder>", and which folder."""
        launcher: Any = self.bot.cogs.get("ProjectLauncherCog")
        folders = [
            Path(path).name
            for path in await launcher.recent_folders(
                getattr(message.guild, "id", 0) or 0, message.author.id
            )
        ]
        for path in await launcher.scanned_folders():
            name = Path(path).name
            if name not in folders:
                folders.append(name)
        return await read_session_request(
            message.content or "",
            folders=folders,
            claude_command=self.runner.command,
            env=self.runner._build_env(),
        )

    async def _try_folder_session(self, message: discord.Message) -> bool:
        """Open a folder-bound thread when the message asks for one; else decline.

        Typed in the control center, "make me a session about Harbor in the harbor
        folder" used to become a quick chat whose agent then opened the real
        thread — two threads for one session, which is the clutter this channel
        was cleared out to avoid. Resolving the folder *before* anything is
        created makes one message one thread.

        Every uncertainty answers ``False``: no launcher, a message that never
        mentions a session, a model that cannot be reached, a folder name that
        matches nothing on this computer. The caller then opens the quick chat
        it would have opened anyway — the cost of declining is nothing, and the
        cost of guessing wrong is a session pointed at the wrong folder.
        """
        if self.bot.cogs.get("ProjectLauncherCog") is None:
            return False
        if not mentions_a_session(message.content or ""):
            return False
        try:
            request = await self._read_session_request(message)
            if request is None:
                return False
            launcher: Any = self.bot.cogs.get("ProjectLauncherCog")
            folder = await launcher.resolve_folder_phrase(
                getattr(message.guild, "id", 0) or 0, message.author.id, request.folder
            )
            if folder is None:
                return False
            await self._start_folder_thread(message, folder, request.task)
            return True
        except Exception:
            logger.warning("Could not read a session request; using a quick chat", exc_info=True)
            return False

    async def _start_folder_thread(self, message: discord.Message, folder: str, task: str) -> None:
        """A thread off *message*, bound to *folder*, already working on *task*.

        An empty task is a real answer, not a failure: "make me a session in
        harbor" is a request for a place to work, so the thread is bound and left
        idle exactly as `/cd` leaves it. With ``CCDB_PROJECT_CHANNELS`` on the
        thread opens in the folder's own channel and the message gets a link.
        """
        name = with_mode((task or Path(folder).name)[:100], default_mode())
        target = await self.project_channels.channel_for(message.channel, folder)
        if target is message.channel:
            thread = await message.create_thread(
                name=name, auto_archive_duration=THREAD_AUTO_ARCHIVE_MINUTES
            )
        else:
            thread = await target.create_thread(
                name=name,
                type=discord.ChannelType.public_thread,
                auto_archive_duration=THREAD_AUTO_ARCHIVE_MINUTES,
            )
            with contextlib.suppress(discord.HTTPException):
                await message.reply(
                    f"**Opened in its project channel:** {thread.mention}",
                    allowed_mentions=discord.AllowedMentions.none(),
                )
            if task:
                # Shown for context only: the run stays anchored on *message* so the
                # person who asked keeps the status and the completion ping.
                await thread.send(task[:2000], allowed_mentions=discord.AllowedMentions.none())
        await self.repo.save(thread.id, "", working_dir=folder)
        await self._ensure_thread_members(thread)
        await thread.send(
            f"📂 Working folder: `{folder}`",
            allowed_mentions=discord.AllowedMentions.none(),
        )
        if not task:
            await thread.send(
                "Send your task here to begin; replies continue this session.",
                allowed_mentions=discord.AllowedMentions.none(),
            )
            return
        await self._run_claude(
            message,
            thread,
            task,
            session_id=None,
            working_dir_override=folder,
            chat_only=message.channel.id in self._chat_only_channel_ids,
        )

    async def _handle_new_conversation(self, message: discord.Message) -> None:
        """Start a Claude Code session, creating a thread unless inline-reply mode is active."""
        channel = message.channel
        if isinstance(channel, discord.TextChannel) and is_ultraplan_channel(channel.id):
            # CCDB_ULTRAPLAN_CHANNEL_ID: the Ultraplan channel is one inline chat.
            await self._handle_ultraplan_channel(message, channel)
            return
        prompt, images = await self._build_prompt_and_images(message)
        chat_only = message.channel.id in self._chat_only_channel_ids
        if (
            isinstance(channel, discord.TextChannel)
            and channel.id in self._inline_reply_channel_ids
        ):
            # Inline-reply mode: respond directly in the channel without creating
            # a thread. Every message in such a channel lands here, so resume the
            # session stored against the channel id — otherwise the conversation
            # would restart cold on each message, which threads never do (see
            # _handle_thread_reply). The channel is the conversation; /clear ends it.
            record = await self.repo.get(message.channel.id)
            working_dir = getattr(record, "working_dir", None)
            if not isinstance(working_dir, str):
                working_dir = None
            await self._run_claude(
                message,
                channel,
                prompt,
                session_id=record.session_id if record else None,
                images=images,
                working_dir_override=working_dir,
                chat_only=chat_only,
            )
        else:
            thread_name = message.content[:100] if message.content else "Claude Chat"
            thread = await message.create_thread(
                name=with_mode(thread_name, default_mode()),
                auto_archive_duration=THREAD_AUTO_ARCHIVE_MINUTES,
            )
            await self._ensure_thread_members(thread)
            if self._auto_rename_threads and message.content:
                asyncio.create_task(self._background_rename_thread(thread, message.content))
            # A project's own channel: the chat works in that project's folder, so a
            # message there reaches the project even with Ultraplan off (switch-over).
            folder = (
                channel_project(channel.name)
                if isinstance(channel, discord.TextChannel) and in_projects_category(channel)
                else None
            )
            await self._run_claude(
                message,
                thread,
                prompt,
                session_id=None,
                images=images,
                chat_only=chat_only,
                working_dir_override=folder,
            )

    async def _handle_ultraplan_channel(
        self, message: discord.Message, channel: discord.TextChannel
    ) -> None:
        """One message typed in the Ultraplan channel, run in the channel in their order.

        Messages pass one at a time from arrival until their turn is queued in
        the channel's run slot (``on_queued``), so they reach it in their order.
        Whether a turn gets the old thread's talk is decided once it holds the
        slot (``prompt_at_start``); later messages queue behind it.
        """
        intake = self._ultraplan_intake_lock
        await intake.acquire()
        held = True

        def queued() -> None:
            nonlocal held
            if held:
                held = False
                intake.release()

        try:
            prompt, images = await self._build_prompt_and_images(message)
            # CCDB_MORNING_CARD: the day's first Ultraplan message gets the morning card
            # first; its turn gets the same facts so the reply doesn't repeat them.
            await morning_card.greet(message)
            prompt = morning_card.with_morning_card(prompt, morning_card.turn_hint(message.id))
            record = await self.repo.get(channel.id)
            working_dir = getattr(record, "working_dir", None)
            if not isinstance(working_dir, str) or not working_dir:
                working_dir = None
            if working_dir is None:
                working_dir = await self._old_ultraplan_folder(channel.id)
                if working_dir is not None:
                    await self.repo.ensure_working_dir(channel.id, working_dir)
            await self._run_claude(
                message,
                channel,
                prompt,
                session_id=(record.session_id or None) if record else None,
                images=images,
                working_dir_override=working_dir,
                chat_only=channel.id in self._chat_only_channel_ids,
                # Like a thread reply: a message queued behind the first turn
                # continues the session that turn made.
                resume_latest=True,
                on_queued=queued,
                prompt_at_start=functools.partial(self._ultraplan_handoff_at_start, channel.id),
            )
        finally:
            queued()

    async def _old_ultraplan_folder(self, channel_id: int) -> str | None:
        """The old Ultraplan thread's folder (its Deck tab), for the channel to keep."""
        old = old_ultraplan_thread_id()
        if old is None or old == channel_id:
            return None
        try:
            record = await self.repo.get(old)
        except Exception:
            logger.warning("Ultraplan handoff: old thread %s unreadable", old, exc_info=True)
            return None
        folder = getattr(record, "working_dir", None)
        return folder if isinstance(folder, str) and folder else None

    async def _ultraplan_handoff_at_start(self, channel_id: int, prompt: str) -> str:
        """Put the old thread's recent talk in front of a turn that starts with no session.

        Runs inside the channel's run slot, when the turn really starts, so turns
        never race each other for it and nothing is claimed or marked in advance:
        the channel's stored session is the only proof it was used. Until a turn
        stores one (a failed first turn, a restart, a cancel while history
        loads), every turn that starts gets the old talk again.
        """
        old = old_ultraplan_thread_id()
        if old is None or old == channel_id:
            return prompt
        record = await self.repo.get(channel_id)
        if record is not None and record.session_id:
            return prompt  # already handed over: the channel has its own session
        thread = self.bot.get_channel(old)
        if thread is None:
            with contextlib.suppress(Exception):
                thread = await self.bot.fetch_channel(old)
        if thread is None:
            return prompt
        transcript = await build_recent_transcript(
            thread,  # type: ignore[arg-type]
            days=DEFAULT_DAYS,
            limit=ULTRAPLAN_HANDOFF_MESSAGES,
            max_chars=ULTRAPLAN_HANDOFF_CHARS,
            newest_first=True,
        )
        if not transcript:
            return prompt
        return build_ultraplan_handoff(transcript=transcript, prompt=prompt)

    async def _background_rename_thread(
        self,
        thread: discord.Thread,
        user_message: str,
    ) -> None:
        """Rename *thread* to a Claude-generated title based on the first user message.

        Runs as a background asyncio task so it does not block the main session.
        Silently no-ops on any error so the thread name is never left in a bad state.
        Ultraplan keeps its name: it shows only as "Ultraplan" (voice_labels.py).
        """
        from ..ultraplan import is_ultraplan

        if is_ultraplan(thread.id):
            return
        title = await suggest_title(
            user_message,
            claude_command=self.runner.command,
            env=self.runner._build_env(),
        )
        if title:
            try:
                # The mode label ("[plan]") stays: it is what the person reads.
                # No spoken tag (5 Dec 2026): voice routes by the stored tag.
                await thread.edit(name=with_mode(title, mode_of(thread.name)))
                logger.debug("thread %d renamed to %r", thread.id, title)
            except Exception:
                logger.warning("Failed to rename thread %d to %r", thread.id, title, exc_info=True)

    async def spawn_session(
        self,
        channel: discord.TextChannel,
        prompt: str,
        thread_name: str | None = None,
        session_id: str | None = None,
        fork: bool = False,
        auto_start: bool = True,
        result_sink: Callable[[str | None, str | None], Awaitable[None]] | None = None,
        attachments: list[tuple[str, bytes]] | None = None,
        invite_user_id: int | None = None,
        working_dir: str | None = None,
        backend: str | None = None,
        model: str | None = None,
        read_only: bool = False,
        voice_addressable: bool = True,
        before_start: Callable[[discord.Thread], Awaitable[None]] | None = None,
        project_channel: bool = False,
    ) -> discord.Thread:
        """Create a new thread and optionally start a Claude Code session.

        This is the API-initiated equivalent of ``_handle_new_conversation``.
        It bypasses the ``on_message`` bot-author guard, enabling programmatic
        spawning of Claude sessions (e.g. from ``POST /api/spawn``).

        A seed message is posted inside the new thread so that ``StatusManager``
        has a concrete ``discord.Message`` to attach reaction-emoji status to.

        Args:
            channel: The parent text channel in which to create the thread.
            prompt: The instruction to send to Claude Code.
            thread_name: Optional thread title; defaults to the first 100 chars
                of *prompt*.
            session_id: Optional Claude session ID to resume via ``--resume``.
                        When supplied the new Claude process continues the
                        previous conversation rather than starting fresh.
            auto_start: Whether to immediately start a Claude Code session.
                        When ``False``, only the thread and seed message are
                        created — a Claude session will start when a user
                        replies in the thread.  Defaults to ``True``.
            result_sink: Optional callback invoked once with
                        ``(final_assistant_text, error)`` when the spawned
                        session reaches its terminal state. Lets an external
                        caller (e.g. /api/ingest) retrieve the final reply.
                        Only wired when ``auto_start`` is True (otherwise no
                        session runs and no result would ever be produced).
            attachments: Optional ``(filename, bytes)`` pairs to post into the
                        new thread as Discord file attachments, right after the
                        seed prompt. Lets a programmatic caller (e.g. a Forgejo
                        Issue watcher via ``/api/spawn``) surface the original
                        attachments so they're viewable in the thread.
            invite_user_id: Optional Discord user to add as a thread member, so
                        a thread nobody was watching still lands in their joined
                        list. Best-effort: a failure here is a visibility miss,
                        never a reason to fail a spawn that already succeeded.
            working_dir: Optional project directory to bind to the new thread.
                        The binding is stored before an automatic run starts so
                        replies and restarts cannot fall back to another project.
            backend: Optional harness to pin to the new thread before its first
                        run (e.g. ``"claude"`` for a cheap helper worker).
            model: Optional model for *backend*; ignored without *backend*.
            read_only: Restrict the worker to a read-only tool set in argv
                        (a handoff with ``edit: false``). Raises before the
                        thread is created when the backend cannot honour it.
            voice_addressable: False for workflow workers and reviewers that must
                        never occupy a spoken tag. The choice survives restarts.
            before_start: Optional callback given the new thread once it is set up
                        and before its first run starts (e.g. a "part 2" taking
                        over its predecessor's place before its first turn reads it).
                        It must not raise: the thread already exists, and an error
                        here propagates before the run starts.
            project_channel: Open the thread in *working_dir*'s own project channel
                        instead of *channel* when ``CCDB_PROJECT_CHANNELS`` is on
                        (see :mod:`claude_discord.project_channels`). A new chat
                        asks for this; helpers and workers do not.

        Returns:
            The newly created :class:`discord.Thread`.
        """
        if auto_start and not prompt:
            # Reject before creating anything: no orphan thread for a bad request.
            raise ValueError("an automatic session needs a prompt")
        if project_channel:
            channel = await self.project_channels.channel_for(channel, working_dir)
        if is_ultraplan_channel(getattr(channel, "id", None)):
            # CCDB_ULTRAPLAN_CHANNEL_ID: he talks straight in there; no thread inside it.
            raise ValueError("the Ultraplan channel never gets threads; use another channel")
        if read_only and auto_start:
            await self._require_read_only_capable_backend(None, backend)
        default_working_dir = getattr(self.runner, "working_dir", None)
        effective_working_dir = working_dir or (
            default_working_dir if isinstance(default_working_dir, str) else None
        )
        name = (thread_name or prompt)[:100]
        tagger = VoiceTagger(self.bot, self._settings_repo)
        async with tagger.lock:
            thread = await channel.create_thread(
                name=name,
                type=discord.ChannelType.public_thread,
                auto_archive_duration=THREAD_AUTO_ARCHIVE_MINUTES,
            )
            if not voice_addressable:
                await tagger.exclude_thread(thread.id)
        # Added before the seed message so the requester sees the thread from its
        # first line, not after Claude has already been talking to itself.
        if invite_user_id and not self._thread_auto_join_off:
            with contextlib.suppress(Exception):
                await thread.add_user(discord.Object(id=invite_user_id))
        # Configured operators join the thread too, so an unattended spawn is
        # visible to everyone who shares responsibility for it.
        await self._ensure_thread_members(thread)
        # Post the prompt so StatusManager has a Message to add reactions to.
        # Long prompts (e.g. an ingested Teams thread) exceed Discord's
        # per-message limit, so chunk the seed for display. The full prompt is
        # still passed to _run_claude below (the CLI has no such limit), so
        # chunking only affects what's shown in the thread, never what Claude
        # receives. The last chunk becomes the status-reaction anchor.
        seed_message = None
        if prompt:
            chunks = chunk_message(prompt) or [prompt]
            seed_message = await thread.send(chunks[0])
            for chunk in chunks[1:]:
                seed_message = await thread.send(chunk)
        # Surface any caller-provided attachments in the thread so they're
        # viewable alongside the prompt (e.g. files attached to a Forgejo Issue).
        if attachments:
            await send_file_blobs(thread, attachments)
        if effective_working_dir is not None:
            await self.repo.ensure_working_dir(thread.id, effective_working_dir)
        settings = self._backend_settings
        if backend and settings is not None:
            await settings.set_backend(backend, thread_id=thread.id)
            if model:
                await settings.set_model(backend, model, thread_id=thread.id)
        if before_start is not None:
            await before_start(thread)
        if auto_start:
            if seed_message is None:  # unreachable: a prompt was required above
                raise ValueError("an automatic session needs a prompt")
            # Run Claude in the background so /api/spawn returns immediately.
            # The caller gets the thread reference without waiting for Claude to finish.
            asyncio.create_task(
                self._run_claude(
                    seed_message,
                    thread,
                    prompt,
                    session_id=session_id,
                    fork=fork,
                    result_sink=result_sink,
                    working_dir_override=effective_working_dir,
                    read_only=read_only,
                )
            )
        return thread

    async def run_resumed_turn(
        self,
        seed_message: discord.Message,
        thread: discord.Thread | discord.TextChannel,
        prompt: str,
        *,
        then: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        """Run one turn that continues *thread*'s current session, and wait for it.

        ``then`` runs right after the turn while it still holds the thread's run
        slot, so a reply that arrived meanwhile waits behind it. A turn started
        from ``then`` (e.g. ``run_fresh_turn``) reuses the slot instead of
        queueing behind the waiting reply, which would wait on this task forever.
        """
        record = await self.repo.get(thread.id)
        session_id = record.session_id if record else None
        if record is not None and session_id:
            session_id = await self._session_id_for_current_backend(thread, record)
        await self._run_claude(
            seed_message,
            thread,
            prompt,
            session_id=session_id,
            working_dir_override=record.working_dir if record else None,
            then=then,
        )

    async def _pending_starter(self, thread_id: int) -> str | None:
        """The starter of a fresh start that has not begun its session yet.

        A brief database error is retried; a lasting one raises, because "no
        starter" would let the turn start a session without the saved notes and
        the next turn would then drop them for good.
        """
        store = self._settings_repo
        if store is None:
            return None
        key = PENDING_STARTER_KEY.format(thread_id=int(thread_id))
        for delay in (*PENDING_STARTER_RETRY_DELAYS, None):
            try:
                value = await store.get(key)
            except (sqlite3.Error, OSError):
                if delay is None:
                    raise
                logger.warning("could not read the pending starter of %s; retrying", thread_id)
                await asyncio.sleep(delay)
                continue
            except Exception:
                # Not a database error: a store without this key's API (e.g. a stub).
                logger.debug("no pending starter store for %s", thread_id, exc_info=True)
                return None
            return value if isinstance(value, str) and value else None
        return None  # pragma: no cover - the loop returns or raises

    async def _set_pending_starter(self, thread_id: int, prompt: str | None) -> None:
        """Save (raises on failure: no reset without it) or clear the pending starter."""
        store = self._settings_repo
        if store is None:
            return
        key = PENDING_STARTER_KEY.format(thread_id=int(thread_id))
        if prompt:
            await store.set(key, prompt)
            return
        try:
            await store.delete(key)
        except Exception:
            # Left behind, it is only used if this thread loses its session again.
            logger.warning("could not clear the pending starter of %s", thread_id, exc_info=True)

    async def run_fresh_turn(
        self,
        seed_message: discord.Message,
        thread: discord.Thread | discord.TextChannel,
        prompt: str,
    ) -> None:
        """Run one turn in a brand-new session in this same thread, and wait for it.

        The old session is forgotten inside the thread's run slot (see
        ``_run_claude``'s ``fresh_session``), so a reply arriving meanwhile either
        finishes in the old session first or queues and joins the fresh one; it can
        never restore the old session id over the reset.
        """
        record = await self.repo.get(thread.id)
        await self._run_claude(
            seed_message,
            thread,
            prompt,
            session_id=None,
            working_dir_override=record.working_dir if record else None,
            fresh_session=True,
        )

    async def deliver_relayed_message(
        self,
        thread: discord.Thread,
        text: str,
        *,
        interrupt: bool,
        posted_sink: Callable[[list[str]], Awaitable[None]] | None = None,
        display_text: str | None = None,
        resume_latest: bool = False,
        nonce: str | None = None,
        result_sink: Callable[[str | None, str | None], Awaitable[None]] | None = None,
    ) -> None:
        """Feed a message from another session into this thread's Claude session.

        The API-initiated equivalent of a human reply, and the sibling of
        ``spawn_session``: ``on_message`` drops anything a bot wrote, so a
        relayed message would never reach Claude through the normal path.

        The text is posted into the thread first, so the humans watching see the
        AI-to-AI exchange — a relay must never become a back channel.

        Args:
            thread: The receiving thread.
            text: Already-wrapped message (see ``relay.build_relay_prompt``).
            interrupt: When True, SIGINT the turn in flight so a "stop, I have
                this" reaches Claude within seconds. When False, wait for the
                current turn to finish — the right default, because a message
                that preempts a turn can cost the receiver uncommitted work.
            display_text: What the thread shows instead of ``text``, e.g. the
                sender's name and the words without the wrapper
                (``relay.relay_display_text``). It never pings anyone.
            resume_latest: Read the thread's session when this message's turn
                starts, as a human reply does, so a message queued behind a
                thread's very first turn continues that session (Ultraplan).
            nonce: Post the shown text as ONE message with this enforced nonce, so
                Discord itself never takes the same post twice (a retry after a
                lost answer gets the first message back). The shown text must fit
                one message.
            result_sink: Gets the turn's reply text (or error) when it ends, so the
                sender can pass the answer on (Ultraplan's one line back).
        """
        await self._reopen_for_message(thread)
        await self._ensure_thread_members(thread)
        shown = display_text or text
        # A labelled display line never pings; the legacy wrapped text keeps
        # the channel's default mention behaviour.
        mentions = discord.AllowedMentions.none() if display_text else None
        chunks = chunk_message(shown) or [shown]
        if nonce is not None and len(chunks) != 1:
            raise ValueError("a message with a nonce must fit one Discord message")
        try:
            if nonce is not None:
                seed_message = await thread.send(
                    shown, allowed_mentions=mentions or discord.AllowedMentions.none(), nonce=nonce
                )
            else:
                seed_message = await self._send_relay_chunk(thread, chunks[0], mentions)
            message_ids = [str(seed_message.id)]
            for chunk in chunks[1:]:
                seed_message = await self._send_relay_chunk(thread, chunk, mentions)
                message_ids.append(str(seed_message.id))
        except discord.NotFound:
            # Callers fire this as a background task: nothing awaits it, so an
            # uncaught NotFound would only be a nameless "Task exception was never
            # retrieved". With the flag on, say which chat is gone and stop.
            if not relay_gone_named():
                raise
            gone = gone_chat_text(getattr(thread, "name", None), thread.id)
            logger.warning("Relay into thread %s not delivered: %s", thread.id, gone)
            return
        if posted_sink is not None:
            await posted_sink(message_ids)

        record = await self.repo.get(thread.id)
        session_id = record.session_id if record else None
        if record is not None and session_id:
            session_id = await self._session_id_for_current_backend(thread, record)

        chat_only = (thread.parent_id or 0) in self._chat_only_channel_ids
        # _run_claude serializes per thread: with interrupt=False it queues
        # behind the current turn, with interrupt=True it preempts it. Either
        # way eviction + registration is atomic under the per-thread lock, so a
        # relayed message can never spawn a second parallel process here.
        await self._run_claude(
            seed_message,
            thread,
            text,
            session_id=session_id,
            working_dir_override=record.working_dir if record else None,
            chat_only=chat_only,
            interrupt_existing=interrupt,
            interrupt_notice="-# ⚡ Interrupted by another session's message...",
            resume_latest=resume_latest,
            result_sink=result_sink,
        )

    @staticmethod
    async def _send_relay_chunk(
        thread: discord.Thread, chunk: str, mentions: discord.AllowedMentions | None
    ) -> discord.Message:
        if mentions is None:
            return await thread.send(chunk)
        return await thread.send(chunk, allowed_mentions=mentions)

    async def cog_unload(self) -> None:
        if (intake := getattr(self, "ultraplan_intake", None)) is not None:
            await intake.stop()
        await self._mark_active_for_resume()

    async def _mark_active_for_resume(self) -> None:
        """Mark all mid-run Claude sessions for auto-resume on the next bot startup.

        Called by discord.py whenever the cog is removed — including during a
        clean shutdown triggered by ``systemctl restart/stop``, ``bot.close()``,
        or any other SIGTERM-based shutdown.  This ensures that sessions which
        were actively running when the bot was killed will be automatically
        resumed (with a "bot restarted" prompt) as soon as the bot comes back.

        Idle sessions (where Claude has already replied and is waiting for the
        next human message) are NOT in ``_active_runners`` and therefore are not
        marked — they resume naturally via message-triggered resume when the user
        sends their next message.

        No-op when ``_resume_repo`` is not configured.
        """
        if not self._active_runners or self._resume_repo is None:
            return

        logger.info(
            "Shutdown detected: marking %d active session(s) for restart-resume",
            len(self._active_runners),
        )
        for thread_id in list(self._active_runners):
            try:
                session_id: str | None = None
                record = await self.repo.get(thread_id)
                if record is not None:
                    session_id = record.session_id

                await self._resume_repo.mark(
                    thread_id,
                    session_id=session_id,
                    reason="bot_shutdown",
                    resume_prompt=build_restart_resume_prompt(),
                )
                logger.info(
                    "Marked thread %d for restart-resume (session=%s)", thread_id, session_id
                )
            except Exception:
                logger.warning(
                    "Failed to mark thread %d for restart-resume", thread_id, exc_info=True
                )

    async def _add_project_tags(self) -> None:
        try:
            renamed = await self.project_channels.add_tags()
        except Exception:
            logger.warning("Could not add words to project channels", exc_info=True)
            return
        for before, after in renamed:
            logger.info("Project channel %s is now %s", before, after)

    @commands.Cog.listener()
    async def on_ready(self) -> None:
        """Resume any Claude sessions that marked themselves for restart-resume.

        Called each time the bot connects to Discord (including reconnects).
        Only pending resumes within the TTL window (default 5 minutes) are
        processed; older entries are silently discarded by the repository.

        Safety guarantees:
        - Each row is **deleted before** spawning Claude so that even a
          crash during spawn cannot cause a double-resume.
        - The TTL prevents stale markers from triggering after a long
          downtime or accidental second restart.
        - A resume failure (e.g. channel not found) is logged and skipped
          gracefully — it never prevents the bot from becoming ready.
        """
        # One-time backfill of configured thread members into pre-existing
        # threads. Runs before the resume early-return so it is not skipped
        # when resume is disabled.
        if not self._thread_members_backfilled and self._thread_member_ids:
            self._thread_members_backfilled = True
            asyncio.create_task(self._backfill_thread_members())

        # Project channels carry their folder's word (``🎬-blue-harbor-vega``): renamed
        # once per start, in the background (Discord paces renames).
        if self._project_tags_task is None:
            self._project_tags_task = asyncio.create_task(self._add_project_tags())

        # Chats a crash cut off mid-reply join the restart resumes below. First,
        # before anything this start runs records a turn of its own.
        await self._queue_crash_resumes()

        # Bring the session store in line with Discord first, so nothing below
        # resumes into — or posts into — a thread closed while the bot was away.
        await self._sweep_discord_threads()

        # The owner could not tell whether a 20-second restart had run: say so in Ultraplan.
        await self._say_back_after_restart()

        # Ultraplan messages sent while the bot was off are handled once, in order.
        if (intake := getattr(self, "ultraplan_intake", None)) is not None:
            intake.start()  # catch up now, then every minute

        if self._capacity_repo is not None and not self._capacity_turns_loaded:
            self._capacity_turns_loaded = True
            loader = CapacityRestartLoader(self._capacity_repo, self.resume_capacity_turn)
            try:
                resumed = await loader.load_due()
            except Exception:
                logger.warning("Capacity recovery: restart load failed", exc_info=True)
            else:
                if resumed:
                    logger.info("Capacity recovery: resumed %d pending turn(s)", len(resumed))

        # Closes interrupted by the restart: finish them before anything resumes.
        if self.lifecycle is not None:
            try:
                await self.lifecycle.reconcile_pending_closes()
            except Exception:
                logger.exception("Could not reconcile pending closes on startup")
            await self._reconcile_hidden_helpers()

        if self._resume_repo is None:
            return

        pending = await self._resume_repo.get_pending()
        if not pending:
            return

        logger.info("Found %d pending session resume(s) on startup", len(pending))

        for entry in pending:
            # Delete FIRST — prevents double-resume even if spawn fails
            await self._resume_repo.delete(entry.id)

            thread_id = entry.thread_id
            if thread_id > MAX_DISCORD_ID:
                # A derived key, never a Discord thread (a hidden helper): nothing to
                # resume into; the sweep above closed it and told its parent.
                marked = await self.repo.get(thread_id)
                if getattr(marked, "origin", None) == HIDDEN_ORIGIN:
                    continue
            try:
                raw = await self._thread_for_restart(thread_id)
            except Exception:
                logger.warning(
                    "Pending resume: thread %d not found, skipping", thread_id, exc_info=True
                )
                continue
            if raw is None:
                continue

            if not isinstance(raw, discord.Thread):
                logger.warning("Pending resume: channel %d is not a Thread, skipping", thread_id)
                continue

            thread = raw
            if not await may_post_unsolicited(thread, self.repo):
                logger.info("Pending resume: thread %d is closed or locked, skipping", thread_id)
                continue
            parent = thread.parent
            if not isinstance(parent, discord.TextChannel):
                logger.warning(
                    "Pending resume: thread %d has no TextChannel parent, skipping", thread_id
                )
                continue

            resume_prompt = entry.resume_prompt or build_restart_resume_prompt()
            record = await self.repo.get(thread_id)
            working_dir = getattr(record, "working_dir", None)
            if not isinstance(working_dir, str):
                working_dir = None

            logger.info(
                "Resuming session in thread %d (session_id=%s, reason=%s)",
                thread_id,
                entry.session_id,
                entry.reason,
            )
            try:
                # Post directly into the existing thread — no new thread needed
                seed_message = await thread.send(f"🔄 **Bot restarted.**\n{resume_prompt}")
                asyncio.create_task(
                    self._run_claude(
                        seed_message,
                        thread,
                        resume_prompt,
                        session_id=entry.session_id,
                        working_dir_override=working_dir,
                    )
                )
            except Exception:
                logger.error("Failed to resume session in thread %d", thread_id, exc_info=True)

    async def _queue_crash_resumes(self) -> None:
        """Mark turns a killed process never finished for resume (first ``on_ready`` only).

        Each leftover ``inflight_turns`` row becomes a ``pending_resumes`` row, so the
        startup loop resumes it exactly like a turn saved at a planned restart. A
        thread a planned restart already marked keeps its own resume.
        """
        if self._inflight is None or self._resume_repo is None or self._crash_turns_checked:
            return
        self._crash_turns_checked = True
        try:
            cut_off = await self._inflight.take_leftovers(running=set(self._active_runners))
            if not cut_off:
                return
            marked = {entry.thread_id for entry in await self._resume_repo.get_pending()}
            for thread_id in cut_off:
                if thread_id in marked:
                    continue
                record = await self.repo.get(thread_id)
                await self._resume_repo.mark(
                    thread_id,
                    session_id=getattr(record, "session_id", None),
                    reason="crash",
                    resume_prompt=build_restart_resume_prompt(),
                )
                logger.info("Thread %d was cut off by a crash; resuming it", thread_id)
        except Exception:
            logger.exception("Could not queue chats a crash cut off for resume")

    async def _reconcile_hidden_helpers(self) -> None:
        """Close hidden helpers a restart cut off and tell their chats (never fails startup)."""
        from .. import hidden_helpers

        assert self.lifecycle is not None
        try:
            await hidden_helpers.reconcile_hidden_helpers(
                repo=self.repo,
                store=self._settings_repo,
                lifecycle=self.lifecycle,
                notify=lambda parent_id, text: hidden_helpers.post_plain(self.bot, parent_id, text),
                running=set(self._active_runners),
            )
        except Exception:
            logger.exception("Could not close hidden helpers cut off by a restart")

    async def _sweep_discord_threads(self) -> None:
        """Run the thread-follow sweep when that cog is loaded; never fail startup."""
        try:
            get_cog = getattr(self.bot, "get_cog", None)
            follow = get_cog("ThreadFollowCog") if callable(get_cog) else None
            sweep = getattr(follow, "sweep", None) if follow is not None else None
            if not callable(sweep):
                return
            result = sweep()
            if inspect.isawaitable(result):
                await asyncio.wait_for(result, timeout=_SWEEP_TIMEOUT_SECONDS)
        except Exception:
            logger.exception("Discord thread sweep failed on startup")

    async def resume_capacity_turn(self, turn: CapacityPendingTurn) -> None:
        """Continue a turn that was waiting for model capacity when the bot stopped.

        The loader already claimed the record; the claim token travels with the
        run so the coordinator continues the same logical turn instead of
        opening a new one. The run goes through ``_run_claude``, so it takes
        relay admission like any other message.
        """
        raw = await self._thread_for_restart(turn.thread_id)
        if raw is None:
            return  # put away while the bot was down: dropped, not retried
        if not isinstance(raw, discord.Thread):
            raise RuntimeError(f"capacity recovery: channel {turn.thread_id} is not a thread")
        if not await may_post_unsolicited(raw, self.repo):
            logger.info("Capacity recovery: thread %s is closed or locked", turn.thread_id)
            return
        record = await self.repo.get(turn.thread_id)
        working_dir = getattr(record, "working_dir", None)
        seed = await raw.send(
            "-# ⏳ Resuming a request that was waiting for model capacity when the bot restarted."
        )
        asyncio.create_task(
            self._run_claude(
                seed,
                raw,
                turn.prompt_ref,
                session_id=turn.session_id,
                working_dir_override=working_dir if isinstance(working_dir, str) else None,
                recovery=(turn.turn_key, turn.claim_token or ""),
            )
        )

    async def _handle_thread_reply(self, message: discord.Message) -> None:
        """Continue a Claude Code session in an existing thread.

        If work is already running, queue this reply behind it. Only an explicit
        Stop interrupts the current turn; the next reply starts after cleanup.
        """
        thread = message.channel
        assert isinstance(thread, discord.Thread)

        await self._reopen_for_message(thread)
        record = await self.repo.get(thread.id)
        session_id = record.session_id if record else None
        if record is not None and session_id:
            session_id = await self._session_id_for_current_backend(thread, record)
        prompt, images = await self._build_prompt_and_images(message)

        # Threads ccdb did not create are conversations it has only partly seen:
        # a mention wakes it into the middle of a discussion whose earlier turns
        # (and any human chatter since its last run) never reached the session.
        # Prepend a bounded transcript so the answer is about what was actually
        # being discussed.  Threads the bot owns are skipped — it saw every turn
        # there, so re-sending them would only burn tokens.
        bot_owned = self.bot.user is not None and thread.owner_id == self.bot.user.id
        if not bot_owned and self._thread_context_days > 0:
            transcript = await build_recent_transcript(
                thread,
                days=self._thread_context_days,
                exclude_message_id=message.id,
            )
            if transcript:
                prompt = f"{transcript}\n\n---\n\n{prompt}"
        elif record is None:
            # First human reply in a thread created via /api/spawn with
            # auto_start=false.  The seed message (posted by the bot) carries
            # context (e.g. the goodmorning summary) that Claude needs to see.
            seed_context = await self._fetch_seed_context(thread)
            if seed_context:
                prompt = f"{seed_context}\n\n---\n\n{prompt}"

        # Nothing to send — ignore silently (e.g. unsupported attachment only).
        if not prompt and not images:
            return

        # User replied — remove this thread from the inbox immediately so the
        # dashboard no longer surfaces it as needing attention.
        # Use isinstance checks so plain MagicMock bots in tests are ignored safely.
        from ..database.inbox_repo import ThreadInboxRepository
        from ..discord_ui.thread_dashboard import ThreadStatusDashboard

        _inbox_repo = getattr(self.bot, "inbox_repo", None)
        if isinstance(_inbox_repo, ThreadInboxRepository):
            _removed = await _inbox_repo.remove(thread.id)
            if _removed:
                _dashboard = getattr(self.bot, "thread_dashboard", None)
                if isinstance(_dashboard, ThreadStatusDashboard):
                    await _dashboard.refresh_inbox(_inbox_repo)

        # Determine chat_only from the parent channel of this thread.
        chat_only = (thread.parent_id or 0) in self._chat_only_channel_ids
        # Human replies queue in the shared run slot. Reload the native session
        # only when this reply starts: the preceding turn may create or replace it.
        await self._run_claude(
            message,
            thread,
            prompt,
            session_id=session_id,
            images=images,
            working_dir_override=record.working_dir if record else None,
            chat_only=chat_only,
            resume_latest=True,
        )

    async def _session_id_for_current_backend(
        self, thread: discord.Thread | discord.TextChannel, record: SessionRecord
    ) -> str | None:
        """Return the stored session ID, or ``None`` when the backend changed.

        *thread* is whatever the session is keyed on — a thread, or the channel
        itself for the in-place mention flow.

        A global ``/backend`` switch does not touch per-thread session records
        (only a thread-scoped switch does), so a thread can end up holding a
        Codex rollout ID while the active backend is Claude.  Resuming it makes
        the CLI exit instantly with "No conversation found with session ID" and
        the thread looks dead.  Detect the mismatch and start fresh instead.
        """
        if self._backend_settings is None:
            return record.session_id

        current = await self._backend_settings.current_backend(thread.id)
        if session_is_resumable(record.backend, current):
            return record.session_id

        logger.info(
            "Thread %d session %s was created by %s but the active backend is %s "
            "— starting a fresh session instead of resuming",
            thread.id,
            record.session_id,
            record.backend,
            current,
        )
        with contextlib.suppress(discord.HTTPException):
            await thread.send(
                f"-# 🔀 Backend changed (`{record.backend}` → `{current}`). "
                f"`{current}` cannot resume a `{record.backend}` session, "
                "so its file-backed conversation history will be carried into a fresh session."
            )
        return None

    async def _prepare_cross_backend_handoff(
        self,
        thread: discord.Thread | discord.TextChannel,
        prompt: str,
        session_id: str | None,
    ) -> tuple[str | None, str]:
        """Replace an incompatible native resume with a text transcript handoff."""
        if self._backend_settings is None:
            return session_id, prompt

        record = await self.repo.get(thread.id)
        if record is None or not record.backend or not record.session_id:
            return session_id, prompt
        current = await self._backend_settings.current_backend(thread.id)
        if session_is_resumable(record.backend, current):
            return session_id, prompt

        transcript = await asyncio.to_thread(
            self._conversation_history.read,
            record.backend,
            record.session_id,
        )
        if not transcript:
            logger.warning(
                "No file-backed transcript found for cross-backend handoff: "
                "thread=%d backend=%s session=%s",
                thread.id,
                record.backend,
                record.session_id,
            )
            return None, prompt

        logger.info(
            "Injecting cross-backend transcript: thread=%d %s->%s chars=%d",
            thread.id,
            record.backend,
            current,
            len(transcript),
        )
        return None, build_handoff_prompt(
            source_backend=record.backend,
            target_backend=current,
            transcript=transcript,
            current_prompt=prompt,
        )

    async def _build_prompt_and_images(
        self, message: discord.Message
    ) -> tuple[str, list[ImageData]]:
        """Delegate to the standalone prompt_builder module.

        When the message has attachments, creates a temporary directory so all
        files (including PDF, Excel, etc.) are saved to disk and their paths
        are listed in a header prepended to the prompt.
        """
        save_dir: str | None = None
        if message.attachments:
            save_dir = os.path.join(tempfile.gettempdir(), "ccdb-uploads", str(message.id))
            os.makedirs(save_dir, exist_ok=True)
        prompt, images = await build_prompt_and_images(message, save_dir=save_dir)
        await self._remember_ultraplan_words(message, prompt)
        return prompt, images

    async def _remember_ultraplan_words(self, message: discord.Message, prompt: str) -> None:
        """In the Ultraplan thread, keep what the person wrote for the word-for-word check.

        Only a person's own message counts, before any history is put in front
        of it: the bot's replies and other sessions' relays are never "their words".
        """
        from ..ultraplan import is_ultraplan, remember_source
        from ..ultraplan_intake import door_words

        channel_id = getattr(message.channel, "id", None)
        if self._settings_repo is None:
            return
        # A labelled door message ("From voice: ...") carries their words: keep those.
        words = door_words(message, getattr(self.bot.user, "id", None))
        if words is not None:
            prompt = words
        elif getattr(message.author, "bot", True) is not False:
            return
        else:
            # Their own words: the text, a voice message's transcript or a long message.txt
            # (both put in the text before this), never the "[Attached files ...]" note the
            # prompt carries for a file (the route's word check only saw that, 6 Dec).
            prompt = (message.content or "").strip()
        if not is_ultraplan(channel_id) or not prompt:
            return
        try:
            await remember_source(self._settings_repo, int(channel_id), prompt)  # type: ignore[arg-type]
        except Exception:
            logger.warning("Ultraplan message not remembered", exc_info=True)

    @staticmethod
    async def _fetch_seed_context(thread: discord.Thread) -> str | None:
        """Return the seed text of a thread, if it was posted by the bot.

        Used to recover context from ``/api/spawn`` threads with ``auto_start=false``,
        where the bot posted a seed message but did not start Claude.  Returns
        ``None`` if the seed cannot be retrieved or was not from a bot.

        Reads the *leading run* of bot messages, not just the first one: a prompt
        longer than Discord's per-message limit is chunked by ``spawn_session``, so
        taking only message #1 hands Claude a seed cut off mid-sentence — silently,
        and worse the longer the seed is. The run stops at the first human message,
        which is the reply that triggered this lookup.
        """
        try:
            chunks: list[str] = []
            async for message in thread.history(
                limit=SEED_CONTEXT_MESSAGE_LIMIT, oldest_first=True
            ):
                # Only include bot-authored seed messages (from /api/spawn).
                if not message.author.bot:
                    break
                if message.content:
                    chunks.append(message.content)
            return "\n".join(chunks) or None
        except Exception:
            logger.debug("Failed to fetch seed message for thread %d", thread.id, exc_info=True)
            return None

    async def _evict_active_run(
        self,
        thread: discord.Thread | discord.TextChannel,
        *,
        interrupt: bool,
        notice: str,
    ) -> None:
        """Clear the thread's active run so the caller can register a new one.

        Must be called while holding ``self._thread_locks[thread.id]``. When
        ``interrupt`` is True the in-flight runner is asked to stop (the notice
        distinguishes a pending stop); otherwise we simply wait for it to finish — queue
        semantics. Either way we await the run's task so its cleanup (its own
        ``finally``) completes before the caller registers a replacement, which
        is what keeps at most one runner per thread.

        No deadlock: a task is only in ``_active_tasks`` after it finished its
        own phase 1 and released the lock, so it never blocks on the lock we
        hold here.
        """
        existing_runner = self._active_runners.get(thread.id)
        if existing_runner is None:
            return
        existing_task = self._active_tasks.get(thread.id)
        if interrupt:
            with contextlib.suppress(Exception):
                await existing_runner.interrupt()
            if getattr(existing_runner, "is_stopping", False) is True:
                notice = (
                    "-# ⏳ Stop requested — the worker is still running. "
                    "Your next message will wait until it finishes."
                )
            with contextlib.suppress(discord.HTTPException):
                await thread.send(notice)
        if (
            existing_task is not None
            and existing_task is not asyncio.current_task()
            and not existing_task.done()
        ):
            try:
                # Cancelling a waiting reply must not cancel the current turn.
                await asyncio.shield(existing_task)
            except asyncio.CancelledError:
                current = asyncio.current_task()
                if current is not None and current.cancelling():
                    raise
                # Stop can cancel a turn still waiting for capacity. Its cleanup
                # has finished, so advance the queue rather than cancelling it.
            except Exception:
                logger.exception("Previous turn failed in thread %d", thread.id)

    @contextlib.asynccontextmanager
    async def hold_run_slot(
        self, thread: discord.Thread | discord.TextChannel, runner: SessionBackend
    ) -> AsyncIterator[Callable[[], bool]]:
        """Take the thread's single run slot for a turn no message started (a scheduled job).

        The admission a reply gets in :meth:`_run_claude`: under the thread's lock,
        wait for the turn in flight, register this runner and task, release the lock;
        on the way out clear only our own entries and finish a close asked for
        meanwhile. A reply sent while the job runs waits for it. Yields a check: is
        a reply already waiting behind this turn (it holds the lock while it waits)?
        """
        current_task = asyncio.current_task()
        lock = self._thread_locks.setdefault(thread.id, asyncio.Lock())
        async with lock:
            await self._evict_active_run(thread, interrupt=False, notice="")
            self._active_runners[thread.id] = runner
            if current_task is not None:
                self._active_tasks[thread.id] = current_task
            if self._inflight is not None:
                await self._inflight.begin(thread.id)
        try:
            yield lock.locked
        finally:
            if self._active_runners.get(thread.id) is runner:
                self._active_runners.pop(thread.id, None)
                if self._inflight is not None:
                    await self._inflight.end(thread.id)
            if self._active_tasks.get(thread.id) is current_task:
                self._active_tasks.pop(thread.id, None)
            await self._complete_pending_close(thread.id)

    async def _run_claude(
        self,
        user_message: discord.Message,
        thread: discord.Thread | discord.TextChannel,
        prompt: str,
        session_id: str | None,
        images: list[ImageData] | None = None,
        fork: bool = False,
        working_dir_override: str | None = None,
        chat_only: bool = False,
        result_sink: Callable[[str | None, str | None], Awaitable[None]] | None = None,
        interrupt_existing: bool = False,
        interrupt_notice: str = "-# ⚡ Interrupted. Starting with new instruction...",
        resume_latest: bool = False,
        lounge: bool = True,
        slot: tuple[str, str, int] = ("chat", "", 0),
        recovery: tuple[str, str] | None = None,
        read_only: bool = False,
        fresh_session: bool = False,
        then: Callable[[], Awaitable[None]] | None = None,
        on_queued: Callable[[], None] | None = None,
        prompt_at_start: Callable[[str], Awaitable[str]] | None = None,
    ) -> None:
        """Execute Claude Code CLI and stream results to the thread.

        This is the single serialization point for a thread: at most one Claude
        run may be active per thread at any time. Under the thread's per-thread
        lock it evicts whatever run is already in flight — interrupting it when
        ``interrupt_existing`` is set, otherwise waiting for it to finish (queue
        semantics) — then builds and *registers* the new runner, and only then
        releases the lock and starts the subprocess.

        Registering the runner under the *same* lock that checks for an existing
        one is what closes the race: without it, two near-simultaneous messages
        both pass the "nothing is running" check during the awaits below (model
        lookup, runner build) and both spawn parallel CLI processes in the same
        thread. The subprocess itself runs *outside* the lock so a later message
        can still interrupt this run.
        """
        dashboard = self._get_dashboard()
        description = prompt[:100].replace("\n", " ")

        current_task = asyncio.current_task()
        lock = self._thread_locks.setdefault(thread.id, asyncio.Lock())
        # Called from a running turn's ``then``: this task already holds the slot,
        # and a reply waiting under the lock is waiting for this very task, so
        # taking the lock again would deadlock. Nothing else can hold the slot.
        owns_slot = current_task is not None and self._active_tasks.get(thread.id) is current_task

        model_override = await self._get_current_model()
        effective_model = model_override or self.runner.model

        async def _notify_stall() -> None:
            # A post would un-archive a thread Discord put away mid-run.
            if thread_is_archived(thread):
                return
            threshold = status._stall_hard
            await thread.send(
                f"-# ⚠️ No activity for {threshold}s — could be extended thinking "
                "or context compression. Will resume automatically."
            )

        status = StatusManager(
            user_message,
            on_hard_stall=_notify_stall,
            model=effective_model,
        )
        # A waiting reply gets an hourglass immediately, not only after the
        # previous turn finishes. Queueing does not start the stall timer.
        await status.set_queued()

        # --- Phase 1: atomically take the thread's single run slot -----------
        # Everything from evicting the previous run through registering this one
        # happens under the lock, so no concurrent _run_claude can observe an
        # empty slot and spawn a parallel process.
        if on_queued is not None:
            # No await between this and taking the lock's queue place, so a
            # caller's next message (Ultraplan channel) can only queue behind it.
            on_queued()
        async with contextlib.nullcontext() if owns_slot else lock:
            await self._evict_active_run(
                thread, interrupt=interrupt_existing, notice=interrupt_notice
            )

            if fresh_session:
                # Forget the old session while holding the slot: the turn before
                # has finished (it was evicted above) and the next waits behind us.
                latest = await self.repo.get(thread.id)
                working_dir_override = (
                    latest.working_dir if latest is not None else working_dir_override
                )
                # Saved before the reset: if the bot stops before the fresh session
                # starts, the next turn here still begins from the notes.
                await self._set_pending_starter(thread.id, prompt)
                await self.repo.save(thread.id, "", working_dir=working_dir_override)
                window = (getattr(latest, "context_window", None) or 0) if latest else 0
                await self.repo.update_context_stats(
                    thread.id, context_window=window, context_used=0
                )
                session_id = None
            elif resume_latest and not fork:
                latest = await self.repo.get(thread.id)
                if latest is not None:
                    session_id = await self._session_id_for_current_backend(thread, latest)
                    working_dir_override = latest.working_dir
            pending_starter: str | None = None
            if not session_id and not fresh_session:
                try:
                    pending_starter = await self._pending_starter(thread.id)
                except Exception:
                    logger.warning(
                        "pending starter unreadable for thread %s", thread.id, exc_info=True
                    )
                    with contextlib.suppress(discord.HTTPException):
                        await thread.send(
                            "-# ⚠️ Couldn't read the saved notes for the fresh start just "
                            "now, so this message wasn't run. Send it again in a moment."
                        )
                    return
            if pending_starter:
                # An earlier fresh start was cut off: lead with its starter.
                prompt = f"{pending_starter}\n\nThen answer this message:\n{prompt}"
            if prompt_at_start is not None and not (pending_starter or fresh_session):
                # Decided when the turn really starts (it holds the run slot), so
                # it sees what every earlier turn stored, e.g. a failed first turn.
                # A fresh start after a memory reset leads with its saved notes,
                # not the old thread's talk.
                prompt = await prompt_at_start(prompt)
            session_id, prompt = await self._prepare_cross_backend_handoff(
                thread, prompt, session_id
            )

            # Mark thread as PROCESSING when Claude starts
            if dashboard is not None:
                await dashboard.set_state(
                    thread.id,
                    ThreadState.PROCESSING,
                    description,
                    thread=thread,
                )

            tools_override = await self._get_allowed_tools()
            effort_override = await self._get_current_effort()

            runner = await self._build_runner_for_thread(
                thread_id=thread.id,
                model_override=model_override,
                tools_override=tools_override,
                fork_session=fork,
                working_dir_override=working_dir_override,
                effort_override=effort_override,
            )
            if read_only:
                # A read-only handoff: the tool set is cut in argv, not asked
                # for in the prompt. Raises rather than run unrestricted.
                restrict_to_read_only(runner)
            # Register as the sole active run BEFORE releasing the lock. Track
            # the task too so a later eviction can await our cleanup.
            self._active_runners[thread.id] = runner
            if current_task is not None:
                self._active_tasks[thread.id] = current_task
            if self._inflight is not None:
                await self._inflight.begin(thread.id)

            # In chat_only mode, skip the "Session running" message and stop button.
            stop_view: StopView | None = None
            if not chat_only:
                stop_view = StopView(runner)
                stop_msg = await thread.send("-# Preparing session…", view=stop_view)
                stop_view.set_message(stop_msg)

        # --- Phase 2: run the subprocess OUTSIDE the lock --------------------
        # The lock is released so a later message can interrupt this run. The
        # runner is already registered, so that message will find and evict it.
        def update_active_runner(live_runner: SessionBackend) -> None:
            nonlocal runner
            runner = live_runner
            self._active_runners[thread.id] = live_runner

        surface: Any = None
        # The run returns the session id; the reply text arrives through the sink,
        # which still hands it on to the caller's own sink.
        replies: list[str | None] = []

        async def keep_reply(text: str | None, error: str | None) -> None:
            replies.append(text)
            if result_sink is not None:
                await result_sink(text, error)

        try:
            config = RunConfig(
                thread=thread,
                runner=runner,
                on_runner_changed=update_active_runner,
                repo=self.repo,
                prompt=prompt,
                session_id=session_id,
                status=status,
                registry=self._registry,
                ask_repo=self._ask_repo,
                usage_repo=self._usage_repo,
                lounge_repo=self._lounge_repo if lounge else None,
                slim_context=not lounge,  # a headless worker turn: a slim briefing
                file_activity=getattr(self.bot, "file_activity", None),
                stop_view=stop_view,
                worktree_manager=getattr(self.bot, "worktree_manager", None),
                images=images,
                attach_on_request=wants_file_attachment(prompt),
                inbox_repo=getattr(self.bot, "inbox_repo", None),
                inbox_dashboard=dashboard,
                claude_command=runner.command,
                chat_only=chat_only,
                notify_user_id=self._notify_target(user_message),
                result_sink=keep_reply,
                backend_settings=self._backend_settings,
                codex_command=(
                    self._factory.codex_command if self._factory is not None else "codex"
                ),
                slot_kind=slot[0],
                slot_build_id=slot[1],
                slot_unblocks=slot[2],
                recovery_turn_key=recovery[0] if recovery else None,
                recovery_claim_token=recovery[1] if recovery else None,
            )
            surface = config.surface
            self._active_surfaces[thread.id] = surface
            if thread.id in self._muted_runs:
                await self._mute_surface(surface)
            await run_claude_with_config(config)
            if pending_starter or fresh_session:
                latest_after = await self.repo.get(thread.id)
                if latest_after is not None and latest_after.session_id:
                    await self._set_pending_starter(thread.id, None)  # it started
            if then is not None:
                await then()
        finally:
            if stop_view is not None:
                await stop_view.disable()
            # Identity-guarded cleanup: only clear our own entries. A successor
            # that evicted us may already have registered its runner/task, and
            # we must not delete it. _thread_locks is intentionally NOT popped:
            # the lock must stay stable for the thread's lifetime, or a later
            # message could create a fresh Lock and run concurrently with one
            # still holding the old object.
            if self._active_runners.get(thread.id) is runner:
                self._active_runners.pop(thread.id, None)
                if self._inflight is not None:
                    await self._inflight.end(thread.id)
            if self._active_tasks.get(thread.id) is current_task:
                self._active_tasks.pop(thread.id, None)
            if surface is not None and self._active_surfaces.get(thread.id) is surface:
                self._active_surfaces.pop(thread.id, None)
            muted = thread.id in self._muted_runs
            self._muted_runs.discard(thread.id)

            # The pending close, the reply-needed notice (addressed to this
            # message's author, independently of shared thread membership) and
            # the context nudge — in the one order that does not un-archive a
            # thread this turn just closed.
            await self._finish_turn(
                thread,
                dashboard=dashboard,
                description=description,
                notify_user_id=self._finish_ping_target(user_message, thread),
                muted=muted,
                reply=replies[-1] if replies else None,
            )
