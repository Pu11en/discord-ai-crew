"""REST API server for Discord bot push notifications.

Optional extension — requires aiohttp. Install with:
    pip install claude-code-discord-bridge[api]

Provides endpoints for sending immediate and scheduled notifications
to Discord channels via the bot.

Security:
- Binds to 127.0.0.1 by default (localhost only)
- Optional Bearer token authentication via api_secret
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import contextlib
import dataclasses
import hmac
import ipaddress
import json
import logging
import os
import re
import time
import uuid
import zipfile
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

import aiosqlite
from aiohttp import ClientError, ClientSession, ClientTimeout, web

from claude_code_core.session_repo import LifecycleState
from claude_code_core.thread_search import run_thread_search
from claude_code_core.transcript_search import default_transcripts_root

from .. import decisions as decision_rules
from .. import ultraplan_resume, ultraplan_rules, ultraplan_sorters, ultraplan_workers
from ..agent_router import AgentRoute, parse_agent_routes
from ..backend_settings import ALL_BACKENDS
from ..catalog_service import entry_to_dict, project_to_dict, resolution_to_dict
from ..database.decision_repo import DecisionRepository
from ..database.spoken_receipts import SpokenReceiptRepository, payload_hash
from ..deck_cards import DeckError
from ..deck_cards import writer_from_env as deck_writer_from_env
from ..discord_ui.file_sender import send_file_blobs
from ..handoff_status import load_handoff_status, render_handoff_status
from ..lounge import API_AUTH_HEADER, length_hint
from ..project_catalog import DEFAULT_QUERY_LIMIT, MAX_QUERY_LIMIT, RootStatus, normalize_token
from ..project_lookup_worker import (
    build_project_lookup_prompt,
    project_lookup_harness,
    project_lookup_thread_name,
    resolve_project_lookup_root,
)
from ..relay import (
    MODE_INTERRUPT,
    MODE_QUEUE,
    ULTRAPLAN_MAX_MESSAGES_PER_WINDOW,
    VALID_MODES,
    RelayGuard,
    build_relay_prompt,
    build_wake_prompt,
    relay_display_text,
)
from ..runtime_identity import BOOT_IDENTITY, UNKNOWN, RuntimeIdentity, disk_revision
from ..session_family import (
    ACTOR_RE,
    FAMILY_WORKFLOW_ID,
    HELPER_ROLE,
    MAX_BRIEF_CHARS,
    MAX_OPEN_HELPERS,
    MAX_RESULT_CHARS,
    MAX_WRAP_UP_CHARS,
    WAKE_KEY,
    FamilyMember,
    add_child,
    child_title,
    cites_proof,
    clean_text,
    combined_summary,
    drop_close_note,
    helper_ref,
    helper_result_prompt,
    is_helper,
    list_children,
    load_meta,
    parent_of,
    save_and_close_prompt,
    save_close_note,
    save_result,
)
from ..session_lifecycle import (
    CloseAuthorization,
    CloseState,
    SessionLifecycleService,
    close_outcome_text,
)
from ..session_view import STATE_HISTORY, STATE_RUNNING, build_session_views
from ..spoken import MAX_SPOKEN_TEXT_CHARS, VALID_SOURCES, VOICE, build_spoken_prompt
from ..thread_mode import default_mode, with_mode
from ..thread_policy import THREAD_AUTO_ARCHIVE_MINUTES, may_post_unsolicited, thread_is_archived
from ..ultraplan import (
    CARDS_TOPIC,
    build_card,
    build_piece_message,
    cards_enabled,
    find_main,
    is_ultraplan_channel,
    load_sources,
    missing_excerpts,
    old_thread_id,
    parse_pieces,
)
from ..ultraplan import thread_id as ultraplan_thread_id
from ..voice_labels import SPOKEN_LABELS, ULTRAPLAN_TITLE, thread_id_from_key
from ..voice_tags import VoiceTagger, fixed_label
from . import ingest_manifest, teams_sync
from .deck_answers_api import DeckAnswersRoutes
from .teams_store import TeamsVaultStore
from .teams_sync import ThreadRef
from .ultrabuild_api import UltrabuildRoutes
from .ultraplan_intake_api import UltraplanIntakeRoutes
from .ultraplan_rules_api import install as install_fixed_rules
from .ultraplan_sorters_api import UltraplanSorters
from .ultraplan_status_api import UltraplanStatusRoutes
from .ultraplan_workers_api import UltraplanWorkerRoutes

if TYPE_CHECKING:
    import discord
    from discord.ext.commands import Bot

    from ..backend_settings import BackendSettings
    from ..catalog_service import ProjectCatalogService
    from ..database.claims_repo import ClaimRepository
    from ..database.handoff_repo import HandoffRepository
    from ..database.ingest_repo import IngestResultRepository
    from ..database.lounge_repo import LoungeRepository
    from ..database.notification_repo import NotificationRepository
    from ..database.repository import SessionRepository
    from ..database.resume_repo import PendingResumeRepository
    from ..database.settings_repo import SettingsRepository
    from ..database.summary_repo import ThreadSummaryRepository
    from ..database.task_repo import TaskRepository

# /api/ingest — authenticated spawn for untrusted external clients (browser
# extensions, mobile shortcuts, webhooks) that may carry file attachments.
_MAX_INGEST_ATTACHMENTS = 20
_MAX_INGEST_TOTAL_BYTES = 50 * 1024 * 1024
# Clients may bundle many files into a single ``.zip`` attachment (so a whole
# Teams thread's attachments arrive as one upload rather than hitting the
# per-request count cap). Such archives are expanded server-side so the spawned
# Claude session reads files by path instead of inflating the prompt. Guards
# below bound the cost of a malicious or accidental zip bomb.
_MAX_INGEST_UNZIP_TOTAL_BYTES = 200 * 1024 * 1024
_MAX_INGEST_UNZIP_MEMBERS = 5000
# /api/spawn — trusted localhost callers may forward attachments to post into
# the spawned thread (e.g. files attached to a Forgejo Issue). Capped to keep a
# single request from buffering an unbounded amount of base64 in memory.
_MAX_SPAWN_ATTACHMENTS = 10
_MAX_SPAWN_TOTAL_BYTES = 25 * 1024 * 1024
_MAX_DISCORD_THREAD_NAME_LENGTH = 100

# /api/sessions and /api/threads/{id}/messages — cross-session observability.
# Bounded so one session peeking at another can never pull an unbounded amount
# of history into its own context window.
_DEFAULT_SESSION_LIMIT = 20
_MAX_SESSION_LIMIT = 100
# /api/herald/sessions — the read-only snapshot. Open rows are enumerated in
# full: an open session is a thread visible in Discord, and Discord allows far
# fewer live threads per guild than this, so the scan limit is a safety net,
# not a page size.
_OPEN_SESSION_SCAN_LIMIT = 10_000
# How many threads missing from the bot's cache one snapshot may fetch from
# Discord. A verdict is remembered, so a steady poll costs nothing; the cap
# bounds the first read after a restart and any read Discord answers slowly.
_MAX_SNAPSHOT_THREAD_FETCHES = 25
# Other bots' and hand-made threads listed in the Herald snapshot, newest first.
_MAX_OTHER_THREADS = 25
# How long a fetched verdict (title, archived, gone) is trusted. The bot's own
# cache is consulted first and holds every live thread, so a thread that comes
# back is seen at once; this only bounds how long a stale verdict can live.
_SNAPSHOT_FACT_TTL_SECONDS = 600.0
_DEFAULT_THREAD_MESSAGE_LIMIT = 30
_MAX_THREAD_MESSAGE_LIMIT = 100
#: Longest line the note endpoint adds, and Discord's own message limit.
_MAX_NOTE_LINE = 300
_DISCORD_MESSAGE_LIMIT = 2000
_DEFAULT_SEARCH_LIMIT = 15
_MAX_SEARCH_LIMIT = 50
# How far back to scan the lounge when attaching each thread's latest note.
_LOUNGE_LOOKBACK = 50
# Per-message cap; a single Claude reply can be many KB of code.
_MAX_THREAD_MESSAGE_CHARS = 2000
# Cap on one part of a relayed message. A relay is a short coordination note ("I
# started at 13:02 on branch X, stand down"), not a payload channel; a longer one
# (up to _MAX_RELAY_PARTS parts) is still delivered as one turn and shown in parts
# (7 Dec: texts over 4000 characters were refused outright).
_MAX_RELAY_TEXT_CHARS = 4000
_MAX_RELAY_PARTS = 4
# Bounds on what a catalog query may carry: a folder name or an owner phrase,
# never a document. Anything larger is refused before the catalog is asked.
_CATALOG_TEXT_MAX = 200
_CATALOG_OWNER_MAX = 64
_CATALOG_KEY_MAX = 512


def _catalog_text(value: object, *, field: str, required: bool) -> str:
    if value is None:
        value = ""
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string")
    text = value.strip()
    if required and not text:
        raise ValueError(f"{field} is required")
    if len(text) > _CATALOG_TEXT_MAX:
        raise ValueError(f"{field} must be at most {_CATALOG_TEXT_MAX} characters")
    if any(ch < " " for ch in text):
        raise ValueError(f"{field} must not contain control characters")
    return text


def _catalog_owner(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("owner must be a string")
    owner = value.strip()
    if not owner:
        return None
    if len(owner) > _CATALOG_OWNER_MAX:
        raise ValueError(f"owner must be at most {_CATALOG_OWNER_MAX} characters")
    # Same rule the identity uses: at least one letter or digit.
    normalize_token(owner, kind="owner")
    return owner


def _catalog_limit(value: str | None) -> int:
    if value is None or not value.strip():
        return DEFAULT_QUERY_LIMIT
    try:
        limit = int(value)
    except ValueError:
        raise ValueError("limit must be an integer") from None
    if not 1 <= limit <= MAX_QUERY_LIMIT:
        raise ValueError(f"limit must be between 1 and {MAX_QUERY_LIMIT}")
    return limit


def _catalog_flag(value: str | None, *, field: str) -> bool:
    if value is None:
        return False
    lowered = value.strip().lower()
    if lowered in ("1", "true", "yes"):
        return True
    if lowered in ("", "0", "false", "no"):
        return False
    raise ValueError(f"{field} must be 1 or 0")


def _catalog_user(guild: str | None, user: str | None) -> tuple[int | None, int | None]:
    if guild is None and user is None:
        return None, None
    if guild is None or user is None:
        raise ValueError("guild_id and user_id must be given together")
    try:
        return int(guild), int(user)
    except ValueError:
        raise ValueError("guild_id and user_id must be integers") from None


def _root_status_to_dict(status: RootStatus) -> dict[str, Any]:
    return {
        "key": status.root.key,
        "label": status.root.label,
        "availability": status.availability.value,
        "reason": status.reason,
    }


def _serialize_thread_message(message: Any) -> dict[str, object]:
    """Reduce a discord.Message to the fields another session needs."""
    content = str(getattr(message, "content", "") or "")
    truncated = len(content) > _MAX_THREAD_MESSAGE_CHARS
    author: Any = getattr(message, "author", None)
    created_at: Any = getattr(message, "created_at", None)
    return {
        "id": getattr(message, "id", None),
        "author": str(getattr(author, "display_name", None) or author or "unknown"),
        "is_bot": bool(getattr(author, "bot", False)),
        "content": content[:_MAX_THREAD_MESSAGE_CHARS],
        "truncated": truncated,
        "created_at": created_at.isoformat() if hasattr(created_at, "isoformat") else None,
        "jump_url": getattr(message, "jump_url", None),
    }


@dataclass(frozen=True)
class _ThreadFact:
    """What Discord last said about a thread, for the Herald snapshot.

    ``visible`` is True for a thread Discord shows, False for one that is
    archived or gone, and None when nothing is known.
    """

    name: str | None
    visible: bool | None


def _fact_from_channel(channel: Any) -> _ThreadFact:
    """Read a cached or fetched channel; only a real title counts as a name."""
    name = getattr(channel, "name", None)
    return _ThreadFact(
        name=name if isinstance(name, str) else None,
        visible=not getattr(channel, "archived", False),
    )


def build_herald_session_snapshot(
    *,
    records: list[Any],
    active: list[Any] | None = None,
    running_thread_ids: set[int] | None = None,
    thread_names: dict[int, str] | None = None,
    voice_labels: dict[int, str] | None = None,
) -> list[dict[str, object]]:
    """Build Herald's compact read-only view of existing sessions.

    The caller supplies already-read database rows, cached thread titles, and
    stored spoken tags. Runtime inputs are accepted for old callers but ignored
    in this narrow field mapper. This helper deliberately does no Discord or
    database access, so polling it cannot mint tags, rename threads, or modify
    session rows.
    """
    _ = (active, running_thread_ids)
    names = thread_names or {}
    tags = voice_labels or {}
    return [
        {
            "thread_id": str(record.thread_id),
            "tag": tags.get(record.thread_id),
            "name": names.get(record.thread_id),
            "project": record.working_dir,
        }
        for record in records
    ]


# Max accepted request body. aiohttp defaults to 1 MiB, which 413s any real
# ingest (a full conversation thread plus base64 attachments). Base64 inflates
# the decoded payload ~4/3, so the body limit must exceed the decoded
# attachment cap by that factor, plus headroom for the surrounding JSON.
_DEFAULT_MAX_BODY_BYTES = _MAX_INGEST_TOTAL_BYTES * 4 // 3 + 1024 * 1024
# Characters allowed in a saved attachment filename; everything else → "_".
_UNSAFE_FILENAME_RE = re.compile(r"[^\w.\-]+")

# /api/spawn correlation/parent metadata. A caller that records "spawning"
# before the request and then loses the answer must be able to ask whether a
# spawn with *this* identity happened, instead of spawning again. The identity
# is the caller's (a run-state correlation id, a split key such as
# "<parent-thread>:<slug>"), so the shape is loose but bounded and path-safe.
_CORRELATION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:\-]{0,119}$")
_SPOKEN_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,119}$")
_THREAD_META_KEY = "thread_meta:{thread_id}"

# GET /obsidian redirect hardening: the two query values fully control the
# redirect target, so each part must be free of CR/LF (header/log injection),
# ":" (scheme smuggling) and URL delimiters before it is embedded.
_OBSIDIAN_PART_RE = re.compile(r"[^\r\n:&?%]+")
_CORRELATION_KEY = "thread_correlation:{correlation_id}"


def _is_helper_request(data: dict[str, Any]) -> bool:
    """A spawn asking for a ↳ helper: ``"role": "helper"`` or ``close_on_done: true``."""
    return data.get("role") == HELPER_ROLE or data.get("close_on_done") is True


def _parse_spawn_metadata(
    data: dict[str, Any],
) -> tuple[int | None, str | None, str | None]:
    """Validate the optional ``parent_thread_id`` / ``correlation_id`` spawn fields.

    Returns ``(parent_thread_id, correlation_id, error)``; a non-empty *error* is
    the 400 message and the other two are then meaningless.
    """
    parent: int | None = None
    raw_parent = data.get("parent_thread_id")
    if raw_parent is not None:
        try:
            parent = int(raw_parent) if not isinstance(raw_parent, bool | float) else 0
        except (TypeError, ValueError):
            parent = 0
        if parent <= 0:
            return None, None, "parent_thread_id must be a positive integer"
    correlation = data.get("correlation_id")
    if correlation is not None and (
        not isinstance(correlation, str) or not _CORRELATION_ID_RE.fullmatch(correlation)
    ):
        return (
            None,
            None,
            "correlation_id must be 1-120 characters of letters, digits, '.', '_', ':' or '-'",
        )
    return parent, correlation, None


def _safe_attachment_name(raw: object, index: int) -> str:
    """Reduce a client-supplied filename to a safe basename.

    Strips any directory component (path-traversal guard), replaces unsafe
    characters, and drops leading dots so attachments can't masquerade as
    hidden/dotfiles. Falls back to ``attachment_{index}`` when nothing usable
    remains.
    """
    name = os.path.basename(str(raw or "")).strip()
    name = _UNSAFE_FILENAME_RE.sub("_", name).lstrip(".")
    return name or f"attachment_{index}"


def _decode_spawn_attachments(
    attachments: object,
) -> tuple[list[tuple[str, bytes]], web.Response | None]:
    """Decode ``/api/spawn`` base64 attachments into ``(filename, bytes)`` pairs.

    Each item must be an object ``{filename?, data}`` where ``data`` is
    base64-encoded file bytes. Filenames are reduced to a safe basename. On any
    validation failure the second element is a ready-to-return 400 response and
    the first is empty.
    """
    if not attachments:
        return [], None
    if not isinstance(attachments, list):
        return [], web.json_response({"error": "attachments must be a list"}, status=400)
    if len(attachments) > _MAX_SPAWN_ATTACHMENTS:
        return [], web.json_response(
            {"error": f"Too many attachments (max {_MAX_SPAWN_ATTACHMENTS})"},
            status=400,
        )

    decoded: list[tuple[str, bytes]] = []
    total = 0
    for i, att in enumerate(attachments):
        if not isinstance(att, dict):
            return [], web.json_response({"error": f"Attachment {i} must be an object"}, status=400)
        data_b64 = att.get("data")
        if not data_b64:
            return [], web.json_response({"error": f"Attachment {i} missing 'data'"}, status=400)
        try:
            blob = base64.b64decode(str(data_b64), validate=True)
        except (binascii.Error, ValueError):
            return [], web.json_response(
                {"error": f"Attachment {i} has invalid base64 'data'"}, status=400
            )
        total += len(blob)
        if total > _MAX_SPAWN_TOTAL_BYTES:
            return [], web.json_response(
                {"error": "Attachments exceed total size limit"}, status=413
            )
        decoded.append((_safe_attachment_name(att.get("filename"), i), blob))
    return decoded, None


logger = logging.getLogger(__name__)


def _sanitize_log(value: object) -> str:
    """Sanitize user-provided values before writing to logs.

    Strips newline and carriage-return characters to prevent log injection
    attacks where an attacker embeds fake log entries in a single field.
    """
    return re.sub(r"[\r\n]", " ", str(value))


def _normalize_thread_name(value: object) -> str | None:
    """Return a Discord-safe thread name, or None when no usable name was supplied."""
    if value is None:
        return None
    name = str(value).strip()
    if not name:
        return None
    return name[:_MAX_DISCORD_THREAD_NAME_LENGTH]


class ApiServer:
    """Embedded REST API server for Discord bot notifications.

    Usage::

        from claude_discord.database.notification_repo import NotificationRepository
        from claude_discord.ext.api_server import ApiServer

        repo = NotificationRepository("data/notifications.db")
        await repo.init_db()
        api = ApiServer(repo=repo, bot=bot, default_channel_id=12345)
        await api.start()
        # ... bot runs ...
        await api.stop()
    """

    def __init__(
        self,
        repo: NotificationRepository,
        bot: Bot,
        default_channel_id: int | None = None,
        host: str = "127.0.0.1",
        port: int = 8080,
        api_secret: str | None = None,
        ingest_token: str | None = None,
        ingest_host: str | None = None,
        ingest_port: int | None = None,
        max_body_bytes: int | None = None,
        working_dir: str | None = None,
        task_repo: TaskRepository | None = None,
        lounge_repo: LoungeRepository | None = None,
        lounge_channel_id: int | None = None,
        resume_repo: PendingResumeRepository | None = None,
        session_repo: SessionRepository | None = None,
        ingest_repo: IngestResultRepository | None = None,
        summary_repo: ThreadSummaryRepository | None = None,
        claims_repo: ClaimRepository | None = None,
        transcripts_path: str | None = None,
        ingest_require_complete: bool | None = None,
        teams_vault_root: str | None = None,
    ) -> None:
        if host.lower() != "localhost":
            try:
                local_bind = ipaddress.ip_address(host).is_loopback
            except ValueError:
                local_bind = False
            if not local_bind and not api_secret:
                raise ValueError("A non-loopback control-plane bind requires an API secret")
        self.repo = repo
        self.bot = bot
        self.runtime_identity: RuntimeIdentity = BOOT_IDENTITY
        self.disk_revision: Callable[[], Awaitable[str]] = disk_revision
        self.default_channel_id = default_channel_id
        self.host = host
        self.port = port
        self.api_secret = api_secret
        # Other bots' names for the Herald snapshot, looked up once per process.
        self._owner_names: dict[int, str | None] = {}
        self.ingest_token = ingest_token
        self.ingest_host = ingest_host
        self.ingest_port = ingest_port
        self.max_body_bytes = max_body_bytes or _DEFAULT_MAX_BODY_BYTES
        self.working_dir = working_dir
        self.task_repo = task_repo
        self.lounge_repo = lounge_repo
        self.resume_repo = resume_repo
        self.session_repo = session_repo
        self.ingest_repo = ingest_repo
        self.summary_repo = summary_repo
        self.claims_repo = claims_repo
        self.handoff_repo: HandoffRepository | None = None
        # Close/reopen without destroying anything; wired by
        # BridgeComponents.apply_to_api_server. Without it /api/threads/{id}/close
        # answers 503 rather than archiving a thread on its own.
        self.lifecycle: SessionLifecycleService | None = None
        # Key-value store for the generic spawn metadata (parent thread and
        # correlation id); wired by BridgeComponents.apply_to_api_server.
        # Without it the fields are validated and echoed but not persisted.
        self.settings_repo: SettingsRepository | None = None
        # Session families: one close-all at a time per main session, and how
        # often the close-all waits check whether every helper has closed.
        self._family_tasks: dict[int, asyncio.Task[None]] = {}
        self._family_closing: set[int] = set()
        self._wake_tasks: set[asyncio.Task[None]] = set()
        self._woken: dict[int, str] = {}  # helper thread -> the close that woke its parent
        self.family_poll_seconds = 5.0
        # Backend/model selection, shared with the /backend and /model slash
        # commands; wired by BridgeComponents.apply_to_api_server. Without it
        # /api/threads/{id}/runtime answers 503 rather than guessing at defaults.
        self.backend_settings: BackendSettings | None = None
        # The shared project catalog behind /api/projects; wired by
        # BridgeComponents.apply_to_api_server. Without it the catalog
        # endpoints answer 503 rather than scanning anything on their own.
        self.project_catalog: ProjectCatalogService | None = None
        # Where Claude Code transcripts live, for /api/search?body=1. Falls back
        # to the standard ~/.claude/projects location so body search is
        # Zero-Config wherever Claude Code has run.
        self.transcripts_path = transcripts_path or default_transcripts_root()
        # Reject an ingest whose manifest proves attachments went missing,
        # instead of starting a session on partial evidence. Off by default: a
        # partial export is usually still worth answering, now that its gaps are
        # stated in the prompt. Turn on where the attachments *are* the request.
        if ingest_require_complete is None:
            ingest_require_complete = os.getenv(
                "CCDB_INGEST_REQUIRE_COMPLETE", ""
            ).strip().lower() in (
                "1",
                "true",
                "yes",
            )
        self.ingest_require_complete = ingest_require_complete
        # Where /api/teams/sync mirrors upstream threads. Defaults to
        # {working_dir}/teams, beside the ingest tree; point it at a notes vault
        # or anywhere else with CCDB_TEAMS_VAULT_ROOT.
        self.teams_vault_root = teams_vault_root
        # Loop/rate brake for thread-to-thread relays. Process-local by design:
        # after a restart there are no in-flight relay chains to protect.
        self.relay_guard = RelayGuard()
        # Ultraplan: answers already given per request_id (a retry must not post
        # twice) and threads it opened that have not done a turn yet.
        self._ultraplan_receipts: dict[str, dict[str, object]] = {}
        self._ultraplan_opened: dict[str, int] = {}
        # One goal-card update at a time per thread, so two PUTs on a new thread
        # cannot post two cards or drop a finished item. Grows by one small lock
        # per thread that ever set a card.
        self._goal_locks: dict[int, asyncio.Lock] = {}
        # Verdicts the Herald snapshot fetched for threads the bot's cache does
        # not hold (archived, gone, never seen), by thread id, with the monotonic
        # deadline after which the thread is asked again. Bounded by the number
        # of open rows; the bot's cache is always consulted before this.
        self._snapshot_thread_facts: dict[int, tuple[float, _ThreadFact]] = {}
        # Friendly names for relay targets, e.g. "homepc" -> a Discord thread.
        self.agent_directory = parse_agent_routes(os.getenv("CCDB_AGENT_ROUTES"))
        # AI Lounge Discord mirror (OPTIONAL, human-facing). When a channel is
        # configured, lounge messages are echoed there so a human can watch the
        # AI-to-AI chatter in Discord. Leave it unset to run the lounge DB-only:
        # the prompt-injected lounge and every coordination API keep working, so
        # a deployment whose humans don't read the channel loses nothing.
        # Falls back to COORDINATION_CHANNEL_ID for backward compatibility.
        if lounge_channel_id is None:
            ch_str = os.getenv("COORDINATION_CHANNEL_ID", "")
            lounge_channel_id = int(ch_str) if ch_str.isdigit() else None
        self.lounge_channel_id = lounge_channel_id
        # Set once the mirror channel is found to be gone (deleted / no access),
        # so a removed channel doesn't log a warning on every single post.
        self._lounge_mirror_disabled = False

        self.spoken_receipts = SpokenReceiptRepository(repo.db_path)
        # Classified decisions (q886 A), opened on first use; the frozen seed is
        # loaded then (rows already stored keep their state).
        self.decision_repo: DecisionRepository | None = None
        self._decision_lock = asyncio.Lock()
        # Ultrabuild (/api/builds): off unless CCDB_ULTRABUILD=on.
        self.ultrabuild = UltrabuildRoutes(self)
        # Ultraplan's hidden project workers: off unless CCDB_ULTRAPLAN_WORKERS=on.
        self.ultraplan_workers = UltraplanWorkerRoutes(self)
        # After a restart or crash every Ultraplan job resumes, one line says which:
        # off unless CCDB_ULTRAPLAN_RESUME=on. Sorters add their kind with .add().
        self.ultraplan_resume = ultraplan_resume.ResumeBoard(self._say_in_ultraplan)
        self.ultraplan_resume.add("workers", self._resume_workers)
        self.ultraplan_resume.add("sorters", self._resume_sorters)
        self._ultraplan_resume_task: asyncio.Task[list[str]] | None = None
        self._ultraplan_jobs: ultraplan_resume.JobLedger | None = None
        # Ultraplan status ("what's running?", pinned board): off unless CCDB_ULTRAPLAN_STATUS=on.
        self.ultraplan_status = UltraplanStatusRoutes(self)
        # One quick sorter per Ultraplan message: off unless CCDB_ULTRAPLAN_SORTERS=on.
        self.ultraplan_sorters = UltraplanSorters(self)
        ultraplan_sorters.register_taker(self.ultraplan_sorters.take)
        # CCDB_ULTRAPLAN_FIXED_RULES: card answers, stop/go on/undo and project-channel
        # messages are routed by fixed rules, no model (off by default).
        install_fixed_rules(self)
        # Ultraplan's small door for other sources: off unless CCDB_ULTRAPLAN_INTAKE=on.
        self.ultraplan_intake = UltraplanIntakeRoutes(self)
        # When and what the owner tapped on the Deck: off unless CCDB_DECK_TAP_ANSWERS=on.
        self.deck_answers = DeckAnswersRoutes()
        self.app = web.Application(client_max_size=self.max_body_bytes)
        if os.getenv("CCDB_CONTROL_PLANE_HOST_GUARD", "1").lower() not in ("0", "false", "no"):
            self.app.middlewares.append(self._host_middleware)
        if self.api_secret:
            self.app.middlewares.append(self._auth_middleware)
        self._setup_routes()
        # Separate app for the externally reachable (non-localhost) listener.
        # It exposes ONLY the token-gated ingest surface so the RCE-capable
        # control plane (/api/spawn etc.) never leaves localhost.
        self.external_app = self._build_external_app()
        self._runner: web.AppRunner | None = None
        self._ext_runner: web.AppRunner | None = None

    def _setup_routes(self) -> None:
        self.app.router.add_get("/api/health", self.health)
        self.app.router.add_get("/obsidian", self.open_obsidian)
        self.app.router.add_post("/api/notify", self.notify)
        self.app.router.add_post("/api/schedule", self.schedule)
        self.app.router.add_get("/api/scheduled", self.list_scheduled)
        self.app.router.add_delete("/api/scheduled/{id}", self.cancel_scheduled)
        # Scheduled task routes (requires task_repo)
        self.app.router.add_post("/api/tasks", self.create_task)
        self.app.router.add_get("/api/tasks", self.list_tasks)
        self.app.router.add_delete("/api/tasks/{id}", self.delete_task)
        self.app.router.add_patch("/api/tasks/{id}", self.patch_task)
        # Classified decisions: decided -> building -> built -> checked (q886 A)
        self.app.router.add_get("/api/decisions", self.list_decisions)
        self.app.router.add_get("/api/decisions/unclassified", self.list_unclassified_decisions)
        self.app.router.add_patch("/api/decisions", self.patch_decision)
        # AI Lounge routes (requires lounge_repo)
        self.app.router.add_get("/api/lounge", self.get_lounge)
        self.app.router.add_post("/api/lounge", self.post_lounge)
        # Advisory resource claims (requires claims_repo)
        self.app.router.add_post("/api/claims", self.create_claim)
        self.app.router.add_get("/api/claims", self.list_claims)
        self.app.router.add_delete("/api/claims", self.delete_claim)
        # Cross-session observability routes (requires session_repo)
        self.app.router.add_get("/api/sessions", self.list_sessions)
        self.app.router.add_get("/api/herald/sessions", self.session_snapshot)
        self.app.router.add_get("/api/herald/turns", self.herald_turns)
        self.app.router.add_get("/api/search", self.search_sessions)
        self.app.router.add_get("/api/agents", self.list_agents)
        self.app.router.add_get("/api/handoffs/status", self.handoff_status)
        self.app.router.add_post("/api/agents/{agent_id}/message", self.relay_agent_message)
        self.app.router.add_post(
            "/api/agents/{agent_id}/project-lookup", self.relay_agent_project_lookup
        )
        self.app.router.add_post("/api/project-lookup", self.project_lookup)
        # Shared project catalog (requires project_catalog): bounded metadata
        # only, never a folder's contents. Local app only — never external.
        self.app.router.add_get("/api/projects", self.list_projects)
        self.app.router.add_post("/api/projects/resolve", self.resolve_project)
        self.app.router.add_get("/api/projects/{key}", self.get_project)
        self.app.router.add_get("/api/threads/{thread_id}/messages", self.get_thread_messages)
        self.app.router.add_post("/api/threads/{thread_id}/message", self.relay_thread_message)
        self.app.router.add_post("/api/threads/{thread_id}/note", self.append_thread_note)
        self.app.router.add_post("/api/ultraplan/route", self.ultraplan_route)
        self.app.router.add_post(
            "/api/ultraplan/new-project", self.ultraplan_sorters.new_project_route
        )
        self.ultraplan_workers.register(self.app)
        self.ultraplan_status.register(self.app)
        self.ultraplan_intake.register(self.app)
        self.deck_answers.register(self.app)
        # The same delivery, but for words a person said out loud rather than
        # a peer session's relay — see claude_discord/spoken.py for why the two
        # cannot share a prompt or a guard.
        self.app.router.add_post("/api/threads/{thread_id}/spoken", self.deliver_spoken_message)
        self.app.router.add_get(
            "/api/threads/{thread_id}/spoken/{request_id}", self.get_spoken_receipt
        )
        # Which agent answers in this thread, for a surface that has no slash
        # commands of its own to offer.
        self.app.router.add_get("/api/threads/{thread_id}/runtime", self.get_thread_runtime)
        self.app.router.add_post("/api/threads/{thread_id}/runtime", self.set_thread_runtime)
        self.app.router.add_post("/api/threads/{thread_id}/stop-turn", self.stop_thread_turn)
        self.app.router.add_post("/api/threads/{thread_id}/close", self.close_session)
        # Session families: a main session's helper threads, and "close them all".
        self.app.router.add_get("/api/threads/{thread_id}/children", self.list_thread_children)
        self.app.router.add_post(
            "/api/threads/{thread_id}/children/close", self.close_thread_children
        )
        # Generic spawn metadata: which parent a thread belongs to and the
        # caller's correlation id, so a lost spawn answer can be reconciled.
        self.app.router.add_get("/api/threads/{thread_id}/metadata", self.get_thread_metadata)
        self.app.router.add_get(
            "/api/correlations/{correlation_id}", self.get_thread_by_correlation
        )
        # Session spawn route
        self.app.router.add_post("/api/spawn", self.spawn)
        self.app.router.add_post("/api/secrets/request", self.request_secret)
        self.app.router.add_get("/api/threads/{thread_id}/goal", self.get_goal_card)
        self.app.router.add_put("/api/threads/{thread_id}/goal", self.put_goal_card)
        # Ultrabuild: the one place that runs every build (parallel checked parts).
        self.ultrabuild.register(self.app)
        # Authenticated external ingest route (browser extension / webhooks)
        self.app.router.add_post("/api/ingest", self.ingest)
        # Running per-thread summaries. GET (external, token) reads the stored
        # summary+marker; POST (internal control plane) lets the Claude session
        # save an updated summary. Register the fixed `/summary` paths BEFORE the
        # dynamic `/{result_id}` so "summary" is never captured as a result id.
        self.app.router.add_get("/api/ingest/summary", self.get_thread_summary)
        self.app.router.add_post("/api/ingest/summary", self.save_thread_summary)
        self.app.router.add_delete("/api/ingest/summary", self.delete_thread_summary)
        # Poll an ingest session's final result (requires ingest_repo)
        self.app.router.add_get("/api/ingest/{result_id}", self.get_ingest_result)
        # Teams thread sync (have/want). Mirrors an upstream thread into the
        # vault as one file per message; the client keeps no state of its own.
        self.app.router.add_post("/api/teams/sync/plan", self.teams_sync_plan)
        self.app.router.add_post("/api/teams/sync/push", self.teams_sync_push)
        # Startup resume routes
        self.app.router.add_post("/api/mark-resume", self.mark_resume)

    def _build_external_app(self) -> web.Application:
        """Build the app served on the externally reachable listener.

        Only the safe, token-gated ingest surface is registered here. The
        ``ingest`` and ``get_ingest_result`` handlers enforce ``ingest_token``
        themselves (constant-time compare), so no global middleware is needed.
        ``/api/health`` is intentionally open for liveness probes.
        """
        app = web.Application(client_max_size=self.max_body_bytes)
        app.router.add_get("/api/health", self.health)
        app.router.add_post("/api/ingest", self.ingest)
        # External clients read the running summary/marker to compute their diff.
        # Registered before the dynamic result route (see _setup_routes). The
        # summary POST is intentionally NOT exposed here — writing a summary is a
        # localhost control-plane action performed by the Claude session, not the
        # untrusted external client.
        app.router.add_get("/api/ingest/summary", self.get_thread_summary)
        app.router.add_get("/api/ingest/{result_id}", self.get_ingest_result)
        # The Teams sync pair is the browser extension's main surface, so it has
        # to be reachable on the same listener as /api/ingest. Both handlers
        # enforce the ingest token themselves and write only under the vault
        # root, never spawning anything.
        app.router.add_post("/api/teams/sync/plan", self.teams_sync_plan)
        app.router.add_post("/api/teams/sync/push", self.teams_sync_push)
        return app

    @web.middleware
    async def _host_middleware(
        self,
        request: web.Request,
        handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
    ) -> web.StreamResponse:
        """Refuse accidental proxying/rebinding of the privileged local app.

        This is defense in depth: a proxy that strips every forwarding header
        and rewrites Host can conceal itself. Never expose this app publicly.
        Deliberate authenticated proxies must explicitly disable this guard.
        """
        try:
            address = urlsplit("//" + request.headers.get("Host", ""))
            host = address.hostname or ""
            valid_port = address.port is None or 0 < address.port < 65536
            local = host.lower() == "localhost" or ipaddress.ip_address(host).is_loopback
            valid = (
                local
                and valid_port
                and not (
                    address.username
                    or address.password
                    or address.path
                    or address.query
                    or address.fragment
                )
            )
            origin = request.headers.get("Origin")
            if origin:
                source = urlsplit(origin)
                valid = (
                    valid and source.scheme in ("http", "https") and source.netloc == address.netloc
                )
        except ValueError:
            valid = False
        if any(
            name in request.headers
            for name in ("Forwarded", "X-Forwarded-For", "X-Forwarded-Host", "X-Forwarded-Proto")
        ):
            valid = False
        if not valid:
            return web.json_response(
                {"error": "Control plane accepts direct loopback requests only"}, status=403
            )
        return await handler(request)

    @web.middleware
    async def _auth_middleware(
        self,
        request: web.Request,
        handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
    ) -> web.StreamResponse:
        """Bearer token authentication middleware."""
        if request.path == "/api/health" or request.path == "/obsidian":
            return await handler(request)

        auth_header = request.headers.get("Authorization", "")
        if not auth_header.startswith("Bearer "):
            return web.json_response({"error": "Missing Authorization header"}, status=401)

        token = auth_header[7:]
        # 定数時間比較でタイミング攻撃を防ぐ（`==` は一致長で実行時間が変わる）。
        # この middleware は api_secret 設定時のみ登録される（secret は str 確定）。
        secret = self.api_secret or ""
        if not hmac.compare_digest(token, secret):
            return web.json_response({"error": "Invalid token"}, status=401)

        return await handler(request)

    async def start(self) -> None:
        """Start the API server."""
        self._runner = web.AppRunner(self.app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, self.host, self.port, reuse_address=True)
        await site.start()
        logger.info("REST API started: http://%s:%d", self.host, self.port)
        await self._start_external_listener()
        self.ultraplan_status.start()
        self.start_ultraplan_resume()
        self.ultraplan_sorters.start()
        self.ultrabuild.start_rearm()

    def start_ultraplan_resume(self) -> asyncio.Task[list[str]] | None:
        """Once Discord is ready, resume every Ultraplan job left mid-work (once)."""
        if not ultraplan_resume.enabled() or ultraplan_thread_id() is None:
            return None
        if self._ultraplan_resume_task is None:

            async def run() -> list[str]:
                wait = getattr(self.bot, "wait_until_ready", None)
                if wait is not None:
                    await wait()
                return await self.ultraplan_resume.run_once()

            self._ultraplan_resume_task = asyncio.get_running_loop().create_task(run())
        return self._ultraplan_resume_task

    @property
    def ultraplan_jobs(self) -> ultraplan_resume.JobLedger:
        """The one saved-jobs ledger (hand-offs and every registered kind)."""
        if self._ultraplan_jobs is None:
            self._ultraplan_jobs = ultraplan_resume.JobLedger(
                ultraplan_workers.state_dir() / "jobs.json"
            )
        return self._ultraplan_jobs

    def register_ultraplan_job(self, kind: str, run: ultraplan_resume.JobRunner) -> None:
        """For other parts (the sorters): jobs of ``kind`` saved in :attr:`ultraplan_jobs`
        while they run are run again by ``run(job)`` after a restart or a kill, and named
        in the one "Back. Resumed:" line."""
        self.ultraplan_resume.add_jobs(kind, lambda: self.ultraplan_jobs, run)

    async def _resume_workers(self) -> list[str]:
        if not self.ultraplan_workers.enabled():
            return []
        return await self.ultraplan_workers.pool().resume()

    async def _resume_sorters(self) -> list[str]:
        """Sorter hand-offs a restart cut off. Messages saved but not yet sorted are
        the intake's (it re-sorts them in order on start)."""
        if not self.ultraplan_workers.enabled():
            return []
        return await self.ultraplan_workers.pool().resume_deliveries()

    async def _say_in_ultraplan(self, text: str) -> None:
        await self.ultraplan_workers.post_line(text)

    async def _start_external_listener(self) -> None:
        """Start the ingest-only listener on a non-localhost interface.

        Enabled only when both ``ingest_host`` and ``ingest_port`` are set. A
        missing ``ingest_token`` is a hard refusal (not a silent skip): exposing
        an unauthenticated surface to the LAN would be a security regression, so
        we log a warning and leave the listener down.
        """
        if not (self.ingest_host and self.ingest_port):
            return
        if not self.ingest_token:
            logger.warning(
                "External ingest listener requested (%s:%d) but no ingest_token "
                "is set — refusing to expose an unauthenticated surface. "
                "Set CCDB_INGEST_TOKEN to enable it.",
                self.ingest_host,
                self.ingest_port,
            )
            return
        self._ext_runner = web.AppRunner(self.external_app)
        await self._ext_runner.setup()
        ext_site = web.TCPSite(
            self._ext_runner, self.ingest_host, self.ingest_port, reuse_address=True
        )
        await ext_site.start()
        logger.info(
            "External ingest API started: http://%s:%d (ingest-only, token-gated)",
            self.ingest_host,
            self.ingest_port,
        )

    def prepare_shutdown(self) -> None:
        """The bot is closing: jobs cut off now stay marked for the resume on start."""
        if self.ultraplan_workers._pool is not None:
            self.ultraplan_workers._pool.stopping()

    async def stop(self) -> None:
        """Stop the API server."""
        self.prepare_shutdown()
        await self.ultraplan_status.stop()
        await self.ultraplan_sorters.stop()
        if self._runner:
            await self._runner.cleanup()
        if self._ext_runner:
            await self._ext_runner.cleanup()

    async def health(self, request: web.Request) -> web.Response:
        """GET /api/health — health check, including delivery backlog.

        A scheduled notification that is stored but never sent used to be
        undetectable from outside: create returned 201, the list endpoint
        showed it, and only the human waiting for it ever found out.  The
        backlog is therefore part of "healthy" — a row whose time has passed
        and is still pending means the dispatcher is not draining the queue.
        """
        overdue = 0
        try:
            now = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
            overdue = len(await self.repo.get_pending(before=now))
        except Exception:
            # A liveness probe must answer even when the store is unreadable.
            logger.exception("Health check could not read the notification backlog")

        # What is running is fixed at startup; the checkout on disk may have moved.
        running = self.runtime_identity
        on_disk = await self.disk_revision()
        known = UNKNOWN not in (running.commit, on_disk)
        return web.json_response(
            {
                "status": "degraded" if overdue else "ok",
                "overdue_notifications": overdue,
                "timestamp": datetime.now().isoformat(),
                "runtime": running.as_dict(),
                "disk_commit": on_disk,
                "running_matches_disk": (running.commit == on_disk) if known else None,
            }
        )

    async def handoff_status(self, request: web.Request) -> web.Response:
        """GET /api/handoffs/status — compact view of handoff jobs."""
        if self.handoff_repo is None:
            return web.json_response(
                {"error": "Handoff ledger not configured (handoff_repo is None)"},
                status=503,
            )

        recipient = request.rel_url.query.get("recipient")
        try:
            limit = int(request.rel_url.query.get("limit", "20"))
        except ValueError:
            return web.json_response({"error": "limit must be an integer"}, status=400)

        summary = await load_handoff_status(
            self.handoff_repo,
            recipient=recipient.strip().lower() if recipient else None,
            limit=limit,
        )
        return web.json_response(
            {
                "counts": summary.counts,
                "items": [item.to_dict() for item in summary.items],
                "text": render_handoff_status(summary),
            }
        )

    async def open_obsidian(self, request: web.Request) -> web.Response:
        """GET /open/obsidian — redirect to ``obsidian://open`` URI.

        No authentication required.  Used by Discord link buttons to open
        Obsidian notes on the user's machine.
        """
        from urllib.parse import quote

        vault = request.rel_url.query.get("vault", "")
        file_path = request.rel_url.query.get("file", "")
        if not vault or not file_path:
            return web.json_response(
                {"error": "vault and file query parameters are required"}, status=400
            )
        # The redirect target is fully controlled by these two query values, so
        # reject anything that could break out of the intended obsidian:// form:
        # CR/LF (header/log injection), ":" (scheme smuggling), and the URL
        # delimiters "&", "?" and "%" (query-structure rewriting).
        if (
            _OBSIDIAN_PART_RE.fullmatch(vault) is None
            or _OBSIDIAN_PART_RE.fullmatch(file_path) is None
        ):
            return web.json_response(
                {"error": "vault and file must not contain control or URL delimiter characters"},
                status=400,
            )
        # quote(safe="") percent-encodes every delimiter, so the fixed scheme and
        # query shape cannot be altered by the values themselves.
        target = f"obsidian://open?vault={quote(vault, safe='')}&file={quote(file_path, safe='')}"
        raise web.HTTPFound(location=target)

    async def notify(self, request: web.Request) -> web.Response:
        """POST /api/notify — send an immediate notification."""
        try:
            data = await request.json()
        except json.JSONDecodeError:
            return web.json_response({"error": "Invalid JSON"}, status=400)

        message = data.get("message")
        if not message:
            return web.json_response({"error": "message is required"}, status=400)

        channel_id = data.get("channel_id") or self.default_channel_id
        if not channel_id:
            return web.json_response({"error": "No channel specified"}, status=400)

        raw_channel = self.bot.get_channel(channel_id)
        if not raw_channel:
            try:
                raw_channel = await self.bot.fetch_channel(channel_id)
            except Exception as e:
                return web.json_response({"error": str(e)}, status=500)

        if not hasattr(raw_channel, "send"):
            return web.json_response({"error": "Channel is not messageable"}, status=400)

        # Build poll if specified
        poll_data = data.get("poll")
        poll_obj = None
        if poll_data:
            poll_result = self._build_poll(poll_data)
            if isinstance(poll_result, web.Response):
                return poll_result
            poll_obj = poll_result

        thread_name = _normalize_thread_name(data.get("thread_name"))
        fmt = data.get("format", "text" if thread_name else "embed")

        # Determine target: create a new thread or send directly to channel
        if thread_name:
            if not hasattr(raw_channel, "create_thread"):
                return web.json_response({"error": "Channel does not support threads"}, status=400)
            thread_result = await raw_channel.create_thread(  # type: ignore[union-attr]
                name=thread_name,
                auto_archive_duration=THREAD_AUTO_ARCHIVE_MINUTES,
            )
            # create_thread may return Thread or ThreadWithMessage depending on discord.py version
            thread = thread_result.thread if hasattr(thread_result, "thread") else thread_result  # type: ignore[union-attr]
            target = thread
        else:
            target = raw_channel
            thread = None

        if poll_obj:
            await target.send(content=message, poll=poll_obj)  # type: ignore[union-attr]
        elif fmt == "text":
            await target.send(message)  # type: ignore[union-attr]
        else:
            title = data.get("title")
            embed = self._build_embed(message=message, title=title, color=data.get("color"))
            await target.send(embed=embed)  # type: ignore[union-attr]

        result: dict[str, str] = {"status": "sent"}
        if thread is not None:
            result["thread_id"] = str(thread.id)  # type: ignore[union-attr]
            result["thread_name"] = thread.name  # type: ignore[union-attr]
        return web.json_response(result)

    async def schedule(self, request: web.Request) -> web.Response:
        """POST /api/schedule — schedule a notification for later."""
        try:
            data = await request.json()
        except json.JSONDecodeError:
            return web.json_response({"error": "Invalid JSON"}, status=400)

        message = data.get("message")
        scheduled_at = data.get("scheduled_at")

        if not message:
            return web.json_response({"error": "message is required"}, status=400)
        if not scheduled_at:
            return web.json_response({"error": "scheduled_at is required"}, status=400)

        try:
            dt = datetime.fromisoformat(scheduled_at)
            scheduled_str = dt.strftime("%Y-%m-%dT%H:%M:%S")
        except ValueError:
            return web.json_response(
                {"error": "scheduled_at must be ISO 8601 format"},
                status=400,
            )

        notification_id = await self.repo.create(
            message=message,
            scheduled_at=scheduled_str,
            title=data.get("title"),
            color=data.get("color", 0x00BFFF),
            source="api",
            channel_id=data.get("channel_id"),
        )

        return web.json_response({"status": "scheduled", "id": notification_id})

    async def list_scheduled(self, request: web.Request) -> web.Response:
        """GET /api/scheduled — list pending notifications."""
        pending = await self.repo.get_pending()
        return web.json_response({"notifications": pending})

    async def cancel_scheduled(self, request: web.Request) -> web.Response:
        """DELETE /api/scheduled/{id} — cancel a pending notification."""
        try:
            notification_id = int(request.match_info["id"])
        except (ValueError, KeyError):
            return web.json_response({"error": "Invalid ID"}, status=400)

        success = await self.repo.cancel(notification_id)
        if success:
            return web.json_response({"status": "cancelled"})
        return web.json_response(
            {"error": "Not found or already processed"},
            status=404,
        )

    # ------------------------------------------------------------------
    # Scheduled task endpoints (/api/tasks)
    # ------------------------------------------------------------------

    def _require_task_repo(self) -> web.Response | None:
        """Return a 503 response if task_repo is not configured."""
        if self.task_repo is None:
            return web.json_response(
                {"error": "SchedulerCog not configured (task_repo is None)"},
                status=503,
            )
        return None

    @staticmethod
    def _parse_anchor_time(raw: str | None) -> tuple[int | None, int | None]:
        """Parse ``"HH:MM"`` into (hour, minute).  Returns (None, None) if absent."""
        if not raw:
            return None, None
        parts = raw.split(":")
        if len(parts) != 2:  # noqa: PLR2004
            raise ValueError(f"anchor_time must be HH:MM, got {raw!r}")
        return int(parts[0]), int(parts[1])

    async def create_task(self, request: web.Request) -> web.Response:
        """POST /api/tasks — register a scheduled Claude Code task.

        Body (JSON):
            name: Unique task identifier.
            prompt: Claude Code prompt to run on schedule.
            interval_seconds: How often to run (seconds).
            channel_id: Discord channel ID for thread creation.
            working_dir: (optional) Working directory for Claude.
            run_immediately: (optional) Fire on next loop tick. Default true,
                or false when ``anchor_time`` is given (first run at that time).
            anchor_time: (optional) Wall-clock time ``"HH:MM"`` to snap to,
                preventing time drift. When set, next_run_at is calculated as
                the next future occurrence of that time.
            thread_id: (optional) Discord thread ID for follow-up mode.
                When set, the scheduler posts into this existing thread
                instead of creating a new one.
            one_shot: (optional, default false) If true, auto-disable after
                a single execution.
        """
        if err := self._require_task_repo():
            return err
        try:
            data = await request.json()
        except json.JSONDecodeError:
            return web.json_response({"error": "Invalid JSON"}, status=400)

        for field in ("name", "prompt", "interval_seconds", "channel_id"):
            if not data.get(field):
                return web.json_response({"error": f"{field} is required"}, status=400)

        try:
            anchor_hour, anchor_minute = self._parse_anchor_time(data.get("anchor_time"))
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)

        # Parse optional follow-up parameters
        raw_thread_id = data.get("thread_id")
        thread_id: int | None = None
        if raw_thread_id is not None:
            with contextlib.suppress(ValueError, TypeError):
                thread_id = int(raw_thread_id)

        one_shot = bool(data.get("one_shot", False))

        try:
            task_id = await self.task_repo.create(  # type: ignore[union-attr]
                name=str(data["name"]),
                prompt=str(data["prompt"]),
                interval_seconds=int(data["interval_seconds"]),
                channel_id=int(data["channel_id"]),
                working_dir=data.get("working_dir"),
                run_immediately=(
                    None if data.get("run_immediately") is None else bool(data["run_immediately"])
                ),
                anchor_hour=anchor_hour,
                anchor_minute=anchor_minute,
                thread_id=thread_id,
                one_shot=one_shot,
            )
        except Exception as exc:
            # Most likely a UNIQUE constraint violation on name
            logger.warning("Failed to create task: %s", exc)
            return web.json_response({"error": "Task name already exists"}, status=409)

        logger.info(
            "Task registered via API: id=%d, name=%s",
            task_id,
            str(data["name"]).replace("\r", "").replace("\n", ""),
        )
        return web.json_response({"status": "created", "id": task_id}, status=201)

    async def list_tasks(self, request: web.Request) -> web.Response:
        """GET /api/tasks — list all registered tasks."""
        if err := self._require_task_repo():
            return err
        tasks = await self.task_repo.get_all()  # type: ignore[union-attr]
        return web.json_response({"tasks": tasks})

    async def delete_task(self, request: web.Request) -> web.Response:
        """DELETE /api/tasks/{id} — remove a scheduled task."""
        if err := self._require_task_repo():
            return err
        try:
            task_id = int(request.match_info["id"])
        except (ValueError, KeyError):
            return web.json_response({"error": "Invalid ID"}, status=400)

        deleted = await self.task_repo.delete(task_id)  # type: ignore[union-attr]
        if deleted:
            return web.json_response({"status": "deleted"})
        return web.json_response({"error": "Task not found"}, status=404)

    async def decision_store(self) -> DecisionRepository:
        """The decision repository, created (and the seed loaded) on first use."""
        async with self._decision_lock:
            if self.decision_repo is None:
                repo = DecisionRepository(self.repo.db_path)
                await repo.init_db()
                seed = decision_rules.seed_path()
                if seed.is_file():
                    result = await repo.import_seed(decision_rules.load_seed(seed))
                    logger.info("Decision seed %s: %s", seed.name, result)
                self.decision_repo = repo
            return self.decision_repo

    async def list_decisions(self, request: web.Request) -> web.Response:
        """GET /api/decisions?state=decided&kind=build (kind defaults to build; "all")."""
        store = await self.decision_store()
        try:
            rows = await store.list(
                state=request.query.get("state") or None,
                kind=request.query.get("kind") or "build",
            )
        except decision_rules.DecisionError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response({"decisions": rows})

    async def list_unclassified_decisions(self, request: web.Request) -> web.Response:
        """GET /api/decisions/unclassified: answered cards waiting for a kind."""
        store = await self.decision_store()
        return web.json_response({"unclassified": await store.unclassified()})

    async def patch_decision(self, request: web.Request) -> web.Response:
        """PATCH /api/decisions: add a classified record or move one on.

        New card: ``card_id``, ``title``, ``kind`` (starts ``decided``). Existing card:
        ``card_id`` plus ``state`` (one step on; ``built`` needs ``commit``, ``checked``
        also ``evidence``) and/or a new ``title``/``kind``. Bad input is 400, no change.
        """
        try:
            data = await request.json()
        except (json.JSONDecodeError, UnicodeDecodeError):
            return web.json_response({"error": "Invalid JSON"}, status=400)
        if not isinstance(data, dict):
            return web.json_response({"error": "Body must be a JSON object"}, status=400)
        store = await self.decision_store()
        try:
            card_id = decision_rules.check_card_id(data.get("card_id"))
            # A supplied field is validated even when it is null; only absence skips it.
            title = decision_rules.check_title(data["title"]) if "title" in data else None
            kind = decision_rules.check_kind(data["kind"]) if "kind" in data else None
            state = decision_rules.check_state(data["state"]) if "state" in data else None
            commit = data.get("commit")
            evidence = data.get("evidence")
            if commit is not None and not isinstance(commit, str):
                raise decision_rules.DecisionError("commit must be a string")
            if evidence is not None and not isinstance(evidence, str):
                raise decision_rules.DecisionError("evidence must be a string")
            existing = await store.get(card_id)
            if existing is None:
                if title is None or kind is None:
                    raise decision_rules.DecisionError(
                        f"no decision {card_id}; give title and kind to add it"
                    )
                if state not in (None, "decided"):
                    raise decision_rules.DecisionError("a new decision starts as decided")
                await store.add_if_absent(card_id, title, kind, "decided", None)
                status = 200
            else:
                if state is not None:
                    await store.set_state(
                        card_id,
                        state,
                        commit=commit,
                        evidence=evidence,
                        project_root=decision_rules.project_root(),
                    )
                await store.classify(card_id, title=title, kind=kind)
                status = 200
        except decision_rules.DecisionError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        logger.info("Decision %s updated", _sanitize_log(card_id))
        return web.json_response({"decision": await store.get(card_id)}, status=status)

    async def patch_task(self, request: web.Request) -> web.Response:
        """PATCH /api/tasks/{id} — update a task.

        Body (JSON, all optional):
            enabled: bool
            prompt: str
            interval_seconds: int
            working_dir: str
            anchor_time: ``"HH:MM"`` to set, or ``null`` to clear
            next_run_at: float (epoch) — manual schedule reset
        """
        if err := self._require_task_repo():
            return err
        try:
            task_id = int(request.match_info["id"])
        except (ValueError, KeyError):
            return web.json_response({"error": "Invalid ID"}, status=400)

        try:
            data = await request.json()
        except json.JSONDecodeError:
            return web.json_response({"error": "Invalid JSON"}, status=400)

        updated = False
        if "enabled" in data:
            result = await self.task_repo.set_enabled(task_id, enabled=bool(data["enabled"]))  # type: ignore[union-attr]
            updated = updated or result

        patch_kwargs: dict[str, object] = {}
        if "prompt" in data:
            patch_kwargs["prompt"] = str(data["prompt"])
        if "interval_seconds" in data:
            patch_kwargs["interval_seconds"] = int(data["interval_seconds"])
        if "working_dir" in data:
            patch_kwargs["working_dir"] = str(data["working_dir"])

        # anchor_time: "HH:MM" to set, null to clear
        if "anchor_time" in data:
            raw_anchor = data["anchor_time"]
            if raw_anchor is None:
                patch_kwargs["anchor_hour"] = -1  # sentinel: clear
            else:
                try:
                    h, m = self._parse_anchor_time(raw_anchor)
                except ValueError as exc:
                    return web.json_response({"error": str(exc)}, status=400)
                patch_kwargs["anchor_hour"] = h
                patch_kwargs["anchor_minute"] = m

        if patch_kwargs:
            result = await self.task_repo.update(task_id, **patch_kwargs)  # type: ignore[union-attr]
            updated = updated or result

        # Manual next_run_at override
        if "next_run_at" in data:
            await self.task_repo._db_execute(  # type: ignore[union-attr]
                "UPDATE scheduled_tasks SET next_run_at = ? WHERE id = ?",
                (float(data["next_run_at"]), task_id),
            )
            updated = True

        if updated:
            return web.json_response({"status": "updated"})
        return web.json_response({"error": "Task not found"}, status=404)

    # ------------------------------------------------------------------
    # AI Lounge endpoints (/api/lounge)
    # ------------------------------------------------------------------

    def _require_lounge_repo(self) -> web.Response | None:
        """Return a 503 response if lounge_repo is not configured."""
        if self.lounge_repo is None:
            return web.json_response(
                {"error": "AI Lounge not configured (lounge_repo is None)"},
                status=503,
            )
        return None

    async def get_lounge(self, request: web.Request) -> web.Response:
        """GET /api/lounge — list recent AI Lounge messages.

        Query params:
            limit: Maximum number of messages to return (default 10, max 50).
        """
        if err := self._require_lounge_repo():
            return err

        try:
            raw_limit = request.rel_url.query.get("limit", "10")
            limit = max(1, min(50, int(raw_limit)))
        except ValueError:
            return web.json_response({"error": "limit must be an integer"}, status=400)

        messages = await self.lounge_repo.get_recent(limit=limit)  # type: ignore[union-attr]
        return web.json_response(
            {
                "messages": [
                    {
                        "id": m.id,
                        "label": m.label,
                        "message": m.message,
                        "thread_id": m.thread_id,
                        "posted_at": m.posted_at,
                    }
                    for m in messages
                ]
            }
        )

    async def post_lounge(self, request: web.Request) -> web.Response:
        """POST /api/lounge — post a message to the AI Lounge.

        Body (JSON):
            message: The lounge message text (required).
            label: The sender's label/nickname (optional, default "AI").

        The message is stored in SQLite and forwarded to the configured
        lounge Discord channel (if lounge_channel_id is set).
        """
        if err := self._require_lounge_repo():
            return err

        try:
            data = await request.json()
        except json.JSONDecodeError:
            return web.json_response({"error": "Invalid JSON"}, status=400)

        message = data.get("message", "").strip()
        if not message:
            return web.json_response({"error": "message is required"}, status=400)

        label = str(data.get("label", "AI")).strip() or "AI"

        # thread_id is optional — allows tracing which Discord thread posted the message
        raw_thread_id = data.get("thread_id")
        thread_id: int | None = None
        if raw_thread_id is not None:
            with contextlib.suppress(ValueError, TypeError):
                thread_id = int(raw_thread_id)

        stored = await self.lounge_repo.post(message=message, label=label, thread_id=thread_id)  # type: ignore[union-attr]

        # Forward to Discord lounge channel if configured
        if self.lounge_channel_id:
            await self._send_lounge_to_discord(stored.label, stored.message, stored.posted_at)

        payload: dict[str, Any] = {
            "status": "posted",
            "id": stored.id,
            "label": stored.label,
            "message": stored.message,
            "thread_id": stored.thread_id,
            "posted_at": stored.posted_at,
        }
        if hint := length_hint(stored.message):
            payload["hint"] = hint

        return web.json_response(payload, status=201)

    # ------------------------------------------------------------------
    # Session spawn endpoint (/api/spawn)
    # ------------------------------------------------------------------

    async def list_agents(self, _request: web.Request) -> web.Response:
        """GET /api/agents — list friendly relay names this bot knows."""
        return web.json_response(
            {"agents": [route.to_public_dict() for route in self.agent_directory.routes]}
        )

    async def relay_agent_message(self, request: web.Request) -> web.Response:
        """POST /api/agents/{agent_id}/message — talk to a named live session.

        This is the ergonomic layer over ``/api/threads/{thread_id}/message``:
        peer agents can say "homepc" or "laptop" without knowing the destination
        Discord thread ID.
        """
        raw_agent_id = request.match_info.get("agent_id", "")
        try:
            route = self.agent_directory.resolve(raw_agent_id)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        except KeyError:
            known = ", ".join(self.agent_directory.known_agent_ids()) or "none configured"
            return web.json_response(
                {"error": f"Unknown agent '{raw_agent_id}'. Known agents: {known}"},
                status=404,
            )

        try:
            data = await request.json()
        except json.JSONDecodeError:
            return web.json_response({"error": "Invalid JSON"}, status=400)

        if route.remote_url is not None:
            return await self._relay_to_remote_agent(route=route, data=data)

        if route.thread_id is None:
            return web.json_response({"error": "Agent route has no thread target"}, status=500)
        return await self._relay_to_thread(
            thread_id=route.thread_id,
            data=data,
            response_extra={"agent_id": route.agent_id},
        )

    async def _relay_to_remote_agent(self, *, route: AgentRoute, data: object) -> web.Response:
        """Forward a named-agent relay to another ccdb control plane."""
        if not isinstance(data, dict):
            return web.json_response({"error": "JSON body must be an object"}, status=400)
        if route.remote_url is None:
            return web.json_response({"error": "Agent route has no remote target"}, status=500)

        headers = {"Content-Type": "application/json"}
        if route.bearer_token:
            headers["Authorization"] = f"Bearer {route.bearer_token}"

        try:
            async with (
                ClientSession(timeout=ClientTimeout(total=10)) as session,
                session.post(route.remote_url, json=data, headers=headers) as resp,
            ):
                raw = await resp.text()
                content_type = resp.headers.get("Content-Type", "")
                if "application/json" in content_type:
                    try:
                        payload = json.loads(raw)
                    except json.JSONDecodeError:
                        payload = {"status": "remote_error", "body": raw}
                else:
                    payload = {"status": "remote_response", "body": raw}
                if isinstance(payload, dict):
                    payload.setdefault("agent_id", route.agent_id)
                    payload.setdefault("target", "remote")
                return web.json_response(payload, status=resp.status)
        except TimeoutError:
            return web.json_response(
                {"error": f"Remote agent '{route.agent_id}' timed out"},
                status=504,
            )
        except ClientError:
            return web.json_response(
                {"error": f"Remote agent '{route.agent_id}' could not be reached"},
                status=502,
            )

    async def relay_agent_project_lookup(self, request: web.Request) -> web.Response:
        """POST /api/agents/{agent_id}/project-lookup — ask a named peer to search projects."""
        raw_agent_id = request.match_info.get("agent_id", "")
        try:
            route = self.agent_directory.resolve(raw_agent_id)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        except KeyError:
            known = ", ".join(self.agent_directory.known_agent_ids()) or "none configured"
            return web.json_response(
                {"error": f"Unknown agent '{raw_agent_id}'. Known agents: {known}"},
                status=404,
            )

        try:
            data = await request.json()
        except json.JSONDecodeError:
            return web.json_response({"error": "Invalid JSON"}, status=400)
        if not isinstance(data, dict):
            return web.json_response({"error": "JSON body must be an object"}, status=400)

        payload = dict(data)
        query = str(payload.get("text") or payload.get("query") or "").strip()
        if not query:
            return web.json_response({"error": "text or query is required"}, status=400)
        payload.setdefault("text", query)
        payload.setdefault("from_agent", self._local_agent_id())

        if route.remote_url is None:
            return web.json_response(
                {"error": f"Agent '{route.agent_id}' is not configured as a remote project lookup"},
                status=400,
            )
        return await self._relay_to_remote_agent(route=route, data=payload)

    def _local_agent_id(self) -> str:
        """The name this bot should use when another bot sees its lookup request."""
        for key in ("CCDB_AGENT_ID", "CCDB_BOT_NAME", "BOT_NAME"):
            value = os.getenv(key, "").strip()
            if value:
                return value
        return "ccdb"

    async def relay_thread_message(self, request: web.Request) -> web.Response:
        """POST /api/threads/{thread_id}/message — talk to another live session.

        The write side of cross-session coordination: a session that has seen a
        peer working on the same task can say so, and ask it to stand down.

        ``on_message`` ignores anything a bot wrote (that guard is what stops
        the bot from talking to itself), so relays go through this endpoint —
        the same shape as ``/api/spawn``, which also bypasses it deliberately.

        Body (JSON):
            text: What to say. Wrapped in a marker so the receiver cannot
                mistake it for its human's instruction.
            from_thread: The sending session's thread ID (required — a relay
                without an origin is not answerable).
            mode: ``queue`` (default) waits for the receiver's current turn to
                finish; ``interrupt`` SIGINTs it. Use ``interrupt`` only for
                "stop now", since it can cost the receiver uncommitted work.
            hop: Chain depth, 0 for a fresh conversation. A reply passes
                ``hop + 1``; the guard refuses beyond MAX_HOP.

        Returns 202 when delivered (Claude runs in the background), 429 when
        the relay guard refuses (loop/cooldown/rate), 404 for unknown threads.
        """
        try:
            thread_id = int(request.match_info["thread_id"])
        except (ValueError, KeyError):
            return web.json_response({"error": "Invalid thread_id"}, status=400)

        try:
            data = await request.json()
        except json.JSONDecodeError:
            return web.json_response({"error": "Invalid JSON"}, status=400)

        return await self._relay_to_thread(thread_id=thread_id, data=data)

    async def _relay_to_hidden_helper(
        self, cog: Any, *, thread_id: int, text: str, from_thread: int, hop: int
    ) -> web.Response:
        """A helper with no Discord thread takes no messages; say so plainly.

        Queueing words for its next turn could lose them when that turn failed
        (Astra's pre-restart check, 7 Dec, twice), so nothing is accepted: the sender
        waits for the helper's result in its parent chat, or starts a new helper.
        """
        del cog, text, hop
        logger.info("Relay refused: thread %s → hidden helper %s", from_thread, thread_id)
        return web.json_response(
            {
                "error": "That is a hidden helper; it can't take messages. Wait for its "
                "result in its parent chat, or start a new helper with the change."
            },
            status=409,
        )

    async def ultraplan_route(self, request: web.Request) -> web.Response:
        """POST /api/ultraplan/route — pass the owner's words on to each project's chat.

        Only the instance's Ultraplan thread (``CCDB_ULTRAPLAN_THREAD_ID``) may
        call it. Every line of every piece must come word for word from the
        messages he sent there (the bot remembered them; no model call), so a
        piece is never retold. Each piece goes to its project's main session,
        or to a new plan-mode session in that folder when there is none, and
        shows there labelled "From Ultraplan". All pieces are checked before
        any is sent, so a refused request sends nothing.

        Body (JSON): ``from_thread``, ``pieces`` (``[{folder, text, project}]``),
        optional ``request_id`` (a retry with the same id answers again
        without posting twice).

        With ``CCDB_ULTRAPLAN_CARDS=on`` and a writable Deck, a piece marked
        ``"card": "unclear"`` or ``"card": "new"`` (or naming a folder that does
        not exist) is never sent: it becomes a card on Ultraplan's own Deck tab
        and answers ``"action": "card"`` with its ``card_id``.

        Returns 202 with where each piece went; 404 when Ultraplan is off; 403
        from another thread; 400 for a bad request or unknown folder (or card
        pieces while cards are off); 422 when a piece is not their exact words.
        """
        ultraplan = ultraplan_thread_id()
        if ultraplan is None:
            return web.json_response({"error": "Ultraplan is off on this instance"}, status=404)
        try:
            data = await request.json()
        except json.JSONDecodeError:
            return web.json_response({"error": "Invalid JSON"}, status=400)
        if not isinstance(data, dict):
            return web.json_response({"error": "JSON body must be an object"}, status=400)
        try:
            from_thread = int(data["from_thread"])
        except (KeyError, TypeError, ValueError):
            return web.json_response({"error": "from_thread is required (integer)"}, status=400)
        if from_thread != ultraplan:
            return web.json_response(
                {"error": "only the Ultraplan thread routes pieces"}, status=403
            )
        request_id = data.get("request_id")
        if request_id is not None and (
            not isinstance(request_id, str) or not _SPOKEN_REQUEST_ID_RE.fullmatch(request_id)
        ):
            return web.json_response({"error": "invalid request_id"}, status=400)
        if request_id and request_id in self._ultraplan_receipts:
            return web.json_response(self._ultraplan_receipts[request_id], status=200)
        if request_id and self.ultraplan_workers.enabled():
            # Kept on disk: a sorter's retry after a restart never sends twice.
            kept = self.ultraplan_workers.pool().jobs.receipt(request_id)
            if kept is not None:
                return web.json_response(kept, status=200)

        pieces, error = parse_pieces(data)
        if error is not None:
            return web.json_response({"error": error}, status=400)
        # Unclear or not-yet-made projects become Deck cards, never a guess.
        deck = deck_writer_from_env() if cards_enabled() else None
        if deck is not None:
            pieces = [
                dataclasses.replace(p, card="new")
                if p.card is None and not os.path.isdir(p.folder)
                else p
                for p in pieces
            ]
        elif any(p.card for p in pieces):
            return web.json_response(
                {
                    "error": "Deck cards are off on this instance: put those pieces on the "
                    "Deck yourself (plan-mode Deck tools) and send the rest",
                },
                status=400,
            )
        unknown = [p.folder for p in pieces if p.card is None and not os.path.isdir(p.folder)]
        if unknown:
            return web.json_response(
                {
                    "error": "unknown project folder: ask the owner on the Deck which project, "
                    "don't guess",
                    "folders": unknown,
                },
                status=400,
            )
        if self.settings_repo is None:
            return web.json_response({"error": "Ultraplan needs the settings store"}, status=503)
        sources = await load_sources(self.settings_repo, ultraplan)
        retold = [
            {"project": p.project, "missing": missing}
            for p in pieces
            if (missing := missing_excerpts(p.text, sources))
        ]
        if retold:
            return web.json_response(
                {
                    "error": "not word for word: copy their exact sentences, never retell. "
                    "These lines are not in their recent messages",
                    "pieces": retold,
                },
                status=422,
            )

        from ..cogs.claude_chat import ClaudeChatCog

        cog: ClaudeChatCog | None = self.bot.cogs.get("ClaudeChatCog")  # type: ignore[assignment]
        if cog is None and any(p.card is None for p in pieces):
            return web.json_response({"error": "ClaudeChatCog is not loaded"}, status=503)

        import discord as _discord

        async def thread_of(thread_id: int | None) -> _discord.Thread | None:
            if thread_id is None:
                return None
            found = self.bot.get_channel(thread_id)
            if found is None:
                with contextlib.suppress(Exception):
                    found = await self.bot.fetch_channel(thread_id)
            return found if isinstance(found, _discord.Thread) else None

        if request_id:
            # Checked again with no await before it: a duplicate sent at the same
            # moment gets this answer instead of posting the pieces twice.
            if request_id in self._ultraplan_receipts:
                return web.json_response(self._ultraplan_receipts[request_id], status=200)
            self._ultraplan_receipts[request_id] = {"status": "in_progress"}
        fixed = ultraplan_rules.current()
        sent_to = [p.folder for p in pieces if not p.card]
        if fixed is not None and sent_to:
            fixed.note_project(sent_to[-1])  # "undo" / bare "stop" mean this project now
        try:
            return await self._ultraplan_send(
                ultraplan, pieces, request_id, cog, thread_of, deck=deck
            )
        except BaseException:
            # Never leave the id "in progress": a retry must be able to send.
            if self._ultraplan_receipts.get(request_id or "") == {"status": "in_progress"}:
                self._ultraplan_receipts.pop(request_id or "", None)
            raise

    async def _ultraplan_send(
        self,
        ultraplan: int,
        pieces: list[Any],
        request_id: str | None,
        cog: Any,
        thread_of: Callable[[int | None], Awaitable[Any]],
        *,
        deck: Any = None,
    ) -> web.Response:
        """Deliver checked pieces (``ultraplan_route``'s second half).

        Card pieces go on Ultraplan's own Deck tab (its chat's folder) first and
        are never sent; the others go to their project's chat.
        """
        import discord as _discord

        sends = [piece for piece in pieces if not piece.card]
        from .. import project_channels

        for piece in sends:  # each project's channel back from 💤 PARKED first (9 Dec)
            await project_channels.unpark(cog, piece.folder)
        # Hidden workers on: each piece starts or feeds its project's worker, no thread.
        workers_on = self.ultraplan_workers.enabled()
        # Switch-over: only trial projects use workers, none after 'go back'.
        by_worker = [self.ultraplan_workers.takes(piece.folder) for piece in sends]

        targets: list[_discord.Thread | None] = []
        for piece, worker in zip(sends, by_worker, strict=True):
            if worker:
                targets.append(None)
                continue
            main = await find_main(self.settings_repo, self.session_repo, piece.folder)
            target = await thread_of(main)
            if target is None:
                # A chat Ultraplan opened has no stored turn yet; reuse it while open.
                opened_id = self._ultraplan_opened.get(piece.folder)
                record = (
                    await self.session_repo.get(opened_id)
                    if opened_id is not None and self.session_repo is not None
                    else None
                )
                if record is None or record.lifecycle_state == "open":
                    target = await thread_of(opened_id)
            targets.append(target)

        # A project with no chat opens in its own project channel when that is on;
        # only pieces without one need the default channel (which may be deleted).
        parents: list[_discord.TextChannel | None] = [
            None if target is not None or worker else await self._project_parent(cog, piece.folder)
            for piece, target, worker in zip(sends, targets, by_worker, strict=True)
        ]
        # The Ultraplan channel (CCDB_ULTRAPLAN_CHANNEL_ID) never gets a thread inside it.
        parents = [None if is_ultraplan_channel(getattr(p, "id", None)) else p for p in parents]
        channel: object = None
        if any(
            not worker and target is None and parent is None
            for target, parent, worker in zip(targets, parents, by_worker, strict=True)
        ):
            channel_id = self.default_channel_id or getattr(
                self.bot.get_channel(ultraplan), "parent_id", None
            )
            channel = self.bot.get_channel(int(channel_id)) if channel_id else None
            if isinstance(channel, _discord.TextChannel) and is_ultraplan_channel(channel.id):
                if request_id:
                    self._ultraplan_receipts.pop(request_id, None)
                return web.json_response(
                    {
                        "error": "no channel to open a project chat in: the Ultraplan "
                        "channel never gets threads; set a different default channel "
                        "or turn on project channels"
                    },
                    status=503,
                )
            if not isinstance(channel, _discord.TextChannel):
                if request_id:
                    self._ultraplan_receipts.pop(request_id, None)
                return web.json_response(
                    {"error": "no channel to open a project chat in"}, status=503
                )

        carded: dict[int, dict[str, object]] = {}
        card_at = [n for n, piece in enumerate(pieces) if piece.card]
        if card_at:
            own = await self.session_repo.get(ultraplan) if self.session_repo is not None else None
            folder = getattr(own, "working_dir", None)
            ids: list[str] = []
            if folder and deck is not None:
                # One card per project: a project whose new-project card already waits
                # gets these words on that card (or, with a yes, is started), not a second.
                route_key = int(time.time() * 1000)
                for n in [n for n in card_at if pieces[n].card == "new"]:
                    try:
                        merged = await self.ultraplan_sorters.merge_new(
                            folder, pieces[n].project, pieces[n].text, f"{route_key}-{n}"
                        )
                    except Exception:
                        logger.warning("Ultraplan: new-project card not checked", exc_info=True)
                        merged = None
                    if merged is not None:
                        card_at.remove(n)
                        carded[n] = {
                            "project": pieces[n].project,
                            "action": "card",
                            "card": "new",
                            "card_id": merged,
                        }
            if folder and deck is not None and card_at:
                try:
                    ids = await asyncio.to_thread(
                        deck.add_cards,
                        folder,
                        [build_card(pieces[n]) for n in card_at],
                        topic=CARDS_TOPIC,
                    )
                except DeckError:
                    logger.warning("Ultraplan could not put %d card(s) on the Deck", len(card_at))
            for slot, n in enumerate(card_at):
                piece = pieces[n]
                if slot < len(ids):
                    carded[n] = {
                        "project": piece.project,
                        "action": "card",
                        "card": piece.card,
                        "card_id": ids[slot],
                    }
                else:
                    carded[n] = {"project": piece.project, "action": "failed"}

        owner_id = getattr(self.bot, "owner_id", None)
        routed: list[dict[str, object]] = []
        handed: list[str | None] = []
        to_workers = [p for p, worker in zip(sends, by_worker, strict=True) if worker]
        if to_workers:
            # One saved sorter job: on disk before the first piece, resumed after a restart.
            handed = await self.ultraplan_workers.pool().deliver(
                request_id or f"route-{uuid.uuid4().hex}",
                [
                    {
                        "project": p.project,
                        "folder": p.folder,
                        "text": p.text,
                        "small": p.small,
                    }
                    for p in to_workers
                ],
            )
        states = iter(handed)
        for piece, target, parent, worker in zip(sends, targets, parents, by_worker, strict=True):
            if worker:
                state = next(states)
                if state is None:
                    routed.append(
                        {"project": piece.project, "folder": piece.folder, "action": "failed"}
                    )
                    continue
                routed.append(
                    {
                        "project": piece.project,
                        "folder": piece.folder,
                        "action": "worker",
                        "worker": state,
                    }
                )
                continue
            message = build_piece_message(text=piece.text, from_thread=ultraplan)
            if target is not None:
                asyncio.create_task(
                    cog.deliver_relayed_message(
                        target,
                        message,
                        interrupt=False,
                        display_text=message,
                        resume_latest=True,
                    )
                )
                routed.append(
                    {
                        "project": piece.project,
                        "folder": piece.folder,
                        "thread_id": str(target.id),
                        "action": "delivered",
                    }
                )
                continue
            home = parent or channel
            assert isinstance(home, _discord.TextChannel)
            try:
                opened = await cog.spawn_session(
                    home,
                    message,
                    thread_name=with_mode(piece.project, "plan"),
                    working_dir=piece.folder,
                    invite_user_id=owner_id if isinstance(owner_id, int) else None,
                    project_channel=True,
                )
            except Exception:
                logger.exception("Ultraplan could not open a chat for %s", piece.project)
                routed.append(
                    {"project": piece.project, "folder": piece.folder, "action": "failed"}
                )
                continue
            self._ultraplan_opened[piece.folder] = int(opened.id)
            with contextlib.suppress(Exception):
                await VoiceTagger(
                    self.bot, self.settings_repo, session_repo=self.session_repo
                ).tag_thread(opened)
            routed.append(
                {
                    "project": piece.project,
                    "folder": piece.folder,
                    "thread_id": str(opened.id),
                    "action": "opened",
                }
            )

        sent = iter(routed)
        routed = [carded[n] if n in carded else next(sent) for n in range(len(pieces))]
        failed = any(item["action"] == "failed" for item in routed)
        result: dict[str, object] = {"status": "partly failed" if failed else "routed"}
        result["pieces"] = routed
        if carded:
            result["cards"] = [item["card_id"] for item in routed if item["action"] == "card"]
        if failed:
            result["error"] = "send the failed pieces again alone, with a new request_id"
        if request_id:
            # Kept even when a piece failed, so a same-id retry never doubles the rest.
            self._ultraplan_receipts[request_id] = result
            if workers_on:
                self.ultraplan_workers.pool().jobs.set_receipt(request_id, result)
            while len(self._ultraplan_receipts) > 200:
                self._ultraplan_receipts.pop(next(iter(self._ultraplan_receipts)))
        # Only counts are logged: the words are their, not the log's.
        logger.info("Ultraplan routed %d piece(s) from thread %s", len(routed), ultraplan)
        return web.json_response(result, status=502 if failed else 202)

    async def deliver_spoken_message(self, request: web.Request) -> web.Response:
        """POST /api/threads/{thread_id}/spoken — the user said this out loud.

        A voice companion transcribes its owner and posts the utterance here.
        The receiving session must read it as its human's own instruction, so
        this is deliberately *not* ``/api/threads/{id}/message``: that endpoint
        stamps every message "NOT from your human" and rate-limits a sender to
        one message per pair per minute, both correct for agents talking to
        each other and both wrong for a person mid-sentence.

        Body (JSON):
            text: What they said, already transcribed.
            speaker_id: Who said it. Required whenever the bot has an owner
                configured, and must be that owner — a shared voice room means
                anyone present is transcribed, and only one of them may steer
                a session.
            source: Transcription surface. ``voice`` (default) today.
            mode: ``queue`` (default) waits for the running turn; ``interrupt``
                SIGINTs it, for "stop, that is the wrong file".

        Returns 202 when delivered, 403 when the speaker is not the owner,
        404 for unknown threads.
        """
        try:
            thread_id = int(request.match_info["thread_id"])
        except (ValueError, KeyError):
            return web.json_response({"error": "Invalid thread_id"}, status=400)

        try:
            data = await request.json()
        except json.JSONDecodeError:
            return web.json_response({"error": "Invalid JSON"}, status=400)
        if not isinstance(data, dict):
            return web.json_response({"error": "JSON body must be an object"}, status=400)

        text = str(data.get("text") or "").strip()
        if not text:
            return web.json_response({"error": "text is required"}, status=400)
        if len(text) > MAX_SPOKEN_TEXT_CHARS:
            return web.json_response(
                {"error": f"text must be at most {MAX_SPOKEN_TEXT_CHARS} characters"},
                status=400,
            )

        source = str(data.get("source") or VOICE).lower()
        if source not in VALID_SOURCES:
            return web.json_response(
                {"error": f"source must be one of {', '.join(VALID_SOURCES)}"}, status=400
            )

        mode = str(data.get("mode") or MODE_QUEUE).lower()
        if mode not in VALID_MODES:
            return web.json_response(
                {"error": f"mode must be one of {', '.join(VALID_MODES)}"}, status=400
            )

        # Everyone in a voice room is transcribed; only the owner may act.
        owner_id = getattr(self.bot, "owner_id", None)
        if isinstance(owner_id, int):
            try:
                speaker_id = int(data["speaker_id"])
            except (KeyError, TypeError, ValueError):
                return web.json_response(
                    {"error": "speaker_id is required (integer) when an owner is configured"},
                    status=403,
                )
            if speaker_id != owner_id:
                return web.json_response(
                    {"error": "Only the configured owner may drive a session by voice"},
                    status=403,
                )

        from ..cogs.claude_chat import ClaudeChatCog

        cog: ClaudeChatCog | None = self.bot.cogs.get("ClaudeChatCog")  # type: ignore[assignment]
        if cog is None:
            return web.json_response({"error": "ClaudeChatCog is not loaded"}, status=503)

        import discord as _discord

        thread = self.bot.get_channel(thread_id)
        if thread is None:
            try:
                thread = await self.bot.fetch_channel(thread_id)
            except Exception as exc:
                return web.json_response({"error": str(exc)}, status=404)
        if not isinstance(thread, _discord.Thread):
            return web.json_response({"error": "Target must be a thread"}, status=400)

        request_id = data.get("request_id")
        if request_id is not None and (
            not isinstance(request_id, str) or not _SPOKEN_REQUEST_ID_RE.fullmatch(request_id)
        ):
            return web.json_response({"error": "invalid request_id"}, status=400)
        if request_id:
            fingerprint = payload_hash(
                thread_id=str(thread_id),
                speaker_id=str(data.get("speaker_id") or ""),
                text=text,
                mode=mode,
                source=source,
            )
            receipt, created = await self.spoken_receipts.reserve(
                request_id, str(thread_id), fingerprint
            )
            if receipt.thread_id != str(thread_id) or receipt.payload_hash != fingerprint:
                return web.json_response(
                    {"error": "request_id already belongs to different input"}, status=409
                )
            if not created:
                return web.json_response(receipt.public(), status=200)

        prompt = build_spoken_prompt(text=text, source=source)

        async def deliver() -> None:
            try:
                if request_id:
                    await cog.deliver_relayed_message(
                        thread,
                        prompt,
                        interrupt=mode == MODE_INTERRUPT,
                        posted_sink=partial(self.spoken_receipts.mark_posted, request_id),
                    )
                else:
                    await cog.deliver_relayed_message(
                        thread, prompt, interrupt=mode == MODE_INTERRUPT
                    )
            except Exception:
                logger.exception("Spoken request delivery failed for thread %s", thread_id)
                if request_id:
                    await self.spoken_receipts.mark_failed(
                        request_id, "delivery failed or incomplete"
                    )

        asyncio.create_task(deliver())
        # The words themselves are never logged: a live microphone is the one
        # input where an operator has not chosen what the log will contain.
        logger.info(
            "Spoken message accepted for thread %s (source=%s, mode=%s, chars=%s)",
            str(thread_id).replace("\r", "").replace("\n", ""),
            str(source).replace("\r", "").replace("\n", ""),
            str(mode).replace("\r", "").replace("\n", ""),
            len(text),
        )
        return web.json_response(
            {
                "status": "accepted",
                "thread_id": str(thread_id),
                "mode": mode,
                "source": source,
                "request_id": request_id,
            },
            status=202,
        )

    async def get_spoken_receipt(self, request: web.Request) -> web.Response:
        """Read the receipt for one exact target; polling has no side effects."""
        thread_id = request.match_info.get("thread_id", "")
        request_id = request.match_info.get("request_id", "")
        if not thread_id.isdigit() or not _SPOKEN_REQUEST_ID_RE.fullmatch(request_id):
            return web.json_response({"error": "invalid receipt identity"}, status=400)
        receipt = await self.spoken_receipts.get(request_id)
        if receipt is None or receipt.thread_id != thread_id:
            return web.json_response({"error": "receipt not found"}, status=404)
        return web.json_response(receipt.public())

    async def stop_thread_turn(self, request: web.Request) -> web.Response:
        """Stop only the named active turn on an explicit owner voice request."""
        raw_thread_id = request.match_info.get("thread_id", "")
        if not raw_thread_id.isdigit():
            return web.json_response({"error": "invalid thread_id"}, status=400)
        owner_id = getattr(self.bot, "owner_id", None)
        if not isinstance(owner_id, int):
            return web.json_response({"error": "owner is not configured"}, status=503)
        try:
            body = await request.json()
        except (json.JSONDecodeError, ValueError):
            return web.json_response({"error": "invalid JSON"}, status=400)
        if not isinstance(body, dict) or str(body.get("speaker_id") or "") != str(owner_id):
            return web.json_response({"error": "only the owner may stop a turn"}, status=403)

        import discord as _discord

        thread_id = int(raw_thread_id)
        thread = self.bot.get_channel(thread_id)
        if thread is None:
            try:
                thread = await self.bot.fetch_channel(thread_id)
            except Exception:
                return web.json_response({"error": "thread not found"}, status=404)
        if not isinstance(thread, _discord.Thread):
            return web.json_response({"error": "target must be a thread"}, status=400)
        cog: Any = self.bot.cogs.get("ClaudeChatCog")
        if cog is None:
            return web.json_response({"error": "ClaudeChatCog is not loaded"}, status=503)
        stopped = await cog.stop_turn(thread_id)
        return web.json_response(
            {"thread_id": raw_thread_id, "status": "stopped" if stopped else "idle"}
        )

    async def get_thread_runtime(self, request: web.Request) -> web.Response:
        """GET /api/threads/{thread_id}/runtime — which agent answers here."""
        if self.backend_settings is None:
            return web.json_response({"error": "backend_settings is not configured"}, status=503)
        try:
            thread_id = int(request.match_info["thread_id"])
        except (ValueError, KeyError):
            return web.json_response({"error": "Invalid thread_id"}, status=400)

        backend = await self.backend_settings.current_backend(thread_id)
        return web.json_response(
            {
                "thread_id": thread_id,
                "backend": backend,
                "model": await self.backend_settings.current_model(backend, thread_id),
                "backends": list(ALL_BACKENDS),
            }
        )

    async def set_thread_runtime(self, request: web.Request) -> web.Response:
        """POST /api/threads/{thread_id}/runtime — switch this thread's agent.

        The write side of ``/backend`` and ``/model`` for a surface that has no
        slash commands. It writes through ``BackendSettings``, the same store
        those commands use, so voice and Discord cannot disagree about which
        agent a thread is on.

        Body (JSON), both optional but at least one required:
            backend: One of ``claude``, ``codex``, ``local``, ``dsh``, ``agui``.
            model: Free text — the model names are not a closed set, and a
                validating allowlist here would go stale on every model launch
                (see Key Design Decision 11).

        A change applies to the thread's *next* turn; a turn already running
        keeps the agent it started with.
        """
        if self.backend_settings is None:
            return web.json_response({"error": "backend_settings is not configured"}, status=503)
        try:
            thread_id = int(request.match_info["thread_id"])
        except (ValueError, KeyError):
            return web.json_response({"error": "Invalid thread_id"}, status=400)
        try:
            data = await request.json()
        except json.JSONDecodeError:
            return web.json_response({"error": "Invalid JSON"}, status=400)
        if not isinstance(data, dict):
            return web.json_response({"error": "JSON body must be an object"}, status=400)

        backend = data.get("backend")
        model = data.get("model")
        if backend is None and model is None:
            return web.json_response({"error": "backend or model is required"}, status=400)

        if backend is not None:
            backend = str(backend).strip().lower()
            if backend not in ALL_BACKENDS:
                return web.json_response(
                    {"error": f"backend must be one of {', '.join(ALL_BACKENDS)}"}, status=400
                )

        if model is not None:
            model = str(model).strip()
            if not model or len(model) > 100:
                return web.json_response(
                    {"error": "model must be a non-blank string of at most 100 characters"},
                    status=400,
                )

        if backend is not None:
            await self.backend_settings.set_backend(backend, thread_id=thread_id)

        # A model belongs to a backend, so a model-only change applies to
        # whichever backend the thread is on now — that is what "use sonnet
        # here" means when nobody mentioned a backend.
        effective = backend or await self.backend_settings.current_backend(thread_id)
        if model is not None:
            await self.backend_settings.set_model(effective, model, thread_id=thread_id)

        logger.info(
            "Thread %s runtime set: backend=%s model=%s",
            str(thread_id).replace("\r", "").replace("\n", ""),
            str(effective).replace("\r", "").replace("\n", ""),
            str(model).replace("\r", "").replace("\n", ""),
        )
        return web.json_response(
            {
                "status": "set",
                "thread_id": thread_id,
                "backend": effective,
                "model": await self.backend_settings.current_model(effective, thread_id),
                "applies": "next turn",
            }
        )

    async def _relay_to_thread(
        self,
        *,
        thread_id: int,
        data: object,
        response_extra: dict[str, object] | None = None,
    ) -> web.Response:
        if not isinstance(data, dict):
            return web.json_response({"error": "JSON body must be an object"}, status=400)

        text = str(data.get("text") or "").strip()
        if not text:
            return web.json_response({"error": "text is required"}, status=400)
        if len(text) > _MAX_RELAY_TEXT_CHARS * _MAX_RELAY_PARTS:
            limit = _MAX_RELAY_TEXT_CHARS * _MAX_RELAY_PARTS
            return web.json_response(
                {"error": f"text must be at most {limit} characters; put more in a file"},
                status=400,
            )

        try:
            from_thread = int(data["from_thread"])
        except (KeyError, TypeError, ValueError):
            return web.json_response({"error": "from_thread is required (integer)"}, status=400)

        mode = str(data.get("mode") or MODE_QUEUE).lower()
        if mode not in VALID_MODES:
            return web.json_response(
                {"error": f"mode must be one of {', '.join(VALID_MODES)}"}, status=400
            )

        try:
            hop = int(data.get("hop", 0))
        except (TypeError, ValueError):
            return web.json_response({"error": "hop must be an integer"}, status=400)

        # A thread that handed off is closed: deliver to its newest part instead
        # of reopening it (a helper's brief still carries the old address).
        redirected_from: int | None = None
        if self.settings_repo is not None:
            from ..session_family import latest_part

            try:
                newest = await latest_part(self.settings_repo, thread_id)
            except Exception:
                logger.warning("could not look up thread %s's newest part", thread_id)
                newest = thread_id
            if newest != thread_id:
                redirected_from, thread_id = thread_id, newest

        # A thread's message to itself is a wake-up (a restart script, or an old
        # part's address): queued only, never an interrupt, rate-limited by the guard.
        wake = from_thread == thread_id
        now = time.monotonic()
        wide = from_thread in {ultraplan_thread_id(), old_thread_id()}
        refusal = (
            "A wake-up a thread sends itself is queued only (mode=queue)"
            if wake and mode == MODE_INTERRUPT
            else self.relay_guard.check(
                from_thread=from_thread,
                to_thread=thread_id,
                hop=hop,
                now=now,
                **({"max_messages": ULTRAPLAN_MAX_MESSAGES_PER_WINDOW} if wide else {}),
            )
        )
        if refusal is not None:
            logger.info("Relay refused (%s → %s): %s", from_thread, thread_id, refusal)
            return web.json_response({"error": refusal}, status=429)
        # Counted in the same step as the check (no await in between): the lookups
        # below are awaited, and a second request arriving meanwhile must already see
        # this one. Taken back if this message is not delivered after all.
        previous = self.relay_guard.reserve(from_thread=from_thread, to_thread=thread_id, now=now)
        delivered = False
        try:
            response = await self._deliver_admitted_relay(
                thread_id=thread_id,
                text=text,
                from_thread=from_thread,
                hop=hop,
                mode=mode,
                wake=wake,
                redirected_from=redirected_from,
                response_extra=response_extra,
            )
            delivered = response.status == 202
            return response
        finally:
            if not delivered:
                self.relay_guard.release(
                    from_thread=from_thread, to_thread=thread_id, now=now, previous=previous
                )

    async def _deliver_admitted_relay(
        self,
        *,
        thread_id: int,
        text: str,
        from_thread: int,
        hop: int,
        mode: str,
        wake: bool,
        redirected_from: int | None,
        response_extra: dict[str, object] | None,
    ) -> web.Response:
        """Deliver a relay the guard already admitted and counted; 202 = delivered."""
        from ..cogs.claude_chat import ClaudeChatCog, gone_chat_text, relay_gone_named

        cog: ClaudeChatCog | None = self.bot.cogs.get("ClaudeChatCog")  # type: ignore[assignment]
        if cog is None:
            return web.json_response({"error": "ClaudeChatCog is not loaded"}, status=503)

        meta = await self._thread_metadata(thread_id)
        if (meta or {}).get("hidden") is True:
            return await self._relay_to_hidden_helper(
                cog, thread_id=thread_id, text=text, from_thread=from_thread, hop=hop
            )

        import discord as _discord

        thread = self.bot.get_channel(thread_id)
        if thread is None:
            try:
                thread = await self.bot.fetch_channel(thread_id)
            except _discord.NotFound as exc:
                if not relay_gone_named():
                    return web.json_response({"error": str(exc)}, status=404)
                gone = gone_chat_text(await self._gone_chat_name(thread_id, meta), thread_id)
                logger.warning("Relay from thread %s not delivered: %s", from_thread, gone)
                return web.json_response({"error": gone}, status=404)
            except Exception as exc:
                return web.json_response({"error": str(exc)}, status=404)
        if not isinstance(thread, _discord.Thread):
            return web.json_response({"error": "Target must be a thread"}, status=400)

        if wake:
            prompt = build_wake_prompt(text=text)
            display = f"⏰ **Wake-up** (a script or an earlier turn of this chat):\n{text}"
        else:
            prompt = build_relay_prompt(text=text, from_thread=from_thread, hop=hop)
            # The thread shows who sent it (its title) and the words, not the wrapper.
            sender = self.bot.get_channel(from_thread)
            sender_name = getattr(sender, "name", None) if sender is not None else None
            display = relay_display_text(
                text=text,
                sender_name=_discord.utils.escape_markdown(sender_name)
                if isinstance(sender_name, str)
                else None,
                from_thread=from_thread,
            )

        # Run in the background so the sender is not blocked for the length of
        # the receiver's turn.
        asyncio.create_task(
            cog.deliver_relayed_message(
                thread, prompt, interrupt=mode == MODE_INTERRUPT, display_text=display
            )
        )
        logger.info(
            "Relayed message: thread %s → thread %s (mode=%s, hop=%s)",
            str(from_thread).replace("\r", "").replace("\n", ""),
            str(thread_id).replace("\r", "").replace("\n", ""),
            str(mode).replace("\r", "").replace("\n", ""),
            str(hop).replace("\r", "").replace("\n", ""),
        )
        return web.json_response(
            {
                "status": "delivered",
                **(response_extra or {}),
                **({"redirected_from": redirected_from} if redirected_from else {}),
                "thread_id": thread_id,
                "mode": mode,
                "hop": hop,
            },
            status=202,
        )

    async def _gone_chat_name(self, thread_id: int, meta: dict[str, Any] | None) -> str | None:
        """What a deleted chat was called: its spawn title, else its project folder."""
        title = (meta or {}).get("title")
        if isinstance(title, str) and title.strip():
            return title
        record = await self.session_repo.get(thread_id) if self.session_repo else None
        folder = getattr(record, "working_dir", None)
        if not isinstance(folder, str) or not folder:
            return None
        return Path(folder).name or None

    def _require_claims_repo(self) -> web.Response | None:
        """Return a 503 response if claims_repo is not configured."""
        if self.claims_repo is None:
            return web.json_response(
                {"error": "claims_repo is not configured"},
                status=503,
            )
        return None

    def _claim_json(self, claim: object) -> dict[str, object]:
        """Serialize a Claim, annotating the holder so 409s are actionable."""
        thread_id = getattr(claim, "thread_id", None)
        return {
            "resource": getattr(claim, "resource", None),
            "thread_id": thread_id,
            "note": getattr(claim, "note", None),
            "created_at": getattr(claim, "created_at", None),
            "expires_at": getattr(claim, "expires_at", None),
            "holder_state": (
                STATE_RUNNING if thread_id in self._running_thread_ids() else STATE_HISTORY
            ),
            "holder_thread_name": self._thread_names({thread_id}).get(thread_id)
            if isinstance(thread_id, int)
            else None,
        }

    async def create_claim(self, request: web.Request) -> web.Response:
        """POST /api/claims — claim a resource, or learn who already holds it.

        The cheap half of cross-session coordination: no LLM round trip, no
        negotiation.  A session claims what it is about to work on; a second
        session asking for the same thing gets 409 and steps aside before doing
        any work.  Claims are advisory and expire.

        Body (JSON):
            resource: Free-form name agreed by convention, e.g. ``repo:ccdb``,
                ``repo:ccdb#issue-123``, ``file:claude_discord/bot.py``.
            thread_id: The claiming session's Discord thread ID.
            ttl_seconds: Optional lifetime (default 2h, max 24h).
            note: Optional human-readable intent shown to whoever collides.

        Returns 201 when acquired or renewed, 409 when another live thread
        holds it (body carries the holder, its state and its note).
        """
        if err := self._require_claims_repo():
            return err
        try:
            data = await request.json()
        except json.JSONDecodeError:
            return web.json_response({"error": "Invalid JSON"}, status=400)

        from ..database.claims_repo import (
            DEFAULT_TTL_SECONDS,
            MAX_NOTE_LENGTH,
            MAX_RESOURCE_LENGTH,
            normalize_resource,
        )

        resource = normalize_resource(data.get("resource"))
        if not resource:
            return web.json_response({"error": "resource is required"}, status=400)
        if len(resource) > MAX_RESOURCE_LENGTH:
            return web.json_response(
                {"error": f"resource must be at most {MAX_RESOURCE_LENGTH} characters"},
                status=400,
            )

        try:
            thread_id = int(data["thread_id"])
        except (KeyError, TypeError, ValueError):
            return web.json_response({"error": "thread_id is required (integer)"}, status=400)

        try:
            ttl_seconds = int(data.get("ttl_seconds", DEFAULT_TTL_SECONDS))
        except (TypeError, ValueError):
            return web.json_response({"error": "ttl_seconds must be an integer"}, status=400)

        note = data.get("note")
        note = str(note)[:MAX_NOTE_LENGTH] if note else None

        acquired, claim = await self.claims_repo.acquire(  # type: ignore[union-attr]
            resource, thread_id, ttl_seconds=ttl_seconds, note=note
        )
        if not acquired:
            logger.info(
                "Claim denied: %s wanted by thread %s, held by thread %s",
                resource.replace("\r", "").replace("\n", ""),
                str(thread_id).replace("\r", "").replace("\n", ""),
                str(claim.thread_id).replace("\r", "").replace("\n", ""),
            )
            return web.json_response(
                {"status": "held", "claim": self._claim_json(claim)},
                status=409,
            )
        return web.json_response(
            {"status": "acquired", "claim": self._claim_json(claim)},
            status=201,
        )

    async def list_claims(self, request: web.Request) -> web.Response:
        """GET /api/claims — list live claims.

        Query params:
            resource: Exact resource name to look up (optional).
        """
        if err := self._require_claims_repo():
            return err

        from ..database.claims_repo import normalize_resource

        raw = request.rel_url.query.get("resource")
        resource = normalize_resource(raw) if raw else None
        claims = await self.claims_repo.list_active(resource)  # type: ignore[union-attr]
        return web.json_response({"claims": [self._claim_json(c) for c in claims]})

    async def delete_claim(self, request: web.Request) -> web.Response:
        """DELETE /api/claims?resource=X&thread_id=Y[&force=true] — release a claim.

        A session releases what it finished.  ``force=true`` lets a session take
        over a resource pinned by a peer that is no longer running (the 409 body
        from ``POST /api/claims`` reports the holder's state, which is how a
        caller justifies forcing).
        """
        if err := self._require_claims_repo():
            return err

        from ..database.claims_repo import normalize_resource

        resource = normalize_resource(request.rel_url.query.get("resource"))
        if not resource:
            return web.json_response({"error": "resource is required"}, status=400)

        force = request.rel_url.query.get("force", "").lower() in ("1", "true", "yes")
        raw_thread = request.rel_url.query.get("thread_id")
        thread_id = 0
        if raw_thread:
            try:
                thread_id = int(raw_thread)
            except ValueError:
                return web.json_response({"error": "thread_id must be an integer"}, status=400)
        elif not force:
            return web.json_response(
                {"error": "thread_id is required unless force=true"}, status=400
            )

        released = await self.claims_repo.release(  # type: ignore[union-attr]
            resource, thread_id, force=force
        )
        if not released:
            return web.json_response(
                {"error": "No matching claim (not held, expired, or held by another thread)"},
                status=404,
            )
        return web.json_response({"status": "released", "resource": resource})

    def _require_session_repo(self) -> web.Response | None:
        """Return a 503 response if session_repo is not configured."""
        if self.session_repo is None:
            return web.json_response(
                {"error": "session_repo is not configured"},
                status=503,
            )
        return None

    def _running_thread_ids(self) -> set[int]:
        """Threads with a Claude turn in flight right now.

        Two independent signals agree in practice: the SessionRegistry (entry
        exists only between turn start and turn end) and ClaudeChatCog's live
        runner map.  Their union is used so a session is never reported idle
        while it is actually working.  ``isinstance`` guards keep MagicMock
        bots (tests, embedded setups) from producing junk.
        """
        from ..concurrency import SessionRegistry

        running: set[int] = set()

        registry = getattr(self.bot, "session_registry", None)
        if isinstance(registry, SessionRegistry):
            running.update(s.thread_id for s in registry.list_active())

        cog = self.bot.cogs.get("ClaudeChatCog") if hasattr(self.bot, "cogs") else None
        active_runners = getattr(cog, "_active_runners", None)
        if isinstance(active_runners, dict):
            running.update(int(tid) for tid in active_runners)

        return running

    def _active_sessions(self) -> list:
        """Registry entries describing what each live session is doing."""
        from ..concurrency import SessionRegistry

        registry = getattr(self.bot, "session_registry", None)
        if isinstance(registry, SessionRegistry):
            return registry.list_active()
        return []

    # ------------------------------------------------------------------
    # Shared project catalog — the one query surface every harness uses
    # ------------------------------------------------------------------

    async def list_projects(self, request: web.Request) -> web.Response:
        """GET /api/projects — bounded list/search of this computer's catalog.

        Query: ``q`` (name substring, may carry an owner phrase), ``owner``,
        ``limit`` (1..MAX_QUERY_LIMIT), ``refresh`` (``1``/``0``) and, for a
        personal view, both ``guild_id`` and ``user_id``. Answers with project
        metadata (identity, label, availability, actions) plus root
        availability. A remote or unknown owner yields no projects — reaching
        another computer is the handoff subsystem's job, not a directory
        listing's.
        """
        catalog = self.project_catalog
        if catalog is None:
            return web.json_response({"error": "project catalog is not configured"}, status=503)
        params = request.query
        try:
            text = _catalog_text(params.get("q", ""), field="q", required=False)
            owner = _catalog_owner(params.get("owner"))
            limit = _catalog_limit(params.get("limit"))
            refresh = _catalog_flag(params.get("refresh"), field="refresh")
            guild_id, user_id = _catalog_user(params.get("guild_id"), params.get("user_id"))
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)

        listing = await catalog.list_projects(
            guild_id, user_id, query=text, owner=owner, limit=limit, refresh=refresh
        )
        return web.json_response(
            {
                "computer": catalog.local_qualifier,
                "projects": [entry_to_dict(entry) for entry in listing.entries],
                "roots": [_root_status_to_dict(status) for status in listing.roots],
                "truncated": listing.truncated,
            }
        )

    async def resolve_project(self, request: web.Request) -> web.Response:
        """POST /api/projects/resolve — one typed resolution for one request.

        Body: ``{"text": "...", "owner": "..."}`` (owner optional). The answer
        is one of ``local_available`` (with the canonical path),
        ``local_unavailable``, ``remote_target`` (owner-qualified, deliberately
        path-free), ``ambiguous_owner`` (ask, never guess) or ``no_match``.
        """
        catalog = self.project_catalog
        if catalog is None:
            return web.json_response({"error": "project catalog is not configured"}, status=503)
        try:
            data = await request.json()
        except json.JSONDecodeError:
            return web.json_response({"error": "Invalid JSON"}, status=400)
        if not isinstance(data, dict):
            return web.json_response({"error": "JSON body must be an object"}, status=400)
        try:
            text = _catalog_text(data.get("text"), field="text", required=True)
            owner = _catalog_owner(data.get("owner"))
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        result = await catalog.resolve(text, owner=owner)
        return web.json_response(resolution_to_dict(result))

    async def get_project(self, request: web.Request) -> web.Response:
        """GET /api/projects/{key} — revalidate one identity this computer issued.

        404 for a key this computer never issued (another computer, an unknown
        root, a malformed key). A known project whose folder is gone or which
        resolves outside its root is answered with its availability and
        ``working_directory: null`` — a caller cannot bind what is not there.
        """
        catalog = self.project_catalog
        if catalog is None:
            return web.json_response({"error": "project catalog is not configured"}, status=503)
        key = request.match_info.get("key", "")
        if len(key) > _CATALOG_KEY_MAX:
            return web.json_response({"error": "key is too long"}, status=400)
        project = await catalog.find(key)
        if project is None:
            return web.json_response({"error": "unknown catalog project"}, status=404)
        payload = project_to_dict(project)
        directory = project.working_directory
        payload["working_directory"] = str(directory) if directory is not None else None
        payload["locally_verified"] = True
        return web.json_response(payload)

    async def project_lookup(self, request: web.Request) -> web.Response:
        """POST /api/project-lookup — spawn a read-only worker in the owner's projects root."""
        try:
            data = await request.json()
        except json.JSONDecodeError:
            return web.json_response({"error": "Invalid JSON"}, status=400)
        if not isinstance(data, dict):
            return web.json_response({"error": "JSON body must be an object"}, status=400)

        query = str(data.get("text") or data.get("query") or "").strip()
        if not query:
            return web.json_response({"error": "text or query is required"}, status=400)

        try:
            # Same precedence as the Discord-envelope path: configuration first,
            # the runner's working directory only when nothing is configured.
            project_root = resolve_project_lookup_root(fallback=self.working_dir)
        except ValueError:
            # The caller is remote; the path we looked at stays in the log.
            logger.warning("project lookup root is not usable", exc_info=True)
            return web.json_response(
                {"error": "project lookup root is not configured or not a directory"},
                status=503,
            )

        raw_from_thread = data.get("from_thread")
        from_thread: int | None = None
        if raw_from_thread is not None:
            try:
                from_thread = int(raw_from_thread)
            except (TypeError, ValueError):
                return web.json_response({"error": "from_thread must be an integer"}, status=400)

        raw_channel_id = data.get("channel_id") or self.default_channel_id
        if not raw_channel_id:
            return web.json_response({"error": "No channel specified"}, status=400)
        try:
            channel_id = int(raw_channel_id)
        except (TypeError, ValueError):
            return web.json_response({"error": "channel_id must be an integer"}, status=400)

        from ..cogs.claude_chat import ClaudeChatCog  # avoid circular import at module level

        cog: ClaudeChatCog | None = self.bot.cogs.get("ClaudeChatCog")  # type: ignore[assignment]
        if cog is None:
            return web.json_response({"error": "ClaudeChatCog is not loaded"}, status=503)

        import discord as _discord

        raw = self.bot.get_channel(channel_id)
        if raw is None:
            try:
                raw = await self.bot.fetch_channel(channel_id)
            except Exception:
                logger.warning("could not fetch channel %s", channel_id, exc_info=True)
                return web.json_response({"error": "channel could not be fetched"}, status=500)
        if not isinstance(raw, _discord.TextChannel):
            return web.json_response(
                {"error": "Channel must be a text channel that supports threads"},
                status=400,
            )

        from_agent = data.get("from_agent")
        if from_agent is not None and not isinstance(from_agent, str):
            return web.json_response({"error": "from_agent must be a string"}, status=400)
        thread_name = data.get("thread_name")
        if thread_name is not None and not isinstance(thread_name, str):
            return web.json_response({"error": "thread_name must be a string"}, status=400)

        prompt = build_project_lookup_prompt(
            query=query,
            project_root=project_root,
            from_agent=from_agent,
            from_thread=from_thread,
        )
        lookup_backend, lookup_model = project_lookup_harness()
        worker_thread_holder: dict[str, Any] = {}

        async def _project_lookup_result_sink(
            text: str | None,
            error: str | None,
        ) -> None:
            if from_thread is None:
                return
            await self._send_project_lookup_result(
                thread_id=from_thread,
                text=text,
                error=error,
            )
            worker_thread = worker_thread_holder.get("thread")
            if worker_thread is not None:
                await self._close_project_lookup_worker(worker_thread, cog)

        try:
            thread = await cog.spawn_session(
                raw,
                prompt,
                thread_name=thread_name or project_lookup_thread_name(query),
                auto_start=True,
                working_dir=project_root,
                result_sink=_project_lookup_result_sink if from_thread is not None else None,
                backend=lookup_backend,
                model=lookup_model,
                read_only=True,  # a lookup never edits: enforced in argv, not by the prompt
            )
        except Exception:
            logger.exception("project lookup spawn_session failed")
            return web.json_response({"error": "project lookup worker could not start"}, status=500)
        worker_thread_holder["thread"] = thread

        logger.info("Spawned project lookup worker in thread %s (%s)", thread.id, thread.name)
        return web.json_response(
            {
                "status": "spawned",
                "thread_id": str(thread.id),
                "thread_name": thread.name,
                "working_dir": project_root,
            },
            status=201,
        )

    async def _close_project_lookup_worker(self, worker_thread: Any, cog: Any) -> None:
        """Close the finished lookup worker's session, not just its thread.

        A bare archive left the row open: a ghost session holding a spoken tag.
        The lifecycle service closes the row on the workflow's authority and
        archives the thread unlocked. Only a thread with no session row (or no
        lifecycle service) falls back to the plain archive it always had.
        """
        lifecycle = self.lifecycle or getattr(cog, "lifecycle", None)
        if isinstance(lifecycle, SessionLifecycleService):
            try:
                outcome = await lifecycle.close(
                    int(worker_thread.id),
                    CloseAuthorization.from_workflow("project-lookup", close_on_done=True),
                )
            except Exception:
                logger.warning(
                    "Could not close project lookup worker %s", worker_thread.id, exc_info=True
                )
                return
            if outcome.state is not CloseState.NO_SESSION:
                return
        if hasattr(worker_thread, "edit") and not thread_is_archived(worker_thread):
            with contextlib.suppress(Exception):
                await worker_thread.edit(archived=True, reason="project lookup completed")

    async def _send_project_lookup_result(
        self,
        *,
        thread_id: int,
        text: str | None,
        error: str | None,
    ) -> None:
        target: Any = self.bot.get_channel(thread_id)
        if target is None:
            with contextlib.suppress(Exception):
                target = await self.bot.fetch_channel(thread_id)
        if target is None or not hasattr(target, "send"):
            logger.warning("Project lookup result target %s is not reachable", thread_id)
            return
        if not await may_post_unsolicited(target):
            # The requester put that conversation away; a post would reopen it.
            logger.info("Project lookup result not posted: thread %s is archived", thread_id)
            return

        if error:
            message = f"⚠️ HomePC project lookup failed\n\n{error}"
        else:
            body = text or "The lookup finished with no text."
            message = f"✅ HomePC project lookup result\n\n{body}"
        for start in range(0, len(message), 1900):  # Discord's 2,000-character limit
            await target.send(message[start : start + 1900])

    async def list_sessions(self, request: web.Request) -> web.Response:
        """GET /api/sessions — what every other Claude session is doing.

        Lets a session discover its peers before touching a shared repository:
        which threads are alive, where they are working, and what they last
        announced in the AI Lounge. This also maintains spoken tags and titles;
        use the session_snapshot endpoint for a read-only snapshot.

        Query params:
            limit: Max persisted sessions to consider (default 20, max 100).
                   Live sessions are always included regardless of this cap.
            state: ``running``, ``queued``, or ``history`` to filter execution state.
            exclude_thread: Thread ID to omit (typically the caller's own).
        """
        if err := self._require_session_repo():
            return err

        try:
            raw_limit = request.rel_url.query.get("limit", str(_DEFAULT_SESSION_LIMIT))
            limit = max(1, min(_MAX_SESSION_LIMIT, int(raw_limit)))
        except ValueError:
            return web.json_response({"error": "limit must be an integer"}, status=400)

        exclude_raw = request.rel_url.query.get("exclude_thread")
        exclude_thread: int | None = None
        if exclude_raw:
            try:
                exclude_thread = int(exclude_raw)
            except ValueError:
                return web.json_response({"error": "exclude_thread must be an integer"}, status=400)

        records = await self.session_repo.list_all(limit=limit)  # type: ignore[union-attr]
        lounge_messages = (
            await self.lounge_repo.get_recent(limit=_LOUNGE_LOOKBACK)
            if self.lounge_repo is not None
            else []
        )

        active = self._active_sessions()
        thread_ids = {r.thread_id for r in records} | {s.thread_id for s in active}
        views = build_session_views(
            records=records,
            active=active,
            running_thread_ids=self._running_thread_ids(),
            lounge_messages=lounge_messages,
            thread_names=self._thread_names(thread_ids),
        )
        # Spoken tags are assigned over the ordered view, so the threads most
        # likely to be spoken to get the earliest letters. Done after the merge
        # because that order is the answer, not an input.
        await self._apply_voice_labels(views)

        from ..cogs._run_helper import capacity_coordinator, session_limit

        # Provider recovery is reported apart from relay admission: "queued" is
        # a local slot wait, "recovery" is a turn the provider could not answer
        # yet. Each entry is category and timing only — never the prompt.
        coordinator = capacity_coordinator()
        recovery = list(coordinator.snapshot().values()) if coordinator is not None else []
        capacity = {
            "limit": session_limit(),
            "running": sum(v["state"] == STATE_RUNNING for v in views),
            "queued": sum(v["state"] == "queued" for v in views),
            "recovering": len(recovery),
            "recovery": recovery,
        }
        state_filter = request.rel_url.query.get("state")
        if state_filter in {STATE_RUNNING, "queued", STATE_HISTORY}:
            views = [v for v in views if v["state"] == state_filter]
        if exclude_thread is not None:
            views = [v for v in views if v["thread_id"] != exclude_thread]

        return web.json_response({"sessions": views, "capacity": capacity})

    async def session_snapshot(self, request: web.Request) -> web.Response:
        """GET /api/herald/sessions — the read-only, string-ID owner view for voice routing.

        "Open" means visible in Discord, so every row whose lifecycle is not
        closed is listed, in full; closed rows appear only with
        ``include_closed=1`` — the newest ``limit`` (default and at most 100),
        flagged ``closed`` — so a history search can still find them. Each row
        also says whether Discord shows the thread (``visible``: True for a live
        thread, False for one archived or gone, None when unknown), and the
        envelope carries ``open_count``, ``discord_active_threads`` (EBI's own
        live threads in the bot's cache — bot-owned or backed by an open row —
        for comparison), ``other_threads`` (live threads the bot can see that
        are not EBI's, such as other bots' or hand-made ones, newest first, at
        most 25) and ``generated_at``. Reading this
        never mints a tag, renames a thread or writes a row — only
        ``/api/sessions`` does — so Herald may poll it freely.
        """
        if err := self._require_session_repo():
            return err
        query = request.rel_url.query
        try:
            include_closed = _catalog_flag(query.get("include_closed"), field="include_closed")
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        try:
            closed_limit = max(1, min(_MAX_SESSION_LIMIT, int(query.get("limit", "100"))))
        except ValueError:
            return web.json_response({"error": "limit must be an integer"}, status=400)

        # A row that is not closed is open: `closing` is a wrap-up in flight and
        # its thread is still on screen. The store filters one state at a time.
        open_rows = await self.session_repo.list_all(  # type: ignore[union-attr]
            limit=_OPEN_SESSION_SCAN_LIMIT, lifecycle_state=LifecycleState.OPEN
        )
        closing_rows = await self.session_repo.list_all(  # type: ignore[union-attr]
            limit=_OPEN_SESSION_SCAN_LIMIT, lifecycle_state=LifecycleState.CLOSING
        )
        records = sorted(open_rows + closing_rows, key=lambda r: r.last_used_at, reverse=True)
        if include_closed:
            records += await self.session_repo.list_all(  # type: ignore[union-attr]
                limit=closed_limit, lifecycle_state=LifecycleState.CLOSED
            )
        active = self._active_sessions()
        thread_ids = {r.thread_id for r in records} | {s.thread_id for s in active}
        # Live registry entries first, then open rows newest first: the threads
        # most likely to be spoken to are resolved before the fetch cap bites.
        # Closed rows are never fetched; their thread is archived by definition.
        fetch_order = [s.thread_id for s in active]
        fetch_order += [r.thread_id for r in records if not r.is_closed]
        facts = await self._resolve_thread_facts(thread_ids, fetch_order=fetch_order)
        labels = await self._stored_voice_labels(thread_ids)
        views = build_session_views(
            records=records,
            active=active,
            running_thread_ids=self._running_thread_ids(),
            lounge_messages=[],
            thread_names={tid: f.name for tid, f in facts.items() if f.name is not None},
            voice_labels=labels,
        )
        sessions: list[dict[str, Any]] = []
        for view in views:
            fact = facts.get(view["thread_id"])
            if fixed_label(view["thread_id"]):
                view["thread_name"] = ULTRAPLAN_TITLE  # its visible name is just this
            sessions.append(
                {
                    "thread_id": str(view["thread_id"]),
                    "tag": None if view["closed"] else view["voice_label"],
                    "aliases": [] if view["closed"] else view["voice_label_aliases"],
                    "name": view["thread_name"],
                    "project": view["working_dir"],
                    "state": view["state"],
                    "current_task": view["current_task"],
                    "closed": view["closed"],
                    "visible": None if fact is None else fact.visible,
                }
            )
        own_thread_ids = {r.thread_id for r in records if not r.is_closed}
        own_thread_ids |= {s.thread_id for s in active}
        active_threads, other_threads = self._discord_active_threads(own_thread_ids)
        await self._fill_owner_names(other_threads)
        return web.json_response(
            {
                "sessions": sessions,
                "open_count": sum(1 for s in sessions if not s["closed"]),
                "discord_active_threads": active_threads,
                "other_threads": other_threads,
                "generated_at": datetime.now(UTC).isoformat(),
                # The size of the spoken-tag pool: why a thread may have no tag.
                "tag_words": len(SPOKEN_LABELS),
            }
        )

    async def herald_turns(self, request: web.Request) -> web.Response:
        """Read bounded Discord turn journal updates without modifying EBI state."""
        if err := self._require_session_repo():
            return err
        since = request.query.get("since", "")
        after = request.query.get("after", "")
        try:
            parsed = datetime.fromisoformat(since)
            if parsed.tzinfo is None or len(since) > 40 or len(after) > 150:
                raise ValueError("invalid cursor")
            limit = max(1, min(200, int(request.query.get("limit", "100"))))
        except ValueError:
            return web.json_response({"error": "invalid turn cursor"}, status=400)
        db_path = Path(self.session_repo.db_path).resolve()  # type: ignore[union-attr]
        try:
            async with aiosqlite.connect(db_path.as_uri() + "?mode=ro", uri=True, timeout=1) as db:
                db.row_factory = aiosqlite.Row
                async with db.execute(
                    "SELECT turn_key, thread_id, state, next_attempt_at, expires_at, "
                    "claimed_at, accepted_at, created_at, updated_at "
                    "FROM capacity_pending_turns WHERE frontend = 'discord' AND "
                    "(updated_at > ? OR (updated_at = ? AND turn_key > ?)) "
                    "ORDER BY updated_at, turn_key LIMIT ?",
                    (since, since, after, limit + 1),
                ) as cursor:
                    rows = list(await cursor.fetchall())
        except (aiosqlite.Error, OSError):
            logger.exception("Could not read Herald turn journal")
            return web.json_response({"error": "turn journal unavailable"}, status=503)
        page = rows[:limit]
        return web.json_response(
            {
                "turns": [
                    {
                        "turn_key": row["turn_key"],
                        "thread_id": str(row["thread_id"]),
                        "state": row["state"],
                        "parked": row["state"] == "scheduled"
                        and row["next_attempt_at"] == row["expires_at"],
                        "claimed_at": row["claimed_at"],
                        "accepted_at": row["accepted_at"],
                        "created_at": row["created_at"],
                        "updated_at": row["updated_at"],
                    }
                    for row in page
                ],
                "next": None
                if not page
                else {
                    "since": page[-1]["updated_at"],
                    "after": page[-1]["turn_key"],
                },
                "has_more": len(rows) > limit,
            }
        )

    async def _stored_voice_labels(self, thread_ids: set[int]) -> dict[int, str]:
        """Read persisted tags without minting, renaming, or releasing any.

        Ultraplan's word (Atlas) comes from settings, never from storage, and a
        stored Atlas on any other chat is not a tag.
        """
        from ..voice_labels import ULTRAPLAN_LABEL
        from ..voice_tags import fixed_label

        fixed = {tid: label for tid in thread_ids if (label := fixed_label(tid))}
        if self.settings_repo is None or not thread_ids:
            return fixed
        try:
            settings = await self.settings_repo.get_all()
        except Exception:
            # Unknown tags stay unknown; Ultraplan's comes from settings, not storage.
            logger.warning("Could not read spoken tags for the snapshot", exc_info=True)
            return fixed
        labels: dict[int, str] = {}
        for key, value in settings.items():
            thread_id = thread_id_from_key(key)
            if thread_id in thread_ids and value and value != ULTRAPLAN_LABEL:
                labels[thread_id] = value
        return labels | fixed

    async def _apply_voice_labels(self, views: list[dict[str, Any]]) -> None:
        """Attach a spoken tag to each view, minting the missing ones.

        Delegates to :class:`claude_discord.voice_tags.VoiceTagger`. The logic
        moved out of here because this was one of only two places a thread could
        ever be tagged, which made the tag depend on something polling this
        endpoint — see that module's docstring.
        """
        await VoiceTagger(self.bot, self.settings_repo, session_repo=self.session_repo).apply(views)

    async def search_sessions(self, request: web.Request) -> web.Response:
        """GET /api/search — find a past thread by keyword.

        Discord threads vanish from the sidebar once they auto-archive, and
        their titles are often vague.  This searches the persistent per-thread
        ``summary`` (the opening prompt, already stored for every session) plus
        the working directory, and returns a Discord deep-link so an archived
        thread can be reopened with one click.  No AI tokens, no new storage —
        just a ``LIKE`` query over data ccdb already keeps.

        Query params:
            q: Keyword (required, non-blank). Matched against summary and
               working_dir (case-insensitive substring).
            origin: ``discord`` or ``cli`` to filter by session origin.
            limit: Max summary results (default 15, max 50).
            body: ``1`` to also grep local Claude transcripts for the keyword
                  (token-free), surfacing threads whose *conversation* mentioned
                  it even when the opening summary did not.
        """
        if err := self._require_session_repo():
            return err

        query = (request.rel_url.query.get("q") or "").strip()
        if not query:
            return web.json_response({"error": "q must be a non-blank string"}, status=400)

        try:
            raw_limit = request.rel_url.query.get("limit", str(_DEFAULT_SEARCH_LIMIT))
            limit = max(1, min(_MAX_SEARCH_LIMIT, int(raw_limit)))
        except ValueError:
            return web.json_response({"error": "limit must be an integer"}, status=400)

        origin = request.rel_url.query.get("origin")
        if origin not in (None, "discord", "cli"):
            return web.json_response({"error": "origin must be 'discord' or 'cli'"}, status=400)

        include_body = request.rel_url.query.get("body") in ("1", "true", "yes")

        results = await run_thread_search(
            session_repo=self.session_repo,  # type: ignore[arg-type]
            query=query,
            origin=origin,
            limit=limit,
            include_body=include_body,
            transcripts_root=self.transcripts_path,
        )
        names = self._thread_names({r.thread_id for r in results if r.thread_id is not None})
        guild_id = self._guild_id()

        payload = [
            {
                "thread_id": r.thread_id,
                "thread_id_str": None if r.thread_id is None else str(r.thread_id),
                "session_id": r.session_id,
                "thread_name": names.get(r.thread_id) if r.thread_id is not None else None,
                "summary": r.summary,
                "working_dir": r.working_dir,
                "origin": r.origin,
                "last_used_at": r.last_used_at,
                "snippet": r.snippet,
                "source": r.source,
                "deep_link": (
                    f"https://discord.com/channels/{guild_id}/{r.thread_id}"
                    if guild_id is not None and r.thread_id is not None
                    else None
                ),
            }
            for r in results
        ]
        return web.json_response({"query": query, "results": payload})

    def _guild_id(self) -> int | None:
        """Best-effort guild ID for building thread deep-links.

        Tries the configured default channel's guild first, then any guild the
        bot is a member of.  Deep-links work for archived threads too, so this
        does not depend on the thread being in the channel cache.
        """
        if self.default_channel_id is not None:
            channel = self.bot.get_channel(self.default_channel_id)
            gid = getattr(getattr(channel, "guild", None), "id", None)
            if isinstance(gid, int):
                return gid
        for guild in getattr(self.bot, "guilds", None) or []:
            gid = getattr(guild, "id", None)
            if isinstance(gid, int):
                return gid
        return None

    def _thread_names(self, thread_ids: set[int]) -> dict[int, str]:
        """Resolve Discord thread titles from the bot's cache (no API calls)."""
        names: dict[int, str] = {}
        for thread_id in thread_ids:
            channel = self.bot.get_channel(thread_id)
            name = getattr(channel, "name", None)
            if isinstance(name, str):
                names[thread_id] = name
        return names

    async def _resolve_thread_facts(
        self, thread_ids: set[int], *, fetch_order: list[int]
    ) -> dict[int, _ThreadFact]:
        """Title and visibility per thread for the Herald snapshot, cheaply.

        The bot's channel cache answers first: it holds every live thread and
        drops one the moment it is archived, so a thread that comes back is
        seen at once. What it lacks is asked of Discord — the ``fetch_order``
        threads only, at most ``_MAX_SNAPSHOT_THREAD_FETCHES`` per read — and
        the verdict is remembered for a while so polling stays cheap. "Gone" is
        a verdict; any other failure ends fetching for this read, because
        Discord being unreachable must not turn one poll into twenty-five slow
        calls. A thread past the cap or the failure is simply unknown. Nothing
        here writes anywhere, and nothing raises.
        """
        import discord

        now = time.monotonic()
        facts: dict[int, _ThreadFact] = {}
        for thread_id in thread_ids:
            channel = self.bot.get_channel(thread_id)
            if channel is not None:
                facts[thread_id] = _fact_from_channel(channel)
                continue
            remembered = self._snapshot_thread_facts.get(thread_id)
            if remembered is not None and remembered[0] > now:
                facts[thread_id] = remembered[1]
        fetched = 0
        for thread_id in fetch_order:
            if thread_id in facts:
                continue
            if fetched >= _MAX_SNAPSHOT_THREAD_FETCHES:
                break
            fetched += 1
            try:
                fact = _fact_from_channel(await self.bot.fetch_channel(thread_id))
            except discord.NotFound:
                fact = _ThreadFact(name=None, visible=False)
            except Exception:
                logger.warning(
                    "Snapshot could not fetch thread %s; leaving the rest unknown this read",
                    thread_id,
                    exc_info=True,
                )
                break
            self._snapshot_thread_facts[thread_id] = (now + _SNAPSHOT_FACT_TTL_SECONDS, fact)
            facts[thread_id] = fact
        return facts

    def _discord_active_threads(
        self, own_thread_ids: set[int]
    ) -> tuple[int, list[dict[str, str | None]]]:
        """EBI's own live threads in the bot's cache, and the others it can see.

        discord.py drops a thread from the cache when it is archived, so the
        non-archived cached threads are the ones on screen in Discord. A thread
        is EBI's when this bot owns it or ``own_thread_ids`` (open rows and live
        sessions) names it; that count is what ``open_count`` should agree with.
        The rest — other bots' threads, hand-made ones — are described, newest
        first, at most ``_MAX_OTHER_THREADS``. Cache only; no API calls.
        """
        bot_id = getattr(getattr(self.bot, "user", None), "id", None)
        own = 0
        others: list[tuple[int, dict[str, str | None]]] = []
        for guild in getattr(self.bot, "guilds", None) or []:
            for thread in getattr(guild, "threads", None) or []:
                if getattr(thread, "archived", True):
                    continue
                thread_id = getattr(thread, "id", None)
                owner_id = getattr(thread, "owner_id", None)
                if thread_id in own_thread_ids or (bot_id is not None and owner_id == bot_id):
                    own += 1
                    continue
                name = getattr(thread, "name", None)
                parent_name = getattr(getattr(thread, "parent", None), "name", None)
                others.append(
                    (
                        thread_id if isinstance(thread_id, int) else 0,
                        {
                            "thread_id": str(thread_id),
                            "name": name if isinstance(name, str) else None,
                            "owner_id": None if owner_id is None else str(owner_id),
                            "owner_name": self._cached_user_name(guild, owner_id),
                            "channel": parent_name if isinstance(parent_name, str) else None,
                        },
                    )
                )
        # Snowflake IDs grow with time, so the highest ID is the newest thread.
        others.sort(key=lambda pair: pair[0], reverse=True)
        return own, [view for _, view in others[:_MAX_OTHER_THREADS]]

    async def _fill_owner_names(self, other_threads: list[dict[str, str | None]]) -> None:
        """Name the other bots that run ``other_threads`` when the cache could not.

        Bots rarely sit in the member cache, so "run by someone else" would be all
        Herald could say. Each unknown owner is fetched once for the life of the
        process (a few per read at most); a failed lookup leaves the name unknown.
        """
        import discord

        lookups = 0
        for view in other_threads:
            owner = view.get("owner_id")
            if view.get("owner_name") or not owner or not owner.isdigit():
                continue
            user_id = int(owner)
            if user_id not in self._owner_names:
                if lookups >= 5:
                    continue
                lookups += 1
                try:
                    user = await self.bot.fetch_user(user_id)
                except discord.NotFound:
                    self._owner_names[user_id] = None
                    continue
                except Exception:
                    logger.debug("Snapshot could not look up user %s", user_id, exc_info=True)
                    continue
                name = getattr(user, "display_name", None) or getattr(user, "name", None)
                self._owner_names[user_id] = name if isinstance(name, str) and name else None
            view["owner_name"] = self._owner_names[user_id]

    def _cached_user_name(self, guild: Any, user_id: Any) -> str | None:
        """A member's display name, else a cached user's; None when not cached."""
        if not isinstance(user_id, int):
            return None
        for person in (guild.get_member(user_id), self.bot.get_user(user_id)):
            for attr in ("display_name", "name"):
                value = getattr(person, attr, None)
                if isinstance(value, str) and value:
                    return value
        return None

    async def get_thread_messages(self, request: web.Request) -> web.Response:
        """GET /api/threads/{thread_id}/messages — read another thread's conversation.

        The companion to ``/api/sessions``: once a session knows *that* another
        thread is working on the same thing, this is how it reads *what* that
        thread actually did.  Sessions have no Discord token of their own, so
        the bot performs the read and this endpoint stays localhost-only.

        Query params:
            limit: Number of most recent messages (default 30, max 100).

        Returns messages oldest-first, each truncated to keep responses small.
        """
        try:
            thread_id = int(request.match_info["thread_id"])
        except (ValueError, KeyError):
            return web.json_response({"error": "Invalid thread_id"}, status=400)

        try:
            raw_limit = request.rel_url.query.get("limit", str(_DEFAULT_THREAD_MESSAGE_LIMIT))
            limit = max(1, min(_MAX_THREAD_MESSAGE_LIMIT, int(raw_limit)))
        except ValueError:
            return web.json_response({"error": "limit must be an integer"}, status=400)

        channel = self.bot.get_channel(thread_id)
        if channel is None:
            try:
                channel = await self.bot.fetch_channel(thread_id)
            except Exception as exc:
                return web.json_response({"error": str(exc)}, status=404)

        # Threads and text channels expose history(); categories and forums do
        # not. discord.py's union of channel types has no common protocol for
        # this, hence the runtime check plus an untyped handle.
        history = getattr(channel, "history", None)
        if history is None:
            return web.json_response(
                {"error": "Channel does not support message history"}, status=400
            )

        try:
            messages: list[Any] = [msg async for msg in history(limit=limit)]
        except Exception as exc:  # forbidden, deleted thread, transient API error
            return web.json_response({"error": str(exc)}, status=502)

        messages.reverse()  # Discord returns newest-first; read order is oldest-first
        return web.json_response(
            {
                "thread_id": thread_id,
                "thread_name": getattr(channel, "name", None),
                "messages": [_serialize_thread_message(m) for m in messages],
            }
        )

    async def append_thread_note(self, request: web.Request) -> web.Response:
        """POST /api/threads/{thread_id}/note — add one line to the thread's channel note.

        The note is the bot's own message in the parent channel that started the
        thread (a scheduled run's short brief). The nightly safe-publish step uses
        this to add "Live now" after its fix went live. Only the bot's own message
        is edited; the result stays within Discord's 2000-character limit.

        Body (JSON): ``append`` (1-300 characters).
        """
        import discord

        try:
            thread_id = int(request.match_info["thread_id"])
        except (ValueError, KeyError):
            return web.json_response({"error": "Invalid thread_id"}, status=400)
        try:
            data = await request.json()
        except json.JSONDecodeError:
            return web.json_response({"error": "Invalid JSON"}, status=400)
        line = data.get("append") if isinstance(data, dict) else None
        if not isinstance(line, str) or not line.strip() or len(line) > _MAX_NOTE_LINE:
            return web.json_response(
                {"error": f"append must be 1-{_MAX_NOTE_LINE} characters"}, status=400
            )

        thread = self.bot.get_channel(thread_id)
        if thread is None:
            try:
                thread = await self.bot.fetch_channel(thread_id)
            except Exception as exc:
                return web.json_response({"error": str(exc)}, status=404)
        if not isinstance(thread, discord.Thread) or not isinstance(
            thread.parent, discord.TextChannel
        ):
            return web.json_response({"error": "not a thread in a text channel"}, status=400)

        try:
            note = await thread.parent.fetch_message(thread.id)
        except discord.HTTPException as exc:
            return web.json_response({"error": str(exc)}, status=404)
        if note.author != self.bot.user:
            return web.json_response({"error": "note is not the bot's message"}, status=403)

        line = line.strip()
        head = (note.content or "")[: _DISCORD_MESSAGE_LIMIT - len(line) - 1]
        try:
            await note.edit(
                content=f"{head}\n{line}" if head else line,
                allowed_mentions=discord.AllowedMentions.none(),
            )
        except discord.HTTPException as exc:
            return web.json_response({"error": str(exc)}, status=502)
        return web.json_response({"status": "edited", "thread_id": str(thread_id)})

    async def request_secret(self, request: web.Request) -> web.Response:
        """POST /api/secrets/request — post a 🔒 button so the person can hand over a secret.

        The value goes through a Discord pop-up into a 0600 file; it never appears in
        chat, in this API or in logs.

        Body (JSON):
            thread_id: The thread (or channel) to post the button in (required).
            name: Secret name, e.g. ``WP_ADMIN_PASSWORD`` (required; normalised to
                upper case, letters, digits and _).
            why: A few words on what it is for (optional).

        Returns (201): ``{"status": "posted", "name": "...", "path": "...",
        "saved": false}`` — poll for *path* to exist; read it only inside a command.
        """
        try:
            data = await request.json()
        except json.JSONDecodeError:
            return web.json_response({"error": "Invalid JSON"}, status=400)
        from ..secret_box import normalize_name, secret_path

        name = normalize_name(str(data.get("name") or ""))
        if name is None:
            return web.json_response(
                {"error": "name must be letters, digits or _ (e.g. WP_ADMIN_PASSWORD)"},
                status=400,
            )
        try:
            channel_id = int(data.get("thread_id"))
        except (TypeError, ValueError):
            return web.json_response({"error": "thread_id must be an integer"}, status=400)
        cog: Any = self.bot.cogs.get("SecretBoxCog")
        if cog is None:
            return web.json_response({"error": "SecretBoxCog is not loaded"}, status=503)
        channel = self.bot.get_channel(channel_id)
        if channel is None:
            try:
                channel = await self.bot.fetch_channel(channel_id)
            except Exception:
                return web.json_response({"error": "thread not found"}, status=404)
        try:
            await cog.request(channel, name, str(data.get("why") or ""))
        except Exception:
            logger.warning("secret box: couldn't post the button", exc_info=True)
            return web.json_response({"error": "couldn't post the button"}, status=502)
        path = secret_path(name)
        return web.json_response(
            {"status": "posted", "name": name, "path": str(path), "saved": path.exists()},
            status=201,
        )

    async def get_goal_card(self, request: web.Request) -> web.Response:
        """GET /api/threads/{thread_id}/goal — the thread's goal card, or 404."""
        from ..goal_card import load_goal_card

        if self.settings_repo is None:
            return web.json_response({"error": "no settings store"}, status=503)
        try:
            thread_id = int(request.match_info["thread_id"])
        except ValueError:
            return web.json_response({"error": "thread_id must be an integer"}, status=400)
        card = await load_goal_card(self.settings_repo, thread_id)
        if card is None:
            return web.json_response({"error": "no goal card"}, status=404)
        return web.json_response({"card": card.public()})

    async def put_goal_card(self, request: web.Request) -> web.Response:
        """PUT /api/threads/{thread_id}/goal — set or update the thread's pinned goal card.

        Body (JSON): ``purpose``, ``in_scope``, ``done_when`` (all required the first
        time, each optional afterwards), ``done`` (list, replaces the finished items),
        ``add_done`` (one finished item to append) and the optional Jog story lines
        ``about``, ``now`` and ``next`` (``""`` clears one), and ``choices`` (a list of up
        to 3 short next steps Jog shows as "Next choices"; ``[]`` clears it). A change
        that leaves the pinned text the same is saved without editing the message. With
        ``CCDB_GOAL_CARD_PIN=off`` the card is only saved (Jog shows it). Otherwise the
        first call posts the card in the thread and pins it; later calls edit that
        message (posting a fresh one if it was deleted). A failed pin is reported and
        retried on the next update. Updates to one thread run one at a time.

        Returns (200): ``{"status": "saved", "card": {...}, "pinned": bool}``.
        """
        if self.settings_repo is None:
            return web.json_response({"error": "no settings store"}, status=503)
        try:
            thread_id = int(request.match_info["thread_id"])
        except ValueError:
            return web.json_response({"error": "thread_id must be an integer"}, status=400)
        try:
            data = await request.json()
        except json.JSONDecodeError:
            return web.json_response({"error": "Invalid JSON"}, status=400)
        if not isinstance(data, dict):
            return web.json_response({"error": "body must be a JSON object"}, status=400)
        lock = self._goal_locks.setdefault(thread_id, asyncio.Lock())
        async with lock:
            return await self._update_goal_card(thread_id, data)

    async def _update_goal_card(self, thread_id: int, data: dict[str, Any]) -> web.Response:
        import discord as _discord

        from ..goal_card import (
            goal_card_message,
            goal_card_pin_enabled,
            load_goal_card,
            merge_update,
            save_goal_card,
        )

        assert self.settings_repo is not None  # put_goal_card checked
        current = await load_goal_card(self.settings_repo, thread_id)
        card, error = merge_update(current, data)
        if card is None:
            return web.json_response({"error": error}, status=400)

        if not goal_card_pin_enabled():
            # The instance shows the goal in Jog: keep the data, post nothing.
            await save_goal_card(self.settings_repo, thread_id, card)
            return web.json_response({"status": "saved", "card": card.public(), "pinned": False})

        text = goal_card_message(card)
        if (
            current is not None
            and current.message_id is not None
            and current.pinned
            and goal_card_message(current) == text
            and (current.about, current.now, current.next, current.choices)
            != (card.about, card.now, card.next, card.choices)
        ):
            # Only Jog's story lines (or choices) changed: the pinned message reads the same, so
            # save without a Discord edit on every turn.
            await save_goal_card(self.settings_repo, thread_id, card)
            return web.json_response({"status": "saved", "card": card.public(), "pinned": True})

        thread = self.bot.get_channel(thread_id)
        if thread is None:
            try:
                thread = await self.bot.fetch_channel(thread_id)
            except Exception:
                return web.json_response({"error": "thread not found"}, status=404)
        # The Ultraplan channel (CCDB_ULTRAPLAN_CHANNEL_ID) is a chat without a thread.
        if not (
            isinstance(thread, _discord.Thread)
            or (isinstance(thread, _discord.TextChannel) and is_ultraplan_channel(thread_id))
        ):
            return web.json_response({"error": "goal cards live in threads"}, status=400)

        # The card is agent-written text: it must never ping anyone.
        quiet = _discord.AllowedMentions.none()
        message = None
        if card.message_id is not None:
            try:
                message = await thread.fetch_message(card.message_id)
                await message.edit(content=text, allowed_mentions=quiet)
            except _discord.NotFound:
                message = None
            except _discord.HTTPException:
                logger.warning("goal card: couldn't edit thread %d's card", thread_id)
                return web.json_response({"error": "couldn't edit the card"}, status=502)
        if message is None:
            try:
                message = await thread.send(text, allowed_mentions=quiet)
            except _discord.HTTPException:
                logger.warning("goal card: couldn't post in thread %d", thread_id)
                return web.json_response({"error": "couldn't post the card"}, status=502)
            card.message_id = message.id
            card.pinned = False
        if not card.pinned:
            # Retried on every update until it works (e.g. a missing permission fixed).
            try:
                await message.pin(reason="Session goal card")
                card.pinned = True
            except _discord.HTTPException:
                logger.warning("goal card: couldn't pin in thread %d", thread_id)
        await save_goal_card(self.settings_repo, thread_id, card)
        return web.json_response({"status": "saved", "card": card.public(), "pinned": card.pinned})

    async def _project_parent(self, cog: Any, working_dir: str) -> Any:
        """*working_dir*'s project channel when project channels are on, else None."""
        import discord as _discord

        from .. import project_channels

        manager = getattr(cog, "project_channels", None)
        if not project_channels.enabled() or manager is None:
            return None
        found = await manager.channel_for(None, working_dir)
        return found if isinstance(found, _discord.TextChannel) else None

    async def spawn(self, request: web.Request) -> web.Response:
        """POST /api/spawn — create a new Discord thread and optionally start Claude Code.

        Unlike posting a message to the channel directly, this endpoint
        bypasses the ``on_message`` bot-author guard and works even when
        called from within another Claude Code session.

        Body (JSON):
            prompt: The instruction to send to Claude (required).
            channel_id: Parent channel ID (optional; defaults to the
                ``default_channel_id`` configured at startup).
            thread_name: Custom thread title (optional; defaults to the
                first 100 characters of *prompt*).
            auto_start: Whether to immediately start a Claude Code session
                (optional; defaults to ``true``).  When ``false``, only the
                thread and seed message are created — a Claude session will
                start when a user replies in the thread.
            user_id: Discord user to add to the new thread (optional), so the
                thread appears in their joined list instead of having to be
                found in the channel. Mirrors what ``/api/ingest`` does for the
                bot owner.

        Returns (201):
            ``{"status": "spawned", "thread_id": "...", "thread_name": "..."}``
        """
        try:
            data = await request.json()
        except json.JSONDecodeError:
            return web.json_response({"error": "Invalid JSON"}, status=400)

        empty = data.get("empty") is True
        prompt = (data.get("prompt") or "").strip()
        if empty and (
            data.get("auto_start", True) is not False
            or not isinstance(data.get("thread_name"), str)
            or not data["thread_name"].strip()
            or prompt
        ):
            return web.json_response(
                {"error": "empty spawn needs auto_start=false, a thread_name, and no prompt"},
                status=400,
            )
        if not empty and not prompt:
            return web.json_response({"error": "prompt is required"}, status=400)

        raw_channel_id = data.get("channel_id") or self.default_channel_id
        if not raw_channel_id:
            return web.json_response({"error": "No channel specified"}, status=400)

        # Resolve ClaudeChatCog lazily from the bot (zero-config; no constructor change).
        from ..cogs.claude_chat import ClaudeChatCog  # avoid circular import at module level

        cog: ClaudeChatCog | None = self.bot.cogs.get("ClaudeChatCog")  # type: ignore[assignment]
        if cog is None:
            return web.json_response(
                {"error": "ClaudeChatCog is not loaded"},
                status=503,
            )

        try:
            channel_id = int(raw_channel_id)
        except (TypeError, ValueError):
            return web.json_response({"error": "channel_id must be an integer"}, status=400)

        import discord as _discord

        raw_working_dir = data.get("working_dir")
        if raw_working_dir is not None and not isinstance(raw_working_dir, str):
            return web.json_response({"error": "working_dir must be a string"}, status=400)
        working_dir = raw_working_dir.strip() if raw_working_dir else None

        # A new chat with a project folder goes to its project channel first, so a
        # deleted default channel (e.g. after the sidebar layout) never blocks it.
        # Helpers stay beside the chat that started them.
        raw: Any = None
        if working_dir and not _is_helper_request(data):
            raw = await self._project_parent(cog, working_dir)
        if raw is None:
            raw = self.bot.get_channel(channel_id)
        if raw is None:
            try:
                raw = await self.bot.fetch_channel(channel_id)
            except Exception:
                logger.warning("could not fetch channel %s", channel_id, exc_info=True)
                return web.json_response(
                    {
                        "error": f"channel could not be fetched: {channel_id} may be deleted; "
                        "pass channel_id, or update DISCORD_CHANNEL_ID"
                    },
                    status=500,
                )

        if not isinstance(raw, _discord.TextChannel):
            return web.json_response(
                {"error": "Channel must be a text channel that supports threads"},
                status=400,
            )

        thread_name: str | None = data.get("thread_name") or None
        auto_start: bool = data.get("auto_start", True)
        backend = data.get("backend")
        model = data.get("model")
        if backend is not None:
            if not isinstance(backend, str) or backend.strip().lower() not in ALL_BACKENDS:
                return web.json_response({"error": "invalid backend"}, status=400)
            backend = backend.strip().lower()
            if self.backend_settings is None:
                return web.json_response({"error": "backend settings unavailable"}, status=503)
        if model is not None:
            if backend is None or not isinstance(model, str) or not 0 < len(model.strip()) <= 100:
                return web.json_response(
                    {"error": "model needs a valid explicit backend"}, status=400
                )
            model = model.strip()

        # Validated here rather than swallowed downstream: a typo'd user_id is a
        # caller bug and should say so, while a Discord-side failure to add the
        # member is only a visibility miss and must never fail the spawn.
        raw_user_id = data.get("user_id")
        invite_user_id: int | None = None
        if raw_user_id is not None:
            try:
                invite_user_id = int(raw_user_id)
            except (TypeError, ValueError):
                return web.json_response({"error": "user_id must be an integer"}, status=400)
            if invite_user_id <= 0:
                return web.json_response({"error": "user_id must be positive"}, status=400)

        # Optional attachments to post into the new thread (e.g. files attached
        # to a Forgejo Issue forwarded by a watcher). Decoded here; posting is
        # handled inside spawn_session right after the seed prompt.
        decoded_attachments, att_err = _decode_spawn_attachments(data.get("attachments"))
        if att_err is not None:
            return att_err

        parent_thread_id, correlation_id, meta_err = _parse_spawn_metadata(data)
        if meta_err is not None:
            return web.json_response({"error": meta_err}, status=400)
        # Session families are opt-in: only "role": "helper" (or an explicit
        # close_on_done: true) makes a ↳ helper; a plain spawn with a parent — "start
        # another session", Teamchat feature workers — stays an ordinary session.
        role = data.get("role")
        if role is not None and role != HELPER_ROLE:
            return web.json_response({"error": f'role must be "{HELPER_ROLE}"'}, status=400)
        raw_close_on_done = data.get("close_on_done")
        if raw_close_on_done is not None and not isinstance(raw_close_on_done, bool):
            return web.json_response({"error": "close_on_done must be true or false"}, status=400)
        helper = _is_helper_request(data)
        close_on_done = helper and raw_close_on_done is not False
        goal = done_when = None
        if helper:
            refusal, parent_thread_id, goal, done_when = await self._helper_spawn_check(
                data, parent_thread_id, empty=empty
            )
            if refusal is not None:
                return refusal
            assert parent_thread_id is not None
            thread_name = child_title(
                await self._helper_job(thread_name or prompt[:100], working_dir, parent_thread_id),
                await self._spoken_tag(parent_thread_id),
            )
            prompt = f"{prompt}\n\nGoal: {goal}\nDone when: {done_when}"
        elif default_mode() is not None and (thread_name or prompt):
            # A new session shows its mode ("[plan] …") when the instance sets one;
            # helpers keep their "helper for" title, which the voice tagger reads.
            thread_name = with_mode((thread_name or prompt)[:100], default_mode())
        if correlation_id is not None:
            # The same identity again is the same spawn: answer with the thread
            # that already exists rather than opening a duplicate.
            existing = await self._thread_for_correlation(correlation_id)
            if existing is not None:
                return web.json_response({"status": "existing", **existing}, status=200)

        from .. import hidden_helpers

        if helper and auto_start and not decoded_attachments and hidden_helpers.enabled():
            # CCDB_HELPERS_HIDDEN=on: no thread; its result still reaches the parent.
            assert parent_thread_id is not None
            return await self._spawn_hidden_helper(
                cog,
                prompt,
                title=thread_name or prompt[:100],
                working_dir=working_dir,
                backend=backend,
                model=model,
                parent_thread_id=parent_thread_id,
                correlation_id=correlation_id,
                close_on_done=close_on_done,
                goal=goal,
                done_when=done_when,
            )

        try:
            thread = await cog.spawn_session(
                raw,
                prompt,
                thread_name=thread_name,
                auto_start=auto_start,
                attachments=decoded_attachments or None,
                invite_user_id=invite_user_id,
                working_dir=working_dir,
                backend=backend,
                model=model,
                # A new chat opens in its project's own channel when that is on;
                # a helper stays beside the chat that started it.
                project_channel=not helper,
            )
        except Exception as exc:
            logger.error("spawn_session failed: %s", exc, exc_info=True)
            return web.json_response({"error": str(exc)}, status=500)

        logger.info("Spawned new Claude session in thread %s (%s)", thread.id, thread.name)
        await self._record_thread_metadata(
            thread.id,
            parent_thread_id,
            correlation_id,
            helper=helper,
            close_on_done=close_on_done,
            title=str(thread.name),
            goal=goal,
            done_when=done_when,
        )
        # Make the new thread addressable using the same ownership and lifecycle
        # checks as the roster; no free word means explicitly untagged.
        label = await VoiceTagger(
            self.bot, self.settings_repo, session_repo=self.session_repo
        ).tag_thread(thread)
        return web.json_response(
            {
                "status": "spawned",
                "thread_id": str(thread.id),
                "thread_name": thread.name,
                "voice_label": label,
                "parent_thread_id": None if parent_thread_id is None else str(parent_thread_id),
                "correlation_id": correlation_id,
            },
            status=201,
        )

    async def _spawn_hidden_helper(
        self,
        cog: Any,
        prompt: str,
        *,
        title: str,
        working_dir: str | None,
        backend: str | None,
        model: str | None,
        parent_thread_id: int,
        correlation_id: str | None,
        close_on_done: bool,
        goal: str | None,
        done_when: str | None,
    ) -> web.Response:
        """Start a helper with no Discord thread (see :mod:`claude_discord.hidden_helpers`).

        Recorded before its run starts, so its first turn already reads whose
        helper it is and how to report back.
        """
        from .. import hidden_helpers

        default_dir = getattr(cog.runner, "working_dir", None)
        folder = working_dir or (default_dir if isinstance(default_dir, str) else None)
        surface = hidden_helpers.TranscriptSurface.new(
            hidden_helpers.transcript_dir(), working_dir=folder
        )
        key = surface.thread_key
        await self._record_thread_metadata(
            key,
            parent_thread_id,
            correlation_id,
            helper=True,
            close_on_done=close_on_done,
            title=title,
            goal=goal,
            done_when=done_when,
            transcript=str(surface.path),
        )
        repo = self.session_repo or getattr(cog, "repo", None)
        if repo is not None and folder:
            # The session exists from the start, so the parent's list shows it.
            await repo.ensure_working_dir(
                thread_id=key, working_dir=folder, origin=hidden_helpers.HIDDEN_ORIGIN
            )
        task = asyncio.create_task(
            hidden_helpers.run_hidden_helper(
                cog,
                surface,
                prompt,
                working_dir=folder,
                backend=backend,
                model=model,
                finish=self._finish_hidden_helper,
            )
        )
        self._wake_tasks.add(task)
        task.add_done_callback(self._wake_tasks.discard)
        logger.info("Spawned hidden helper %s for thread %s", key, parent_thread_id)
        return web.json_response(
            {
                "status": "spawned",
                "thread_id": str(key),
                "thread_name": title,
                "voice_label": None,
                "parent_thread_id": str(parent_thread_id),
                "correlation_id": correlation_id,
                "hidden": True,
                "transcript": str(surface.path),
            },
            status=201,
        )

    async def _finish_hidden_helper(self, thread_id: int, reply: str | None) -> None:
        """After a hidden helper's turn: finish its self-close, or close it and say so.

        Nobody can reply to a session with no thread, so one that stopped without
        closing itself (no result with proof, or a failed run) is closed here and
        its last words go to the chat that started it.
        """
        from .. import hidden_helpers
        from ..session_family import latest_part

        if self.lifecycle is None:
            return
        outcome = await self.lifecycle.complete_pending_close(thread_id)
        if outcome.state not in (CloseState.NOT_REQUESTED, CloseState.NO_SESSION):
            return  # it closed itself; the result already reached its parent
        meta = await load_meta(self.settings_repo, thread_id)
        words = hidden_helpers.last_words(reply)
        parent_id = parent_of(meta)
        title = str((meta or {}).get("title") or "helper")
        name = hidden_helpers.short_title(title)
        # CCDB_HELPER_NO_REPORT_WAKE=on: the parent is woken to pick the job back up
        # (below, once the helper is closed) instead of getting a notice only.
        wake = parent_id is not None and hidden_helpers.no_report_wake_enabled()
        if parent_id is not None and not wake:
            await self._post_to_parent(
                parent_id,
                f"⚠️ The hidden helper **{name}** stopped without a result.\n"
                f"Its last words: {words}",
            )
        if outcome.state is CloseState.NOT_REQUESTED:
            if self.settings_repo is not None:
                await save_close_note(
                    self.settings_repo, thread_id, f"Stopped without a result. Last words: {words}"
                )
            await self.lifecycle.close(
                thread_id, CloseAuthorization.from_workflow(FAMILY_WORKFLOW_ID, close_on_done=True)
            )
        if wake and parent_id is not None:
            if self.settings_repo is not None:
                parent_id = await latest_part(self.settings_repo, parent_id)
            await self._wake_parent(
                parent_id,
                thread_id,
                title,
                words,
                hidden_helpers.STOPPED_WAKE_ID,
                hidden=True,
                notice=hidden_helpers.stopped_notice(name, words),
                prompt=hidden_helpers.stopped_prompt(name=name, words=words),
            )

    async def _helper_spawn_check(
        self, data: dict[str, Any], parent_thread_id: int | None, *, empty: bool
    ) -> tuple[web.Response | None, int | None, str | None, str | None]:
        """Validate a helper spawn: parent, brief, no nesting, and the open-helper cap.

        Returns ``(refusal, parent, goal, done_when)``; the parent may move up one
        level, because a helper's own helpers belong to the main session.
        """

        def refuse(message: str, status: int = 400) -> tuple[web.Response, None, None, None]:
            return web.json_response({"error": message}, status=status), None, None, None

        if parent_thread_id is None:
            return refuse("a helper needs parent_thread_id (its main session)")
        if empty:
            return refuse("a helper needs a task: send a prompt, not an empty spawn")
        if self.settings_repo is None:
            return refuse("helper sessions need the settings store", 503)
        # One line each: they are shown inside the helper's per-turn hint.
        goal = clean_text(" ".join(str(data.get("goal") or "").split()), MAX_BRIEF_CHARS)
        done_when = clean_text(" ".join(str(data.get("done_when") or "").split()), MAX_BRIEF_CHARS)
        if not goal or not done_when:
            return refuse(
                'a helper brief needs "goal" and "done_when" (one plain line each), '
                "so it knows when it is finished"
            )
        parent_meta = await load_meta(self.settings_repo, parent_thread_id)
        if is_helper(parent_meta):
            parent_thread_id = parent_of(parent_meta)
            assert parent_thread_id is not None
        # Other sessions in the main's folder share its children list (folder_main)
        # but are not helpers, so they do not count toward the helper limit.
        open_helpers = [
            m
            for m in await list_children(self.settings_repo, self.session_repo, parent_thread_id)
            if m.state != "closed" and is_helper(await load_meta(self.settings_repo, m.thread_id))
        ]
        if len(open_helpers) >= MAX_OPEN_HELPERS:
            return refuse(
                f"this main session already has {len(open_helpers)} open helpers (the most "
                f"is {MAX_OPEN_HELPERS}); finish or close one first",
                409,
            )
        return None, parent_thread_id, goal, done_when

    async def _helper_job(self, job: str, working_dir: str | None, parent_thread_id: int) -> str:
        """A helper's job words plus the crew word of the project it helps (q436 C):
        ``check prices (Vega)``. Its folder, else its main chat's; no crew word: as is."""
        from .. import hidden_helpers

        folder = working_dir
        if not folder and self.session_repo is not None:
            with contextlib.suppress(Exception):
                record = await self.session_repo.get(parent_thread_id)
                folder = getattr(record, "working_dir", None) if record is not None else None
        crew = await hidden_helpers.crew_word_for(self.settings_repo, folder)
        return hidden_helpers.crew_title(job, crew)

    async def _spoken_tag(self, thread_id: int) -> str | None:
        """The thread's spoken star tag (stored, else read off its title).

        Atlas is Ultraplan's alone, straight from settings; a stored or
        title-borne Atlas on any other chat is not a tag.
        """
        from ..voice_labels import ULTRAPLAN_LABEL, label_key, title_tag
        from ..voice_tags import fixed_label

        if fixed := fixed_label(thread_id):
            return fixed  # Ultraplan's tag never depends on reading storage
        tag: str | None = None
        if self.settings_repo is not None:
            with contextlib.suppress(Exception):
                tag = await self.settings_repo.get(label_key(thread_id)) or None
        if tag is None:
            thread = self.bot.get_channel(thread_id)
            tag = title_tag(getattr(thread, "name", "") or "") if thread is not None else None
        return None if tag == ULTRAPLAN_LABEL else tag

    async def _record_thread_metadata(
        self,
        thread_id: int,
        parent_thread_id: int | None,
        correlation_id: str | None,
        *,
        helper: bool = False,
        close_on_done: bool = False,
        title: str | None = None,
        goal: str | None = None,
        done_when: str | None = None,
        transcript: str | None = None,
    ) -> None:
        """Persist the spawn's parent/correlation metadata, if there is a store for it.

        ``transcript`` marks a hidden helper (no Discord thread) and where its
        transcript is kept.
        """
        if parent_thread_id is None and correlation_id is None:
            return
        if self.settings_repo is None:
            logger.warning(
                "spawn metadata for thread %s not persisted: no settings repository", thread_id
            )
            return
        record: dict[str, Any] = {
            "thread_id": str(thread_id),
            "parent_thread_id": None if parent_thread_id is None else str(parent_thread_id),
            "correlation_id": correlation_id,
        }
        if helper and parent_thread_id is not None:
            record.update(
                role=HELPER_ROLE,
                close_on_done=close_on_done,
                title=title,
                goal=goal,
                done_when=done_when,
            )
            if transcript is not None:
                record.update(
                    hidden=True,
                    transcript=transcript,
                    started_at=datetime.now(UTC).isoformat(timespec="seconds"),
                )
        await self.settings_repo.set(
            _THREAD_META_KEY.format(thread_id=thread_id), json.dumps(record, sort_keys=True)
        )
        if helper and parent_thread_id is not None:
            await add_child(self.settings_repo, parent_thread_id, thread_id)
        if correlation_id is not None:
            await self.settings_repo.set(
                _CORRELATION_KEY.format(correlation_id=correlation_id), str(thread_id)
            )

    async def _thread_metadata(self, thread_id: int) -> dict[str, Any] | None:
        if self.settings_repo is None:
            return None
        raw = await self.settings_repo.get(_THREAD_META_KEY.format(thread_id=thread_id))
        if not raw:
            return None
        try:
            record = json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("unreadable spawn metadata for thread %s", thread_id)
            return None
        return record if isinstance(record, dict) else None

    async def _thread_for_correlation(self, correlation_id: str) -> dict[str, Any] | None:
        if self.settings_repo is None:
            return None
        raw = await self.settings_repo.get(_CORRELATION_KEY.format(correlation_id=correlation_id))
        if not raw or not raw.isdigit():
            return None
        record = await self._thread_metadata(int(raw))
        return record or {
            "thread_id": raw,
            "parent_thread_id": None,
            "correlation_id": correlation_id,
        }

    async def get_thread_metadata(self, request: web.Request) -> web.Response:
        """GET /api/threads/{thread_id}/metadata — parent and correlation id of a spawn."""
        raw_thread_id = request.match_info.get("thread_id", "")
        if not raw_thread_id.isdigit():
            return web.json_response({"error": "thread_id must be an integer"}, status=400)
        if self.settings_repo is None:
            return web.json_response({"error": "thread metadata store not configured"}, status=503)
        record = await self._thread_metadata(int(raw_thread_id))
        if record is None:
            return web.json_response({"error": "no metadata for this thread"}, status=404)
        return web.json_response(record)

    async def get_thread_by_correlation(self, request: web.Request) -> web.Response:
        """GET /api/correlations/{correlation_id} — the thread a spawn identity produced.

        404 means the control plane has no record of that identity (it never
        spawned here, or was spawned without one). 503 means there is no store
        to ask, which a caller must not read as absence.
        """
        correlation_id = request.match_info.get("correlation_id", "")
        if not _CORRELATION_ID_RE.fullmatch(correlation_id):
            return web.json_response({"error": "invalid correlation_id"}, status=400)
        if self.settings_repo is None:
            return web.json_response({"error": "thread metadata store not configured"}, status=503)
        record = await self._thread_for_correlation(correlation_id)
        if record is None:
            return web.json_response({"error": "unknown correlation_id"}, status=404)
        return web.json_response(record)

    # ------------------------------------------------------------------
    # Authenticated external ingest endpoint (/api/ingest)
    # ------------------------------------------------------------------

    def _ingest_root(self) -> Path:
        """Directory under which ingested attachments are saved."""
        return Path(self.working_dir or os.getcwd()) / "ingest"

    def _contained_path(self, path: Path) -> Path | None:
        """Resolve ``path`` and return it only if it stays inside the ingest root.

        Filenames and zip member names are attacker-controlled. They are already
        reduced to a safe basename upstream, but that sanitiser lives far from
        the filesystem calls it protects, so this re-establishes containment
        *at* the sink: every path ccdb opens, stats or writes under the ingest
        tree passes through here first. Returns ``None`` for anything that
        resolves outside the root (or cannot be resolved at all), which callers
        treat as a refusal rather than a path to use.

        The check is written as ``os.path.realpath`` + a ``startswith`` prefix
        test rather than ``Path.resolve()`` + ``relative_to()``. The two are
        equivalent, but only the former is recognised as a path sanitiser by
        static analysis — with the pathlib spelling, CodeQL still reported every
        call below as a live path injection and the hardening was invisible to
        the very tool meant to check it. Comparing against ``root + os.sep``
        (not bare ``root``) is what stops a sibling directory whose name merely
        starts with the root's from passing.
        """
        try:
            root = os.path.realpath(str(self._ingest_root()))
            resolved = os.path.realpath(str(path))
        except OSError:
            return None
        if resolved != root and not resolved.startswith(root + os.sep):
            return None
        return Path(resolved)

    def _unique_path(self, path: Path) -> Path | None:
        """Return ``path``, or the first free ``name_2.ext``-style variant.

        Two attachments in one request routinely share a filename (Teams names
        every pasted screenshot ``image.png``). Writing both to the same path
        would leave one file where two were sent — a silent loss that looks
        identical to success in the saved count.

        Returns ``None`` when the requested path escapes the ingest root; the
        containment check happens before any filesystem access, and every
        candidate variant is re-checked because ``with_name`` takes a value
        derived from the same untrusted filename.

        The check is written out here rather than delegated to
        ``_contained_path``. The two are identical, but a guard that lives in a
        helper does not propagate across the call boundary for static analysis:
        with the delegated version CodeQL still reported both ``exists()`` calls
        below as live path injections. Keeping the ``realpath`` + prefix test in
        the same function as the filesystem call it protects makes the guarantee
        local — to a reader and to the analyser alike.
        """
        try:
            root = os.path.realpath(str(self._ingest_root()))
        except OSError:
            return None

        stem, suffix = path.stem, path.suffix
        candidates = [path] + [path.with_name(f"{stem}_{n}{suffix}") for n in range(2, 1001)]
        for candidate in candidates:
            try:
                resolved = os.path.realpath(str(candidate))
            except OSError:
                return None
            # root + os.sep, not bare root: "/…/ingest-evil" has "/…/ingest" as
            # a string prefix without being inside it.
            if resolved != root and not resolved.startswith(root + os.sep):
                return None
            if not os.path.exists(resolved):
                return Path(resolved)
        # 1000 files of the same name in one request is not a real export; refuse
        # it rather than inventing a random name nothing else can predict.
        return None

    def _save_ingest_attachments(
        self, attachments: list[dict], thread_id: str
    ) -> tuple[list[Path], web.Response | None]:
        """Decode base64 attachments to disk under a per-request directory.

        Returns ``(saved_paths, error_response)``. On any validation failure the
        second element is a ready-to-return :class:`web.Response` and the first
        is empty.
        """
        if len(attachments) > _MAX_INGEST_ATTACHMENTS:
            return [], web.json_response(
                {"error": f"Too many attachments (max {_MAX_INGEST_ATTACHMENTS})"},
                status=400,
            )

        dest_dir = self._ingest_root() / thread_id
        saved: list[Path] = []
        total = 0
        for i, att in enumerate(attachments):
            if not isinstance(att, dict):
                return [], web.json_response(
                    {"error": f"Attachment {i} must be an object"}, status=400
                )
            data_b64 = att.get("data")
            if not data_b64:
                return [], web.json_response(
                    {"error": f"Attachment {i} missing 'data'"}, status=400
                )
            try:
                blob = base64.b64decode(str(data_b64), validate=True)
            except (binascii.Error, ValueError):
                return [], web.json_response(
                    {"error": f"Attachment {i} has invalid base64 'data'"}, status=400
                )
            total += len(blob)
            if total > _MAX_INGEST_TOTAL_BYTES:
                return [], web.json_response(
                    {"error": "Attachments exceed total size limit"}, status=413
                )
            filename = _safe_attachment_name(att.get("filename"), i)
            dest_dir.mkdir(parents=True, exist_ok=True)
            path = self._unique_path(dest_dir / filename)
            if path is None:
                logger.warning("Refusing ingest attachment outside the ingest root: %s", i)
                return [], web.json_response(
                    {"error": f"Attachment {i} has an unusable filename"}, status=400
                )
            try:
                path.write_bytes(blob)
            except OSError as exc:
                logger.error("Failed to write ingest attachment: %s", exc)
                return [], web.json_response({"error": "Failed to persist attachment"}, status=500)
            saved.append(path)
            logger.info("Saved ingest attachment %s (%d bytes)", _sanitize_log(path), len(blob))
        return saved, None

    def _write_attachment_report(
        self, result: ingest_manifest.Reconciliation, request_id: str
    ) -> None:
        """Write the delivery ledger next to the files it describes.

        The prompt only carries the headline; this is the auditable record of
        what the client declared versus what landed, so a loss can be diagnosed
        after the fact instead of being reconstructed from logs. Best-effort:
        failing to write a report must never fail the ingest.
        """
        with contextlib.suppress(OSError):
            dest_dir = self._ingest_root() / request_id
            dest_dir.mkdir(parents=True, exist_ok=True)
            (dest_dir / "ATTACHMENTS-REPORT.md").write_text(
                ingest_manifest.render_report(result), encoding="utf-8"
            )

    def _expand_zip_bundles(self, saved_paths: list[Path]) -> list[Path]:
        """Expand any ``.zip`` among ``saved_paths`` into its member files.

        A single zip lets a client bundle a whole thread's attachments into one
        upload (sidestepping the per-request count cap) and keeps the prompt to
        paths only — the spawned session reads files selectively rather than
        receiving every byte inline.

        Each archive is extracted into its own directory next to the zip; the
        zip is removed and replaced in the returned list by its extracted files.
        Extraction is bounded (``_MAX_INGEST_UNZIP_*``) and refuses members that
        would escape the target directory (zip-slip). On any failure the zip is
        left untouched in the list so nothing is silently lost.

        The original is deleted **only** when extraction actually produced
        files. ``zipfile.is_zipfile()`` looks for the end-of-central-directory
        signature near the end of a file; it does not require the file to start
        like an archive. Any binary can end up containing a well-formed empty
        EOCD by chance — Windows event logs (.evtx), dumps and captures are
        exactly the large opaque blobs where that happens — and such a file was
        "expanded" into nothing and then unlinked, destroying the attachment
        while the count still read as a success. Replacing a file with nothing
        is never an improvement, so if there is nothing to replace it with, it
        stays.
        """
        result: list[Path] = []
        for path in saved_paths:
            if not zipfile.is_zipfile(path):
                result.append(path)
                continue
            extracted = self._safe_extract_zip(path)
            if not extracted:
                # Refused, failed, or an "archive" with no members at all —
                # almost certainly not a bundle. Keep the original.
                if extracted is not None:
                    logger.info(
                        "Ingest attachment %s looks like a zip but holds no files — "
                        "keeping it as-is",
                        _sanitize_log(path),
                    )
                result.append(path)
                continue
            result.extend(extracted)
            with contextlib.suppress(OSError):
                path.unlink()
        return result

    def _safe_extract_zip(self, zip_path: Path) -> list[Path] | None:
        """Extract ``zip_path`` into a sibling dir; return extracted files.

        Returns ``None`` (and writes nothing) when the archive is malformed or
        exceeds the size/member guards. Members that would escape the target
        directory are skipped individually.
        """
        dest_dir = zip_path.parent / f"{zip_path.stem}_files"
        dest_root = dest_dir.resolve()
        extracted: list[Path] = []
        try:
            with zipfile.ZipFile(zip_path) as zf:
                infos = [i for i in zf.infolist() if not i.is_dir()]
                if len(infos) > _MAX_INGEST_UNZIP_MEMBERS:
                    logger.warning(
                        "Ingest zip %s has too many members (%d) — left unextracted",
                        _sanitize_log(zip_path),
                        len(infos),
                    )
                    return None
                total = sum(i.file_size for i in infos)
                if total > _MAX_INGEST_UNZIP_TOTAL_BYTES:
                    logger.warning(
                        "Ingest zip %s uncompressed size %d exceeds cap — left unextracted",
                        _sanitize_log(zip_path),
                        total,
                    )
                    return None
                for info in infos:
                    member = info.filename
                    if member.startswith("__MACOSX/"):
                        continue
                    dest = (dest_dir / member).resolve()
                    if dest != dest_root and dest_root not in dest.parents:
                        logger.warning(
                            "Skipping zip member escaping target dir: %s",
                            _sanitize_log(member),
                        )
                        continue
                    # Two members can carry the same name (some writers allow
                    # duplicates); overwriting would drop one file while still
                    # reporting both as extracted. This also re-checks
                    # containment right before the write.
                    unique = self._unique_path(dest)
                    if unique is None:
                        logger.warning(
                            "Skipping zip member escaping the ingest root: %s",
                            _sanitize_log(member),
                        )
                        continue
                    unique.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(info) as src, open(unique, "wb") as out:
                        out.write(src.read())
                    extracted.append(unique)
        except (zipfile.BadZipFile, OSError) as exc:
            logger.error("Failed to extract ingest zip %s: %s", _sanitize_log(zip_path), exc)
            return None
        return extracted

    def _build_ingest_prompt(
        self,
        *,
        content: str,
        saved_paths: list[Path],
        summary_key: str | None,
        stored_summary: str,
        result_id: str | None,
        reconciliation: ingest_manifest.Reconciliation | None = None,
    ) -> str:
        """Assemble the session prompt: caller content + attachments + summary.

        When ``summary_key`` is set this ingest is one turn of a long running
        thread, so the prompt (a) prepends the stored running summary as context
        and (b) — when a ``result_id`` exists to key it — asks the session to
        save an updated summary back to ccdb via the control-plane endpoint. The
        marker is NOT the session's concern: ccdb advances it from the ingest row
        when the summary is saved.
        """
        parts: list[str] = []

        # A missing attachment leads the prompt. Buried at the bottom it reads
        # as a footnote; at the top it is a precondition on the whole reply.
        if reconciliation is not None:
            warning = ingest_manifest.render_prompt_warning(reconciliation)
            if warning:
                parts.append(warning)

        if summary_key and stored_summary:
            parts.append(
                "このスレッドは継続的にやり取りされている長いスレッドです。\n"
                "以下は【これまでの要約】（過去の全履歴を圧縮したもの）です。"
                "今回の添付は前回要約以降の【新規メッセージ（差分）】です。\n\n"
                "===== これまでの要約 =====\n"
                f"{stored_summary}\n"
                "==========================\n"
            )
        elif summary_key:
            parts.append(
                "このスレッドは継続的にやり取りされる長いスレッドとして扱います"
                "（今回が最初の取り込みのため、まだ保存された要約はありません）。\n"
            )

        parts.append(content)

        if saved_paths:
            result = reconciliation or ingest_manifest.Reconciliation(verified=False)
            parts.append(ingest_manifest.render_attachment_section(result, saved_paths))

        if summary_key and result_id:
            parts.append(
                "【重要・次回のための要約保存】返信ドラフトを作成したあと、"
                "このスレッド全体（これまでの要約＋今回の差分）を反映した"
                "**最新の要約**を必ず保存してください。次回はこの要約＋新しい差分だけで"
                "文脈を完全に復元できるようにするのが目的です。"
                "Bash ツールで次を実行します（要約は JSON として正しくエスケープすること）:\n"
                f'  curl -sS -X POST "$CCDB_API_URL/api/ingest/summary" \\\n'
                f'    -H "{API_AUTH_HEADER}" \\\n'
                f'    -H "Content-Type: application/json" \\\n'
                f"    --data-binary @/tmp/ccdb_summary_{result_id}.json\n"
                f"  # 事前に /tmp/ccdb_summary_{result_id}.json へ "
                f'{{"result_id":"{result_id}","summary":"..."}} を書き出しておくと安全です。\n'
                "要約には、決定事項・未解決の論点・相手の関心事・重要な固有名詞や専門用語・"
                "次のアクションを簡潔に含めてください（冗長にせず、文脈復元に必要な密度で）。"
            )

        return "\n\n".join(parts)

    async def ingest(self, request: web.Request) -> web.Response:
        """POST /api/ingest — authenticated spawn for untrusted external clients.

        Unlike ``/api/spawn`` (trusted, unauthenticated localhost callers), this
        endpoint is meant for clients such as a browser extension. It requires a
        dedicated bearer token (``ingest_token``) and can carry base64 file
        attachments that are written to ``{working_dir}/ingest/{thread_id}/`` so
        the spawned Claude session can read them.

        The endpoint is opt-in: when no ``ingest_token`` is configured it
        responds ``503`` so it can never run unauthenticated by accident. It is
        independent of the global ``api_secret`` middleware, so enabling it does
        not change the auth requirements of any other route.

        Body (JSON):
            content: The message body / instruction (required). ``prompt`` is
                accepted as an alias.
            thread_name: Custom thread title (optional).
            channel_id: Parent channel ID (optional; defaults to startup value).
            auto_start: Start a Claude session immediately (optional, default true).
            attachments: Optional list of ``{filename, mimetype?, data}`` where
                ``data`` is base64-encoded file bytes.

        Returns (201):
            ``{"status": "spawned", "thread_id": "...", "thread_name": "...",
               "attachments_saved": N}``
        """
        # --- Opt-in + auth (independent of the global api_secret middleware) ---
        if not self.ingest_token:
            return web.json_response({"error": "Ingest endpoint is disabled"}, status=503)

        auth_header = request.headers.get("Authorization", "")
        if not auth_header.startswith("Bearer "):
            return web.json_response({"error": "Missing Authorization header"}, status=401)
        if not hmac.compare_digest(auth_header[7:], self.ingest_token):
            return web.json_response({"error": "Invalid token"}, status=401)

        try:
            data = await request.json()
        except json.JSONDecodeError:
            return web.json_response({"error": "Invalid JSON"}, status=400)

        content = (data.get("content") or data.get("prompt") or "").strip()
        if not content:
            return web.json_response({"error": "content is required"}, status=400)

        raw_channel_id = data.get("channel_id") or self.default_channel_id
        if not raw_channel_id:
            return web.json_response({"error": "No channel specified"}, status=400)

        attachments = data.get("attachments") or []
        if not isinstance(attachments, list):
            return web.json_response({"error": "attachments must be a list"}, status=400)

        # What the client says it found upstream, and how each one fared. Used
        # below to prove the bytes that arrived are the bytes that were meant to.
        manifest_entries, manifest_err = ingest_manifest.parse_manifest(
            data.get("attachments_manifest")
        )
        if manifest_err is not None:
            return web.json_response({"error": manifest_err}, status=400)

        # Optional running-summary linkage. When the client supplies a stable
        # summary_key, this ingest is one turn of a long upstream thread: ccdb
        # injects the stored summary as context and asks the session to save an
        # updated summary at the end. latest_marker is the newest upstream
        # message id in this (diff) export; it becomes the summary's marker once
        # the session saves a summary. Both are opaque strings.
        summary_key = self._valid_summary_key(data.get("summary_key"))
        raw_marker = data.get("latest_marker")
        latest_marker = str(raw_marker) if raw_marker not in (None, "") else None

        from ..cogs.claude_chat import ClaudeChatCog  # avoid circular import

        cog: ClaudeChatCog | None = self.bot.cogs.get("ClaudeChatCog")  # type: ignore[assignment]
        if cog is None:
            return web.json_response({"error": "ClaudeChatCog is not loaded"}, status=503)

        try:
            channel_id = int(raw_channel_id)
        except (TypeError, ValueError):
            return web.json_response({"error": "channel_id must be an integer"}, status=400)

        import discord as _discord

        raw = self.bot.get_channel(channel_id)
        if raw is None:
            try:
                raw = await self.bot.fetch_channel(channel_id)
            except Exception:
                logger.warning("could not fetch channel %s", channel_id, exc_info=True)
                return web.json_response({"error": "channel could not be fetched"}, status=500)

        if not isinstance(raw, _discord.TextChannel):
            return web.json_response(
                {"error": "Channel must be a text channel that supports threads"},
                status=400,
            )

        # Save attachments under a stable per-request id reused for the dir name.
        request_id = uuid.uuid4().hex
        saved_paths, err = self._save_ingest_attachments(attachments, request_id)
        if err is not None:
            return err
        # Expand any bundled .zip so the session reads individual files by path.
        saved_paths = self._expand_zip_bundles(saved_paths)

        # Verify the delivery against the manifest before anything is spawned:
        # a shortfall changes what the session is told, and (in strict mode)
        # whether a session is worth starting at all.
        # Only hash files proven to live under the ingest root — the names came
        # from the client, so containment is re-checked at the read as well.
        contained = [p for p in (self._contained_path(p) for p in saved_paths) if p is not None]
        reconciliation = ingest_manifest.reconcile(
            manifest_entries, ingest_manifest.hash_files(contained)
        )
        self._write_attachment_report(reconciliation, request_id)
        if not reconciliation.is_complete:
            logger.warning(
                "Ingest %s is missing %d attachment(s) the client declared: %s",
                request_id,
                len(reconciliation.lost),
                _sanitize_log(", ".join(e.name for e in reconciliation.lost)),
            )
            if self.ingest_require_complete:
                # Opt-in: refuse a lossy ingest outright so the client retries
                # with the full set instead of a session answering on partial
                # evidence. Off by default — a partial export is still useful,
                # as long as its gaps are stated (which they now are).
                return web.json_response(
                    {
                        "error": "Attachment delivery is incomplete",
                        "attachments": ingest_manifest.summarize_for_response(reconciliation),
                    },
                    status=409,
                )

        thread_name: str | None = data.get("thread_name") or None
        auto_start: bool = data.get("auto_start", True)

        # Generate the result id up front so it can be embedded in the prompt's
        # "save the updated summary via curl" instruction. Only produced when a
        # session actually starts and the ingest store exists.
        result_id: str | None = None
        if self.ingest_repo is not None and auto_start:
            result_id = uuid.uuid4().hex

        # Pull any stored running summary for this thread so the session has the
        # full historical context even though the attachment is just the diff.
        stored_summary = ""
        if summary_key and self.summary_repo is not None:
            existing = await self.summary_repo.get(summary_key)
            if existing is not None:
                stored_summary = existing["summary"] or ""

        prompt = self._build_ingest_prompt(
            content=content,
            saved_paths=saved_paths,
            summary_key=summary_key,
            stored_summary=stored_summary,
            result_id=result_id,
            reconciliation=reconciliation,
        )

        # When result retrieval is available, register a result row up front and
        # wire a sink that captures the session's final reply. Only meaningful
        # when the session actually starts (auto_start); otherwise no result is
        # ever produced. The row is created before spawn so the sink (which only
        # fires after the whole Claude run completes) can never race ahead of it.
        result_sink: Callable[[str | None, str | None], Awaitable[None]] | None = None
        # One-element holder for the spawned thread, so the completion sink (which
        # fires minutes later, after the session ends) can ping the owner in it.
        # Populated right after spawn_session returns — long before the sink runs.
        spawned_thread: list[discord.Thread] = []
        if result_id is not None and self.ingest_repo is not None:
            await self.ingest_repo.create(
                result_id=result_id,
                summary_key=summary_key,
                pending_marker=latest_marker,
            )
            ingest_repo = self.ingest_repo
            captured_id = result_id

            async def _capture_result(text: str | None, error: str | None) -> None:
                if error is not None:
                    await ingest_repo.set_error(captured_id, error)
                    body = "⚠️ セッションがエラーで終了しました。"
                else:
                    answer = text or ""
                    await ingest_repo.set_result(captured_id, answer)
                    if answer and spawned_thread:
                        await send_file_blobs(
                            spawned_thread[0],
                            [("ccdb-answer.md", answer.encode("utf-8"))],
                            content="-# 📎 Answer attached",
                        )
                    body = "✅ 回答ができました（このスレッドの最新メッセージ）。"
                # Ping the owner so a long-running result is delivered over
                # Discord without anyone watching a foreground poller.
                if spawned_thread:
                    await self._ingest_notify_owner(spawned_thread[0], body)

            result_sink = _capture_result

        try:
            thread = await cog.spawn_session(
                raw,
                prompt,
                thread_name=thread_name,
                auto_start=auto_start,
                result_sink=result_sink,
                working_dir=self.working_dir,
            )
        except Exception as exc:
            logger.error("ingest spawn_session failed: %s", exc, exc_info=True)
            if result_id is not None and self.ingest_repo is not None:
                await self.ingest_repo.set_error(result_id, str(exc))
            return web.json_response({"error": str(exc)}, status=500)

        if result_sink is not None:
            spawned_thread.append(thread)

        # Attach thread info for traceability. The completion sink already has
        # the thread reference above, before this await can yield to the session
        # task.
        if result_id is not None and self.ingest_repo is not None:
            await self.ingest_repo.set_thread(result_id, str(thread.id), thread.name)

        # Pull the owner into the thread and ping them on start, so the
        # unattended session is visible and they're notified again on completion
        # (via the result sink). Only when a session actually started.
        if result_sink is not None:
            await self._ingest_add_owner(thread)
            await self._ingest_notify_owner(
                thread,
                "🧵 Teams ingest セッションを開始しました。完了したらここで通知します。",
            )

        logger.info(
            "Ingested external session in thread %s (%s), %d attachment(s)",
            thread.id,
            _sanitize_log(thread.name),
            len(saved_paths),
        )
        response: dict[str, object] = {
            "status": "spawned",
            "thread_id": str(thread.id),
            "thread_name": thread.name,
            "attachments_saved": len(saved_paths),
            # The sender is the only party that can re-send a lost attachment,
            # so it gets the verdict rather than a bare count it cannot check.
            "attachments": ingest_manifest.summarize_for_response(reconciliation),
        }
        if result_id is not None:
            # Poll GET /api/ingest/{result_id} to retrieve the final reply.
            response["result_id"] = result_id
        return web.json_response(response, status=201)

    async def _ingest_add_owner(self, thread: discord.Thread) -> None:
        """Add the configured thread members to an ingest thread (best-effort).

        An ingested session runs unattended and may take many minutes; adding
        every configured operator as a thread member makes the thread show up
        in their joined list instead of having to be searched for.  Falls back
        to the single owner when no member set is configured.  Errors are
        suppressed — this is best-effort visibility, never a hard failure.
        """
        member_ids = getattr(self.bot, "thread_member_ids", None)
        if isinstance(member_ids, (set, frozenset)) and not member_ids:
            return  # explicitly off (CCDB_THREAD_MEMBER_IDS=none)
        if not isinstance(member_ids, (set, frozenset)) or not member_ids:
            owner_id = getattr(self.bot, "owner_id", None)
            if not owner_id:
                return
            member_ids = {int(owner_id)}
        with contextlib.suppress(Exception):
            import discord as _discord

            for user_id in sorted(member_ids):
                with contextlib.suppress(Exception):
                    await thread.add_user(_discord.Object(id=int(user_id)))

    async def _ingest_notify_owner(self, thread: discord.Thread, body: str) -> None:
        """Post a message in *thread* that @mentions the bot owner (no-op if unset).

        Used to ping the owner when an ingest session starts and again when it
        finishes, so a long-running result is delivered asynchronously over
        Discord without anyone watching a foreground poller. Mentioning a user
        also adds them to the thread. Errors are suppressed.
        """
        owner_id = getattr(self.bot, "owner_id", None)
        if not owner_id:
            return
        with contextlib.suppress(Exception):
            from ..discord_ui.mentions import user_mention_kwargs

            kwargs = user_mention_kwargs(int(owner_id))
            kwargs["content"] = f"{kwargs.get('content', '')} {body}".strip()
            await thread.send(**kwargs)

    def _require_ingest_repo(self) -> web.Response | None:
        """Return a 503 response if ingest result retrieval is not configured."""
        if self.ingest_repo is None:
            return web.json_response(
                {"error": "Ingest result retrieval not configured (ingest_repo is None)"},
                status=503,
            )
        return None

    async def get_ingest_result(self, request: web.Request) -> web.Response:
        """GET /api/ingest/{result_id} — poll the final result of an ingest run.

        Shares the ingest authentication model (dedicated ``ingest_token``,
        independent of the global ``api_secret`` middleware) so the same
        external client that posted the work can retrieve its answer.
        """
        if not self.ingest_token:
            return web.json_response({"error": "Ingest endpoint is disabled"}, status=503)
        auth_header = request.headers.get("Authorization", "")
        if not auth_header.startswith("Bearer "):
            return web.json_response({"error": "Missing Authorization header"}, status=401)
        if not hmac.compare_digest(auth_header[7:], self.ingest_token):
            return web.json_response({"error": "Invalid token"}, status=401)

        if err := self._require_ingest_repo():
            return err

        result_id = request.match_info["result_id"]
        record = await self.ingest_repo.get(result_id)  # type: ignore[union-attr]
        if record is None:
            return web.json_response({"error": "ingest result not found"}, status=404)

        return web.json_response(
            {
                "result_id": record["result_id"],
                "status": record["status"],
                "result": record["result"],
                "error": record["error"],
                "thread_id": record["thread_id"],
                "thread_name": record["thread_name"],
            }
        )

    # ------------------------------------------------------------------
    # Running thread summaries (/api/ingest/summary)
    # ------------------------------------------------------------------

    #: Upper bound on a client-provided summary key; it is opaque otherwise.
    MAX_SUMMARY_KEY_LEN = 512

    def _require_summary_repo(self) -> web.Response | None:
        """Return a 503 response if the thread summary store is not configured."""
        if self.summary_repo is None:
            return web.json_response(
                {"error": "Thread summaries not configured (summary_repo is None)"},
                status=503,
            )
        return None

    def _check_ingest_token(self, request: web.Request) -> web.Response | None:
        """Enforce the dedicated ingest bearer token (shared with /api/ingest)."""
        if not self.ingest_token:
            return web.json_response({"error": "Ingest endpoint is disabled"}, status=503)
        auth_header = request.headers.get("Authorization", "")
        if not auth_header.startswith("Bearer "):
            return web.json_response({"error": "Missing Authorization header"}, status=401)
        if not hmac.compare_digest(auth_header[7:], self.ingest_token):
            return web.json_response({"error": "Invalid token"}, status=401)
        return None

    # ------------------------------------------------------------------
    # Teams thread sync (/api/teams/sync) — raw messages, one file each
    # ------------------------------------------------------------------

    def _teams_store(self) -> TeamsVaultStore:
        return TeamsVaultStore(self.teams_vault_root, working_dir=self.working_dir)

    async def _read_teams_request(
        self, request: web.Request, *, require_body: bool
    ) -> tuple[tuple[ThreadRef, list, dict], None] | tuple[None, web.Response]:
        """Auth + parse the shared body shape of both sync endpoints."""
        if err := self._check_ingest_token(request):
            return None, err
        try:
            data = await request.json()
        except json.JSONDecodeError:
            return None, web.json_response({"error": "Invalid JSON"}, status=400)
        try:
            ref = teams_sync.parse_thread_ref(data.get("thread"))
            messages = teams_sync.parse_messages(data.get("messages"), require_body=require_body)
        except teams_sync.ValidationError as exc:
            return None, web.json_response({"error": str(exc)}, status=400)
        raw_coverage = data.get("coverage")
        coverage: dict = {}
        if isinstance(raw_coverage, dict):
            oldest = str(raw_coverage.get("oldest_seen_mid") or "").strip()
            if oldest.isdigit():
                coverage["oldest_seen_mid"] = oldest
            if raw_coverage.get("full_scan"):
                # A full scan means nothing above is unexamined any more.
                coverage["oldest_seen_mid"] = None
                coverage["full_scan"] = True
            raw_scan = raw_coverage.get("attachment_scan")
            if isinstance(raw_scan, dict):
                try:
                    detected = int(raw_scan.get("detected", 0))
                    ignored = int(raw_scan.get("ignored", 0))
                except (TypeError, ValueError):
                    detected = ignored = -1
                if 0 <= ignored <= detected <= 100_000:
                    coverage["attachment_scan"] = {
                        "detected": detected,
                        "ignored": ignored,
                    }
        return (ref, messages, coverage), None

    async def teams_sync_plan(self, request: web.Request) -> web.Response:
        """POST /api/teams/sync/plan — "what don't you have?".

        The client sends the mid + content hash of every message it can see (no
        bodies, so the request stays small) and gets back the subset the vault is
        missing or holds at a different hash. Nothing is written here.

        Answering from the files rather than from a stored marker is the point of
        the whole design: the client keeps no sync state, so there is no state to
        drift, and pressing the button twice is harmless.
        """
        parsed, err = await self._read_teams_request(request, require_body=False)
        if err is not None:
            return err
        ref, messages, _coverage = parsed  # type: ignore[misc]

        store = self._teams_store()
        thread_dir = store.find_thread_dir(ref)
        stored = store.load_stored(thread_dir) if thread_dir else {}
        meta = store.read_meta(thread_dir) if thread_dir else {}
        plan = teams_sync.build_plan(
            messages,
            stored,
            pending=meta.get("pending_attachments") or [],
            unavailable=meta.get("unavailable_attachments") or [],
        )
        return web.json_response(
            {
                "folder": str(thread_dir) if thread_dir else None,
                "exists": thread_dir is not None,
                "have": plan.have,
                "want_messages": plan.want_messages,
                "want_attachments": plan.want_attachments,
                # The client uses this exactly like the old summary marker, to
                # stop scrolling early. Its meaning is weaker on purpose: "this
                # is stored raw", not "this was folded into a summary". Getting
                # it wrong costs one extra sync, not a hole in the history.
                "newest_have_mid": plan.newest_have_mid,
                "pending": meta.get("pending_attachments") or [],
                "unavailable": meta.get("unavailable_attachments") or [],
                "attachment_summary": meta.get("attachment_summary")
                or {
                    "detected": 0,
                    "saved": 0,
                    "unavailable": 0,
                    "ignored": 0,
                    "pending": len(meta.get("pending_attachments") or []),
                },
                "message_count": int(meta.get("message_count") or len(stored)),
                # What this server supports, so a client can tell it apart from
                # an older one. `conversation_scope` is the permission a client
                # needs before it may upload a partially-scrolled chat: against
                # a server without it, each partial scan reports a different
                # root mid and lands in its own folder.
                "capabilities": {"conversation_scope": True},
            }
        )

    async def teams_sync_push(self, request: web.Request) -> web.Response:
        """POST /api/teams/sync/push — store the messages the plan asked for.

        Writes one Markdown file per message, the attachment bytes beside it, and
        one append-only line per message to ``chain.jsonl``. Re-sending a message
        that has not changed is a no-op beyond a refreshed timestamp, so a client
        that skips the plan step still converges — it just sends more.
        """
        parsed, err = await self._read_teams_request(request, require_body=True)
        if err is not None:
            return err
        ref, messages, coverage = parsed  # type: ignore[misc]
        if not messages:
            return web.json_response({"error": "messages is empty"}, status=400)

        store = self._teams_store()
        try:
            thread_dir = store.ensure_thread_dir(ref)
        except (OSError, ValueError) as exc:
            logger.error("Teams sync could not open a thread folder: %s", exc)
            return web.json_response({"error": "Could not open the thread folder"}, status=500)

        # `prev` links each message to the one before it in time. Known mids come
        # from the chain; the batch's own mids join them so a first sync links up
        # correctly too. mid is Unix-ms, so numeric order is chronological order.
        known = sorted(
            {int(m) for m in store.latest_chain(thread_dir)} | {int(m.mid) for m in messages}
        )
        ordered = sorted(messages, key=lambda m: int(m.mid))

        created = updated = attachments_saved = 0
        fresh_pending: list[dict] = []
        fresh_unavailable: list[dict] = []
        for msg in ordered:
            position = known.index(int(msg.mid))
            prev_mid = str(known[position - 1]) if position > 0 else None
            try:
                report = store.save_message(thread_dir, msg, ref, prev_mid=prev_mid)
            except (OSError, ValueError) as exc:
                logger.error("Teams sync failed to store a message: %s", exc)
                return web.json_response({"error": "Could not store a message"}, status=500)
            if report["action"] == "created":
                created += 1
            else:
                updated += 1
            attachments_saved += report["attachments_saved"]
            fresh_pending.extend(report["pending"])
            fresh_unavailable.extend(report["unavailable"])

        unavailable = store.merge_unavailable(thread_dir, fresh_unavailable, pushed=ordered)
        pending = store.merge_pending(
            thread_dir,
            fresh_pending,
            pushed=ordered,
            unavailable=unavailable,
        )
        meta = store.write_meta(
            thread_dir,
            ref,
            pending=pending,
            unavailable=unavailable,
            coverage=coverage,
        )
        logger.info(
            "Teams sync: %s (+%d new, %d updated, %d attachments, %d pending)",
            _sanitize_log(thread_dir.name),
            created,
            updated,
            attachments_saved,
            len(pending),
        )
        return web.json_response(
            {
                "folder": str(thread_dir),
                "created": created,
                "updated": updated,
                "attachments_saved": attachments_saved,
                # Never reported as an empty success: whatever did not arrive is
                # listed here, in thread.json and in the folder's README.
                "pending": pending,
                "unavailable": unavailable,
                "attachment_summary": meta["attachment_summary"],
                "message_count": meta["message_count"],
            }
        )

    @staticmethod
    def _valid_summary_key(value: object) -> str | None:
        """Return a trimmed key if it is a usable non-empty string, else None."""
        if not isinstance(value, str):
            return None
        key = value.strip()
        if not key or len(key) > ApiServer.MAX_SUMMARY_KEY_LEN:
            return None
        return key

    async def get_thread_summary(self, request: web.Request) -> web.Response:
        """GET /api/ingest/summary?key=... — read the running summary for a thread.

        Token-gated (same model as /api/ingest) so the external client that owns
        the thread can fetch the stored summary and ``marker`` before exporting,
        and send only the messages newer than ``marker`` (the diff).

        Returns 200 with ``exists=false`` and empty fields when the key is
        unknown — friendlier for a first-run client than a 404.
        """
        if err := self._check_ingest_token(request):
            return err
        if err := self._require_summary_repo():
            return err

        key = self._valid_summary_key(request.query.get("key"))
        if key is None:
            return web.json_response({"error": "key is required"}, status=400)

        record = await self.summary_repo.get(key)  # type: ignore[union-attr]
        if record is None:
            return web.json_response({"key": key, "exists": False, "summary": "", "marker": None})
        return web.json_response(
            {
                "key": key,
                "exists": True,
                "summary": record["summary"],
                "marker": record["marker"],
                "updated_at": record["updated_at"],
            }
        )

    async def save_thread_summary(self, request: web.Request) -> web.Response:
        """POST /api/ingest/summary — save an updated running summary.

        Internal control-plane endpoint (localhost, behind the global
        ``api_secret`` middleware — same trust model as /api/tasks): the Claude
        session spawned by an ingest run calls this with its own ``result_id``
        after drafting a reply. ccdb resolves the
        ``summary_key`` and the pending marker from the ingest row, so the marker
        only advances when a summary is actually saved (a failed session leaves
        the marker untouched and the same diff is re-exported next time).

        Body (JSON), either:
            {"result_id": "...", "summary": "..."}  (primary: marker from the row)
            {"key": "...", "summary": "...", "marker": "..."}  (direct, for tests)
        """
        if err := self._require_summary_repo():
            return err
        try:
            data = await request.json()
        except json.JSONDecodeError:
            return web.json_response({"error": "Invalid JSON"}, status=400)

        summary = data.get("summary")
        if not isinstance(summary, str):
            return web.json_response({"error": "summary is required"}, status=400)

        key: str | None = None
        marker: str | None = None
        result_id = data.get("result_id")
        if result_id:
            if self.ingest_repo is None:
                return web.json_response(
                    {"error": "result_id given but ingest_repo is not configured"}, status=503
                )
            row = await self.ingest_repo.get(str(result_id))
            if row is None:
                return web.json_response({"error": "unknown result_id"}, status=404)
            key = self._valid_summary_key(row.get("summary_key"))
            if key is None:
                return web.json_response(
                    {"error": "this ingest run has no summary_key to update"}, status=400
                )
            marker = row.get("pending_marker")
        else:
            key = self._valid_summary_key(data.get("key"))
            if key is None:
                return web.json_response({"error": "key or result_id is required"}, status=400)
            raw_marker = data.get("marker")
            marker = str(raw_marker) if raw_marker is not None else None

        record = await self.summary_repo.upsert(  # type: ignore[union-attr]
            key, summary=summary, marker=marker
        )
        return web.json_response({"status": "saved", "key": key, "marker": record["marker"]})

    async def delete_thread_summary(self, request: web.Request) -> web.Response:
        """DELETE /api/ingest/summary?key=... — drop a stored summary (reset).

        Localhost admin/reset path (registered only on the internal app). Forces
        the next export to be treated as a first run. Token-gated when an ingest
        token is configured, for parity with the other ingest routes.
        """
        if err := self._check_ingest_token(request):
            return err
        if err := self._require_summary_repo():
            return err
        key = self._valid_summary_key(request.query.get("key"))
        if key is None:
            return web.json_response({"error": "key is required"}, status=400)
        removed = await self.summary_repo.delete(key)  # type: ignore[union-attr]
        return web.json_response({"status": "deleted" if removed else "not_found", "key": key})

    # ------------------------------------------------------------------
    # Close endpoint (/api/threads/{thread_id}/close)
    # ------------------------------------------------------------------

    async def close_session(self, request: web.Request) -> web.Response:
        """POST /api/threads/{thread_id}/close — end a session from inside it.

        This exists because "close this session" is said to the agent, in the
        thread, and the agent had no way to carry it out: `/close` is a slash
        command a person runs. The authority is not invented here — the caller
        must name the ``actor`` who asked, and the request is recorded as a
        :class:`CloseAuthority.USER_INSTRUCTION` close, so an agent deciding on
        its own that it is finished remains unrepresentable.

        A turn in flight (the usual case: the agent calls this during its own
        final turn) is not killed. The service stores the request and returns
        ``pending``; the wrap-up and the archive happen when the turn ends.

        Body: ``actor`` (the person who asked), or ``done: true`` with no actor —
        a helper closing itself, allowed only when it was spawned as a helper with
        close_on_done and its ``result`` cites proof (otherwise 422: nothing closes
        and the claim is reported to the main session). Optional ``wrap_up`` is the
        session's own save point, used instead of the stored-fields summary;
        optional ``result`` is a one-line outcome posted to a helper's main thread.
        """
        if self.lifecycle is None:
            return web.json_response(
                {"error": "SessionLifecycleService not configured (lifecycle is None)"},
                status=503,
            )
        raw_thread = request.match_info.get("thread_id", "")
        if not raw_thread.isdigit():
            return web.json_response({"error": "thread_id must be numeric"}, status=400)
        try:
            body = await request.json()
        except (json.JSONDecodeError, ValueError):
            body = {}
        if not isinstance(body, dict):
            return web.json_response({"error": "body must be a JSON object"}, status=400)
        thread_id = int(raw_thread)
        actor = str(body.get("actor") or "").strip()
        wrap_up = clean_text(body.get("wrap_up"), MAX_WRAP_UP_CHARS)
        result = clean_text(body.get("result"), MAX_RESULT_CHARS)
        for field in ("wrap_up", "result"):
            if body.get(field) is not None and not isinstance(body.get(field), str):
                return web.json_response({"error": f"{field} must be text"}, status=400)
        meta = await load_meta(self.settings_repo, thread_id)
        if actor:
            authorization = CloseAuthorization.from_user_instruction(actor)
        elif body.get("done") is True:
            # A helper finished its task: allowed only when its spawn set close_on_done.
            if not is_helper(meta) or (meta or {}).get("close_on_done") is not True:
                return web.json_response(
                    {
                        "error": "this session was not opened with close_on_done; "
                        "close it only when the person asks (send their actor id)"
                    },
                    status=403,
                )
            if not cites_proof(result):
                parent_id = parent_of(meta)
                assert parent_id is not None
                await self._post_to_parent(
                    parent_id,
                    f"⚠️ {helper_ref(thread_id, hidden=(meta or {}).get('hidden') is True)}"
                    f"{(meta or {}).get('title') or ''} says it is done, "
                    f"but showed no proof, so it stayed open: {result or '(no result)'}",
                )
                return web.json_response(
                    {
                        "state": "not_closed",
                        "error": "a done close needs a result that cites proof: the command "
                        "and its output, a commit, a PR or a link. Reported to the main "
                        "session; the session stays open.",
                    },
                    status=422,
                )
            authorization = CloseAuthorization.from_workflow(FAMILY_WORKFLOW_ID, close_on_done=True)
        else:
            return web.json_response(
                {"error": "actor is required: name the person who asked for the close"},
                status=400,
            )
        # Read before any await: a close-all that finishes while this close runs
        # has already folded this helper into its summary.
        in_close_all = parent_of(meta) in self._family_closing
        if wrap_up and self.settings_repo is not None:
            await save_close_note(self.settings_repo, thread_id, wrap_up)
        outcome = await self.lifecycle.close(thread_id, authorization)
        if (
            outcome.state in (CloseState.NO_SESSION, CloseState.ALREADY_CLOSED)
            and wrap_up
            and self.settings_repo is not None
        ):
            await drop_close_note(self.settings_repo, thread_id)
        if outcome.state is CloseState.NO_SESSION:
            return web.json_response(
                {"state": outcome.state.value, "error": "no session is bound to that thread"},
                status=404,
            )
        parent_id = parent_of(meta)
        if (
            result
            and is_helper(meta)
            and parent_id is not None
            and outcome.state in (CloseState.CLOSED, CloseState.PENDING)
        ):
            if self.settings_repo is not None:
                await save_result(self.settings_repo, thread_id, result)
            if not in_close_all and parent_id not in self._family_closing:
                # A close-all folds every result into one summary instead.
                title = str((meta or {}).get("title") or f"thread {thread_id}")
                record = outcome.record
                close_id = (
                    str(record.close_requested_at or record.lifecycle_version) if record else ""
                )
                await self._wake_parent(
                    parent_id,
                    thread_id,
                    title,
                    result,
                    close_id,
                    hidden=(meta or {}).get("hidden") is True,
                )
        return web.json_response(
            {
                "state": outcome.state.value,
                "archived": outcome.archived,
                "wrap_up": outcome.wrap_up,
                "message": close_outcome_text(outcome),
            }
        )

    # ------------------------------------------------------------------
    # Session families (/api/threads/{thread_id}/children[/close])
    # ------------------------------------------------------------------

    async def _post_to_parent(self, parent_id: int, text: str) -> None:
        """Post a plain notice in a main session's thread: no turn, no pings."""
        import discord as _discord

        from ..discord_ui.chunker import chunk_message

        try:
            thread: Any = self.bot.get_channel(parent_id) or await self.bot.fetch_channel(parent_id)
            for chunk in chunk_message(text) or [text]:
                await thread.send(chunk, allowed_mentions=_discord.AllowedMentions.none())
        except Exception:
            logger.warning("could not post a helper notice to thread %s", parent_id)

    async def _wake_parent(
        self,
        parent_id: int,
        child_id: int,
        title: str,
        result: str,
        close_id: str,
        *,
        hidden: bool = False,
        notice: str | None = None,
        prompt: str | None = None,
    ) -> None:
        """Start a turn in the session that opened a finished helper, once per close.

        The parent gets the helper's result as a labelled bot note and acts on it
        without anyone writing. ``close_id`` (when the close was asked for) makes a
        repeated close call a no-op, while a reopened helper's next close reports
        again. A parent that is closed or unknown is never reopened: it gets the
        plain notice only, as before, and so does a parent whose turn could not be
        started. ``notice`` and ``prompt`` replace the "finished" wording (a helper
        that stopped without a report).
        """
        notice = notice or (
            f"✅ {helper_ref(child_id, hidden=hidden)}{' '.join(title.split())} finished: {result}"
        )
        # Checked and claimed before any await, so overlapping calls wake once.
        if self._woken.get(child_id) == close_id:
            return
        self._woken[child_id] = close_id
        if self.settings_repo is None:
            await self._post_to_parent(parent_id, notice)
            return
        wake_key = WAKE_KEY.format(thread_id=int(child_id))
        if await self.settings_repo.get(wake_key) == close_id:
            return  # this close already reported (before a restart)
        await self.settings_repo.set(wake_key, close_id)
        cog: Any = self.bot.cogs.get("ClaudeChatCog")
        parent_record = await self.session_repo.get(parent_id) if self.session_repo else None
        if cog is None or parent_record is None or not parent_record.is_open:
            await self._post_to_parent(parent_id, notice)
            return
        import discord as _discord

        # Agent text in a turn-starting post: no @everyone or user pings.
        escape = _discord.utils.escape_mentions
        prompt = (
            escape(prompt)
            if prompt
            else helper_result_prompt(
                child_id=child_id, title=escape(title), result=escape(result), hidden=hidden
            )
        )

        async def _deliver() -> None:
            try:
                parent = self.bot.get_channel(parent_id) or await self.bot.fetch_channel(parent_id)
                await cog.deliver_relayed_message(parent, prompt, interrupt=False)
            except Exception:
                logger.warning(
                    "helper %s could not wake thread %s", child_id, parent_id, exc_info=True
                )
                await self._post_to_parent(parent_id, notice)

        if parent_id in self._family_closing:
            return  # a close-all began meanwhile; its one summary carries this result
        # In the background: the helper's close call must not wait for the
        # parent's whole turn. A busy parent gets it after its current turn.
        task = asyncio.create_task(_deliver())
        self._wake_tasks.add(task)
        task.add_done_callback(self._wake_tasks.discard)

    def _is_running(self, thread_id: int) -> bool:
        cog: Any = self.bot.cogs.get("ClaudeChatCog")
        runners = getattr(cog, "_active_runners", None)
        return isinstance(runners, dict) and thread_id in runners

    async def list_thread_children(self, request: web.Request) -> web.Response:
        """GET /api/threads/{thread_id}/children — a main session's helper threads.

        Open helpers by default, newest first, each with its state (running,
        idle, closing), title, last activity and goal-card purpose. ``?all=1``
        adds the closed ones with their wrap-ups.
        """
        raw = request.match_info.get("thread_id", "")
        if not raw.isdigit():
            return web.json_response({"error": "thread_id must be an integer"}, status=400)
        if self.settings_repo is None:
            return web.json_response({"error": "thread metadata store not configured"}, status=503)
        include_closed = request.query.get("all", "") in ("1", "true", "yes")
        members = await list_children(
            self.settings_repo,
            self.session_repo,
            int(raw),
            include_closed=include_closed,
            is_running=self._is_running,
        )
        return web.json_response(
            {"parent_thread_id": raw, "children": [m.public() for m in members]}
        )

    async def close_thread_children(self, request: web.Request) -> web.Response:
        """POST /api/threads/{thread_id}/children/close — "close them all".

        The authority is the person's instruction to the main session, so the
        caller names the ``actor`` exactly like a single close. Every open helper
        is interrupted (``mode: "queue"`` waits for its turn instead) and told to
        save where it stands: a progress note in its project, then a close
        carrying its own wrap-up. The wait runs in the background: when every
        helper has closed — or ``wait_minutes`` (default 10, at most 60) has
        passed, after which idle stragglers are closed on the same authority and
        ones still mid-turn are left to close themselves — the main session
        receives one combined summary to plan the rest.
        """
        raw = request.match_info.get("thread_id", "")
        if not raw.isdigit():
            return web.json_response({"error": "thread_id must be an integer"}, status=400)
        if self.lifecycle is None or self.settings_repo is None or self.session_repo is None:
            return web.json_response({"error": "session families are not configured"}, status=503)
        try:
            body = await request.json()
        except (json.JSONDecodeError, ValueError):
            body = {}
        if not isinstance(body, dict):
            return web.json_response({"error": "body must be a JSON object"}, status=400)
        actor = str(body.get("actor") or "").strip()
        if not ACTOR_RE.fullmatch(actor):
            return web.json_response(
                {
                    "error": "actor is required: the numeric id of the person who asked "
                    "to close the helpers"
                },
                status=400,
            )
        # "Close them all" means stop where you are: interrupt by default so each
        # helper saves now rather than after a long turn; "queue" waits instead.
        mode = str(body.get("mode") or MODE_INTERRUPT).lower()
        if mode not in VALID_MODES:
            return web.json_response(
                {"error": f"mode must be one of {', '.join(VALID_MODES)}"}, status=400
            )
        wait = body.get("wait_minutes", 10)
        if isinstance(wait, bool) or not isinstance(wait, int | float) or not 0 < wait <= 60:
            return web.json_response(
                {"error": "wait_minutes must be a number above 0 and at most 60"}, status=400
            )
        from ..cogs.claude_chat import ClaudeChatCog

        cog: ClaudeChatCog | None = self.bot.cogs.get("ClaudeChatCog")  # type: ignore[assignment]
        if cog is None:
            return web.json_response({"error": "ClaudeChatCog is not loaded"}, status=503)
        parent_id = int(raw)
        if parent_id in self._family_closing:
            return web.json_response(
                {"error": "a close-all for this session is already running"}, status=409
            )
        # Claimed before any await, so two calls cannot both pass the check.
        self._family_closing.add(parent_id)
        try:
            return await self._start_close_all(cog, parent_id, actor, mode, float(wait))
        except BaseException:
            self._family_closing.discard(parent_id)
            raise

    async def _start_close_all(
        self, cog: Any, parent_id: int, actor: str, mode: str, wait: float
    ) -> web.Response:
        """Tell every open helper to save and close; the wait runs in the background."""
        assert self.settings_repo is not None
        members = [
            m
            for m in await list_children(
                self.settings_repo, self.session_repo, parent_id, is_running=self._is_running
            )
            if m.state != "no_session"
        ]
        if not members:
            self._family_closing.discard(parent_id)
            return web.json_response({"status": "none", "children": []})

        import discord as _discord

        for member in members:
            if member.hidden:
                # No thread to post in: it is closed when its turn ends (or below).
                continue
            try:
                thread = self.bot.get_channel(member.thread_id) or await self.bot.fetch_channel(
                    member.thread_id
                )
            except Exception:
                logger.warning("helper thread %s unreachable for close-all", member.thread_id)
                continue
            if not isinstance(thread, _discord.Thread):
                continue
            prompt = save_and_close_prompt(
                parent_id=parent_id, child_id=member.thread_id, actor_id=actor
            )
            asyncio.create_task(
                cog.deliver_relayed_message(thread, prompt, interrupt=mode == MODE_INTERRUPT)
            )
        task = asyncio.create_task(
            self._finish_close_all(cog, parent_id, members, actor, wait * 60)
        )
        self._family_tasks[parent_id] = task  # keeps a reference until it finishes

        def _done(finished: asyncio.Task[None]) -> None:
            self._family_tasks.pop(parent_id, None)
            self._family_closing.discard(parent_id)
            if not finished.cancelled() and finished.exception() is not None:
                logger.error(
                    "close-all for thread %s failed", parent_id, exc_info=finished.exception()
                )

        task.add_done_callback(_done)
        logger.info("close-all: %d helper(s) of thread %s", len(members), parent_id)
        return web.json_response(
            {
                "status": "closing",
                "children": [str(m.thread_id) for m in members],
                "wait_minutes": wait,
                "message": "Each helper is saving and closing; the combined summary "
                "will arrive in this thread.",
            },
            status=202,
        )

    async def _finish_close_all(
        self,
        cog: Any,
        parent_id: int,
        members: list[FamilyMember],
        actor: str,
        wait_seconds: float,
    ) -> None:
        """Wait for every helper to close, close stragglers, summarise to the parent."""
        try:
            await self._close_all_and_summarise(cog, parent_id, members, actor, wait_seconds)
        except Exception:
            logger.exception("close-all for thread %s stopped early", parent_id)
            await self._post_to_parent(
                parent_id,
                "⚠️ Closing the helper sessions stopped early. Check them with "
                f"GET /api/threads/{parent_id}/children.",
            )

    async def _close_all_and_summarise(
        self,
        cog: Any,
        parent_id: int,
        members: list[FamilyMember],
        actor: str,
        wait_seconds: float,
    ) -> None:
        assert self.session_repo is not None and self.lifecycle is not None
        loop = asyncio.get_running_loop()
        deadline = loop.time() + wait_seconds
        pending = {m.thread_id for m in members}
        while pending and loop.time() < deadline:
            await asyncio.sleep(self.family_poll_seconds)
            for child_id in list(pending):
                record = await self.session_repo.get(child_id)
                if record is None or record.is_closed:
                    pending.discard(child_id)
        unfinished: list[FamilyMember] = []
        for child_id in pending:
            member = next(m for m in members if m.thread_id == child_id)
            if self._is_running(child_id):
                # Its save-and-close turn is still queued or running and closes it;
                # closing it underneath would archive the thread that turn posts to.
                unfinished.append(member)
                continue
            outcome = await self.lifecycle.close(
                child_id, CloseAuthorization.from_user_instruction(actor)
            )
            if outcome.is_pending:
                unfinished.append(member)
        closed: list[tuple[FamilyMember, str | None]] = []
        for member in members:
            record = await self.session_repo.get(member.thread_id)
            if record is not None and record.is_closed:
                closed.append((member, record.wrap_up))
        text = combined_summary(closed=closed, unfinished=unfinished)
        parent_record = await self.session_repo.get(parent_id)
        if parent_record is None or not parent_record.is_open:
            # The main session was closed meanwhile: leave the summary in its thread,
            # but never reopen it or start a turn there.
            await self._post_to_parent(parent_id, text)
            return
        try:
            parent = self.bot.get_channel(parent_id) or await self.bot.fetch_channel(parent_id)
            await cog.deliver_relayed_message(parent, text, interrupt=False)
        except Exception:
            logger.warning("close-all summary could not reach thread %s", parent_id, exc_info=True)

    # ------------------------------------------------------------------
    # Startup resume endpoint (/api/mark-resume)
    # ------------------------------------------------------------------

    def _require_resume_repo(self) -> web.Response | None:
        """Return a 503 response if resume_repo is not configured."""
        if self.resume_repo is None:
            return web.json_response(
                {"error": "PendingResumeRepository not configured (resume_repo is None)"},
                status=503,
            )
        return None

    async def mark_resume(self, request: web.Request) -> web.Response:
        """POST /api/mark-resume — mark a thread for resumption after bot restart.

        Call this **before** running ``systemctl restart discord-bot`` (or any
        equivalent restart command) from within a Claude Code session.  On the
        next bot startup the ``on_ready`` handler will detect the marker,
        re-spawn Claude in this thread, and then delete the marker.

        Body (JSON):
            thread_id: Discord thread ID (required).
            session_id: Claude session ID for ``--resume`` continuity (optional).
            reason: Human-readable reason string (optional, default ``self_restart``).
            resume_prompt: The message to post + send to Claude on resume
                           (optional; a sensible default is used if omitted).

        Returns (201):
            ``{"status": "marked", "id": <row_id>}``
        """
        if err := self._require_resume_repo():
            return err

        try:
            data = await request.json()
        except json.JSONDecodeError:
            return web.json_response({"error": "Invalid JSON"}, status=400)

        raw_thread_id = data.get("thread_id")
        if not raw_thread_id:
            return web.json_response({"error": "thread_id is required"}, status=400)

        try:
            thread_id = int(raw_thread_id)
        except (TypeError, ValueError):
            return web.json_response({"error": "thread_id must be an integer"}, status=400)

        session_id: str | None = data.get("session_id") or None
        reason: str = str(data.get("reason") or "self_restart")
        resume_prompt: str | None = data.get("resume_prompt") or None

        # Auto-resolve session_id from the sessions table if not provided.
        if session_id is None and self.session_repo is not None:
            try:
                record = await self.session_repo.get(thread_id)
                if record is not None:
                    session_id = record.session_id
                    logger.debug(
                        "mark-resume: auto-resolved session_id=%s for thread %d",
                        session_id,
                        thread_id,
                    )
            except Exception:
                logger.warning(
                    "mark-resume: failed to auto-resolve session_id for thread %d",
                    thread_id,
                    exc_info=True,
                )

        row_id = await self.resume_repo.mark(  # type: ignore[union-attr]
            thread_id,
            session_id=session_id,
            reason=reason,
            resume_prompt=resume_prompt,
        )
        logger.info(
            "Thread %d marked for resume (reason=%s, session_id=%s)",
            thread_id,
            str(reason).replace("\r", "").replace("\n", ""),
            str(session_id).replace("\r", "").replace("\n", ""),
        )
        return web.json_response({"status": "marked", "id": row_id}, status=201)

    async def _send_lounge_to_discord(self, label: str, message: str, posted_at: str) -> None:
        """Mirror a lounge message to the configured Discord lounge channel.

        Best-effort and self-healing: if the channel has been deleted or the bot
        can no longer see it, the mirror disables itself for the rest of the
        process so a removed channel doesn't warn on every post. The lounge DB
        record is already saved by the caller, so disabling the mirror never
        loses a message — it only stops the human-facing echo.
        """
        import discord

        if self._lounge_mirror_disabled or not self.lounge_channel_id:
            return
        try:
            channel = self.bot.get_channel(self.lounge_channel_id)
            if channel is None:
                channel = await self.bot.fetch_channel(self.lounge_channel_id)
            if hasattr(channel, "send"):
                timestamp = posted_at[11:16] if len(posted_at) >= 16 else posted_at
                await channel.send(f"**[{label}]** {message} *({timestamp})*")  # type: ignore[union-attr]
        except (discord.NotFound, discord.Forbidden):
            self._lounge_mirror_disabled = True
            logger.warning(
                "Lounge mirror channel %s is gone or inaccessible; disabling the "
                "Discord mirror for this process (the DB lounge is unaffected).",
                self.lounge_channel_id,
            )
        except Exception:
            logger.warning("Failed to forward lounge message to Discord", exc_info=True)

    @staticmethod
    def _build_poll(poll_data: dict) -> discord.Poll | web.Response:
        """Build a discord.Poll from API request data.

        Returns a Poll on success, or a web.Response (400) on validation error.
        """
        import discord

        question = poll_data.get("question")
        if not question:
            return web.json_response({"error": "poll.question is required"}, status=400)

        answers = poll_data.get("answers")
        if not answers or len(answers) < 2:
            return web.json_response(
                {"error": "poll.answers must have at least 2 items"}, status=400
            )

        duration_hours = poll_data.get("duration_hours", 24)
        allow_multiselect = poll_data.get("allow_multiselect", False)

        poll = discord.Poll(
            question=question,
            duration=timedelta(hours=duration_hours),
            multiple=allow_multiselect,
        )

        for answer in answers:
            if isinstance(answer, str):
                poll.add_answer(text=answer)
            elif isinstance(answer, dict):
                kwargs: dict = {"text": answer["text"]}
                if "emoji" in answer:
                    kwargs["emoji"] = answer["emoji"]
                poll.add_answer(**kwargs)

        return poll

    @staticmethod
    def _build_embed(
        message: str,
        title: str | None = None,
        color: int | None = None,
    ) -> discord.Embed:
        """Build a Discord embed for notification display."""
        import discord

        return discord.Embed(
            title=title or "Notification",
            description=message,
            color=color or 0x00BFFF,
            timestamp=datetime.now(),
        )
