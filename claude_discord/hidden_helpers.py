"""Hidden helpers: helper sessions that run with no Discord thread.

The owner (4 Dec 2026, "Should helper chats show in Discord?"): every helper a main
session opened added a thread to their sidebar. With ``CCDB_HELPERS_HIDDEN=on`` a
helper spawned over ``POST /api/spawn`` (``"role": "helper"``) runs headless:

- no thread is created; the session is filed under a derived key (the same kind
  of key a Teams conversation gets, never a Discord snowflake), with origin
  ``hidden-helper`` so the Discord sweeps and archive never look for a thread;
- everything it says is kept in a transcript file (``CCDB_HELPERS_TRANSCRIPT_DIR``,
  default ``~/.local/state/ccdb/hidden-helpers``), and Claude Code keeps its own
  session log as always;
- it closes itself exactly like a visible helper (``/api/threads/<key>/close`` with
  ``done`` and a result with proof), which posts the one-line result in the chat
  that started it and wakes that chat;
- a helper whose turn ends without closing (or whose run fails) is closed by the
  bot and its last words are posted in the parent chat, because nobody can reply
  to a session that has no thread;
- the parent's Jog lists the helpers still working (:func:`open_helper_labels`).

Off by default: other instances keep visible helper threads.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
import os
import uuid
from collections.abc import Awaitable, Callable, Container, Mapping, Sequence
from pathlib import Path
from typing import Any

from claude_code_core.frontend import ActivitySpec, Notice, OutboundFile
from claude_code_core.memory_surface import MemoryActivity, MemorySurface

from .cogs._run_helper import run_claude_with_config
from .cogs.headless_backend import build_headless_runner
from .cogs.run_config import RunConfig
from .session_family import CHILD_PREFIX, HIDDEN_ORIGIN, is_helper, list_children, load_meta

logger = logging.getLogger(__name__)

__all__ = [
    "HIDDEN_ORIGIN",
    "TranscriptSurface",
    "enabled",
    "open_helper_labels",
    "reconcile_hidden_helpers",
    "run_hidden_helper",
    "transcript_dir",
]

ENV = "CCDB_HELPERS_HIDDEN"
TRANSCRIPT_ENV = "CCDB_HELPERS_TRANSCRIPT_DIR"
#: How much of a helper's last words reach the parent when it stops without a result.
MAX_LAST_WORDS = 300

_ON = frozenset({"1", "on", "true", "yes"})


def enabled(env: Mapping[str, str] | None = None) -> bool:
    values = os.environ if env is None else env
    return values.get(ENV, "").strip().lower() in _ON


def transcript_dir(env: Mapping[str, str] | None = None) -> Path:
    values = os.environ if env is None else env
    configured = values.get(TRANSCRIPT_ENV, "").strip()
    if configured:
        return Path(configured).expanduser()
    return Path.home() / ".local" / "state" / "ccdb" / "hidden-helpers"


class TranscriptSurface(MemorySurface):
    """A surface nobody watches: what the session says is appended to a file."""

    def __init__(self, path: Path, *, external_id: str, working_dir: str | None = None) -> None:
        super().__init__(external_id=external_id, working_dir=working_dir, frontend=HIDDEN_ORIGIN)
        self.path = path

    @classmethod
    def new(cls, folder: Path, *, working_dir: str | None = None) -> TranscriptSurface:
        external_id = uuid.uuid4().hex
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        return cls(folder / f"{external_id}.md", external_id=external_id, working_dir=working_dir)

    def _write(self, text: str) -> None:
        stamp = dt.datetime.now().strftime("%H:%M:%S")
        try:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(f"[{stamp}] {text.rstrip()}\n\n")
        except OSError:
            logger.warning("hidden helper transcript %s not writable", self.path)

    async def send_text(self, text: str) -> str | None:
        ref = await super().send_text(text)
        self._write(text)
        return ref

    async def send_notice(self, notice: Notice) -> str | None:
        ref = await super().send_notice(notice)
        self._write(" ".join(part for part in (notice.title, notice.body) if part))
        return ref

    async def open_activity(self, spec: ActivitySpec) -> MemoryActivity:
        self._write(f"({spec.title}{': ' + spec.detail if spec.detail else ''})")
        return await super().open_activity(spec)

    async def deliver_files(self, files: Sequence[OutboundFile]) -> None:
        await super().deliver_files(files)
        self._write("files: " + ", ".join(f.path or f.display_name for f in files))


async def run_hidden_helper(
    cog: Any,
    surface: TranscriptSurface,
    prompt: str,
    *,
    working_dir: str | None,
    backend: str | None,
    model: str | None,
    finish: Callable[[int, str | None], Awaitable[None]],
) -> None:
    """Run the helper's turn on ``surface``, then let ``finish`` close it.

    The run is registered in the chat cog's active-run table for its length, so
    the lifecycle sees a turn in flight (a self-close is ``pending`` until the
    turn ends) and the parent's helper list shows it running. ``finish`` gets the
    key and the last reply, whatever happened to the run.
    """
    key = surface.thread_key
    runners: dict[int, Any] = getattr(cog, "_active_runners", {})
    tasks: dict[int, Any] = getattr(cog, "_active_tasks", {})
    settings = getattr(cog, "_backend_settings", None)
    replies: list[str | None] = []

    async def keep_reply(text: str | None, _error: str | None) -> None:
        replies.append(text)

    # Taken before any await, so the helper counts as running from the start.
    runners[key] = surface
    current = asyncio.current_task()
    if current is not None:
        tasks[key] = current
    try:
        if backend and settings is not None:
            await settings.set_backend(backend, thread_id=key)
            if model:
                await settings.set_model(backend, model, thread_id=key)
        runner = await build_headless_runner(
            cog.runner,
            factory=getattr(cog, "_factory", None),
            settings=settings,
            thread_id=key,
            working_dir=working_dir,
        )
        runners[key] = runner
        await run_claude_with_config(
            RunConfig(
                surface=surface,
                runner=runner,
                prompt=prompt,
                repo=cog.repo,
                registry=getattr(cog, "_registry", None),
                backend_settings=settings,
                session_origin=HIDDEN_ORIGIN,
                result_sink=keep_reply,
                on_runner_changed=lambda live: runners.__setitem__(key, live),
            )
        )
    except Exception:
        logger.exception("hidden helper %s stopped with an error", key)
    finally:
        runners.pop(key, None)
        if tasks.get(key) is current:
            tasks.pop(key, None)
    try:
        await finish(key, replies[-1] if replies else None)
    except Exception:
        logger.exception("hidden helper %s could not be closed", key)


def last_words(reply: str | None) -> str:
    text = " ".join((reply or "").split())
    if len(text) > MAX_LAST_WORDS:
        text = text[: MAX_LAST_WORDS - 1].rstrip() + "…"
    return text or "(it said nothing)"


def short_title(title: str) -> str:
    """``helper for lyra: check prices`` → ``check prices``."""
    text = " ".join(str(title or "").split())
    for prefix in (CHILD_PREFIX + " ", "helper:"):
        if text.startswith(prefix):
            _, _, rest = text.partition(":")
            return rest.strip() or text
    return text


async def open_helper_labels(
    store: Any, repo: Any, parent_id: int, *, now: dt.datetime | None = None
) -> tuple[str, ...]:
    """The parent's helpers still working, in plain words: ``check prices (12 min)``."""
    if store is None or repo is None:
        return ()
    moment = now or dt.datetime.now(dt.UTC)
    labels: list[str] = []
    for member in await list_children(store, repo, parent_id):
        if member.state in ("closed", "no_session"):
            continue
        meta = await load_meta(store, member.thread_id) or {}
        if not is_helper(meta):
            # A side chat in the same folder is listed under the main too; it is not
            # a helper (The owner, 5 Dec: the email manager showed as Ultraplan's helper).
            continue
        label = short_title(member.title)
        started = meta.get("started_at")
        if isinstance(started, str):
            try:
                begun = dt.datetime.fromisoformat(started)
            except ValueError:
                begun = None
            if begun is not None and begun.tzinfo is not None:
                minutes = max(0, int((moment - begun).total_seconds() // 60))
                label += f" ({minutes} min)"
        labels.append(label)
    return tuple(labels)


#: Why a hidden helper found open at startup stopped: its run died with the bot.
RESTART_REASON = "The bot restarted while it was working."


async def reconcile_hidden_helpers(
    *,
    repo: Any,
    store: Any,
    lifecycle: Any,
    notify: Callable[[int, str], Awaitable[None]],
    running: Container[int] = (),
) -> list[int]:
    """Close hidden helpers a bot restart cut off, and tell each parent chat once.

    A visible helper is picked back up in its thread; a hidden one has no thread
    to resume into, so its open session (origin ``hidden-helper``, no run in
    ``running``) would otherwise stay "working" forever and hold a helper seat.
    Runs on startup and on every reconnect; a helper still running is left alone,
    and a closed one is never told twice. Returns the keys it closed.
    """
    from .session_family import FAMILY_WORKFLOW_ID, parent_of, save_close_note
    from .session_lifecycle import CloseAuthorization, CloseState

    closed: list[int] = []
    for record in await repo.open_rows():
        key = int(record.thread_id)
        if record.origin != HIDDEN_ORIGIN or key in running:
            continue
        if store is not None:
            await save_close_note(store, key, f"Stopped without a result. {RESTART_REASON}")
        outcome = await lifecycle.close(
            key, CloseAuthorization.from_workflow(FAMILY_WORKFLOW_ID, close_on_done=True)
        )
        if outcome.state is not CloseState.CLOSED:
            continue
        closed.append(key)
        meta = await load_meta(store, key)
        parent_id = parent_of(meta)
        if parent_id is None:
            continue
        name = short_title(str((meta or {}).get("title") or "helper"))
        try:
            await notify(
                parent_id,
                f"⚠️ The hidden helper **{name}** stopped without a result.\n{RESTART_REASON}",
            )
        except Exception:
            logger.warning("could not tell thread %s its helper stopped", parent_id)
    if closed:
        logger.info("Closed %d hidden helper(s) cut off by a restart", len(closed))
    return closed


async def post_plain(bot: Any, channel_id: int, text: str) -> None:
    """A notice in a chat: no turn, and no one is pinged."""
    import discord

    channel = bot.get_channel(channel_id) or await bot.fetch_channel(channel_id)
    await channel.send(text, allowed_mentions=discord.AllowedMentions.none())
