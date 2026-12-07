"""Project homes: a project that needs the owner always has a channel and a main chat.

The owner (5 Dec 2026): "for them to be made and put on Discord so I can go to them
like the others; we will have more pop up". When a project waits on them (open Deck
cards on its tab, or a build paused or stuck) but has no project channel and/or no
open main chat, the bot makes them:

- the project channel, by the same rules as every other one
  (:mod:`claude_discord.project_channels`: icon + folder + crew word, PROJECTS
  category);
- a plan-mode main chat thread in it, bound to the project folder, whose first
  message is a short note of what waits (``Deck project (Menkar): 2 cards waiting``).
  No turn runs (no model call); the chat starts when he replies.

It runs on each Ultraplan status read (the pinned board refreshes every 30 s),
before the Jog and result-line links are filled, so those links point at the new
chat and channel. Each project is handled once per bot run; the chat made is kept
in the settings store, so a restart reuses it while it is open instead of making
a second one. A chat he closed is made again only after a restart, and only while
cards still wait. Folders that are not projects never get one: a project root
itself (``CCDB_PROJECT_ROOTS``, e.g. projects), the Discord Bot's own folder
(that is Ultraplan) and hidden folders.

On only where project channels are on (``CCDB_PROJECT_CHANNELS`` + category).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import re
import time
from collections.abc import Callable, MutableMapping
from pathlib import PurePosixPath
from typing import Any

from . import project_channels
from .ultraplan_status import ProjectStatus, Snapshot

logger = logging.getLogger(__name__)

__all__ = ["STORE_KEY", "ProjectHomes", "is_project", "note", "waits_on_him"]

#: Settings key holding the main chat this feature made for a project folder.
STORE_KEY = "project_home:{key}"
ROOTS_ENV = "CCDB_PROJECT_ROOTS"
#: A failed attempt is tried again after this long (Discord hiccup, missing permission).
RETRY_SECONDS = 600.0


def _norm(path: str) -> str:
    return os.path.normpath(os.path.expanduser(path.strip())) if path.strip() else ""


def _roots() -> set[str]:
    raw = os.environ.get(ROOTS_ENV, "")
    return {r for r in (_norm(p) for p in re.split(r"[,\n" + os.pathsep + "]", raw)) if r}


def is_project(folder: str) -> bool:
    """A real project folder: not a project root, the bot's own folder or one of its
    parts (the Deck), home or hidden."""
    from .folder_labels import bot_folder, bot_part

    norm = _norm(folder)
    if not norm or norm in _roots() or norm == _norm("~") or norm == os.sep:
        return False
    if any(part.startswith(".") for part in PurePosixPath(norm).parts) or bot_part(norm):
        return False
    return project_channels.folder_slug(norm) != project_channels.folder_slug(bot_folder())


def waits_on_him(p: ProjectStatus) -> bool:
    """Open Deck cards, or a build paused or stuck on them."""
    return bool(p.cards or p.builds_waiting)


def note(p: ProjectStatus) -> str:
    """The new chat's first message: ``Deck project (Menkar): 2 cards waiting``."""
    who = f"{p.name} ({p.crew})" if p.crew else p.name
    parts: list[str] = []
    if p.cards:
        parts.append(f"{p.cards} card{'s' if p.cards != 1 else ''} waiting")
    parts.extend(p.builds_waiting)
    return f"{who}: {' · '.join(parts)}"


class ProjectHomes:
    """Makes the missing channel and main chat for projects that wait on them."""

    def __init__(
        self,
        *,
        cog: Callable[[], Any],
        store: Any,
        repo: Any,
        opened: MutableMapping[str, int],
        owner: Callable[[], int | None] = lambda: None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._cog = cog
        self._store = store
        self._repo = repo
        #: The server's folder -> chat map of chats opened with no turn yet (shared
        #: with Ultraplan's routing, so their next piece for the project goes there).
        self._opened = opened
        self._owner = owner
        self._clock = clock
        self._done: set[str] = set()
        self._failed: dict[str, float] = {}
        self._lock = asyncio.Lock()

    async def ensure(self, snap: Snapshot) -> list[str]:
        """Give every waiting project its channel and main chat; the folders acted on.

        Also fills ``chat`` for projects whose main chat is one this made (it has no
        turn yet, so :func:`~claude_discord.ultraplan.find_main` can't see it)."""
        if not project_channels.enabled():
            return []
        manager = getattr(self._cog(), "project_channels", None)
        if not isinstance(manager, project_channels.ProjectChannels):
            return []
        acted: list[str] = []
        async with self._lock:
            for p in snap.projects:
                if not waits_on_him(p) or not is_project(p.key):
                    continue
                if p.chat is None:
                    p.chat = await self._known_chat(p.key)
                if p.key in self._done:
                    continue
                failed = self._failed.get(p.key)
                if failed is not None and self._clock() - failed < RETRY_SECONDS:
                    continue
                try:
                    if await self._make(p, manager):
                        acted.append(p.key)
                except Exception:
                    self._failed[p.key] = self._clock()
                    logger.warning("project home for %s failed", p.key, exc_info=True)
                    continue
                self._failed.pop(p.key, None)
                self._done.add(p.key)
        return acted

    async def _make(self, p: ProjectStatus, manager: project_channels.ProjectChannels) -> bool:
        """Make what is missing; True when something was made."""
        if p.chat is not None:
            if await manager.existing(p.key) is not None:
                return False
            made = await manager.channel_for(None, p.key)
            if made is None:
                raise RuntimeError("the project channel could not be made")
            logger.info("Project home: made channel %s for %s", made.name, p.key)
            return True
        home = await manager.channel_for(None, p.key)
        if home is None:
            raise RuntimeError("no project channel to open the main chat in")
        from .thread_mode import with_mode

        owner = self._owner()
        thread = await self._cog().spawn_session(
            home,
            note(p),
            thread_name=with_mode(p.name, "plan"),
            working_dir=p.key,
            invite_user_id=owner,
            auto_start=False,
        )
        tid = int(thread.id)
        p.chat = tid
        self._opened[p.key] = tid
        if self._store is not None:
            await self._store.set(STORE_KEY.format(key=p.key), str(tid))
        with contextlib.suppress(Exception):
            from .voice_tags import VoiceTagger

            await VoiceTagger(self._cog().bot, self._store, session_repo=self._repo).tag_thread(
                thread
            )
        logger.info("Project home: opened main chat %s for %s", tid, p.key)
        return True

    async def _known_chat(self, key: str) -> int | None:
        """The still-open chat this made for *key* (this run's, else the stored one)."""
        candidates: list[int] = []
        if key in self._opened:
            candidates.append(int(self._opened[key]))
        if self._store is not None:
            with contextlib.suppress(Exception):
                raw = await self._store.get(STORE_KEY.format(key=key))
                if raw and str(raw).isdigit():
                    candidates.append(int(raw))
        for tid in candidates:
            record = await self._repo.get(tid) if self._repo is not None else None
            if record is not None and getattr(record, "lifecycle_state", "open") == "open":
                self._opened.setdefault(key, tid)
                return tid
        return None
