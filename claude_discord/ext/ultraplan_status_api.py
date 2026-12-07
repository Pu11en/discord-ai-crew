"""Ultraplan status in the bot (``CCDB_ULTRAPLAN_STATUS=on``): live data, pinned board.

The text work is :mod:`claude_discord.ultraplan_status`. This module only reads
the bot's live state for it and keeps the pinned board current:

- :meth:`UltraplanStatusRoutes.read` gathers a fresh snapshot (Ultraplan's
  workers, running chats, Ultrabuild builds, every Deck tab); it is registered
  as the status source, so "what's running?" and Ultraplan's Jog read it too;
- ``GET /api/ultraplan/status``: the same snapshot as JSON plus its answer,
  board and Jog lines (404 while status is off);
- :class:`BoardKeeper` posts one board in Ultraplan, pins it, and edits that
  same message whenever what it says changes (checked every
  ``CCDB_ULTRAPLAN_STATUS_EVERY`` seconds, default 30). Its id is kept in the
  settings store, so a restart edits the same message instead of posting again.

No model call anywhere: everything is read from the bot's own state.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import time
from collections.abc import Awaitable, Callable
from dataclasses import asdict
from typing import TYPE_CHECKING, Any, Protocol

from aiohttp import web

from .. import folder_labels
from .. import ultraplan_status as us
from ..ultraplan import thread_id as ultraplan_thread_id

if TYPE_CHECKING:
    from .api_server import ApiServer

logger = logging.getLogger(__name__)


class _Store(Protocol):
    async def get(self, key: str) -> str | None: ...

    async def set(self, key: str, value: str) -> None: ...


class BoardKeeper:
    """One pinned board message in Ultraplan, edited in place when it changes."""

    def __init__(
        self,
        *,
        read: Callable[[], Awaitable[us.Snapshot]],
        channel: Callable[[], Awaitable[Any]],
        store: _Store | None,
        thread_id: int,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.read = read
        self.channel = channel
        self.store = store
        self.thread_id = thread_id
        self.clock = clock
        #: The board's id when there is no settings store to keep it in.
        self._message_id: int | None = None
        self._lock = asyncio.Lock()

    @property
    def _key(self) -> str:
        return us.BOARD_KEY.format(thread_id=self.thread_id)

    async def _saved_id(self) -> int | None:
        if self.store is None:
            return self._message_id
        raw = await self.store.get(self._key)
        try:
            return int(raw) if raw else None
        except ValueError:
            return None

    async def _remember(self, message_id: int) -> None:
        self._message_id = message_id
        if self.store is not None:
            await self.store.set(self._key, str(message_id))

    async def refresh(self) -> bool:
        """Read fresh and make the pinned board say it; True when a message was posted or edited.

        The board message itself is checked every time (not a copy in memory), so a
        deleted board is posted again and an unpinned one is pinned again, even when
        nothing it says has changed.
        """
        async with self._lock:
            text = us.board_text(await self.read(), now=self.clock())
            body = us.board_body(text)
            import discord

            none = discord.AllowedMentions.none()
            channel = await self.channel()
            if channel is None:
                return False
            message = None
            saved = await self._saved_id()
            if saved is not None:
                try:
                    message = await channel.fetch_message(saved)
                except discord.NotFound:
                    message = None
            changed = False
            if message is None:
                message = await channel.send(text, allowed_mentions=none)
                await self._remember(message.id)
                changed = True
            elif us.board_body(getattr(message, "content", "") or "") != body:
                await message.edit(content=text, allowed_mentions=none)
                changed = True
            if getattr(message, "pinned", False) is not True:
                try:
                    await message.pin(reason="Ultraplan status board")
                except discord.HTTPException:
                    # Tried again on the next refresh.
                    logger.warning("Ultraplan status: board could not be pinned", exc_info=True)
            return changed

    async def run(self, every: float) -> None:
        while True:
            try:
                await self.refresh()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.warning("Ultraplan status: board update failed", exc_info=True)
            await asyncio.sleep(every)


class UltraplanStatusRoutes:
    def __init__(self, server: ApiServer) -> None:
        self.server = server
        self.board: BoardKeeper | None = None
        self._task: asyncio.Task[None] | None = None
        self.homes: Any = None

    def enabled(self) -> bool:
        return us.enabled()

    def register(self, app: web.Application) -> None:
        app.router.add_get("/api/ultraplan/status", self.get_status)
        if self.enabled():
            us.register(self.read)

    # -- live data -----------------------------------------------------------------

    def _build_threads(self, builds: list[Any]) -> set[int]:
        ids: set[int] = set()
        for build in builds:
            ids.update(i for i in (getattr(build, "final_thread_id", None),) if i)
            for part in getattr(build, "parts", []):
                for name in ("thread_id", "check_thread_id", "merge_thread_id"):
                    value = getattr(part, name, None)
                    if isinstance(value, int):
                        ids.add(value)
        return ids

    async def _builds(self) -> list[Any]:
        routes = getattr(self.server, "ultrabuild", None)
        if routes is None:
            return []
        engine = routes._engine()
        if isinstance(engine, web.Response):
            return []
        return await engine.list_builds()

    async def read(self) -> us.Snapshot:
        """A fresh snapshot of every project (never cached)."""
        workers: dict[str, Any] = {}
        yeses: list[dict[str, Any]] = []
        reports: list[dict[str, Any]] = []
        worker_ids: set[int] = set()
        pool_routes = getattr(self.server, "ultraplan_workers", None)
        if pool_routes is not None and pool_routes.enabled():
            pool = pool_routes.pool()
            workers = pool.status()
            yeses = pool.waiting_yeses()
            reports = pool.reports()
            worker_ids = {int(w["sid"]) for w in workers.values() if w.get("sid") is not None}
        builds = await self._builds()
        skip = worker_ids | self._build_threads(builds)
        ultraplan = ultraplan_thread_id()
        if ultraplan is not None:
            skip.add(ultraplan)
        running = self.server._running_thread_ids()
        store = getattr(self.server, "settings_repo", None)
        sessions = [
            {
                "working_dir": s.working_dir,
                "state": getattr(s, "execution_state", "running"),
                "now": await self._now_words(store, s),
            }
            for s in self.server._active_sessions()
            if s.thread_id in running and s.thread_id not in skip and s.working_dir
        ]
        home = os.environ.get("CCDB_DECK_HOME", "").strip()
        deck = await asyncio.to_thread(us.deck_tabs, home)
        crews = await folder_labels.crew_words(store)
        if home and crews:
            await asyncio.to_thread(folder_labels.write_deck_crews, home, crews)
        snap = us.collect(
            now=time.time(),
            workers=workers,
            yeses=yeses,
            reports=reports,
            sessions=sessions,
            builds=[asdict(b) for b in builds],
            deck=deck,
            finished=await self._open_finished(skip),
            crews=crews,
        )
        await self._stories(store, snap)
        await self._homes().ensure(snap)
        await self._links(snap)
        return snap

    def _homes(self) -> Any:
        """Makes the missing channel and main chat for projects that wait on them
        (The owner, 5 Dec: "for them to be made and put on Discord so I can go to them")."""
        if self.homes is None:
            from ..project_homes import ProjectHomes

            server = self.server

            def owner() -> int | None:
                raw = os.environ.get("DISCORD_OWNER_ID", "").strip()
                found = int(raw) if raw.isdigit() else getattr(server.bot, "owner_id", None)
                return found if isinstance(found, int) and found > 0 else None

            self.homes = ProjectHomes(
                cog=lambda: server.bot.cogs.get("ClaudeChatCog"),
                store=getattr(server, "settings_repo", None),
                repo=getattr(server, "session_repo", None),
                opened=server._ultraplan_opened,
                owner=owner,
            )
        return self.homes

    async def _links(self, snap: us.Snapshot) -> None:
        """Projects with cards waiting: their existing project channel (The owner, 5 Dec:
        "when there are cards then the thread and the channel folder should come").
        The main chat comes from :meth:`_stories` (open chats only)."""
        from .. import project_channels

        cog = self.server.bot.cogs.get("ClaudeChatCog")
        for project in snap.projects:
            if project.cards or project.builds_waiting:
                project.channel = await project_channels.existing_channel_id(cog, project.key)

    async def _stories(self, store: Any, snap: us.Snapshot) -> None:
        """Each shown project's own words: its main chat's goal card (last done, next)."""
        from ..goal_card import load_goal_card
        from ..ultraplan import find_main

        repo = getattr(self.server, "session_repo", None)
        if store is None or repo is None:
            return
        for project in snap.projects:
            try:
                main = await find_main(store, repo, project.key)
                project.chat = main
                card = await load_goal_card(store, main) if main is not None else None
            except Exception:
                logger.warning("Ultraplan status: story of %s unreadable", project.name)
                continue
            us.tell_story(project, card)

    @staticmethod
    async def _now_words(store: Any, session: Any) -> str:
        """What a running chat says it is doing: its goal card's 'now' line, else the
        start of its turn's message (not a relayed Ultraplan piece's wrapper)."""
        from ..goal_card import load_goal_card

        try:
            card = await load_goal_card(store, int(session.thread_id))
        except Exception:
            card = None
        if card is not None and card.now.strip():
            return card.now
        task = str(getattr(session, "description", "") or "").strip()
        return "" if task.startswith(("📨", "[", "<")) else task

    async def _open_finished(self, skip: set[int]) -> list[dict[str, Any]]:
        """Pieces their project chats finished lately, only while that chat is open."""
        repo = getattr(self.server, "session_repo", None)
        out: list[dict[str, Any]] = []
        for record in us.finished_pieces():
            if record["chat"] in skip:
                continue
            try:
                row = await repo.get(record["chat"]) if repo is not None else None
            except Exception:
                continue
            if getattr(row, "lifecycle_state", None) == "open":
                out.append(record)
        return out

    async def get_status(self, request: web.Request) -> web.Response:
        if not self.enabled():
            return web.json_response({"error": "Ultraplan status is off"}, status=404)
        snap = await self.read()
        return web.json_response(
            {
                "projects": [asdict(p) | {"group": p.group} for p in snap.projects],
                "cards": snap.cards,
                "yeses": snap.yeses,
                "answer": us.answer_text(snap),
                "board": us.board_text(snap, now=time.time()),
                "jog": list(us.jog_lines(snap)),
                "blocks": list(us.project_blocks(snap, skip=[folder_labels.bot_folder()])),
                "waiting": us.jog_waiting(snap),
            }
        )

    # -- the pinned board ------------------------------------------------------------

    async def _channel(self) -> Any:
        target = ultraplan_thread_id()
        if target is None:
            return None
        bot = self.server.bot
        return bot.get_channel(target) or await bot.fetch_channel(target)

    def start(self) -> None:
        """Keep the pinned board current (only when status and Ultraplan are on)."""
        target = ultraplan_thread_id()
        if not self.enabled() or target is None or self._task is not None:
            return
        self.board = BoardKeeper(
            read=self.read,
            channel=self._channel,
            store=self.server.settings_repo,
            thread_id=target,
        )
        self._task = asyncio.get_running_loop().create_task(self._run(self.board))

    async def _run(self, board: BoardKeeper) -> None:
        wait_ready = getattr(self.server.bot, "wait_until_ready", None)
        if wait_ready is not None:
            await wait_ready()
        await board.run(us.every())

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._task
            self._task = None
        us.register(None)
