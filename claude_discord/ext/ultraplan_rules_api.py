"""The live side of Ultraplan's fixed rules (:mod:`claude_discord.ultraplan_rules`).

:class:`LiveWork` reaches the real work: the hidden project workers
(``ultraplan_workers``), the builds (``ultrabuild``) and the visible chats
running in a project folder. Nothing here calls a model.

- **stop**: the project's worker stops (work kept), its builds pause with their
  sessions stopped (worktrees and sessions kept), and chats running in that
  folder stop their turn (the session is kept; the next message resumes it).
  ``None`` = all of it, builds too. The Ultraplan chat itself never stops.
- **go on**: stopped workers send their kept work again; stopped builds tell
  each session to carry on where it was.
- **deliver**: words go to the project's worker when workers are on, else to
  the project's main chat. Keyed by the Discord message id, so a repeat is
  skipped by the worker.
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import TYPE_CHECKING, Any

from .. import (
    deck_refill,
    project_channels,
    ultraplan_rules,
    ultraplan_switches,
    ultraplan_workers,
)
from ..deck_cards import writer_from_env as deck_writer_from_env
from ..ultraplan import build_piece_message, find_main, is_ultraplan
from ..ultraplan import thread_id as ultraplan_thread_id
from ..ultraplan_rules import FixedRules, pretty
from ..ultraplan_status import deck_tabs
from ..ultraplan_switch import uses_worker

if TYPE_CHECKING:
    from .api_server import ApiServer

logger = logging.getLogger(__name__)


def _inside(path: str | None, folder: str) -> bool:
    if not path:
        return False
    real, root = os.path.realpath(path), os.path.realpath(folder)
    return real == root or real.startswith(root.rstrip("/") + "/")


class LiveWork:
    def __init__(self, server: ApiServer) -> None:
        self.server = server
        self._tasks: set[asyncio.Task[Any]] = set()

    def _pool(self) -> Any:
        routes = self.server.ultraplan_workers
        return routes.pool() if routes.enabled() else None

    def _engine(self) -> Any:
        routes = self.server.ultrabuild
        engine = routes._engine()
        return engine if hasattr(engine, "hold") else None

    def _cog(self) -> Any:
        return self.server.bot.cogs.get("ClaudeChatCog")

    def projects(self) -> list[str]:
        folders = [t["folder"] for t in deck_tabs(os.environ.get("CCDB_DECK_HOME"))]
        pool = self._pool()
        if pool is not None:
            folders += [w["folder"] for w in pool.status().values()]
        return [f for f in dict.fromkeys(folders) if f]

    async def stop(self, folder: str | None) -> list[str]:
        out: list[str] = []
        pool = self._pool()
        if pool is not None:
            out += [f"{name}'s worker" for name in await pool.stop(folder)]
        engine = self._engine()
        if engine is not None:
            out += [f"build {title}" for title in await engine.hold(folder)]
        cog = self._cog()
        chats = 0
        if cog is not None:
            for thread_id, runner in list(getattr(cog, "_active_runners", {}).items()):
                if is_ultraplan(thread_id):
                    continue
                if folder is not None and not _inside(getattr(runner, "working_dir", None), folder):
                    continue
                with _Quiet():
                    if await cog.stop_turn(thread_id):
                        chats += 1
        if chats:
            out.append(f"{chats} chat{'s' if chats != 1 else ''}")
        return out

    async def go_on(self, folder: str | None) -> list[str]:
        out: list[str] = []
        pool = self._pool()
        if pool is not None:
            out += [f"{name}'s worker" for name in await pool.go_on(folder)]
        engine = self._engine()
        if engine is not None:
            out += [f"build {title}" for title in await engine.go_on(folder)]
        return out

    async def deliver(self, folder: str, words: str, *, key: str) -> bool:
        await project_channels.unpark(self._cog(), folder)  # back from 💤 PARKED first
        pool = self._pool()
        if pool is not None and uses_worker(folder):  # switch-over: trial / go back
            await pool.feed(folder, pretty(folder), words, piece=f"fixed:{key}")
            return True
        cog = self._cog()
        if cog is None:
            return False
        main = await find_main(self.server.settings_repo, self.server.session_repo, folder)
        thread = self.server.bot.get_channel(main) if main is not None else None
        if thread is None and main is not None:
            with _Quiet():
                thread = await self.server.bot.fetch_channel(main)
        if thread is None:
            return False
        source = ultraplan_thread_id() or 0
        message = build_piece_message(text=words, from_thread=source)
        posted: asyncio.Future[bool] = asyncio.get_running_loop().create_future()

        async def on_posted(_ids: list[str]) -> None:
            if not posted.done():
                posted.set_result(True)

        async def relay() -> None:
            try:
                await cog.deliver_relayed_message(
                    thread,
                    message,
                    interrupt=False,
                    display_text=message,
                    resume_latest=True,
                    posted_sink=on_posted,
                )
                # Its turn ended: a Deck tab left dry wakes the project's main chat.
                await deck_refill.after_ultraplan(self.server, [folder])
            except Exception:
                logger.warning("Ultraplan fixed rules: relay to %s failed", main, exc_info=True)
            finally:
                if not posted.done():
                    posted.set_result(False)  # it never reached the chat

        # The relay runs the chat's whole turn; it counts as delivered once the words
        # are posted in that chat, not before (and not only when the turn ends).
        task = asyncio.create_task(relay())
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return await posted


class _Quiet:
    """Log and swallow one failure (a single chat that won't stop never blocks the rest)."""

    def __enter__(self) -> None:
        return None

    def __exit__(self, kind: object, exc: BaseException | None, tb: object) -> bool:
        if exc is not None and isinstance(exc, Exception):
            logger.warning("Ultraplan fixed rules: one step failed", exc_info=exc)
            return True
        return False


def install(server: ApiServer) -> FixedRules | None:
    """Register the live fixed rules when ``CCDB_ULTRAPLAN_FIXED_RULES=on``."""
    if not ultraplan_rules.enabled():
        ultraplan_rules.register(None)
        return None
    state = ultraplan_workers.state_dir() / "fixed-rules.json"
    rules = FixedRules(deck_writer_from_env(), LiveWork(server), state_file=str(state))
    # "turn off recording": the instance's own switches (CCDB_ULTRAPLAN_SWITCHES).
    rules.switches = ultraplan_switches.from_env()
    sorters = getattr(server, "ultraplan_sorters", None)
    if sorters is not None:
        # A yes to "Start a new project for X?" makes the folder and opens its chat.
        rules.new_project = sorters.start_new_project
    ultraplan_rules.register(rules)
    return rules
