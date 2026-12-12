"""HTTP routes and the Discord side of Ultrabuild (``/api/builds``).

The planning session calls ``POST /api/builds`` when the owner answers a project's
build-order card. Part, checker and merge sessions report back over
``POST /api/builds/{id}/report``; the planning session resumes a stopped part or
a paused build over ``POST /api/builds/{id}/resume``. Off unless
``CCDB_ULTRABUILD=on``. The state machine lives in :mod:`claude_discord.ultrabuild`;
this module only adapts it to the bot: sessions start through
``ClaudeChatCog.spawn_session`` (same path as ``/api/spawn``), wake through
``deliver_relayed_message`` (same path as a finished helper waking its main) and
close through the lifecycle service as a close-on-done workflow. With
``CCDB_ULTRABUILD_QUIET=on`` the part, checker and merge sessions run hidden
instead (:mod:`claude_discord.ultrabuild_headless`: no Discord thread, transcript
in the build folder) and progress goes to the project's Deck tab as a Builds note.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from typing import TYPE_CHECKING, Any

from aiohttp import web

from ..session_family import latest_part, save_close_note
from ..session_lifecycle import CloseAuthorization
from ..ultrabuild import Build, UltrabuildConfig, UltrabuildEngine
from ..ultrabuild_git import GitOps
from ..ultrabuild_headless import HeadlessSessions
from ..ultrabuild_progress import part_rows, write_builds_note

if TYPE_CHECKING:
    from .api_server import ApiServer

logger = logging.getLogger(__name__)

WORKFLOW_ID = "ultrabuild"


class DiscordBuildBridge:
    """:class:`claude_discord.ultrabuild.BuildBridge` on top of the API server."""

    def __init__(self, server: ApiServer, config: UltrabuildConfig) -> None:
        self.server = server
        self.config = config
        self._tasks: set[asyncio.Task[None]] = set()
        # Always there so a hidden session is still reached after quiet is turned off.
        self.headless: HeadlessSessions | None = HeadlessSessions(
            self._make_runner, root=config.worktree_root, replay_unanswered=False
        )

    def _make_runner(self, backend: str, model: str, session: int, working_dir: str) -> Any:
        """The runner a chat session would get, for a hidden session id."""
        cog: Any = self.server.bot.cogs.get("ClaudeChatCog")
        if cog is None:
            raise RuntimeError("ClaudeChatCog is not loaded")
        factory = getattr(cog, "_factory", None)
        if factory is not None:
            runner = factory.build(backend=backend, model=model, thread_id=session)
        elif backend == "claude":
            runner = cog.runner.clone(thread_id=session, model=model)
        else:
            raise RuntimeError(f"no runner factory for the {backend} backend")
        runner.working_dir = working_dir
        return runner

    async def _channel(self, channel_id: int) -> Any:
        bot = self.server.bot
        return bot.get_channel(channel_id) or await bot.fetch_channel(channel_id)

    async def start_session(
        self,
        *,
        build: Build,
        title: str,
        prompt: str,
        working_dir: str,
        backend: str,
        model: str,
        effort: str = "",
    ) -> int:
        import discord as _discord

        if self.config.quiet and self.headless is not None:
            return await self.headless.start(
                folder=os.path.join(os.path.dirname(build.merge_worktree), "sessions"),
                title=title,
                prompt=prompt,
                working_dir=working_dir,
                backend=backend,
                model=model,
                effort=effort,
            )
        cog: Any = self.server.bot.cogs.get("ClaudeChatCog")
        if cog is None:
            raise RuntimeError("ClaudeChatCog is not loaded")
        channel_id = build.channel_id or self.server.default_channel_id
        if not channel_id:
            raise RuntimeError("no channel for build sessions")
        channel = await self._channel(int(channel_id))
        if not isinstance(channel, _discord.TextChannel):
            raise RuntimeError("build sessions need a text channel")

        async def set_effort(new_thread: Any) -> None:
            # Saved as the thread's own effort, so every turn (fix rounds too) uses it.
            settings = getattr(cog, "_backend_settings", None)
            if effort and settings is not None:
                await settings.set_effort(backend, effort, thread_id=new_thread.id)

        thread = await cog.spawn_session(
            channel,
            # Briefs carry agent-written words (cards, findings): never a ping.
            _discord.utils.escape_mentions(prompt),
            thread_name=title,
            auto_start=True,
            invite_user_id=build.user_id,
            working_dir=working_dir,
            backend=backend,
            model=model,
            voice_addressable=False,
            before_start=set_effort,
        )
        # Recorded under the planning session (not as a helper: build parts are
        # closed by the build itself and do not use up the main's helper seats).
        await self.server._record_thread_metadata(
            thread.id, build.planning_thread_id, None, title=str(thread.name)
        )
        return int(thread.id)

    async def _newest(self, thread_id: int) -> int:
        """The newest part of a chat that handed off (its old thread is closed for good).

        A build keeps the planning thread it started from; without this its wake-ups and
        notices reopen that closed thread (The owner, 5 Dec: two Ultraplan threads).
        """
        store = self.server.settings_repo
        if store is None:
            return thread_id
        try:
            return await latest_part(store, thread_id)
        except Exception:
            logger.warning("ultrabuild: could not look up thread %s's newest part", thread_id)
            return thread_id

    async def newest_chat(self, thread_id: int, project_dir: str) -> int:
        """Where build news goes (``CCDB_ULTRABUILD_NEWEST_CHAT``): the planning chat's
        newest part; when that is closed and no part 2 was recorded, the newest open main
        chat of the build's project folder (The owner, 7 Dec: news reached an old chat)."""
        newest = await self._newest(thread_id)
        repo = self.server.session_repo
        if repo is None:
            return newest
        try:
            row = await repo.get(newest)
            if row is None or row.is_open:
                return newest
            return await self._newest_main(repo, project_dir) or newest
        except Exception:
            logger.warning("ultrabuild: could not find the newest chat for %s", thread_id)
            return newest

    async def _newest_main(self, repo: Any, project_dir: str) -> int | None:
        """The newest open main chat in *project_dir*: not a helper, worker, side chat or
        handed-off part (the same tests as Ultraplan's ``find_main``, which picks the
        oldest and skips Ultraplan). For the Discord Bot's own folder its planning chat,
        Ultraplan, counts as one of its chats wherever Ultraplan works."""
        from ..folder_labels import bot_folder, bot_part, folder_name
        from ..folder_main import _is_worker, normalize
        from ..session_family import child_ids, is_helper, load_meta
        from ..ultraplan import _handed_off, _not_a_main
        from ..ultraplan import thread_id as ultraplan_chat

        store = self.server.settings_repo
        folder = normalize(project_dir)
        ultra = ultraplan_chat()
        bots = ultra is not None and (
            folder_name(project_dir) == bot_folder() or bool(bot_part(project_dir))
        )
        side = set(await child_ids(store, ultra)) if store and ultra is not None else set()
        best: int | None = None
        for row in await repo.open_rows():
            tid = int(row.thread_id)
            if not (bots and tid == ultra):
                if normalize(row.working_dir) != folder or tid in side:
                    continue
                if store is not None and (
                    is_helper(await load_meta(store, tid))
                    or await _is_worker(store, tid)
                    or await _handed_off(store, tid)
                    or await _not_a_main(store, tid)
                ):
                    continue
            if best is None or tid > best:  # Discord ids grow with time: newest wins
                best = tid
        return best

    async def message_session(self, thread_id: int, prompt: str) -> None:
        import discord as _discord

        if self.headless is not None and self.headless.owns(thread_id):
            await self.headless.message(thread_id, prompt)
            return
        thread_id = await self._newest(thread_id)
        cog: Any = self.server.bot.cogs.get("ClaudeChatCog")
        if cog is None:
            raise RuntimeError("ClaudeChatCog is not loaded")
        thread = await self._channel(thread_id)
        prompt = _discord.utils.escape_mentions(prompt)

        async def _deliver() -> None:
            try:
                await cog.deliver_relayed_message(thread, prompt, interrupt=False)
            except Exception:
                logger.warning("ultrabuild: could not start a turn in %s", thread_id, exc_info=True)

        # In the background: a busy session gets it after its current turn, and
        # the build must not wait for a whole turn.
        task = asyncio.create_task(_deliver())
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def session_running(self, thread_id: int) -> bool:
        """Whether a build session has a turn running now (right after a restart, none
        of the hidden ones does)."""
        if self.headless is not None and self.headless.owns(thread_id):
            return self.headless.is_running(thread_id)
        return bool(self.server._is_running(thread_id))

    async def stop_session(self, thread_id: int) -> bool:
        """Stop a build session's running turn and keep the session (The owner said stop)."""
        if self.headless is not None and self.headless.owns(thread_id):
            return await self.headless.pause(thread_id)
        cog: Any = self.server.bot.cogs.get("ClaudeChatCog")
        if cog is None:
            return False
        return bool(await cog.stop_turn(thread_id))

    async def close_session(self, thread_id: int, wrap_up: str) -> None:
        if self.headless is not None and self.headless.owns(thread_id):
            await self.headless.close(thread_id, wrap_up)
            return
        if self.server.lifecycle is None:
            logger.warning("ultrabuild: no lifecycle service; thread %s stays open", thread_id)
            return
        if self.server.settings_repo is not None and wrap_up:
            await save_close_note(self.server.settings_repo, thread_id, wrap_up)
        await self.server.lifecycle.close(
            thread_id, CloseAuthorization.from_workflow(WORKFLOW_ID, close_on_done=True)
        )

    async def notice(self, thread_id: int, text: str) -> None:
        await self.server._post_to_parent(await self._newest(thread_id), text)

    async def alert(self, text: str, *, user_id: int | None) -> bool:
        import discord as _discord

        if self.config.alerts_channel_id is None:
            return False
        try:
            channel = await self._channel(self.config.alerts_channel_id)
            mention = f"<@{user_id}> " if user_id else ""
            await channel.send(
                f"{mention}{text}"[:1900],
                # Only the build's own person is pinged: the text carries agent-written
                # words (part reasons), which must not ping anyone else.
                allowed_mentions=_discord.AllowedMentions(
                    everyone=False,
                    roles=False,
                    users=[_discord.Object(id=user_id)] if user_id else False,
                ),
            )
            return True
        except Exception:
            logger.warning("ultrabuild: could not post to the Alerts channel", exc_info=True)
            return False

    async def builds_post(self, text: str) -> bool:
        """Build news in the #builds channel (``CCDB_BUILDS_CHANNEL_ID``); never a ping."""
        import discord as _discord

        if self.config.builds_channel_id is None:
            return False
        try:
            channel = await self._channel(self.config.builds_channel_id)
            await channel.send(text[:1900], allowed_mentions=_discord.AllowedMentions.none())
            return True
        except Exception:
            logger.warning("ultrabuild: could not post to the #builds channel", exc_info=True)
            return False

    async def show_progress(self, build: Build, text: str) -> None:
        """Quiet builds: the project's Deck tab shows each part, its state and minutes."""
        if not (self.config.quiet and self.config.deck_home):
            return
        await asyncio.to_thread(write_builds_note, self.config.deck_home, build.project_dir, text)

    async def set_jog(self, thread_id: int, now: str) -> None:
        if self.server.settings_repo is None:
            return
        thread_id = await self._newest(thread_id)
        lock = self.server._goal_locks.setdefault(thread_id, asyncio.Lock())
        try:
            async with lock:
                await self.server._update_goal_card(thread_id, {"now": now})
        except Exception:
            logger.warning("ultrabuild: could not update the Jog line", exc_info=True)


class UltrabuildRoutes:
    """``/api/builds`` handlers; the engine is made on first use (stores wire late)."""

    def __init__(self, server: ApiServer) -> None:
        self.server = server
        self.engine: UltrabuildEngine | None = None
        self._rearm_task: asyncio.Task[list[str]] | None = None

    def register(self, app: web.Application) -> None:
        app.router.add_post("/api/builds", self.start)
        app.router.add_get("/api/builds", self.list_builds)
        app.router.add_get("/api/builds/{build_id}", self.get_build)
        app.router.add_post("/api/builds/{build_id}/report", self.report)
        app.router.add_post("/api/builds/{build_id}/resume", self.resume)

    def _engine(self) -> UltrabuildEngine | web.Response:
        if self.engine is None:
            config = UltrabuildConfig.from_env()
            if not config.enabled:
                return web.json_response(
                    {"error": "Ultrabuild is off on this bot (CCDB_ULTRABUILD=on turns it on)"},
                    status=503,
                )
            if self.server.settings_repo is None:
                return web.json_response({"error": "builds need the settings store"}, status=503)
            self.engine = UltrabuildEngine(
                self.server.settings_repo,
                DiscordBuildBridge(self.server, config),
                GitOps(),
                config,
            )
        if not self.engine.config.enabled:
            return web.json_response({"error": "Ultrabuild is off on this bot"}, status=503)
        return self.engine

    def start_rearm(self) -> asyncio.Task[list[str]] | None:
        """Once Discord is ready, re-arm saved running builds' timers (bot start)."""
        if self._rearm_task is not None:
            return self._rearm_task
        enabled = self.engine.config.enabled if self.engine else UltrabuildConfig.from_env().enabled
        if not enabled:
            return None

        async def run() -> list[str]:
            wait = getattr(self.server.bot, "wait_until_ready", None)
            if wait is not None:
                await wait()
            engine = self._engine()  # after ready: the stores are wired by now
            if isinstance(engine, web.Response):
                return []
            try:
                armed = await engine.rearm()
            except Exception:
                logger.warning("ultrabuild: could not re-arm saved builds", exc_info=True)
                return []
            if armed:
                logger.info("ultrabuild: re-armed %d running build(s)", len(armed))
            return armed

        self._rearm_task = asyncio.get_running_loop().create_task(run())
        return self._rearm_task

    @staticmethod
    async def _body(request: web.Request) -> Any:
        try:
            return await request.json()
        except (json.JSONDecodeError, ValueError):
            return None

    async def start(self, request: web.Request) -> web.Response:
        """POST /api/builds — start a build from an approved plan's parts."""
        engine = self._engine()
        if isinstance(engine, web.Response):
            return engine
        status, payload = await engine.start(await self._body(request))
        return web.json_response(payload, status=status)

    async def list_builds(self, request: web.Request) -> web.Response:
        """GET /api/builds — recent builds, newest first, with part counts."""
        del request
        engine = self._engine()
        if isinstance(engine, web.Response):
            return engine
        builds = await engine.list_builds()
        return web.json_response(
            {
                "builds": [
                    {
                        "id": b.id,
                        "title": b.title,
                        "state": b.state,
                        "project_dir": b.project_dir,
                        "counts": b.counts(),
                        "jog": engine.jog_line(b),
                        "parts": part_rows(b, engine.now()),
                        "progress": engine.progress(b),
                    }
                    for b in builds
                ]
            }
        )

    async def get_build(self, request: web.Request) -> web.Response:
        """GET /api/builds/{id} — one build with every part's state."""
        engine = self._engine()
        if isinstance(engine, web.Response):
            return engine
        build = await engine.load(request.match_info["build_id"])
        if build is None:
            return web.json_response({"error": "no such build"}, status=404)
        return web.json_response(
            {
                "build": build.public(),
                "jog": engine.jog_line(build),
                "progress": engine.progress(build),
            }
        )

    async def report(self, request: web.Request) -> web.Response:
        """POST /api/builds/{id}/report — a part, checker or merge session reports."""
        engine = self._engine()
        if isinstance(engine, web.Response):
            return engine
        status, payload = await engine.report(
            request.match_info["build_id"], await self._body(request)
        )
        return web.json_response(payload, status=status)

    async def resume(self, request: web.Request) -> web.Response:
        """POST /api/builds/{id}/resume — go on after the owner answered (part or budget)."""
        engine = self._engine()
        if isinstance(engine, web.Response):
            return engine
        status, payload = await engine.resume(
            request.match_info["build_id"], await self._body(request)
        )
        return web.json_response(payload, status=status)
