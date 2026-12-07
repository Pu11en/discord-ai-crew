"""HTTP routes for Ultraplan's hidden project workers (``CCDB_ULTRAPLAN_WORKERS=on``).

The pool itself is :mod:`claude_discord.ultraplan_workers`. This module only
adapts it to the bot: workers run as hidden sessions
(:class:`~claude_discord.ultrabuild_headless.HeadlessSessions`, runner built the
same way as a chat session's), results are posted in the Ultraplan thread, and
cards go on the project's Deck tab through :mod:`claude_discord.deck_cards`.

Routes (all behind the API's bearer token; 404 while workers are off):

- ``POST /api/ultraplan/report`` ``{worker, short, full | full_file, picture?}``:
  a worker's result. The full report is saved in the project, the short one is
  posted in Ultraplan unchanged.
- ``GET /api/ultraplan/report?project=<name>``: the newest full report ("tell
  me more"); ``POST /api/ultraplan/tell-more`` ``{project?}`` also posts it.
- ``POST /api/ultraplan/ask`` ``{worker, kind: guess|yes, title, what?, options?}``.
- ``POST /api/ultraplan/yes`` ``{text, card_id?}``: the owner said yes.
- ``GET /api/ultraplan/workers``: every worker and what it is doing.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import TYPE_CHECKING, Any

from aiohttp import web

from .. import ultraplan_switch, ultraplan_workers
from ..deck_cards import writer_from_env as deck_writer_from_env
from ..ultrabuild_headless import HeadlessSessions
from ..ultraplan import thread_id as ultraplan_thread_id
from ..ultraplan_workers import WorkerPool

if TYPE_CHECKING:
    from .api_server import ApiServer

logger = logging.getLogger(__name__)

#: Discord's limit is 2000; a little room for safety.
CHUNK = 1900


def chunks(text: str, size: int = CHUNK) -> list[str]:
    """Split ``text`` into Discord-sized messages, at line ends where possible."""
    out: list[str] = []
    rest = text.strip()
    while len(rest) > size:
        cut = rest.rfind("\n", 0, size)
        if cut <= 0:
            cut = size
        out.append(rest[:cut].rstrip())
        rest = rest[cut:].lstrip("\n")
    if rest:
        out.append(rest)
    return out


class UltraplanWorkerRoutes:
    def __init__(self, server: ApiServer) -> None:
        self.server = server
        self._pool: WorkerPool | None = None
        self._watch: asyncio.Task[None] | None = None

    def register(self, app: web.Application) -> None:
        app.router.add_post("/api/ultraplan/report", self.report)
        app.router.add_get("/api/ultraplan/report", self.get_report)
        app.router.add_post("/api/ultraplan/tell-more", self.tell_more)
        app.router.add_post("/api/ultraplan/ask", self.ask)
        app.router.add_post("/api/ultraplan/yes", self.yes)
        app.router.add_post("/api/ultraplan/verify", self.verify)
        app.router.add_get("/api/ultraplan/workers", self.list_workers)

    # -- the pool ----------------------------------------------------------------

    def enabled(self) -> bool:
        return ultraplan_workers.enabled() and ultraplan_thread_id() is not None

    def takes(self, folder: str) -> bool:
        """Whether *folder*'s work goes to a hidden worker: workers on, the project is
        in the trial (``CCDB_ULTRAPLAN_SWITCHED``) and the owner has not said 'go back'."""
        return self.enabled() and ultraplan_switch.uses_worker(folder)

    def pool(self) -> WorkerPool:
        if self._pool is None:
            root = str(ultraplan_workers.state_dir())
            holder: list[WorkerPool] = []

            async def on_idle(sid: int) -> None:
                if holder:
                    await holder[0].on_idle(sid)

            sessions = HeadlessSessions(self._make_runner, root=root, on_idle=on_idle)
            owner = getattr(self.server.bot, "owner_id", None)
            self._pool = WorkerPool(
                sessions,
                root=root,
                post=self._post,
                deck=deck_writer_from_env(),
                owner_id=owner if isinstance(owner, int) else None,
                # One ledger file for hand-offs and every registered job kind.
                jobs=self.server.ultraplan_jobs,
                record=self._record,
            )
            holder.append(self._pool)
            try:
                self._watch = asyncio.get_running_loop().create_task(self._pool.watch())
            except RuntimeError:
                self._watch = None
        return self._pool

    def _make_runner(self, backend: str, model: str, session: int, working_dir: str) -> Any:
        """The runner a chat session would get, for a hidden worker id."""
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
        if hasattr(runner, "steerable"):
            # The owner's card: new words reach the running job right away.
            runner.steerable = True
        return runner

    async def _ultraplan(self) -> Any:
        """The Ultraplan thread (or channel), or ``None`` when Ultraplan is off."""
        target = ultraplan_thread_id()
        if target is None:
            return None
        bot = self.server.bot
        return bot.get_channel(target) or await bot.fetch_channel(target)

    async def _post(self, text: str, files: list[str]) -> int | None:
        """One message in Ultraplan; only the owner may be pinged."""
        import discord

        channel = await self._ultraplan()
        if channel is None:
            return None
        attachments = [discord.File(path) for path in files]
        sent = await channel.send(
            text,
            files=attachments or discord.utils.MISSING,
            allowed_mentions=discord.AllowedMentions(
                everyone=False, roles=False, users=True, replied_user=False
            ),
        )
        return getattr(sent, "id", None)

    async def _record(self, folder: str, project: str, short: str, files: list[str]) -> None:
        """A quiet copy of a finished result in the project's own channel
        (``CCDB_ULTRAPLAN_CHANNEL_RECORD=on``): no ping, no notification."""
        if not ultraplan_switch.record_enabled():
            return
        import discord

        cog: Any = self.server.bot.cogs.get("ClaudeChatCog")
        channels = getattr(cog, "project_channels", None)
        if channels is None:
            return
        channel = await channels.channel_for(None, folder)
        if channel is None:
            return
        await channel.send(
            ultraplan_switch.record_text(project, short),
            files=[discord.File(path) for path in files] or discord.utils.MISSING,
            silent=True,
            allowed_mentions=discord.AllowedMentions.none(),
        )

    async def post_line(self, text: str) -> None:
        """One plain line in Ultraplan (e.g. which jobs resumed after a restart)."""
        await self._post(text, [])

    async def feed(self, folder: str, project: str, words: str, *, small: bool = False) -> str:
        return await self.pool().feed(folder, project, words, small=small)

    # -- routes ------------------------------------------------------------------

    async def _body(self, request: web.Request) -> dict[str, Any] | web.Response:
        if not self.enabled():
            return web.json_response({"error": "Ultraplan workers are off"}, status=404)
        try:
            data = await request.json()
        except json.JSONDecodeError:
            return web.json_response({"error": "Invalid JSON"}, status=400)
        if not isinstance(data, dict):
            return web.json_response({"error": "JSON body must be an object"}, status=400)
        return data

    @staticmethod
    def _worker(data: dict[str, Any]) -> int | None:
        try:
            return int(data["worker"])
        except (KeyError, TypeError, ValueError):
            return None

    async def report(self, request: web.Request) -> web.Response:
        data = await self._body(request)
        if isinstance(data, web.Response):
            return data
        sid = self._worker(data)
        if sid is None:
            return web.json_response({"error": "worker is required"}, status=400)
        fields = {k: data.get(k) for k in ("short", "full", "full_file", "picture")}
        if not all(v is None or isinstance(v, str) for v in fields.values()):
            return web.json_response({"error": "fields must be strings"}, status=400)
        try:
            record = await self.pool().report(
                sid,
                short=fields["short"] or "",
                full=fields["full"],
                full_file=fields["full_file"],
                picture=fields["picture"],
            )
        except KeyError:
            return web.json_response({"error": "unknown worker"}, status=404)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response({"status": "posted", **record}, status=201)

    async def get_report(self, request: web.Request) -> web.Response:
        if not self.enabled():
            return web.json_response({"error": "Ultraplan workers are off"}, status=404)
        found = self.pool().latest_report(request.query.get("project") or None)
        if found is None:
            return web.json_response({"error": "no report yet"}, status=404)
        return web.json_response(found)

    async def tell_more(self, request: web.Request) -> web.Response:
        data = await self._body(request)
        if isinstance(data, web.Response):
            return data
        project = data.get("project")
        found = self.pool().latest_report(project if isinstance(project, str) else None)
        if found is None:
            return web.json_response({"error": "no report yet"}, status=404)
        import discord

        channel = await self._ultraplan()
        for part in chunks(f"**{found['project']}: full report**\n{found['full']}"):
            await channel.send(part, allowed_mentions=discord.AllowedMentions.none())
        return web.json_response(found)

    async def ask(self, request: web.Request) -> web.Response:
        data = await self._body(request)
        if isinstance(data, web.Response):
            return data
        sid = self._worker(data)
        if sid is None:
            return web.json_response({"error": "worker is required"}, status=400)
        options = data.get("options")
        if options is not None and not (
            isinstance(options, list) and all(isinstance(o, str) for o in options)
        ):
            return web.json_response({"error": "options must be a list of strings"}, status=400)
        try:
            result = await self.pool().ask(
                sid,
                kind=str(data.get("kind") or ""),
                title=str(data.get("title") or ""),
                what=str(data.get("what") or ""),
                options=options,
                to=str(data.get("to") or ""),
                subject=str(data.get("subject") or ""),
            )
        except KeyError:
            return web.json_response({"error": "unknown worker"}, status=404)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response(result, status=201)

    async def yes(self, request: web.Request) -> web.Response:
        data = await self._body(request)
        if isinstance(data, web.Response):
            return data
        text = data.get("text")
        card_id = data.get("card_id")
        if not isinstance(text, str) or (card_id is not None and not isinstance(card_id, str)):
            return web.json_response({"error": "text is required"}, status=400)
        return web.json_response(await self.pool().yes(text, card_id=card_id))

    async def verify(self, request: web.Request) -> web.Response:
        """A worker checks, right before sending, that the owner said yes to exactly this email."""
        data = await self._body(request)
        if isinstance(data, web.Response):
            return data
        sid = self._worker(data)
        fields = [data.get(k) for k in ("draft_id", "to", "subject", "what")]
        if sid is None or not all(isinstance(v, str) for v in fields):
            return web.json_response(
                {"error": "worker, draft_id, to, subject and what are required"}, status=400
            )
        draft, to, subject, what = (str(v) for v in fields)
        ok = self.pool().verify(sid, draft, to=to, subject=subject, what=what)
        return web.json_response({"ok": ok})

    async def list_workers(self, request: web.Request) -> web.Response:
        if not self.enabled():
            return web.json_response({"error": "Ultraplan workers are off"}, status=404)
        pool = self.pool()
        return web.json_response({"workers": pool.status(), "yeses": pool.waiting_yeses()})
