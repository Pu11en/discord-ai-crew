"""HTTP side of Ultraplan's small door (``CCDB_ULTRAPLAN_INTAKE=on``).

- ``POST /api/ultraplan/intake`` ``{source, text, request_id?}``: posts their exact
  words into the Ultraplan chat as a labelled bot message ("From voice: ...");
  from there it goes the way a typed message does. Discord is the only record.
  202 with the message id (the "intake id"); the same ``request_id`` again
  (also at the same moment, or after a restart) answers 200 with the same id
  and posts nothing. 400 bad input, 404 while off.
- ``POST /api/ultraplan/intake/ai`` ``{"available": bool}``: marks the AI away
  (new messages get the ✅ and "got it, will sort when the AI is back") or back
  (catch-up then handles what waited, in order).
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import TYPE_CHECKING, Any

from aiohttp import web

from .. import ultraplan_intake as ui

if TYPE_CHECKING:
    from ..cogs.ultraplan_intake_glue import UltraplanIntake
    from .api_server import ApiServer

logger = logging.getLogger(__name__)
MAX_REQUEST_ID = 120
#: Settings key per request id: the message it posted (a retry, even after a
#: restart, answers with that message instead of posting again).
RECEIPT_KEY = "ultraplan_door_request:{request_id}"


class UltraplanIntakeRoutes:
    def __init__(self, server: ApiServer) -> None:
        self.server = server
        #: In memory too, for an instance without a settings store.
        self._receipts: dict[str, str] = {}
        #: One door post at a time: two copies of one request can't both post.
        self._posting = asyncio.Lock()

    def register(self, app: web.Application) -> None:
        app.router.add_post("/api/ultraplan/intake", self.intake)
        app.router.add_post("/api/ultraplan/intake/ai", self.set_ai)

    def _glue(self) -> UltraplanIntake | None:
        cog: Any = self.server.bot.cogs.get("ClaudeChatCog")
        return getattr(cog, "ultraplan_intake", None)

    @staticmethod
    async def _body(request: web.Request) -> dict[str, Any] | web.Response:
        try:
            data = await request.json()
        except json.JSONDecodeError:
            return web.json_response({"error": "Invalid JSON"}, status=400)
        if not isinstance(data, dict):
            return web.json_response({"error": "JSON body must be an object"}, status=400)
        return data

    async def intake(self, request: web.Request) -> web.Response:
        if not ui.enabled():
            return web.json_response({"error": "the Ultraplan door is off"}, status=404)
        glue = self._glue()
        if glue is None:
            return web.json_response({"error": "ClaudeChatCog is not loaded"}, status=503)
        data = await self._body(request)
        if isinstance(data, web.Response):
            return data
        source, text, request_id = data.get("source"), data.get("text"), data.get("request_id")
        if not isinstance(source, str) or source not in ui.DOOR_SOURCES:
            allowed = ", ".join(sorted(ui.DOOR_SOURCES))
            return web.json_response({"error": f"source must be one of: {allowed}"}, status=400)
        if not isinstance(text, str) or not text.strip():
            return web.json_response({"error": "text is required"}, status=400)
        if len(ui.door_text(source, text)) > ui.MAX_DOOR_CHARS:
            return web.json_response(
                {"error": f"text is too long for one message ({ui.MAX_DOOR_CHARS}); split it"},
                status=400,
            )
        if request_id is not None and (
            not isinstance(request_id, str) or not 0 < len(request_id) <= MAX_REQUEST_ID
        ):
            return web.json_response({"error": "invalid request_id"}, status=400)
        async with self._posting:
            kept = await self._receipt(request_id) if request_id else None
            if kept is not None:
                return web.json_response({"message_id": kept}, status=200)
            try:
                posted = await glue.post_from(source, text)
            except PermissionError as exc:  # the same category rule as typed messages
                return web.json_response({"error": str(exc)}, status=403)
            message_id = str(posted.id)
            if request_id:
                await self._keep(request_id, message_id)
        body: dict[str, Any] = {"message_id": message_id}
        if await glue.ai_away():
            body["note"] = ui.AWAY_LINE
        return web.json_response(body, status=202)

    async def _receipt(self, request_id: str) -> str | None:
        if request_id in self._receipts:
            return self._receipts[request_id]
        settings = self.server.settings_repo
        if settings is None:
            return None
        return await settings.get(RECEIPT_KEY.format(request_id=request_id)) or None

    async def _keep(self, request_id: str, message_id: str) -> None:
        self._receipts[request_id] = message_id
        settings = self.server.settings_repo
        if settings is not None:
            try:
                await settings.set(RECEIPT_KEY.format(request_id=request_id), message_id)
            except Exception:
                logger.warning("Ultraplan door: receipt not kept on disk", exc_info=True)

    async def set_ai(self, request: web.Request) -> web.Response:
        if not ui.enabled():
            return web.json_response({"error": "the Ultraplan door is off"}, status=404)
        settings = self.server.settings_repo
        if settings is None:
            return web.json_response({"error": "needs the settings store"}, status=503)
        data = await self._body(request)
        if isinstance(data, web.Response):
            return data
        available = data.get("available")
        if not isinstance(available, bool):
            return web.json_response({"error": "available must be true or false"}, status=400)
        await settings.set(ui.AI_AWAY_KEY, "" if available else "away")
        glue = self._glue()
        if available and glue is not None:
            glue.start_catch_up()  # what waited for the AI is handled now, in order
        return web.json_response({"available": available})
