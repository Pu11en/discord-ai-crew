"""``GET /api/deck/answers?card=q123``: when and what the owner tapped on the Deck (q1187 A).

Reads the Deck's own record through :mod:`claude_discord.deck_taps`; behind the
API's bearer token like every control-plane route. 404 while
``CCDB_DECK_TAP_ANSWERS`` is off; 503 when no Deck is set up (``CCDB_DECK_HOME``).
An unknown card is an empty list.
"""

from __future__ import annotations

import asyncio
import os
import re
from pathlib import Path

from aiohttp import web

from .. import deck_taps
from ..deck_cards import ENV_HOME

_CARD = re.compile(r"q\d{1,9}")


class DeckAnswersRoutes:
    def register(self, app: web.Application) -> None:
        app.router.add_get("/api/deck/answers", self.answers)

    async def answers(self, request: web.Request) -> web.Response:
        if not deck_taps.enabled():
            return web.json_response({"error": "Deck tap answers are off"}, status=404)
        card = request.query.get("card", "").strip().lower()
        if not _CARD.fullmatch(card):
            return web.json_response({"error": "card must look like q123"}, status=400)
        home = os.environ.get(ENV_HOME, "").strip()
        if not home:
            return web.json_response({"error": "no Deck is set up"}, status=503)
        taps = await asyncio.to_thread(deck_taps.answers, Path(home).expanduser(), card)
        return web.json_response({"card": card, "answers": taps})
