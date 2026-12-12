"""A project's Deck tab that runs dry after the owner answers wakes its main chat.

The owner (12 Dec 2026, 07:38): "how come it just ends... when I answer all the cards it
just stops giving me stuff... I really don't read anything on Discord, I just look at
the deck." And 07:45: "why did Hydra stop... there should be cards."

When an Ultraplan-routed message finishes in a project's chat (the sorters' piece, or
the fixed rules telling the chat their card answers), that project's Deck tab is counted
the way the Deck counts it (:func:`ultraplan_status.deck_tabs`; "Got it" info cards
never count). Under :data:`LOW` open cards, one message is queued to the project's main
chat (:func:`ultraplan.find_main`) through the bot's thread-message path
(``POST /api/threads/<id>/message``, ``mode: queue``) asking it to put its Discord asks
and its next decisions up as cards. The same tab is woken at most once per
:data:`QUIET_SECONDS` (kept in a small file, so a restart doesn't wake it twice). A
folder with no tab, or with no open main chat, is skipped.

On wherever Ultraplan and a Deck are (``CCDB_ULTRAPLAN_THREAD_ID`` and
``CCDB_DECK_HOME``); ``CCDB_DECK_REFILL=off`` turns it off.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from collections.abc import Awaitable, Callable, Iterable
from pathlib import Path
from typing import Any

from .deck_status import deck_key, project_root
from .ultraplan_status import deck_tabs

logger = logging.getLogger(__name__)

ENV = "CCDB_DECK_REFILL"
ENV_DECK_HOME = "CCDB_DECK_HOME"
_OFF = frozenset({"0", "off", "false", "no"})

#: Fewer open cards than this = the tab is running dry (their inbox line said "under ~5").
LOW = 3
#: A tab woken once is not woken again for this long.
QUIET_SECONDS = 30 * 60
STATE_FILE = "deck-refill.json"

WAKE = (
    "🃏 Your Deck tab is running dry: {cards} left after the owner's answers. "
    "He only reads the Deck, never Discord.\n"
    "1. Every question or result you left them in this chat: put it on the Deck as a card.\n"
    "2. Add your next decisions as question cards (lettered choices, your pick marked). "
    "Nothing left to decide? Add the choices for the next step.\n"
    "End with one line: how many cards you added."
)

FindMain = Callable[[str], Awaitable[int | None]]
Send = Callable[[int, str], Awaitable[bool]]


def wake_text(open_cards: int) -> str:
    cards = f"{open_cards} open card" + ("" if open_cards == 1 else "s")
    return WAKE.format(cards=cards)


class Refill:
    """Wakes the main chat of each touched project whose tab runs dry, once per 30 min."""

    def __init__(
        self,
        home: str | os.PathLike[str],
        *,
        find_main: FindMain,
        send: Send,
        state_file: str | os.PathLike[str] | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.home = str(home)
        self._find_main = find_main
        self._send = send
        self._state = Path(state_file) if state_file is not None else None
        self._clock = clock
        #: Tab key -> when it was last woken.
        self._woken: dict[str, float] = self._load()

    def _load(self) -> dict[str, float]:
        if self._state is None:
            return {}
        try:
            data = json.loads(self._state.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        if not isinstance(data, dict):
            return {}
        return {str(k): float(v) for k, v in data.items() if isinstance(v, int | float)}

    def _save(self) -> None:
        if self._state is None:
            return
        now = self._clock()
        keep = {k: v for k, v in self._woken.items() if now - v < QUIET_SECONDS}
        try:
            self._state.parent.mkdir(parents=True, exist_ok=True)
            self._state.write_text(json.dumps(keep), encoding="utf-8")
        except OSError:
            logger.warning("Deck refill: %s not saved", self._state, exc_info=True)

    def _dry_tabs(self, folders: list[str]) -> list[tuple[str, str, int]]:
        """``(tab key, folder, open cards)`` for each touched folder whose tab runs dry."""
        by_root = {project_root(t["folder"]): t for t in deck_tabs(self.home)}
        out: dict[str, tuple[str, str, int]] = {}
        for folder in folders:
            root = project_root(folder)
            tab = by_root.get(root)
            if tab is None or tab["open"] >= LOW:
                continue
            key = deck_key(root)
            out.setdefault(key, (key, folder, int(tab["open"])))
        return list(out.values())

    async def after_routing(self, folders: Iterable[str]) -> list[int]:
        """Ultraplan routing to *folders* finished: wake dry tabs' main chats.
        Returns the chats woken."""
        touched = [f for f in dict.fromkeys(folders) if f]
        if not touched:
            return []
        dry = await asyncio.to_thread(self._dry_tabs, touched)
        woken: list[int] = []
        for key, folder, count in dry:
            now = self._clock()
            last = self._woken.get(key)
            if last is not None and now - last < QUIET_SECONDS:
                continue
            self._woken[key] = now  # before any await: a second finish can't double it
            sent = False
            try:
                chat = await self._find_main(folder)
                if chat is not None:
                    sent = await self._send(chat, wake_text(count))
            except Exception:
                logger.warning("Deck refill: %s not woken", folder, exc_info=True)
                chat = None
            if sent and chat is not None:
                woken.append(chat)
                logger.info("Deck refill: woke chat %s (%d open cards)", chat, count)
            elif self._woken.get(key) == now:
                del self._woken[key]  # no main chat or refused: try again next time
        if woken:
            await asyncio.to_thread(self._save)
        return woken


# -- the live bot ------------------------------------------------------------------------

_live: tuple[Any, str, Refill] | None = None


def forget() -> None:
    """Drop the live instance (tests)."""
    global _live
    _live = None


def _for(server: Any) -> Refill | None:
    """The bot's one Refill: Ultraplan and a Deck present, not switched off."""
    global _live
    from . import ultraplan, ultraplan_workers

    home = os.environ.get(ENV_DECK_HOME, "").strip()
    ultraplan_id = ultraplan.thread_id()
    if not home or ultraplan_id is None:
        return None
    if os.environ.get(ENV, "").strip().lower() in _OFF:
        return None
    if _live is not None and _live[0] is server and _live[1] == home:
        return _live[2]

    async def find_main(folder: str) -> int | None:
        return await ultraplan.find_main(server.settings_repo, server.session_repo, folder)

    async def send(chat: int, text: str) -> bool:
        # The thread-message path, queued behind the chat's turn (never an interrupt).
        data = {"text": text, "from_thread": ultraplan_id, "mode": "queue"}
        response = await server._relay_to_thread(thread_id=chat, data=data)
        return getattr(response, "status", None) == 202

    refill = Refill(
        home,
        find_main=find_main,
        send=send,
        state_file=ultraplan_workers.state_dir() / STATE_FILE,
    )
    _live = (server, home, refill)
    return refill


async def after_ultraplan(server: Any, folders: Iterable[str]) -> None:
    """Call where an Ultraplan-routed message finishes in a project chat. Never raises."""
    try:
        refill = _for(server)
        if refill is not None:
            await refill.after_routing(folders)
    except Exception:
        logger.warning("Deck refill failed", exc_info=True)
