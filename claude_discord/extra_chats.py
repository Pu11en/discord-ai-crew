"""A project keeps one main chat: extra chats in its folder hand over and close.

The owner (7 Dec 2026): their words must never land in a stray chat ("where's Pavo
at?"). After any chat turn ends, the folder's open non-helper chats are looked up
(``folder_main``'s seats); each extra one that is idle gets one wake message
through the usual thread message path, telling it to hand its work and Deck
cards to the main chat and then close itself the usual way. A chat in the middle
of a turn is skipped and told after a later turn ends, so it finishes its step.

Never told: the main chat (so the Discord Bot's main chat stays open; its
extra chats are told like any project's), helpers, workflow workers and
Ultraplan. No known main means nobody is told. Each chat is told at
most once.

Off unless the instance sets ``CCDB_EXTRA_CHATS_CLOSE=1`` (it needs
``CCDB_FOLDER_MAIN`` too: that is what gives chats their seats).
"""

from __future__ import annotations

import logging
import os
from collections.abc import Awaitable, Callable, Collection
from typing import Any

from .folder_main import _Store, normalize, seated_sessions
from .folder_main import folder_main as find_main
from .ultraplan import is_ultraplan

logger = logging.getLogger(__name__)

ENV_FLAG = "CCDB_EXTRA_CHATS_CLOSE"
#: Set once a chat has been told to hand over: at most one message per chat.
TOLD_KEY = "extra_chat_told:{thread_id}"

_TRUE = frozenset({"1", "true", "yes", "on"})

#: ``send(to_thread, from_thread, text) -> delivered``.
Send = Callable[[int, int, str], Awaitable[bool]]

MESSAGE = """\
This project already has a main chat: <#{main_id}>. The owner keeps one chat per \
project, so this extra chat hands over and closes. If you are in the middle of a \
step, finish that step first and save it (no push). Then send the main chat a \
short hand-over as your reply to this message: what you did, what is left, \
anything the owner asked here, and any open Deck cards (they stay on the project's \
tab). Then close this chat the usual way. Do not start new work here."""


def enabled() -> bool:
    """Is closing extra chats switched on for this instance?"""
    return os.environ.get(ENV_FLAG, "").strip().lower() in _TRUE


def handover_message(main_id: int) -> str:
    return MESSAGE.format(main_id=int(main_id))


async def extras_to_tell(
    store: _Store, repo: Any, folder: str, *, running: Collection[int] = ()
) -> tuple[int | None, list[int]]:
    """``(main, extras)``: the folder's main chat and the idle extras not yet told."""
    norm = normalize(folder)
    if norm is None:
        return None, []
    main_id = await find_main(store, repo, norm)
    if main_id is None:
        return None, []
    extras: list[int] = []
    for _since, tid in await seated_sessions(store, repo, norm):
        if tid == main_id or tid in running or is_ultraplan(tid):
            continue
        if await store.get(TOLD_KEY.format(thread_id=tid)):
            continue
        extras.append(tid)
    return main_id, extras


async def tell_extras(
    store: _Store,
    repo: Any,
    folder: str,
    *,
    send: Send,
    running: Collection[int] = (),
) -> list[int]:
    """Tell each idle extra chat in ``folder`` once to hand over and close.

    Returns the chats that were told. A chat whose message could not be
    delivered stays untold, so a later turn tries it again.
    """
    main_id, extras = await extras_to_tell(store, repo, folder, running=running)
    if main_id is None:
        return []
    text = handover_message(main_id)
    told: list[int] = []
    for tid in extras:
        try:
            delivered = await send(tid, main_id, text)
        except Exception:
            logger.warning("could not tell extra chat %s to hand over", tid, exc_info=True)
            continue
        if delivered:
            await store.set(TOLD_KEY.format(thread_id=tid), str(main_id))
            told.append(tid)
            logger.info("told extra chat %s to hand over to main %s", tid, main_id)
    return told


def api_sender(api_port: int, api_secret: str | None) -> Send:
    """Send through the bot's own ``POST /api/threads/<id>/message`` (queued)."""

    async def send(to_thread: int, from_thread: int, text: str) -> bool:
        import aiohttp

        headers = {"Authorization": f"Bearer {api_secret}"} if api_secret else {}
        url = f"http://127.0.0.1:{int(api_port)}/api/threads/{int(to_thread)}/message"
        body = {"text": text, "from_thread": int(from_thread), "mode": "queue"}
        timeout = aiohttp.ClientTimeout(total=15)
        async with (
            aiohttp.ClientSession(timeout=timeout) as session,
            session.post(url, json=body, headers=headers) as resp,
        ):
            if resp.status >= 300:
                logger.warning("extra chat %s not told: HTTP %s", to_thread, resp.status)
            return resp.status < 300

    return send
