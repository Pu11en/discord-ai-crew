"""One pinned card at the top of each project channel.

The owner (7 Dec 2026): opening a project channel should show where the project stands
without scrolling. After every finished reply in a chat thread, the thread's parent
channel gets one pinned message, written from the same facts Jog uses
(``jog.gather_jog_facts``: folder name, what it is, where it stands, what's next,
the Deck count from ``deck_status.count_open_cards``, the Deck links) with a dot:
🟢 working, 🟡 needs you, 🔴 stuck, ⚪ quiet.

The first reply posts and pins it (the goal card's post-and-pin way); after that the
same message is edited, at most once a minute: replies inside that minute wait and
the latest text goes out in one edit when the minute is up. A deleted card is posted
and pinned again; an unpinned one is pinned again. A Discord error is logged and
never breaks the reply.

Off unless the instance sets ``CCDB_CHANNEL_PINNED_CARD=on``.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol

import discord

from .deck_status import project_root
from .goal_card import load_goal_card
from .jog import JogFacts, JogSettings, _deck_line, _plain, _short, _waiting_line, gather_jog_facts

logger = logging.getLogger(__name__)

ENV_FLAG = "CCDB_CHANNEL_PINNED_CARD"
_TRUE = frozenset({"1", "on", "true", "yes"})
#: At most one edit of a channel's card per this many seconds.
MIN_GAP_S = 60.0
#: A Discord message holds at most 2000 characters.
MAX_CHARS = 2000
_KEY = "channel_card:{channel_id}"
#: Story lines get shorter in steps until the card fits.
_LIMITS = (0, 400, 160, 60, 1)

WORKING, NEEDS_YOU, STUCK, QUIET = "🟢", "🟡", "🔴", "⚪"


def enabled(env: Mapping[str, str] | None = None) -> bool:
    values = os.environ if env is None else env
    return values.get(ENV_FLAG, "").strip().lower() in _TRUE


def dot_for(facts: Any, *, working: bool, stuck: bool = False) -> str:
    """🟢 a chat in the project is working, 🔴 the last reply broke, 🟡 cards wait, ⚪ quiet."""
    if working:
        return WORKING
    if stuck:
        return STUCK
    if facts.waiting:
        return NEEDS_YOU
    return QUIET


def _text(facts: JogFacts, dot: str, story: int, deck: bool = True) -> str:
    lines = [
        f"{dot} **📁 {_plain(facts.folder)}**",
        f"**{_plain(_short(facts.about, story))}**" if facts.about else None,
        f"**Where it stands:** {_plain(_short(facts.now, story))}" if facts.now else None,
        _waiting_line(facts),
        f"**Next:** {_plain(_short(facts.next, story))}" if facts.next else None,
        _deck_line(facts) if deck else None,
    ]
    return "\n\n".join(line for line in lines if line)


def card_text(facts: JogFacts, *, dot: str) -> str:
    """The card in Jog's look, fitted to one Discord message."""
    for story in _LIMITS:
        text = _text(facts, dot, story)
        if len(text) <= MAX_CHARS:
            return text
    return _text(facts, dot, 1, deck=False)[:MAX_CHARS]


class _Store(Protocol):
    async def get(self, key: str, *, default: str | None = None) -> str | None: ...

    async def set(self, key: str, value: str) -> None: ...


@dataclass
class _State:
    message_id: int | None = None
    last_edit: float | None = None
    shown: str | None = None
    pending: str | None = None
    channel: Any = None
    task: asyncio.Task[None] | None = None


class ChannelCardKeeper:
    """Posts, pins and edits each channel's one card, at most one edit a minute."""

    def __init__(
        self,
        *,
        store: _Store | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.store = store
        self.clock = clock
        self.sleep = sleep
        self._states: dict[int, _State] = {}
        self._lock = asyncio.Lock()

    async def update(self, channel: Any, text: str) -> None:
        """Show *text* on *channel*'s card now, or in one edit when the minute is up."""
        state = self._states.setdefault(channel.id, _State())
        state.channel = channel
        state.pending = text
        if state.task is not None and not state.task.done():
            return  # the waiting edit will carry this latest text
        now = self.clock()
        if state.last_edit is not None and now - state.last_edit < MIN_GAP_S:
            due = state.last_edit + MIN_GAP_S
            state.task = asyncio.create_task(self._later(channel.id, due))
            return
        await self._flush(channel.id)

    async def wait_idle(self) -> None:
        """Wait for every waiting edit (tests and shutdown)."""
        tasks = [s.task for s in self._states.values() if s.task is not None]
        for task in tasks:
            with contextlib.suppress(asyncio.CancelledError):
                await task

    async def _later(self, channel_id: int, due: float) -> None:
        await self.sleep(max(0.0, due - self.clock()))
        await self._flush(channel_id)

    async def _flush(self, channel_id: int) -> None:
        state = self._states[channel_id]
        text, channel = state.pending, state.channel
        if text is None or channel is None:
            return
        try:
            async with self._lock:
                await self._show(channel, state, text)
            state.pending = None
            state.last_edit = self.clock()
        except Exception:
            # Not counted as an edit: the next reply tries again straight away.
            logger.warning("channel card: couldn't update channel %d", channel_id, exc_info=True)

    async def _saved_id(self, channel_id: int, state: _State) -> int | None:
        if state.message_id is not None or self.store is None:
            return state.message_id
        raw = await self.store.get(_KEY.format(channel_id=channel_id))
        return int(raw) if raw and raw.isdigit() else None

    async def _show(self, channel: Any, state: _State, text: str) -> None:
        quiet = discord.AllowedMentions.none()
        message = None
        saved = await self._saved_id(channel.id, state)
        if saved is not None:
            try:
                message = await channel.fetch_message(saved)
                if getattr(message, "content", None) != text:
                    await message.edit(content=text, allowed_mentions=quiet)
            except discord.NotFound:
                message = None  # deleted: a fresh card below
        if message is None:
            message = await channel.send(text, allowed_mentions=quiet)
            if self.store is not None:
                await self.store.set(_KEY.format(channel_id=channel.id), str(message.id))
        state.message_id = message.id
        state.shown = text
        if getattr(message, "pinned", False) is not True:
            await message.pin(reason="Project card")


_keeper: ChannelCardKeeper | None = None


def keeper(store: _Store | None = None) -> ChannelCardKeeper:
    """The instance's one keeper (made on first use with the settings store)."""
    global _keeper  # noqa: PLW0603
    if _keeper is None:
        _keeper = ChannelCardKeeper(store=store)
    return _keeper


def _working(config: Any, folder: str) -> bool:
    """Another chat in this project is in the middle of a turn."""
    registry = getattr(config, "registry", None)
    if registry is None:
        return False
    this = getattr(getattr(config, "surface", None), "thread_key", None)
    try:
        root = project_root(folder)
        return any(
            s.thread_id != this and s.working_dir and project_root(s.working_dir) == root
            for s in registry.list_active()
        )
    except Exception:
        return False


async def _crews(store: Any) -> dict[str, str]:
    """Folder name -> crew word, so the title reads like Jog's ("Blue harbor (Vega)")."""
    from . import folder_labels

    try:
        return await folder_labels.crew_words(store)
    except Exception:
        return {}


async def after_turn(config: Any, *, error: str | None) -> None:
    """Refresh the project channel's card after a finished reply; never raises."""
    if not enabled():
        return
    try:
        thread = getattr(config, "thread", None)
        channel = getattr(thread, "parent", None) if hasattr(thread, "parent_id") else None
        folder = getattr(getattr(config, "runner", None), "working_dir", None)
        if channel is None or not isinstance(folder, str) or not folder:
            return
        store = getattr(getattr(config, "backend_settings", None), "repo", None)
        card = await load_goal_card(store, config.surface.thread_key) if store else None
        settings = JogSettings.from_env({**os.environ, "CCDB_JOG": "on"})
        assert settings is not None
        facts = await gather_jog_facts(
            settings,
            working_dir=folder,
            card=card,
            asks_question=False,
            crews=await _crews(store),
        )
        dot = dot_for(facts, working=_working(config, folder), stuck=bool(error))
        await keeper(store).update(channel, card_text(facts, dot=dot))
    except Exception:
        logger.warning("channel card: skipped after a turn", exc_info=True)
