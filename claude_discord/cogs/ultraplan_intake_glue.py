"""The chat cog's side of Ultraplan's small door (``CCDB_ULTRAPLAN_INTAKE=on``).

V2 of the tiny version (design/plan-mode-20261203/research/intake-door-simple-note.txt):

- Handled list: right after a message is handed to sorting, its Discord id goes on
  a short list in the settings table (last 500 ids). Only ids, never their words.
- Catch-up: read the last 50 Ultraplan messages (their and labelled door messages),
  oldest first, and hand on every one whose id is not on the list. On start, every
  60 s, and when the AI is back. Any failure just waits for the next run.
- One lane: a new message waits behind any older one not yet handled.
- The very first run (no list yet) puts what already looks handled on the list
  (ticked by the bot, or answered by a bot reply), so turning the door on never
  replays old messages.
- A crash between hand-off and saving the id can hand one message on twice; the
  sorters drop it by message id (accepted).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from typing import TYPE_CHECKING, Any

import discord

from .. import ultraplan
from .. import ultraplan_intake as ui
from ..category_scope import category_allowed

if TYPE_CHECKING:
    from .claude_chat import ClaudeChatCog

logger = logging.getLogger(__name__)
NO_PINGS = discord.AllowedMentions.none()
#: Settings key: JSON list of the most recent handled Ultraplan message ids.
HANDLED_KEY = "ultraplan_intake_handled"
#: Settings key: ids ticked before the very first list existed (the seed must not
#: take those ✅ for "already handled"; kept on disk in case the bot stops first).
TICKED_BEFORE_SEED_KEY = "ultraplan_intake_ticked_before_seed"
MAX_HANDLED = 500
CATCH_UP_EVERY = 60.0


class UltraplanIntake:
    def __init__(self, cog: ClaudeChatCog) -> None:
        self.cog = cog
        #: The handled list (loaded from the settings table on first use).
        self._handled: list[int] | None = None
        self._loading = asyncio.Lock()
        self._noting = asyncio.Lock()
        #: How long the first live message's ✅ may wait for the list to load.
        self.load_wait = 0.7
        #: Live arrivals seen by this process (the same gateway event twice is taken once).
        self._seen: set[int] = set()
        #: Away lines posted by this process (said once per message).
        self._said_away: set[int] = set()
        #: Live messages ticked while the list could not be loaded: the first-run seed
        #: must not take that ✅ for "already handled".
        self._ticked_here: set[int] = set()
        #: The one lane: each live message and each catch-up takes its place on arrival
        #: (no await) and goes once the one before it is done. The ✅ never waits.
        self._tail: asyncio.Future[None] | None = None
        self._loop_task: asyncio.Task[None] | None = None
        self._tasks: set[asyncio.Task[Any]] = set()
        self.catch_up_every = CATCH_UP_EVERY

    @property
    def _bot_id(self) -> int | None:
        return getattr(getattr(self.cog.bot, "user", None), "id", None)

    def handles(self, message: discord.Message) -> bool:
        return ui.enabled() and ultraplan.is_ultraplan(getattr(message.channel, "id", None))

    def allowed(self, message: discord.Message) -> bool:
        """Their (an allowed person's) message or the bot's own door message."""
        if ui.door_words(message, self._bot_id) is not None:
            return True
        author = message.author
        if getattr(author, "bot", False) or message.type not in (
            discord.MessageType.default,
            discord.MessageType.reply,
        ):
            return False
        allowed = self.cog._allowed_user_ids
        return allowed is None or author.id in allowed

    async def ai_away(self) -> bool:
        settings = self.cog._settings_repo
        if settings is None:
            return False
        try:
            return bool((await settings.get(ui.AI_AWAY_KEY) or "").strip())
        except Exception:
            logger.warning("Ultraplan intake: AI-away flag unreadable", exc_info=True)
            return False

    # -- the handled list ----------------------------------------------------

    async def _load(self, history: list[Any]) -> list[int]:
        """The list; on the very first run, seeded from what already looks handled."""
        if self._handled is not None:
            return self._handled
        settings = self.cog._settings_repo
        raw = await settings.get(HANDLED_KEY) if settings is not None else None
        if raw is not None:
            loaded = [int(i) for i in json.loads(raw)]
        else:
            # A ✅ the door put on before the list existed is not "already handled".
            not_trusted = self._ticked_here | await self._ticked_before_seed()
            loaded = [i for i in ui.already_handled(history, self._bot_id) if i not in not_trusted]
        self._handled = loaded[-MAX_HANDLED:]
        await self._save()
        if settings is not None and self._ticked_here:
            await settings.set(TICKED_BEFORE_SEED_KEY, "[]")
        return self._handled

    async def _ticked_before_seed(self) -> set[int]:
        settings = self.cog._settings_repo
        raw = await settings.get(TICKED_BEFORE_SEED_KEY) if settings is not None else None
        return {int(i) for i in json.loads(raw)} if raw else set()

    async def _note_tick_before_seed(self, message_id: int) -> None:
        """Saved before the ✅ goes on (a local write), so a stop before the first list
        is saved can't turn this ✅ into "already handled"."""
        self._ticked_here.add(message_id)
        settings = self.cog._settings_repo
        if settings is None:
            return
        try:
            async with self._noting:  # one read-and-write at a time: no id overwritten
                if await settings.get(HANDLED_KEY) is not None:
                    return  # a list exists already: no seed will run
                noted = await self._ticked_before_seed() | self._ticked_here
                await settings.set(TICKED_BEFORE_SEED_KEY, json.dumps(sorted(noted)))
        except Exception:
            logger.warning("Ultraplan intake: could not note an early tick", exc_info=True)

    async def _ensure_loaded(self) -> bool:
        """Load the list before a live message is acted on (one history read, once per
        process), so the seed never sees anything this process has done yet."""
        if self._handled is not None:
            return True
        async with self._loading:
            if self._handled is None:
                try:
                    channel = await self._ultraplan_chat()
                    history = [m async for m in channel.history(limit=ui.HISTORY_LIMIT)]
                    await self._load(history)
                except Exception:
                    logger.warning("Ultraplan intake: handled list not loaded yet", exc_info=True)
                    return False
        return True

    async def _save(self) -> None:
        settings = self.cog._settings_repo
        if settings is not None and self._handled is not None:
            await settings.set(HANDLED_KEY, json.dumps(self._handled[-MAX_HANDLED:]))

    async def _mark_handled(self, message_id: int) -> None:
        if self._handled is None:
            return  # never write over a list that isn't loaded
        if message_id not in self._handled:
            self._handled = [*self._handled, message_id][-MAX_HANDLED:]
        try:
            await self._save()
        except Exception:  # in memory it holds; a restart may hand it on once more
            logger.warning("Ultraplan intake: handled list not saved", exc_info=True)

    def _is_handled(self, message_id: int) -> bool:
        return self._handled is not None and message_id in self._handled

    # -- Discord ---------------------------------------------------------------

    async def _tick(self, message: discord.Message) -> None:
        try:
            await message.add_reaction(ui.TICK)
        except discord.HTTPException:
            logger.warning("Ultraplan intake: could not tick %s", message.id, exc_info=True)

    async def _say_away(self, message: discord.Message) -> None:
        if message.id in self._said_away:
            return
        self._said_away.add(message.id)
        with contextlib.suppress(discord.HTTPException):
            await message.reply(ui.AWAY_LINE, mention_author=False, allowed_mentions=NO_PINGS)

    async def resolve(self, message: discord.Message) -> None:
        """A message from an uncached thread arrives with a partial channel: look it up."""
        if isinstance(message.channel, discord.PartialMessageable):
            bot = self.cog.bot
            channel_id = message.channel.id
            resolved = bot.get_channel(channel_id) or await bot.fetch_channel(channel_id)
            message.channel = resolved  # type: ignore[assignment]

    async def _ultraplan_chat(self) -> Any:
        target = ultraplan.thread_id()
        if target is None:
            raise RuntimeError("Ultraplan is off")
        bot = self.cog.bot
        return bot.get_channel(target) or await bot.fetch_channel(target)

    async def handle(self, message: discord.Message) -> None:
        """The path a typed Ultraplan message already takes (channel or thread):
        fixed rules first, then its own sorter, else the Ultraplan chat."""
        await self.resolve(message)
        from ..long_message import read_long_message
        from ..ultraplan_sorters import took_message
        from ..voice_transcript import hear

        await read_long_message(message)  # Discord's message.txt: their long typed words
        await hear(message)  # a voice message: its transcript becomes their words
        said = self._said(message)
        if await self._fixed_rules(message):
            return
        if took_message(said):
            return
        channel = message.channel
        if isinstance(channel, discord.TextChannel) and ultraplan.is_ultraplan_channel(channel.id):
            await self.cog._handle_ultraplan_channel(message, channel)
        elif isinstance(channel, discord.Thread):
            await self.cog._ensure_thread_members(channel)
            await self.cog._handle_thread_reply(message)
        else:
            raise RuntimeError(f"Ultraplan chat {channel!r} is neither a thread nor a channel")

    def _said(self, message: discord.Message) -> Any:
        """Their words: a door message with its label stripped."""
        words = ui.door_words(message, getattr(self.cog.bot.user, "id", None))
        return message if words is None else _DoorMessage(message, words)

    async def _fixed_rules(self, message: discord.Message) -> bool:
        """Card answers, stop / go on / undo: handled by fixed rules (no AI needed)."""
        from .claude_chat import ultraplan_fixed_rules_answered

        return await ultraplan_fixed_rules_answered(self._said(message))

    async def _hand_on(self, message: discord.Message) -> None:
        await self.handle(message)
        await self._mark_handled(message.id)  # right after the hand-off
        if not ui.ticked(message):
            await self._tick(message)

    # -- the lane ----------------------------------------------------------------

    def _place(self) -> tuple[asyncio.Future[None] | None, asyncio.Future[None]]:
        before = self._tail
        mine: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._tail = mine
        return before, mine

    @staticmethod
    async def _wait_turn(before: asyncio.Future[None] | None) -> None:
        if before is not None and not before.done():
            await asyncio.shield(before)

    @staticmethod
    def _done(before: asyncio.Future[None] | None, mine: asyncio.Future[None]) -> None:
        """Free my place, but never before the one ahead of me is free."""

        def free(_: object = None) -> None:
            if not mine.done():
                mine.set_result(None)

        if before is None or before.done():
            free()
        else:
            before.add_done_callback(free)

    # -- live --------------------------------------------------------------------

    async def _inside_boundary(self, message: discord.Message) -> bool:
        try:
            await self.resolve(message)
        except discord.HTTPException:
            logger.warning("Ultraplan intake: could not look up %s's chat", message.id)
            return False
        return category_allowed(message.channel)

    async def _untick(self, message: discord.Message) -> None:
        user = getattr(self.cog.bot, "user", None)
        if user is not None:
            with contextlib.suppress(discord.HTTPException):
                await message.remove_reaction(ui.TICK, user)

    async def receive(self, message: discord.Message, *, check_category: bool = False) -> None:
        """A new Ultraplan message: ✅ first (no model call), then its place in the lane.

        ``check_category``: the chat wasn't cached, so the category boundary is checked
        after the ✅ (the lookup can be slow); outside it, the ✅ comes off again.

        Every live message goes through the same oldest-first catch-up (itself
        included), so it can never jump an older message that is not handled yet.
        """
        if message.id in self._seen or self._is_handled(message.id):
            return
        self._seen.add(message.id)
        before, mine = self._place()
        try:
            # The first message after a start loads the list first (one history read),
            # so the seed never sees this message's ✅ or a reply to it. The ✅ waits for
            # that at most load_wait seconds; a slower load goes on behind the ✅.
            load = asyncio.ensure_future(self._ensure_loaded())
            self._tasks.add(load)  # stop() cancels it too
            load.add_done_callback(self._tasks.discard)
            await asyncio.wait({load}, timeout=self.load_wait)
            if self._is_handled(message.id):
                return  # it was ticked and handled before (seeded)
            if not ui.ticked(message):
                if self._handled is None:
                    await self._note_tick_before_seed(message.id)  # the seed won't trust it
                await self._tick(message)
            if check_category and not await self._inside_boundary(message):
                await self._untick(message)
                return
            loaded = await load
            from .claude_chat import ultraplan_status_answered

            # Fixed words, no model, no wait (only once the list can record it).
            if loaded and await ultraplan_status_answered(message):
                await self._mark_handled(message.id)
                return
            await self._wait_turn(before)
            await self._run_catch_up(message)
        finally:
            self._done(before, mine)

    # -- catch-up ----------------------------------------------------------------

    def start(self) -> None:
        """On start: catch up now, then every minute (once per process)."""
        if not ui.enabled() or self._loop_task is not None:
            return

        async def every() -> None:
            while True:
                await self.catch_up()
                await asyncio.sleep(self.catch_up_every)

        self._loop_task = asyncio.get_running_loop().create_task(every())

    def start_catch_up(self) -> asyncio.Task[int] | None:
        """One catch-up now (the AI is back)."""
        if not ui.enabled():
            return None
        task = asyncio.get_running_loop().create_task(self.catch_up())
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    async def catch_up(self) -> int:
        """Take a place in the lane and catch up; returns how many were handed on."""
        if not ui.enabled():
            return 0
        before, mine = self._place()
        try:
            await self._wait_turn(before)
            return await self._run_catch_up()
        finally:
            self._done(before, mine)

    async def _run_catch_up(self, live: discord.Message | None = None) -> int:
        try:
            return await self._catch_up(live)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning("Ultraplan catch-up stopped; the next run goes on", exc_info=True)
            return 0

    async def _catch_up(self, live: discord.Message | None = None) -> int:
        channel = await self._ultraplan_chat()
        if not category_allowed(channel):
            return 0  # outside this instance's category boundary: never its messages
        history = [m async for m in channel.history(limit=ui.HISTORY_LIMIT)]
        if live is not None and all(m.id != live.id for m in history):
            history.append(live)  # not in Discord's history yet: it still counts
        handled = await self._load(history)
        waiting = [
            m
            for m in sorted(history, key=lambda m: m.id)  # oldest first
            if ui.is_his(m, self._bot_id) and self.allowed(m) and m.id not in handled
        ]
        if await self.ai_away():
            # Fixed rules need no AI: they still act now; only the rest waits.
            for message in waiting:
                if not ui.ticked(message):
                    await self._tick(message)
                await self.resolve(message)
                if await self._fixed_rules(message):
                    await self._mark_handled(message.id)
                else:
                    await self._say_away(message)
            return 0
        count = 0
        for message in waiting:
            if self._is_handled(message.id):
                continue
            await self._hand_on(message)  # a failure stops here; the next run goes on
            count += 1
        if count:
            logger.info("Ultraplan catch-up: handed on %d message(s)", count)
        return count

    # -- the door for other sources ----------------------------------------------

    async def post_from(self, source: str, words: str) -> discord.Message:
        """Post their words into Ultraplan, labelled, then send them the usual way.

        Same category rule as a typed message: outside the boundary, nothing is posted.
        """
        channel = await self._ultraplan_chat()
        if not category_allowed(channel):
            raise PermissionError("Ultraplan is outside this instance's category boundary")
        posted = await channel.send(ui.door_text(source, words), allowed_mentions=NO_PINGS)
        task = asyncio.get_running_loop().create_task(self.receive(posted))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return posted

    async def stop(self) -> None:
        tasks = [t for t in [self._loop_task, *self._tasks] if t is not None]
        for task in tasks:
            task.cancel()
        for task in tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task


class _DoorMessage:
    """A labelled door message seen as their words (the label stripped), for the fixed
    rules and the sorters; everything else is the real message."""

    def __init__(self, message: discord.Message, words: str) -> None:
        self._message = message
        self.content = words

    def __getattr__(self, name: str) -> Any:
        return getattr(self._message, name)
