"""The bot's side of the Ultraplan sorters (``CCDB_ULTRAPLAN_SORTERS=on``).

The lane itself (``ultraplan_sorters.SorterLane``) knows nothing about Discord; this
module gives it the real pieces:

- **sort**: one Opus run per message on the bot's own runner (``BackendFactory``),
  no tools, outside the chat sessions' shared line (the lane has its own limit).
- **poster**: hidden workers when they are on (their ``feed`` already takes each
  piece id once), else the project's main chat (or a new plan-mode chat in its
  project channel), labelled "From Ultraplan" with the piece id in the footer. A
  post counts only when Discord confirmed it; a piece found half-sent is first
  looked for in the project's chats by that id. Cards go on Ultraplan's Deck tab
  with the piece id as their ``ref``.
- **say**: one plain line under their message in Ultraplan.

``take(message)`` is called by the chat cog for each free-form message there;
``take_text(id, text, said_at)`` lets the intake door hand over a message it caught
up on (same key: the Discord message id).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import re
import secrets
import time
from typing import TYPE_CHECKING, Any

from .. import deck_refill, project_channels
from .. import ultraplan_sorters as us
from ..deck_cards import DeckError, project_root
from ..deck_cards import writer_from_env as deck_writer_from_env
from ..discord_ui.chunker import chunk_message
from ..thread_mode import with_mode
from ..ultraplan import CARDS_TOPIC, build_card, build_piece_message, find_main
from ..ultraplan import Piece as RoutePiece
from ..ultraplan import thread_id as ultraplan_thread_id
from ..ultraplan_new_project import NewProjects
from ..ultraplan_switch import uses_worker
from ..ultraplan_workers import spoken_yes_enabled

if TYPE_CHECKING:
    from .api_server import ApiServer

logger = logging.getLogger(__name__)

#: Made-up session ids for sorter runs: never a Discord snowflake (17+ digits).
_ID_LOW, _ID_HIGH = 10**14, 10**15


def undo_text(words: str) -> str:
    return (
        "↩️ **From Ultraplan: a correction.** the owner said the words below were NOT for this "
        "project. Undo what you did for them and stop that work; nothing else.\n"
        f"> {words}"
    )


def here_prompt(piece: us.Piece) -> str:
    if piece.extra.get("whole"):
        sent = ", ".join(piece.extra.get("sent") or []) or "nothing yet"
        return (
            "Part of the owner's latest Ultraplan message could not be split by the sorters, so "
            f"it came here whole (already sent to its project: {sent}). Handle the bot talk "
            "here, and pass every other project's words on with /api/ultraplan/route, their "
            "exact sentences (card answers in it were already written if a line said so):\n"
            f"{piece.text}"
        )
    return (
        "Bot talk from the owner's latest Ultraplan message (the sorters already sent every "
        "other part to its project; route nothing). Handle it here as bot talk:\n"
        f"{piece.text}"
    )


def repeat_prompt(piece: us.Piece, went: list[str]) -> str:
    """The owner said it again (7 Dec: the 'extra weight?' cards were junk): saying it twice
    means it isn't done yet, so Atlas checks and nudges; never a card."""
    where = ", ".join(went) or "a project chat"
    return (
        f"The owner said this again; it already went to {where} earlier, so he is probably "
        "still waiting on it. Check whether it got done (the chat, its Deck cards, its "
        "commits). If not, nudge that chat with their words; if it is done, tell them where "
        "to see it. Do not make a card for it:\n"
        f"{piece.text}"
    )


#: Discord's limit for one message; a piece is always ONE message (atomic, one nonce).
MAX_POST_CHARS = 2000
#: How far before "now" a reconcile starts reading (clock differences).
SINCE_MARGIN_SECONDS = 300


def since_snowflake() -> int:
    import datetime as dt

    import discord

    when = dt.datetime.now(dt.UTC) - dt.timedelta(seconds=SINCE_MARGIN_SECONDS)
    return int(discord.utils.time_snowflake(when))


def post_texts(piece: us.Piece, ultraplan: int) -> tuple[str, str]:
    """(what the chat's session gets in full, the ONE Discord message shown).

    The shown message always fits one Discord message and ends with the piece id,
    so a post is all or nothing; a long piece is shortened only in the shown copy.
    """
    mark = us.marker(piece.id)
    if piece.kind == us.HERE:
        return here_prompt(piece), f"-# 🗂 Bot talk from your message, handled here · {mark}"

    def wrap(words: str, *, marked: bool) -> str:
        if piece.kind == us.UNDO:
            return undo_text(words) + (f"\n-# {mark}" if marked else "")
        return build_piece_message(
            text=words,
            from_thread=ultraplan,
            marker=mark if marked else None,
            summary=piece.extra.get("summary"),
        )

    full, shown = wrap(piece.text, marked=False), wrap(piece.text, marked=True)
    if len(chunk_message(shown)) > 1:
        cut = "… (shortened here; the chat got every word)"
        room = MAX_POST_CHARS - (len(shown) - len(piece.text)) - len(cut)
        while True:
            shown = wrap(piece.text[: max(room, 0)].rstrip() + cut, marked=True)
            if len(chunk_message(shown)) == 1 or room <= 0:
                return full, shown
            room -= 100
    return full, shown


class UltraplanSorters:
    def __init__(self, server: ApiServer) -> None:
        self.server = server
        self._lane: us.SorterLane | None = None
        self._start: asyncio.Task[None] | None = None
        #: Folder -> a chat the sorters opened there (no stored turn yet).
        self._opened: dict[str, int] = {}
        self._new: NewProjects | None = None
        #: Turns started by a post (they run on after the post is confirmed).
        self._turns: set[asyncio.Task[None]] = set()

    def _keep(self, task: asyncio.Task[None]) -> None:
        self._turns.add(task)
        task.add_done_callback(self._turns.discard)

    def enabled(self) -> bool:
        return us.enabled() and ultraplan_thread_id() is not None

    def lane(self) -> us.SorterLane:
        if self._lane is None:
            from .. import ultraplan_workers
            from ..ultraplan_history import FILE_NAME, RoutingHistory

            store = us.SorterStore(ultraplan_workers.state_dir() / "sorters.db")
            self._lane = us.SorterLane(
                store,
                sort=self._sort,
                poster=self,
                say=self._say,
                projects=self._projects,
                here=os.environ.get("CCDB_ULTRAPLAN_BOT_FOLDER") or None,
                crews=self._crews,
                here_folders=self._here_folders,
                history=RoutingHistory(ultraplan_workers.state_dir() / FILE_NAME),
            )
        return self._lane

    async def _here_folders(self) -> set[str]:
        """The bot's own folders, never a project (The owner, 5 Dec): the Discord Bot's
        folder (its chat IS Ultraplan), its parts (the Deck) and the folder
        Ultraplan itself sits in."""
        from .. import folder_labels

        here = {folder_labels.bot_folder(), *folder_labels.bot_parts()}
        named = os.environ.get("CCDB_ULTRAPLAN_BOT_FOLDER", "").strip()
        if os.path.isabs(os.path.expanduser(named)):
            here.add(os.path.normpath(os.path.expanduser(named)))
        own = await self._ultraplan_folder()
        if own:
            here.add(os.path.normpath(own))
        return here

    def start(self) -> None:
        """After a restart: sort what was saved but not sorted, post what is left."""
        if not self.enabled() or self._start is not None:
            return

        async def run() -> None:
            wait = getattr(self.server.bot, "wait_until_ready", None)
            if wait is not None:
                await wait()
            count = self.lane().resume()
            if count:
                logger.info("Ultraplan sorters: %d saved message(s) sorted again", count)
            await self._look_for_clicks()

        with contextlib.suppress(RuntimeError):
            self._start = asyncio.get_running_loop().create_task(run())

    async def stop(self) -> None:
        if self._start is not None:
            self._start.cancel()
        if self._lane is not None:
            await self._lane.stop()

    # -- in --------------------------------------------------------------------

    def take(self, message: Any) -> bool:
        """A free-form message in Ultraplan: start its sorter now. ``False`` = not ours."""
        from ..ultraplan import is_ultraplan

        if not self.enabled():
            return False
        if not is_ultraplan(getattr(getattr(message, "channel", None), "id", None)):
            return False
        text = (getattr(message, "content", "") or "").strip()
        if not text:
            return False  # a picture or file only: the Ultraplan chat handles it
        created = getattr(message, "created_at", None)
        said_at = created.timestamp() if created is not None else time.time()
        self.take_text(int(message.id), text, said_at)
        self._background(self._look_for_clicks())
        return True

    def take_text(self, message_id: int, text: str, said_at: float) -> bool:
        """For the intake door's catch-up: same key, so a message is never sorted twice."""
        taken = self.lane().take(us.Intake(int(message_id), text, float(said_at)))
        if taken:
            # Their words (a voice message's transcript too) for /api/ultraplan/route's
            # word-for-word check: the sorted message never runs an Ultraplan turn.
            self._background(self._remember_words(text))
        return taken

    def _background(self, coro: Any) -> None:
        try:
            self._keep(asyncio.get_running_loop().create_task(coro))
        except RuntimeError:
            coro.close()  # no loop (a sync caller in tests): nothing to do

    async def _remember_words(self, text: str) -> None:
        from ..ultraplan import remember_source

        store, thread = self.server.settings_repo, ultraplan_thread_id()
        if store is None or thread is None:
            return
        try:
            await remember_source(store, thread, text)
        except Exception:
            logger.warning("Ultraplan: their words not kept for the route check", exc_info=True)

    # -- sorting ---------------------------------------------------------------

    def _runner(self) -> Any:
        cog: Any = self.server.bot.cogs.get("ClaudeChatCog")
        if cog is None:
            raise RuntimeError("ClaudeChatCog is not loaded")
        sid = secrets.randbelow(_ID_HIGH - _ID_LOW) + _ID_LOW
        factory = getattr(cog, "_factory", None)
        if factory is not None:
            runner = factory.build(backend="claude", model=us.MODEL, thread_id=sid)
        else:
            runner = cog.runner.clone(thread_id=sid, model=us.MODEL)
        if hasattr(runner, "tools"):
            runner.tools = []  # a sorter only reads and answers
        if hasattr(runner, "include_partial_messages"):
            runner.include_partial_messages = False
        return runner

    async def _sort(self, prompt: str) -> str:
        from ..claude.types import MessageType

        runner = self._runner()
        final, last = "", ""
        async for event in runner.run(prompt):
            if getattr(event, "is_partial", False):
                continue
            if event.error:
                raise RuntimeError(f"sorter run failed: {event.error}")
            kind = getattr(event, "message_type", None)
            if kind == MessageType.RESULT or event.is_complete:
                final = event.text or final
            elif kind == MessageType.ASSISTANT and event.text:
                last = event.text
        return final or last

    async def _crews(self) -> dict[str, str]:
        from .. import folder_labels

        return await folder_labels.crew_words(self.server.settings_repo)

    async def _projects(self) -> list[us.Project]:
        out: dict[str, us.Project] = {}
        repo = self.server.session_repo
        if repo is not None:
            with contextlib.suppress(Exception):
                for row in await repo.open_rows():
                    folder = getattr(row, "working_dir", None)
                    if folder and folder not in out:
                        out[folder] = us.Project(os.path.basename(folder), folder)
        catalog = getattr(self.server, "project_catalog", None)
        if catalog is not None:
            with contextlib.suppress(Exception):
                listing = await catalog.list_projects(limit=us.MAX_PROJECTS_IN_PROMPT)
                for entry in listing.entries:
                    project = entry.project
                    folder = str(project.path)
                    name = entry.label or project.identity.name
                    out[folder] = us.Project(str(name), folder)
        return list(out.values())

    # -- say ---------------------------------------------------------------------

    async def _ultraplan(self) -> Any:
        target = ultraplan_thread_id()
        if target is None:
            return None
        bot = self.server.bot
        return bot.get_channel(target) or await bot.fetch_channel(target)

    async def _say(self, text: str, reply_to: int | None) -> None:
        import discord

        channel = await self._ultraplan()
        if channel is None:
            return
        kwargs: dict[str, Any] = {"allowed_mentions": discord.AllowedMentions.none()}
        owner = self._owner_to_ping(reply_to)
        if owner is not None:
            # The line is their only reply (no bot talk for the Ultraplan turn): ping them.
            text = f"{text} <@{owner}>"
            kwargs["allowed_mentions"] = discord.AllowedMentions(
                users=[discord.Object(id=owner)], roles=False, everyone=False
            )
        if reply_to is not None:
            kwargs["reference"] = discord.MessageReference(
                message_id=int(reply_to), channel_id=channel.id, fail_if_not_exists=False
            )
            kwargs["mention_author"] = False
        await channel.send(text, **kwargs)

    def _owner_to_ping(self, intake_id: int | None) -> int | None:
        """The owner, when nothing of their message goes to the Ultraplan turn (whose reply
        pings them itself): every reply to their message pings them once (5 Dec)."""
        if intake_id is None:
            return None
        try:
            pieces = self.lane().store.pieces_of(int(intake_id))
        except Exception:
            logger.warning("Ultraplan line: pieces of %s unreadable", intake_id, exc_info=True)
            pieces = []
        if any(p.kind == us.HERE for p in pieces):
            return None
        return self._owner()

    # -- posting (the lane's Poster) ---------------------------------------------

    def _workers(self) -> Any:
        routes = self.server.ultraplan_workers
        return routes.pool() if routes.enabled() else None

    async def _thread(self, thread_id: int | None) -> Any:
        import discord

        if thread_id is None:
            return None
        found = self.server.bot.get_channel(thread_id)
        if found is None:
            with contextlib.suppress(Exception):
                found = await self.server.bot.fetch_channel(thread_id)
        return found if isinstance(found, discord.Thread) else None

    async def _target(self, folder: str) -> Any:
        main = await find_main(self.server.settings_repo, self.server.session_repo, folder)
        target = await self._thread(main)
        if target is None:
            # A chat Ultraplan opened has no stored turn yet; reuse it only while open.
            opened = self._opened.get(folder) or self.server._ultraplan_opened.get(folder)
            repo = self.server.session_repo
            record = await repo.get(opened) if opened is not None and repo is not None else None
            if record is None or record.lifecycle_state == "open":
                target = await self._thread(opened)
            else:
                self._opened.pop(folder, None)
                self.server._ultraplan_opened.pop(folder, None)
        return target

    def _yes_place(self, piece: us.Piece) -> dict[str, Any] | None:
        """Their spoken yes to an email waiting on them (``CCDB_ULTRAPLAN_SPOKEN_YES``,
        the owner 7 Dec 2026: "For Castor, yes" and "Yes pls" never reached Chris's email).
        Checked before the switch-over: a project back in its own chat still has its
        worker's email waiting. A plain yes the sorter sent to a project with an email
        waiting; or, soon after a read-back, words that only pick ("the first one"),
        wherever the sorter put them (a reply to the bot is "here")."""
        if not spoken_yes_enabled() or piece.kind not in (us.SEND, us.HERE, us.CARD):
            return None
        if piece.kind == us.CARD and piece.extra.get("card") != "unclear":
            return None
        pool = self._workers()
        if pool is None:
            return None
        folder = os.path.normpath(piece.folder) if piece.kind == us.SEND else None
        shown = pool.read_back_folder(piece.text)
        if shown is not None and folder in (None, shown):
            return {"kind": "yes", "folder": shown}
        if folder is not None and pool.spoken_yes(folder, piece.text):
            return {"kind": "yes", "folder": folder}
        return None

    async def prepare(self, piece: us.Piece) -> dict[str, Any]:
        """Where the piece goes, saved before its first post. A chat place carries a
        point in time a little before now: a reconcile reads that chat's whole history
        since then, so "not found" means it was never posted."""
        if piece.kind == us.SEND:  # its channel back from 💤 PARKED first (9 Dec)
            await project_channels.unpark(self.server.bot.cogs.get("ClaudeChatCog"), piece.folder)
        yes = self._yes_place(piece)
        if yes is not None:
            return yes
        if piece.kind == us.CARD:
            folder = await self._ultraplan_folder()
            if folder is None or deck_writer_from_env() is None:
                raise RuntimeError("no Deck to put the card on")
            return {"kind": "deck", "folder": folder}
        if (
            piece.kind in (us.SEND, us.UNDO)
            and self._workers() is not None
            and uses_worker(piece.folder)  # switch-over: trial projects, none after go back
        ):
            return {"kind": "worker", "folder": piece.folder}
        since = since_snowflake()
        if piece.kind in (us.HERE, us.REPEAT):
            target = await self._ultraplan()
            if target is None:
                raise RuntimeError("the Ultraplan chat is not reachable")
            return {"kind": "chat", "chat": int(target.id), "since": since}
        target = await self._target(piece.folder)
        if target is None:
            target = await self._open(piece)
        return {"kind": "chat", "chat": int(target.id), "since": since}

    async def find(self, piece: us.Piece, place: dict[str, Any]) -> str | None:
        kind = place.get("kind")
        if kind == "deck":
            deck = deck_writer_from_env()
            if deck is None:
                raise RuntimeError("no Deck to look on")
            return await asyncio.to_thread(find_card, deck, str(place["folder"]), piece.id)
        if kind == "worker":
            pool = self._workers()
            if pool is None:
                raise RuntimeError("hidden workers are off now")
            return "worker" if pool._accepted(str(place["folder"]), piece.id) else None
        if kind == "yes":
            pool = self._workers()
            if pool is None:
                raise RuntimeError("hidden workers are off now")
            return "yes" if pool.took_yes(piece.id) else None
        chat = await self._thread_or_channel(int(place["chat"]))
        if chat is None:
            # Unreadable is not "absent": never post on a guess.
            raise RuntimeError("the project's chat could not be read")
        import discord

        own = getattr(self.server.bot.user, "id", None)
        async for message in chat.history(
            limit=None, after=discord.Object(id=int(place["since"])), oldest_first=True
        ):
            if own is not None and message.author.id != own:
                continue
            if us.has_marker(message.content or "", piece.id):
                return str(message.id)
        return None

    async def post(self, piece: us.Piece, place: dict[str, Any]) -> str:
        kind = place.get("kind")
        if kind == "deck":
            if piece.kind == us.REPEAT:
                # Said-again pieces stopped being cards on 7 Dec; an old saved Deck
                # place must not turn one into a which-project card.
                raise RuntimeError("a said-again piece goes to the Ultraplan chat, not the Deck")
            return await self._card(piece, str(place["folder"]))
        if kind == "worker":
            pool = self._workers()
            if pool is None:
                raise RuntimeError("hidden workers are off now")
            words = undo_text(piece.text) if piece.kind == us.UNDO else piece.text
            state = await pool.feed(
                str(place["folder"]),
                piece.project,
                words,
                small=bool(piece.extra.get("small")),
                piece=piece.id,
            )
            return f"worker:{state}"
        if kind == "yes":
            pool = self._workers()
            if pool is None:
                raise RuntimeError("hidden workers are off now")
            done = await pool.yes(piece.text, folder=str(place["folder"]), piece=piece.id)
            return f"yes:{done['status']}"
        cog: Any = self.server.bot.cogs.get("ClaudeChatCog")
        chat = await self._thread_or_channel(int(place["chat"]))
        if cog is None or chat is None:
            raise RuntimeError("the project's chat is not reachable")
        prompt, shown = post_texts(piece, ultraplan_thread_id() or 0)
        if piece.kind == us.REPEAT:
            went = [
                p.project
                for p in self.lane().store.pieces_of(int(piece.extra.get("of", 0)))
                if p.kind == us.SEND
            ]
            prompt = repeat_prompt(piece, went)
            shown = f"-# 🔁 You said this again; checking it got done · {us.marker(piece.id)}"
        loop = asyncio.get_running_loop()
        posted: asyncio.Future[list[str]] = loop.create_future()
        replies: list[str] = []

        async def sink(ids: list[str]) -> None:
            if not posted.done():
                posted.set_result(ids)

        async def answer(text: str | None, _error: str | None) -> None:
            if text:
                replies.append(text)

        async def run() -> None:
            try:
                await cog.deliver_relayed_message(
                    chat,
                    prompt,
                    interrupt=piece.kind == us.UNDO,
                    posted_sink=sink,
                    display_text=shown,
                    resume_latest=True,
                    nonce=piece.id,
                    result_sink=answer,
                )
            except BaseException as exc:
                if not posted.done():
                    posted.set_exception(exc)
                    return
                logger.warning("Ultraplan piece posted but its turn failed", exc_info=True)
                return
            if piece.kind == us.SEND:
                try:
                    await self._report_back(piece, int(chat.id), replies[-1] if replies else None)
                except Exception:
                    logger.warning("Ultraplan: answer not passed back", exc_info=True)
                # Their words were handled there: a Deck tab left dry wakes its main chat.
                await deck_refill.after_ultraplan(self.server, [piece.folder])

        self._keep(loop.create_task(run()))
        ids = await posted
        return ids[0] if ids else str(chat.id)

    async def _report_back(self, piece: us.Piece, chat_id: int, reply: str | None) -> None:
        """The turn that answered their piece ended: ONE line in Ultraplan, one ping
        (The owner, 5 Dec: "nothing came back to Ultraplan"). Its first line, else
        the chat's goal-card 'now' line; nothing when neither says anything."""
        import discord

        from .. import folder_labels
        from .. import ultraplan_status as status
        from ..deck_status import count_open_cards
        from ..goal_card import load_goal_card

        store = self.server.settings_repo
        words = status.summary(reply)
        if not words:
            try:
                card = await load_goal_card(store, chat_id)
            except Exception:
                card = None
            words = status.summary(card.now if card is not None else "")
        if not words:
            return
        status.note_finished(piece.folder, chat=chat_id, words=words)
        crew = (await folder_labels.folder_words(store)).get(
            folder_labels.folder_name(piece.folder) or "", ""
        )
        home = os.environ.get("CCDB_DECK_HOME", "").strip()
        cards = await asyncio.to_thread(count_open_cards, home, piece.folder) if home else None
        channel_id = None
        if cards:
            cog = self.server.bot.cogs.get("ClaudeChatCog")
            channel_id = await project_channels.existing_channel_id(cog, piece.folder)
        line = status.result_line(
            crew.capitalize(),
            piece.project,
            words,
            cards=cards or 0,
            chat=chat_id,
            channel=channel_id,
        )
        channel = await self._ultraplan()
        if line is None or channel is None:
            return
        kwargs: dict[str, Any] = {"allowed_mentions": discord.AllowedMentions.none()}
        owner = self._owner()
        if owner is not None:
            line = f"{line} <@{owner}>"
            kwargs["allowed_mentions"] = discord.AllowedMentions(
                users=[discord.Object(id=owner)], roles=False, everyone=False
            )
        await channel.send(line, **kwargs)

    def _owner(self) -> int | None:
        raw = os.environ.get("DISCORD_OWNER_ID", "").strip()
        owner = int(raw) if raw.isdigit() else getattr(self.server.bot, "owner_id", None)
        return owner if isinstance(owner, int) and owner > 0 else None

    async def _thread_or_channel(self, chat_id: int) -> Any:
        found = self.server.bot.get_channel(chat_id)
        if found is None:
            with contextlib.suppress(Exception):
                found = await self.server.bot.fetch_channel(chat_id)
        return found

    async def _open(self, piece: us.Piece) -> Any:
        """No chat in that folder yet: an empty plan-mode chat in its project channel.
        Only the chat is made here; the piece is posted like any other (one message)."""
        import discord

        cog: Any = self.server.bot.cogs.get("ClaudeChatCog")
        if cog is None:
            raise RuntimeError("ClaudeChatCog is not loaded")
        home = await self.server._project_parent(cog, piece.folder)
        if home is None:
            channel_id = self.server.default_channel_id
            home = self.server.bot.get_channel(int(channel_id)) if channel_id else None
        if not isinstance(home, discord.TextChannel):
            raise RuntimeError("no channel to open a project chat in")
        owner = getattr(self.server.bot, "owner_id", None)
        opened = await cog.spawn_session(
            home,
            "",
            thread_name=with_mode(piece.project, "plan"),
            working_dir=piece.folder,
            invite_user_id=owner if isinstance(owner, int) else None,
            project_channel=True,
            auto_start=False,
        )
        self._opened[piece.folder] = int(opened.id)
        self.server._ultraplan_opened[piece.folder] = int(opened.id)
        return opened

    # -- new projects ------------------------------------------------------------

    def new_projects(self) -> NewProjects | None:
        """Starts projects from yes answers on new-project cards (``None``: no Deck)."""
        deck = deck_writer_from_env()
        if deck is None:
            return None
        if self._new is None or self._new.deck != deck:
            from .. import ultraplan_workers

            self._new = NewProjects(
                deck,
                open_chat=self._open_new,
                say=self._announce,
                clicks_file=ultraplan_workers.state_dir() / "new-project-clicks.json",
            )
        return self._new

    async def start_new_project(self, card: str) -> str | None:
        """A yes to card *card*: make its project (fixed rules and the route call this)."""
        new = self.new_projects()
        return await new.start(card) if new is not None else None

    async def merge_new(self, tab: str, project: str, text: str, ref: str) -> str | None:
        """The waiting card a new-project piece was merged into, or ``None``."""
        new = self.new_projects()
        return await new.said_again(tab, project, text, ref) if new is not None else None

    async def _look_for_clicks(self) -> None:
        new = self.new_projects()
        if new is None:
            return
        try:
            tab = await self._ultraplan_folder()
            if tab:
                await new.clicked(tab)
        except Exception:
            logger.warning("Ultraplan: Deck clicks not read", exc_info=True)

    async def _open_new(self, name: str, folder: str, words: str, key: str) -> int | None:
        """Their words into the new project's main chat (opened in plan mode when there is
        none), exactly like a sorted piece: looked for by ``key`` first, posted once."""
        intake, _, n = key.partition("-")
        piece = us.Piece(int(intake), int(n or 0), us.SEND, name, folder, words)
        place = await self.prepare(piece)
        if await self.find(piece, place) is None:
            await self.post(piece, place)
        chat = place.get("chat")
        return int(chat) if chat is not None else None

    async def _announce(self, text: str) -> None:
        """One line in Ultraplan that pings the owner (every finished reply does, 4 Dec)."""
        import discord

        channel = await self._ultraplan()
        if channel is None:
            return
        owner = self._owner()
        if owner is None:
            await channel.send(text, allowed_mentions=discord.AllowedMentions.none())
            return
        await channel.send(
            f"{text} <@{owner}>",
            allowed_mentions=discord.AllowedMentions(
                users=[discord.Object(id=owner)], roles=False, everyone=False
            ),
        )

    async def new_project_route(self, request: Any) -> Any:
        """POST /api/ultraplan/new-project ``{"card": "q601"}``: the owner said yes to that
        "Start a new project for X?" card; the bot makes the project and opens its chat."""
        from aiohttp import web

        try:
            data = await request.json()
        except ValueError:
            return web.json_response({"error": "Invalid JSON"}, status=400)
        card = str((data or {}).get("card") or "").strip().lower() if isinstance(data, dict) else ""
        if card.isdigit():
            card = f"q{card}"
        if not re.fullmatch(r"q\d{1,6}", card):
            return web.json_response({"error": 'card must be like "q601"'}, status=400)
        try:
            line = await self.start_new_project(card)
        except Exception as exc:
            logger.warning("Ultraplan: new project for %s failed", card, exc_info=True)
            return web.json_response({"error": f"not made: {str(exc)[:200]}"}, status=500)
        if line is None:
            return web.json_response(
                {"error": "no new-project card with that number (or no Deck)"}, status=404
            )
        return web.json_response({"ok": True, "line": line})

    # -- cards ---------------------------------------------------------------------

    async def _ultraplan_folder(self) -> str | None:
        repo = self.server.session_repo
        target = ultraplan_thread_id()
        if repo is None or target is None:
            return None
        own = await repo.get(target)
        return getattr(own, "working_dir", None) or None

    async def _card(self, piece: us.Piece, folder: str) -> str:
        deck = deck_writer_from_env()
        if deck is None:
            raise RuntimeError("no Deck to put the card on")
        kind = str(piece.extra.get("card") or "unclear")
        new = self.new_projects() if kind == "new" else None
        if new is not None:
            # One card per project: a repeat mention answers or updates its card.
            merged = await new.said_again(folder, piece.project, piece.text, piece.id)
            if merged is not None:
                if piece.extra.get("make"):
                    await new.start(merged, words=piece.text, ref=piece.id)
                return merged
        card = build_card(
            RoutePiece(
                folder="",
                text=piece.text,
                project=piece.project,
                card=kind,
                choices=tuple(piece.extra.get("choices") or ()),
            )
        )
        card["ref"] = piece.id
        topic = CARDS_TOPIC
        try:
            ids = await asyncio.to_thread(deck.add_cards, folder, [card], topic=topic)
        except DeckError as exc:
            raise RuntimeError("the Deck refused the card") from exc
        made = ids[0] if ids else "card"
        new = self.new_projects() if piece.extra.get("make") and ids else None
        if new is not None:
            # He asked for the folder by name (sorter fix B): made now, the card is its
            # record. A failure leaves the card waiting for their yes, never a lost post.
            try:
                await new.start(made)
            except Exception:
                logger.warning("Ultraplan: new project for %s not made", made, exc_info=True)
        return made


def find_card(deck: Any, folder: str, ref: str) -> str | None:
    """The id of the card carrying ``ref`` on *folder*'s Deck tab, if it is there."""
    for _, state in deck._sessions(project_root(folder)):
        for question in state.get("questions") or []:
            if isinstance(question, dict) and (
                question.get("ref") == ref or ref in (question.get("refs") or [])
            ):
                return str(question.get("id") or "card")
    return None
