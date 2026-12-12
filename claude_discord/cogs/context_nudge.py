"""Offer a fresh session when a thread's context gets long — one tap to hand off.

After every turn :class:`ContextNudger` looks at how full the thread's context
window is. On crossing 50 / 75 / 90 % it asks, once per step, whether to
continue in a fresh session. Yes: the current session writes a handoff file
(while it still remembers everything), a new thread starts from that file, and
the old thread links to it. No: silence until the next step.

Auto part 2 (off by default): with ``CCDB_AUTO_HANDOFF_PERCENT`` set (The owner's
instance: 60), a session past that line hands off by itself instead of asking —
same handoff, same linked "· part 2" thread in the same folder, which carries on
without waiting for a "go". Helpers are still asked: their part 2 would lose the
main session and brief they belong to. The new thread is spawned like any other,
so the configured thread members (``CCDB_THREAD_MEMBER_IDS``) are added and it
shows in their thread list.

The rules are in :mod:`claude_code_core.context_nudge`.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime
import json
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING

import discord

from claude_code_core.context_nudge import (
    context_label,
    handoff_path,
    handoff_prompt,
    next_thread_name,
    nudge_step,
    starter_prompt,
)
from claude_code_core.frontend import Choice, ChoicePrompt

from ..folder_main import inherit_seat
from ..session_family import (
    META_KEY,
    add_child,
    child_ids,
    is_helper,
    load_meta,
    parent_of,
    record_continuation,
)
from ..surface import DiscordSurface
from ..ultraplan import is_ultraplan
from ..voice_labels import ULTRAPLAN_LABEL, label_key, strip_title_tag, title_tag

if TYPE_CHECKING:
    from .claude_chat import ClaudeChatCog

logger = logging.getLogger(__name__)

#: A nudge left unanswered this long is dropped (the next step asks again).
NUDGE_TIMEOUT_SECONDS = 6 * 60 * 60

_YES = "yes"
_NO = "no"


def auto_handoff_percent() -> int | None:
    """``CCDB_AUTO_HANDOFF_PERCENT`` (1-99): hand off by itself past this; else off."""
    raw = os.environ.get("CCDB_AUTO_HANDOFF_PERCENT", "").strip()
    try:
        value = int(raw)
    except ValueError:
        return None
    return value if 0 < value < 100 else None


def compact_in_place_dirs() -> set[str]:
    """``CCDB_COMPACT_IN_PLACE_DIRS``: comma-separated folders whose chats never move to a
    part 2 and are never asked; they keep going in one thread and Claude compacts itself
    (The owner, 9 Dec: the blockcraft character design chat "should auto compact")."""
    raw = os.environ.get("CCDB_COMPACT_IN_PLACE_DIRS", "")
    return {os.path.normpath(p.strip()) for p in raw.split(",") if p.strip()}


def _snapshot(path: Path) -> tuple[int, str] | None:
    """``(mtime_ns, text)`` of a notes file, or ``None`` when it is not there."""
    try:
        return path.stat().st_mtime_ns, path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


class ContextNudger:
    """Owned by ClaudeChatCog; called after each finished turn."""

    def __init__(self, chat: ClaudeChatCog) -> None:
        self._chat = chat
        #: Highest step already offered, per thread. In memory: after a restart
        #: a long thread is asked once more, which is harmless.
        self._offered: dict[int, int] = {}
        #: Threads that must never be nudged (task-loop workers start fresh anyway).
        self.skip_thread_ids: set[int] = set()
        #: Threads already handed off by themselves (once each).
        self._auto_handed_off: set[int] = set()
        #: Threads whose automatic handoff failed: they get the questions again.
        self._auto_failed: set[int] = set()
        self._tasks: set[asyncio.Task[None]] = set()

    def after_turn(self, thread: discord.Thread | discord.TextChannel) -> None:
        """Schedule the check so a waiting nudge never blocks the next message."""
        if thread.id in self.skip_thread_ids:
            return
        # The Ultraplan channel is the one channel that holds a session: it resets
        # in place like the Ultraplan thread did. Other channels are never nudged.
        if not isinstance(thread, discord.Thread) and not is_ultraplan(thread.id):
            return
        task = asyncio.create_task(self._check(thread))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _check(self, thread: discord.Thread | discord.TextChannel) -> None:
        try:
            record = await self._chat.repo.get(thread.id)
            if record is None:
                return
            folder = getattr(record, "working_dir", None)
            if folder and os.path.normpath(str(folder)) in compact_in_place_dirs():
                return
            percent = auto_handoff_percent()
            if (
                percent is not None
                and thread.id not in self._auto_failed
                and not await self._is_helper_or_worker(thread.id)
            ):
                # Auto part 2 replaces the questions for ordinary sessions.
                used, window = record.context_used, record.context_window
                if thread.id in self._auto_handed_off or not used or not window:
                    return
                if used * 100 / window >= percent:
                    self._auto_handed_off.add(thread.id)
                    try:
                        new = await self.hand_off(thread, auto=True)
                    except Exception:
                        new = None
                        logger.warning(
                            "auto handoff failed for thread %s", thread.id, exc_info=True
                        )
                    if new is None:
                        # Not handed off: fall back to asking at the next steps.
                        self._auto_failed.add(thread.id)
                    elif is_ultraplan(thread.id):
                        # Same thread, fresh session: it may fill up again later.
                        self._auto_handed_off.discard(thread.id)
                return
            step = nudge_step(
                record.context_used, record.context_window, self._offered.get(thread.id, 0)
            )
            if step is None:
                return
            self._offered[thread.id] = step
            yes = await self._ask(thread, step, getattr(record, "backend", None))
            if yes:
                await self.hand_off(thread)
        except Exception:
            logger.warning("context nudge failed for thread %s", thread.id, exc_info=True)

    async def _ask(
        self, thread: discord.Thread | discord.TextChannel, step: int, backend: str | None = None
    ) -> bool:
        # "Yes" runs a model turn and opens a thread, so only the people allowed
        # to talk to the bot may press it — the same set the chat cog enforces.
        surface = DiscordSurface(thread, allowed_user_ids=self._chat._allowed_user_ids)
        answer = await surface.prompt_choice(
            ChoicePrompt(
                question=(
                    f"This session is about {context_label(step, backend)} full. "
                    "Long sessions get slower and "
                    "start forgetting early details. Continue in a fresh session? "
                    "I'll save a handoff first, so nothing is lost."
                ),
                header="🧹 Start fresh?",
                choices=(
                    Choice(value=_YES, label="Yes, start fresh", style="positive"),
                    Choice(value=_NO, label="Not now"),
                ),
                timeout_seconds=NUDGE_TIMEOUT_SECONDS,
            )
        )
        return bool(answer) and _YES in (answer or ())

    async def _is_helper_or_worker(self, thread_id: int) -> bool:
        """Helpers and workflow workers/reviewers are asked, never split by themselves.

        A helper's part 2 would lose the main session and brief it belongs to; a
        workflow worker (``voice_addressable`` false) would leave its workflow.
        """
        store = getattr(self._chat, "_settings_repo", None)
        try:
            if is_helper(await load_meta(store, thread_id)):
                return True
            return store is not None and (
                await store.get(f"voice_addressable:{int(thread_id)}") == "false"
            )
        except Exception:
            return False

    async def hand_off(
        self, thread: discord.Thread | discord.TextChannel, *, auto: bool = False
    ) -> discord.Thread | discord.TextChannel | None:
        """Write the handoff in this session, then open the fresh thread from it.

        ``auto``: started by the bot past the auto-handoff line, not by a button;
        the new part is told to carry on by itself.

        Ultraplan is one fixed thread, so it never moves: it starts fresh in place.
        """
        if is_ultraplan(thread.id):
            return await self._fresh_in_place(thread)
        if not isinstance(thread, discord.Thread):
            return None  # only the Ultraplan channel holds a session among channels
        record = await self._chat.repo.get(thread.id)
        workdir = (record.working_dir if record else None) or getattr(
            self._chat.runner, "working_dir", None
        )
        parent = thread.parent
        if not isinstance(workdir, str) or not isinstance(parent, discord.TextChannel):
            await thread.send("-# Couldn't hand off: this thread has no project folder.")
            return None
        path = handoff_path(Path(workdir), thread.name, datetime.date.today().isoformat())
        seed = await thread.send("-# 📝 Saving a handoff for the fresh session…")
        await self._chat.run_resumed_turn(seed, thread, handoff_prompt(path, auto=auto))
        if not path.is_file():
            await thread.send(
                f"-# ⚠️ The handoff file wasn't written ({path}). Staying in this session."
            )
            return None
        carried: list[int] = []

        async def take_over(new_thread: discord.Thread) -> None:
            # Before part 2's first turn, so that turn already sees it as the
            # folder's main and as its helpers' main session.
            carried.append(new_thread.id)
            await self._carry_family(thread.id, new_thread.id, workdir)

        new = await self._chat.spawn_session(
            parent,
            starter_prompt(path, thread.mention, auto=auto),
            thread_name=next_thread_name(thread.name),
            working_dir=workdir,
            before_start=take_over,
        )
        if not carried:
            await self._carry_family(thread.id, new.id, workdir)
        await self._carry_spoken_tag(thread, new)
        why = " (this session got full, so it handed off by itself)" if auto else ""
        with contextlib.suppress(discord.HTTPException):
            await thread.send(f"➡️ Continued in {new.mention}{why}. Handoff saved at `{path}`.")
        # A message the person sent during the handoff turn is running now:
        # closing would kill it unanswered, so this thread stays open for it.
        active = getattr(self._chat, "_active_runners", None)
        if isinstance(active, dict) and thread.id in active:
            with contextlib.suppress(discord.HTTPException):
                await thread.send(
                    f"-# This thread stays open to finish its last reply; the work "
                    f"continues in {new.mention}."
                )
            return new
        # The conversation moved, so this session is finished. Leaving it open
        # made the person close it by hand, and until they did it still counted
        # as a live session and still answered to the spoken tag.
        await self._chat.close_session(thread)
        return new

    async def _fresh_in_place(
        self, thread: discord.Thread | discord.TextChannel
    ) -> discord.Thread | discord.TextChannel | None:
        """Save notes, then start a fresh session in this same thread (Ultraplan).

        A part 2 thread would not be Ultraplan: no hint, and the route refuses it.
        Its routing memory (remembered words, ledger) is keyed by this thread, so it
        survives; the notes carry what only the conversation knew.
        """
        record = await self._chat.repo.get(thread.id)
        workdir = (record.working_dir if record else None) or getattr(
            self._chat.runner, "working_dir", None
        )
        if not isinstance(workdir, str):
            return None
        now = datetime.datetime.now()
        # Its own file per reset, so an older reset's notes can never pass as these.
        path = handoff_path(Path(workdir), f"ultraplan-{now:%H%M%S%f}", now.date().isoformat())
        before = _snapshot(path)
        seed = await thread.send("-# 📝 Memory getting full: saving notes…")
        done: list[bool] = []

        async def fresh_start() -> None:
            # Runs inside the notes turn's run slot: a reply sent while the notes
            # were being saved waits, then joins the fresh session.
            after = _snapshot(path)
            if after is None or after == before or not after[1].strip():
                await thread.send(f"-# ⚠️ Notes weren't written ({path}). Staying as is.")
                return
            done.append(True)
            fresh_seed = await thread.send("-# 🧹 Fresh start in this same chat; notes saved.")
            await self._chat.run_fresh_turn(
                fresh_seed, thread, starter_prompt(path, "", same_chat=True)
            )

        await self._chat.run_resumed_turn(
            seed, thread, handoff_prompt(path, same_chat=True), then=fresh_start
        )
        return thread if done else None

    async def _carry_family(self, old_id: int, new_id: int, workdir: str) -> None:
        """Part 2 takes over the old thread's place: its folder seat and open helpers.

        Without this a main session's helpers kept reporting to a closed thread,
        and the folder's next-oldest session became main instead of part 2.
        """
        store = getattr(self._chat, "_settings_repo", None)
        if store is None:
            return
        try:
            await record_continuation(store, old_id, new_id)
            await inherit_seat(store, old_id, new_id, workdir)
            for child in await child_ids(store, old_id):
                record = await self._chat.repo.get(child)
                if record is None or getattr(record, "is_closed", False) is True:
                    continue
                await add_child(store, new_id, child)
                meta = await load_meta(store, child)
                if meta is not None and parent_of(meta) == int(old_id):
                    meta["parent_thread_id"] = str(int(new_id))
                    await store.set(
                        META_KEY.format(thread_id=int(child)), json.dumps(meta, sort_keys=True)
                    )
        except Exception:
            logger.warning(
                "could not carry thread %s's family to %s", old_id, new_id, exc_info=True
            )

    async def _carry_spoken_tag(self, old: discord.Thread, new: discord.Thread) -> None:
        """Hand ``old``'s spoken tag to ``new`` (stored only; titles show no tag).

        A tag is a word the speaker has learned for a conversation, and the
        conversation is what continues — so it has to follow the handoff. Left
        alone, the tag stayed on the thread that just ended: saying it reached a
        session that was over, while the live one answered to a word nobody had
        been told.
        """
        repo = getattr(self._chat, "_settings_repo", None)
        if repo is None or is_ultraplan(old.id):
            return  # its word is Ultraplan's alone and never moves (voice_labels.py)
        try:
            label = await repo.get(label_key(old.id))
            if not label or label == ULTRAPLAN_LABEL:
                return  # a stale Ultraplan word on another chat is never handed on
            await repo.set(label_key(new.id), label)
            await repo.delete(label_key(old.id))
        except Exception:
            logger.warning("could not move the spoken tag to thread %s", new.id, exc_info=True)
            return
        # Titles carry no spoken tag (5 Dec 2026): take an old one off either
        # thread, renaming only when there is one (Discord's rename budget is tight).
        for thread in (new, old):
            if title_tag(thread.name):
                with contextlib.suppress(discord.HTTPException):
                    await thread.edit(name=strip_title_tag(thread.name))
