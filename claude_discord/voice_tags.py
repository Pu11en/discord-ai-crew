"""Giving a thread its spoken tag, from wherever the thread came from.

The words themselves and the rules for handing them out live in
:mod:`claude_discord.voice_labels`. This is the part that talks to storage and to
Discord: read what is already promised, mint what is missing, write it down, and
keep it out of the title (5 Dec 2026; channels show the folder's word instead).

It exists as its own module because tagging used to happen in exactly two places,
both inside the API server — ``GET /api/sessions`` and ``POST /api/spawn``. A
thread opened by voice was therefore tagged at once, while every other way a
thread starts (the control center, a typed message, ``/skill``, ``/fork``) waited
for something to poll ``/api/sessions``. That poll comes from the voice
companion, so a thread created with voice switched off was never tagged at all:
the tag silently depended on a separate service being alive, which is the same
shape of failure as a fix that was committed and never deployed.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import logging
from collections.abc import Mapping
from typing import Any

import discord

from claude_code_core.session_repo import SessionRepository

from . import folder_labels
from .handoff_discord import THREAD_NAME_PREFIX as HANDOFF_THREAD_PREFIX
from .thread_policy import thread_is_archived
from .ultraplan import thread_id as ultraplan_thread_id
from .voice_labels import (
    SPOKEN_LABELS,
    ULTRAPLAN_LABEL,
    ULTRAPLAN_TITLE,
    aliases_for,
    assign_labels,
    label_key,
    strip_title_tag,
    thread_id_from_key,
    title_tag,
)

logger = logging.getLogger(__name__)

__all__ = ["HELPER_TITLE_PREFIXES", "IDLE_RELEASE_HOURS", "MAX_RETITLES_PER_CALL", "VoiceTagger"]

#: Title prefixes of the threads workflows open for themselves: Go Work's ⚡
#: workers and 🔁 build threads, project-lookup workers, handoff job threads and
#: the ↳ helper sessions a main session opens for itself.
#:
#: Read from the title because no stored row marker says "helper" — the one
#: stored marker, ``voice_addressable:<id>=false``, is stricter and keeps a
#: thread out of the pool entirely. A helper that is not excluded still gets a
#: word, but only a leftover one, and gives it back when the owner needs it:
#: the words are for the conversations the owner themselves speaks to.
HELPER_TITLE_PREFIXES: tuple[str, ...] = (
    "⚡",
    "🔁",
    "🔎 Project lookup",
    HANDOFF_THREAD_PREFIX,
    # Helper sessions a main session opened (session families): "↳ lyra: …".
    "↳",
    "helper for ",
    "helper: ",
)

#: How many threads one bulk pass may look up and retitle.
#:
#: Discord's rename limit is per thread rather than global, so this does not
#: protect the rename budget — it bounds the *work* one pass does, which matters
#: because resolving a thread that is not in the cache costs a Discord call and
#: the bulk path is polled every few seconds. Low enough not to stall the
#: request, high enough that a fresh set is fully tagged within a couple of
#: passes rather than ten minutes — the tags are useless until they are visible.
MAX_RETITLES_PER_CALL = 12


#: When every word is promised, a thread untouched this long gives its word to a new one.
#:
#: Closure is the clean release, but sessions are often left open: on 1 Dec 2026 four
#: of the ten words were held by threads last used on 2-3 November, so every new
#: session came up untagged. The owner: "make sure there's always a tag." A thread nobody
#: has used for two hours is done for now; only threads whose idleness is *known*
#: (a session row with a last-used time) ever give a word up, longest-idle first,
#: and only as many as the full pool is short.
IDLE_RELEASE_HOURS = 2


def shown_as(thread_id: int, title: str, label: str | None) -> str:
    """The title ``thread_id`` should show: Ultraplan's is just "Ultraplan".

    Every other title shows no spoken tag (The owner, 5 Dec 2026: project channels
    carry the folder's word, so "the threads shouldn't have a tag then"). The tag
    stays in settings, where voice routing reads it; an old "[vega] " is removed.
    """
    if label == ULTRAPLAN_LABEL and thread_id == ultraplan_thread_id():
        return ULTRAPLAN_TITLE
    return strip_title_tag(title)


def fixed_label(thread_id: int) -> str | None:
    """Ultraplan's tag, straight from settings: never read from tag storage."""
    return ULTRAPLAN_LABEL if thread_id == ultraplan_thread_id() else None


def shows(thread_id: int, title: str, label: str | None) -> bool:
    """Does ``title`` already show what it should? Other chats: no tag at all."""
    if label == ULTRAPLAN_LABEL and thread_id == ultraplan_thread_id():
        return title == ULTRAPLAN_TITLE
    return title_tag(title) is None


class VoiceTagger:
    """Assigns and displays spoken tags. Safe with no settings repository."""

    def __init__(
        self,
        bot: Any,
        settings_repo: Any | None,
        *,
        session_repo: SessionRepository | None = None,
    ) -> None:
        self.bot = bot
        self.settings_repo = settings_repo
        self.session_repo = session_repo
        #: Threads whose word this tagger gave to another thread (titles to clean).
        self.reclaimed: list[int] = []
        if self.session_repo is None:
            bot_repo = getattr(bot, "session_repo", None)
            if isinstance(bot_repo, SessionRepository):
                self.session_repo = bot_repo

    @property
    def lock(self) -> asyncio.Lock:
        """Serialize creation/registration and tag allocation across entry points."""
        lock = getattr(self.bot, "_voice_tag_lock", None)
        if not isinstance(lock, asyncio.Lock):
            lock = asyncio.Lock()
            self.bot._voice_tag_lock = lock
        return lock

    @property
    def ineligible(self) -> set[int]:
        """Workers excluded in this process, honored even if storing it failed."""
        known = getattr(self.bot, "_voice_ineligible", None)
        if not isinstance(known, set):
            known = set()
            self.bot._voice_ineligible = known
        return known

    async def exclude_thread(self, thread_id: int) -> None:
        """Persist worker exclusion. Caller holds ``lock`` while registering a thread.

        Recorded in memory first: if the store refuses the write, the caller still
        sees the error, but this process never hands the worker a user's tag.
        """
        self.ineligible.add(thread_id)
        if self.settings_repo is not None:
            await self.settings_repo.set(f"voice_addressable:{thread_id}", "false")
            await self.settings_repo.delete(label_key(thread_id))

    # -- one thread, at the moment it is created ---------------------------

    async def tag_thread(self, thread: discord.Thread) -> str | None:
        async with self.lock:
            labels = await self._assign([thread.id])
            label = labels.get(thread.id) if labels is not None else None
        label = fixed_label(thread.id) or label
        if label is not None and not shows(thread.id, thread.name, label):
            with contextlib.suppress(discord.HTTPException):
                await thread.edit(name=shown_as(thread.id, thread.name, label))
        await self._untitle_reclaimed()
        return label

    # -- the bulk pass, over a set of session views ------------------------

    async def apply(self, views: list[dict[str, Any]]) -> None:
        async with self.lock:
            labels = await self._assign(
                [v["thread_id"] for v in views],
                closed={v["thread_id"] for v in views if v.get("closed")},
            )
            for view in views:
                label = labels.get(view["thread_id"]) if labels is not None else None
                label = fixed_label(view["thread_id"]) or label
                view["voice_label"] = label
                view["voice_label_aliases"] = list(aliases_for(label))
        # A failed snapshot is unknown, not evidence that a title is stale;
        # only Ultraplan's, fixed by settings, is still known.
        if labels is not None:
            await self.show_in_titles(views)
        else:
            await self.show_in_titles([v for v in views if fixed_label(v["thread_id"])])
        for view in views:
            if fixed_label(view["thread_id"]):
                view["thread_name"] = ULTRAPLAN_TITLE  # even if Discord refused the rename
        await self._untitle_reclaimed()

    async def _assign(
        self, thread_ids: list[int], *, closed: set[int] | None = None
    ) -> dict[int, str] | None:
        """Assign under ``lock``; return only persisted promises, or unknown.

        Inspect every stored holder, not every historical session. Without a
        lifecycle repository only explicit closed views/worker exclusions permit
        release; unknown holders keep their names. A thread archived or deleted in
        Discord releases its name once ThreadFollowCog has closed its session
        (discord_archived).
        """
        stored = await self._stored()
        if stored is None or self.settings_repo is None:
            return None
        existing, excluded = stored
        excluded |= self.ineligible
        # Ultraplan's word is fixed, outside the pool: it never takes, holds or
        # gives a pool word, and only it ever holds its word (ULTRAPLAN_LABEL).
        ultraplan = ultraplan_thread_id()
        ultraplan_held = existing.pop(ultraplan, None) if ultraplan is not None else None
        for thread_id in [t for t, word in existing.items() if word == ULTRAPLAN_LABEL]:
            with contextlib.suppress(Exception):
                await self.settings_repo.delete(label_key(thread_id))
            del existing[thread_id]
        # Fixed by configuration: not even a worker mark takes its word off it.
        fixed = ultraplan if ultraplan in thread_ids else None
        thread_ids = [tid for tid in thread_ids if tid != ultraplan]
        closed = set(closed or ())
        if self.session_repo is not None:
            try:
                for thread_id in set(existing) | set(thread_ids):
                    record = await self.session_repo.get(thread_id)
                    if record is not None:
                        if record.is_closed:
                            closed.add(thread_id)
                        else:
                            closed.discard(thread_id)
            except Exception:
                logger.warning("Could not read spoken-tag lifecycle evidence", exc_info=True)
                return None
        excluded |= closed
        released: set[int] = set()
        for thread_id in excluded & set(existing):
            try:
                await self.settings_repo.delete(label_key(thread_id))
            except Exception:
                logger.warning(
                    "Could not release spoken tag for thread %s", thread_id, exc_info=True
                )
            else:
                released.add(thread_id)
        wanted = [tid for tid in thread_ids if tid not in excluded]
        # Folder words (folder_labels): the folder's main chat gets its word, no one
        # else ever does, and a non-main holder from before gives it back.
        pins, reserved, unpinned = await self._folder_pins(wanted, existing, released)
        for thread_id in unpinned:
            try:
                await self.settings_repo.delete(label_key(thread_id))
            except Exception:
                logger.warning("Could not free folder word from %s", thread_id, exc_info=True)
                continue
            released.add(thread_id)
            if thread_id not in thread_ids:
                self.reclaimed.append(thread_id)
        protected = {tid for tid, word in existing.items() if word in reserved}
        labels, minted, _ = assign_labels(
            wanted, existing, released_ids=released, reserved=reserved, pinned=pins
        )
        # Only a thread in use may take an idle thread's word; handing it to another
        # quiet thread just moves it back and forth on every pass (1 Dec 2026).
        short = [tid for tid in wanted if tid not in labels and not await self._known_idle(tid)]
        if short:
            donors = await self._idle_holders(
                existing, released | set(short) | protected, len(short)
            )
            for thread_id in donors:
                try:
                    await self.settings_repo.delete(label_key(thread_id))
                except Exception:
                    logger.warning("Could not free idle thread %s's tag", thread_id, exc_info=True)
                    continue
                released.add(thread_id)
                self.reclaimed.append(thread_id)
                logger.info(
                    "Spoken tag %r freed from idle thread %s", existing[thread_id], thread_id
                )
            if self.reclaimed:
                labels, minted, _ = assign_labels(
                    wanted, existing, released_ids=released, reserved=reserved, pinned=pins
                )
        for thread_id, label in minted.items():
            try:
                await self.settings_repo.set(label_key(thread_id), label)
            except Exception:
                labels.pop(thread_id, None)
                logger.warning(
                    "Could not assign spoken tag for thread %s", thread_id, exc_info=True
                )
        if fixed is not None:
            # Fixed by configuration, not by storage: a failed write must never
            # leave Ultraplan looking untagged, or it would take another chat's word.
            labels[fixed] = ULTRAPLAN_LABEL
            try:
                if ultraplan_held != ULTRAPLAN_LABEL:
                    await self.settings_repo.set(label_key(fixed), ULTRAPLAN_LABEL)
            except Exception:
                logger.warning("Could not store Ultraplan's spoken tag", exc_info=True)
        return labels

    async def _folder_pins(
        self, wanted: list[int], existing: dict[int, str], released: set[int]
    ) -> tuple[dict[int, str], set[str], set[int]]:
        """``(pins, reserved words, holders to release)`` for folder words.

        A folder word stays with an open main chat already holding it, even one
        outside this pass; otherwise it goes to the folder's main among
        ``wanted`` (``folder_main``, else the first). A folder seen for the first
        time gets the main's current word, or the next free one, while
        ``MIN_FREE_WORDS`` stay unreserved. Off unless the instance seeds it.
        """
        if not folder_labels.enabled() or self.session_repo is None:
            return {}, set(), set()
        words = await folder_labels.folder_words(self.settings_repo)
        reserved = set(words.values())
        seen: dict[int, tuple[str, str] | None] = {}

        async def main_folder(thread_id: int) -> tuple[str, str] | None:
            if thread_id not in seen:
                seen[thread_id] = await self._main_folder(thread_id)
            return seen[thread_id]

        candidates: dict[str, list[int]] = {}
        dirs: dict[str, str] = {}
        bot = folder_labels.bot_folder()  # Ultraplan's folder: no pool word of its own
        for thread_id in wanted:
            found = await main_folder(thread_id)
            if found is not None and found[0] != bot and not folder_labels.bot_part(found[1]):
                candidates.setdefault(found[0], []).append(thread_id)
                dirs.setdefault(found[0], found[1])
        holders = {t: w for t, w in existing.items() if w in reserved and t not in released}
        keep = set()
        for thread_id, word in holders.items():
            found = await main_folder(thread_id)
            if found is not None and words.get(found[0]) == word:
                keep.add(thread_id)
        pins: dict[int, str] = {}
        for folder, tids in candidates.items():
            word = words.get(folder)
            if word is not None:
                mine = [t for t in keep if holders[t] == word]
                inside = [t for t in tids if t in mine]
                if mine and not inside:
                    continue  # an open main outside this pass already holds it
                pick = inside[0] if inside else await self._folder_main(dirs[folder], tids)
                keep -= {t for t in mine if t != pick}
                pins[pick] = word
                continue
            if len(SPOKEN_LABELS) - len(reserved) <= folder_labels.MIN_FREE_WORDS:
                continue
            pick = await self._folder_main(dirs[folder], tids)
            held = {w for t, w in existing.items() if t not in released and t != pick}
            own = existing.get(pick)
            if own in SPOKEN_LABELS and own not in reserved and own not in held:
                word = own
            else:
                word = next((w for w in SPOKEN_LABELS if w not in reserved | held), None)
            if word is None or not await folder_labels.remember(self.settings_repo, folder, word):
                continue
            logger.info("Folder %s keeps the spoken tag %r from now on", folder, word)
            reserved.add(word)
            pins[pick] = word
        return pins, reserved, set(holders) - keep - set(pins)

    async def _main_folder(self, thread_id: int) -> tuple[str, str] | None:
        """``(folder name, working dir)`` of an open non-helper chat, else None."""
        from .session_family import is_helper, load_meta

        try:
            record = await self.session_repo.get(thread_id) if self.session_repo else None
            if record is None or record.is_closed:
                return None
            folder = folder_labels.folder_name(record.working_dir)
            if folder is None or is_helper(await load_meta(self.settings_repo, thread_id)):
                return None
        except Exception:
            logger.debug("Could not read thread %s's folder", thread_id, exc_info=True)
            return None
        thread = self.bot.get_channel(thread_id)  # cache only: never a Discord call
        if isinstance(thread, discord.Thread) and self.is_helper_title(thread.name):
            return None
        return folder, str(record.working_dir)

    async def _folder_main(self, working_dir: str, tids: list[int]) -> int:
        """The folder's main chat among ``tids`` (``folder_main``), else the first."""
        if len(tids) > 1 and self.settings_repo is not None:
            from .folder_main import folder_main

            try:
                main = await folder_main(self.settings_repo, self.session_repo, working_dir)
            except Exception:
                main = None
            if main in tids:
                return int(main)  # type: ignore[arg-type]
        return tids[0]

    # -- the follow pass, over the threads Discord still shows -------------

    @staticmethod
    def is_helper_title(title: str | None) -> bool:
        """Was this thread opened by a workflow rather than by the owner?"""
        base = strip_title_tag(title or "")
        return bool(base) and base.startswith(HELPER_TITLE_PREFIXES)

    async def rebalance(self, threads: Mapping[int, Any]) -> dict[str, int]:
        """Release closed holders' words and hand free ones out, owner threads first.

        ``threads`` maps open session rows to the Discord threads the caller
        already resolved, most relevant first; nothing is fetched here, so a
        pass over a quiet roster costs no Discord call at all. Only visible
        (unarchived) threads take part — an archived thread is a closed
        session waiting for its close to be recorded, not a candidate.

        The owner's threads are offered words before any helper, and when the
        pool is empty an untagged owner thread takes a word back from a helper
        (the helper's title loses the tag). A word never moves between two
        owner threads: that would change what a name the owner already learned means.
        Titles are edited only on visible, unlocked threads.
        """
        report = {"assigned": 0, "reclaimed": 0, "retagged": 0}
        visible = {
            tid: thread
            for tid, thread in threads.items()
            if isinstance(thread, discord.Thread) and not thread_is_archived(thread)
        }
        # Ultraplan is never a helper, whatever its title: helpers give words up.
        ultraplan = ultraplan_thread_id()
        owners = [
            tid
            for tid, t in visible.items()
            if tid == ultraplan or not self.is_helper_title(t.name)
        ]
        helpers = [tid for tid in visible if tid not in set(owners)]
        async with self.lock:
            before = await self._stored()
            labels = await self._assign(owners + helpers)
            if before is None or labels is None or self.settings_repo is None:
                # Tags unknown; Ultraplan's name is fixed by settings, so still fix it.
                for tid, thread in visible.items():
                    label = fixed_label(tid)
                    if label and thread.locked is not True and not shows(tid, thread.name, label):
                        with contextlib.suppress(Exception):
                            await thread.edit(name=shown_as(tid, thread.name, label))
                            report["retagged"] += 1
                return report
            held, excluded = before
            excluded |= self.ineligible
            report["assigned"] = sum(1 for tid, word in labels.items() if held.get(tid) != word)
            wanting = [
                tid
                for tid in owners
                if tid not in labels
                and tid not in excluded
                and tid != ultraplan
                and not await self._known_idle(tid)
            ]
            # The helper least recently used gives its word up first.
            donors = [tid for tid in reversed(helpers) if tid in labels]
            for owner in wanting:
                if not donors:
                    break
                donor = donors.pop(0)
                word = labels[donor]
                try:
                    await self.settings_repo.delete(label_key(donor))
                    del labels[donor]
                    await self.settings_repo.set(label_key(owner), word)
                except Exception:
                    logger.warning("Could not move a helper's spoken tag", exc_info=True)
                    continue
                labels[owner] = word
                report["reclaimed"] += 1
                logger.info(
                    "Spoken tag %r moved from helper thread %s to owner thread %s",
                    word,
                    donor,
                    owner,
                )
        for tid, thread in visible.items():
            if report["retagged"] >= MAX_RETITLES_PER_CALL:
                break
            label = labels.get(tid)
            if shows(tid, thread.name, label) or thread.locked is True:
                continue
            wanted = shown_as(tid, thread.name, label)
            try:
                await thread.edit(name=wanted)
            except Exception as exc:  # rate limit, permissions, archived race
                logger.debug("Could not retitle thread %s: %s", tid, exc)
                continue
            report["retagged"] += 1
        self.reclaimed = [t for t in self.reclaimed if t not in visible]
        await self._untitle_reclaimed()
        return report

    async def show_in_titles(self, views: list[dict[str, Any]]) -> None:
        """Bring each thread's Discord title in line with ``shown_as``.

        Titles used to carry the tag ("[bravo] 📂 repo"); since 5 Dec 2026 they
        carry none, because the project channel shows the folder's word. So this
        now only takes an old tag off (and keeps Ultraplan's name), renaming a
        thread only when its title actually differs.
        """
        spent = 0
        for view in views:
            if spent >= MAX_RETITLES_PER_CALL:
                break
            label = view.get("voice_label")
            name = view.get("thread_name")
            if not name and label and fixed_label(view["thread_id"]) == label:
                # Ultraplan's visible name is known even when the view had none.
                thread = await self.editable_thread(view["thread_id"])
                name = str(getattr(thread, "name", "") or "")
                view["thread_name"] = ULTRAPLAN_TITLE
            if not name or shows(view["thread_id"], name, label):
                continue
            # A closed session is archived, so its title cannot be changed at
            # all; the tag is taken off while it is still editable, as it closes
            # (lifecycle_adapters.py). Looking it up would only ever be waste.
            if view.get("closed"):
                continue
            spent += 1
            thread = await self.editable_thread(view["thread_id"])
            if not isinstance(thread, discord.Thread) or thread.archived or thread.locked:
                continue
            wanted = shown_as(view["thread_id"], name, label)
            try:
                await thread.edit(name=wanted)
            except Exception as exc:  # rate limit, permissions, archived race
                logger.debug("Could not tag thread %s: %s", view["thread_id"], exc)
                continue
            view["thread_name"] = wanted

    async def editable_thread(self, thread_id: int) -> Any:
        """The thread object, from cache or from Discord.

        ``get_channel`` only sees the cache, and a thread the bot has not touched
        since it started is not in it — such a thread silently kept whatever tag
        its title already showed, forever, because the rename was skipped rather
        than attempted. One fetch per stale title is worth paying; a title that
        already matches never gets here.
        """
        thread = self.bot.get_channel(thread_id)
        if isinstance(thread, discord.Thread):
            return thread
        try:
            return await self.bot.fetch_channel(thread_id)
        except Exception as exc:
            # Deleted, or not visible to the bot. Never worth failing the
            # request, but a silently discarded failure is how the stale tag
            # went unnoticed in the first place.
            logger.debug("Could not resolve thread %s: %s", thread_id, exc)
            return None

    async def _owns_open_helpers(self, thread_id: int) -> bool:
        from .session_family import has_open_children

        try:
            return await has_open_children(self.settings_repo, self.session_repo, thread_id)
        except Exception:
            return True  # unknown is never a reason to take a word

    async def _known_idle(self, thread_id: int) -> bool:
        """Untouched for IDLE_RELEASE_HOURS by the session record; unknown is in use."""
        if self.session_repo is None:
            return False
        cutoff = dt.datetime.now() - dt.timedelta(hours=IDLE_RELEASE_HOURS)
        try:
            record = await self.session_repo.get(thread_id)
            used = dt.datetime.fromisoformat(str(record.last_used_at)) if record else None
        except Exception:
            return False
        if used is None or used.tzinfo is not None or used > cutoff:
            return False
        # A main session with open helpers is still in use, however quiet.
        return not await self._owns_open_helpers(thread_id)

    async def _idle_holders(self, existing: dict[int, str], skip: set[int], need: int) -> list[int]:
        """Up to *need* holders idle for IDLE_RELEASE_HOURS, longest-idle first."""
        if self.session_repo is None or need <= 0:
            return []
        idle: list[tuple[dt.datetime, int]] = []
        for thread_id in existing:
            if thread_id in skip or not await self._known_idle(thread_id):
                continue  # unknown idleness is never a reason to take a word
            record = await self.session_repo.get(thread_id)
            if record is not None:
                idle.append((dt.datetime.fromisoformat(str(record.last_used_at)), thread_id))
        return [thread_id for _used, thread_id in sorted(idle)[:need]]

    async def _untitle_reclaimed(self) -> None:
        """Take the old tag off the titles of threads that gave their word away.

        An archived or locked thread keeps its stale title: renaming it brings it
        back into the sidebar, where the next pass hands it a fresh tag (4 Dec 2026).
        """
        while self.reclaimed:
            thread = await self.editable_thread(self.reclaimed.pop(0))
            if (
                isinstance(thread, discord.Thread)
                and title_tag(thread.name)
                and not thread_is_archived(thread)
                and thread.locked is not True
            ):
                with contextlib.suppress(discord.HTTPException):
                    await thread.edit(name=strip_title_tag(thread.name))

    async def _stored(self) -> tuple[dict[int, str], set[int]] | None:
        """Every tag currently promised, or None when it cannot be read."""
        if self.settings_repo is None:
            return None
        try:
            stored = await self.settings_repo.get_all()
        except Exception:
            logger.warning("Could not read spoken tags", exc_info=True)
            return None
        existing: dict[int, str] = {}
        excluded: set[int] = set()
        for key, value in stored.items():
            thread_id = thread_id_from_key(key)
            if thread_id is not None:
                existing[thread_id] = value
            if key.startswith("voice_addressable:") and value == "false":
                suffix = key.removeprefix("voice_addressable:")
                if suffix.isdigit():
                    excluded.add(int(suffix))
        return existing, excluded
