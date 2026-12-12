"""Project channels: each project's chats open in that project's own text channel.

The owner (4 Dec 2026): every chat landed in the control center. With
``CCDB_PROJECT_CHANNELS=on`` and ``CCDB_PROJECTS_CATEGORY_ID`` set, a new chat
bound to a project folder (project launcher, ``POST /api/spawn`` with a
``working_dir``, Ultraplan opening a project with no main chat) opens as a thread
in that project's channel under the PROJECTS category. The channel is created on
first use and reused after that.

- Channel name = icon + folder name (``🎬-blue-harbor``), plus the folder's star
  word when it has a fixed one (``folder_labels``): ``🎬-blue-harbor-vega`` (The owner, 5 Dec
  2026: "next to Blue Harbor it should have the tag of it because I forget"). The Discord
  Bot's own folder (``folder_labels.bot_folder``) always carries Ultraplan's word:
  ``🤖-discord-ai-crew-atlas``. Icons come from a small
  JSON map ``{"blue-harbor": "🎬"}`` at ``CCDB_PROJECT_ICONS_FILE`` (default
  ``data/project-icons.json``); a folder not in the map gets ``📂``.
- An existing channel in the category counts when its name without the leading
  icon matches the folder (``blue-harbor`` or ``🎬-blue-harbor``), so changing an icon
  never makes a second channel. A reused channel is renamed once to icon + folder
  when the map names a different icon or the channel has none (e.g. one made by
  ``scripts/apply_layout.py`` before the map existed); a hand-picked icon for a
  folder the map doesn't name is left alone. A failed rename never blocks the chat.
- A trailing word (``-vega``) is ignored when matching a channel to its folder, so
  a tag never makes a second channel; an exact folder name still wins
  (``match_folders``). On start, ``add_tags`` renames each project channel once to
  carry its word, keeping its id; only channels whose name differs are renamed.
- Channels in the category count as the bot's own channels (no @mention needed),
  also after a restart.
- Old threads stay where they are. Folders under a hidden directory (worktrees in
  ``~/.local/state``) never get a channel. Any Discord failure falls back to the
  channel the caller would have used.
- Parked channels (9 Dec 2026): quiet projects' channels sit in the 💤 PARKED category
  (``CCDB_PARKED_CATEGORY_ID``). Before Ultraplan's words reach such a project
  (:func:`unpark`), and when a chat opens there, its channel moves back under PROJECTS
  (same channel, never a second one). Unset: nothing moves.

Off by default: other instances keep one channel for every chat.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_ICON",
    "ProjectChannels",
    "category_id",
    "channel_name",
    "enabled",
    "folder_slug",
    "in_projects_category",
    "load_icons",
    "match_folders",
    "parked_category_id",
    "unpark",
]

ENV = "CCDB_PROJECT_CHANNELS"
CATEGORY_ENV = "CCDB_PROJECTS_CATEGORY_ID"
PARKED_ENV = "CCDB_PARKED_CATEGORY_ID"
PRODUCTS_ENV = "CCDB_PRODUCTS_CATEGORY_ID"
ICONS_ENV = "CCDB_PROJECT_ICONS_FILE"
DEFAULT_ICONS_FILE = "data/project-icons.json"
DEFAULT_ICON = "📂"
#: Discord allows 100 characters; leave room for the icon and its dash.
_MAX_SLUG = 90

_ON = frozenset({"1", "on", "true", "yes"})


def _tag_words() -> frozenset[str]:
    """Words a channel name may end with (``🎬-blue-harbor-vega``).

    Imported lazily: ``scripts/`` load this file on its own, outside the package,
    and then names carry no word."""
    try:
        from .voice_labels import SPOKEN_LABELS, ULTRAPLAN_LABEL
    except ImportError:
        return frozenset()
    return frozenset(SPOKEN_LABELS) | {ULTRAPLAN_LABEL}


def _id_from(env: str) -> int | None:
    raw = os.environ.get(env, "").strip()
    return int(raw) if raw.isdigit() and int(raw) > 0 else None


def category_id() -> int | None:
    """The PROJECTS category id, or None when unset or not a number."""
    return _id_from(CATEGORY_ENV)


def products_category_id() -> int | None:
    """The PRODUCTS category id (The owner, 9 Dec: a group between DISCORD BOT and PROJECTS for
    their products); its channels count as project channels. None when unset."""
    return _id_from(PRODUCTS_ENV)


def project_category_ids() -> set[int]:
    """PROJECTS plus PRODUCTS: the categories whose channels are project channels."""
    return {cid for cid in (category_id(), products_category_id()) if cid is not None}


def parked_category_id() -> int | None:
    """The 💤 PARKED category id, or None when unset (nothing is moved back then)."""
    return _id_from(PARKED_ENV)


def enabled() -> bool:
    """Whether project channels are on: the switch and a category are both set."""
    return os.environ.get(ENV, "").strip().lower() in _ON and category_id() is not None


def folder_slug(working_dir: str) -> str:
    """The folder's name as a Discord channel name: lowercase words joined by dashes."""
    name = PurePosixPath(working_dir.rstrip("/")).name.lower()
    return re.sub(r"[^a-z0-9]+", "-", name).strip("-")[:_MAX_SLUG].strip("-")


def load_icons(path: str | None = None) -> dict[str, str]:
    """Read the editable folder → icon map; a missing or broken file is an empty map."""
    file = Path(path or os.environ.get(ICONS_ENV) or DEFAULT_ICONS_FILE).expanduser()
    try:
        raw = json.loads(file.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        logger.warning("project icons file %s could not be read", file, exc_info=True)
        return {}
    if not isinstance(raw, dict):
        return {}
    icons: dict[str, str] = {}
    for key, value in raw.items():
        if isinstance(key, str) and isinstance(value, str) and value.strip():
            icons[folder_slug(key) or key] = value.strip()[:8]
    return icons


def _slug_keys(words: Mapping[str, str]) -> dict[str, str]:
    return {folder_slug(k) or k: v for k, v in words.items()}


def seeded_tags() -> dict[str, str]:
    """Folder slug -> fixed word from ``CCDB_FOLDER_LABELS``; empty when folder words are off."""
    try:
        from . import folder_labels
    except ImportError:  # loaded on its own by scripts/
        return {}
    return _with_bot(folder_labels.seeded()) if folder_labels.enabled() else {}


def _with_bot(words: Mapping[str, str]) -> dict[str, str]:
    """Folder slug -> word, plus the Discord Bot's folder -> Ultraplan's word."""
    from . import folder_labels
    from .voice_labels import ULTRAPLAN_LABEL

    tags = _slug_keys(words)
    tags[folder_slug(folder_labels.bot_folder())] = ULTRAPLAN_LABEL
    return tags


def channel_name(
    working_dir: str,
    icons: Mapping[str, str] | None = None,
    tags: Mapping[str, str] | None = None,
) -> str:
    """``<icon>-<folder>[-<word>]``, e.g. ``🎬-blue-harbor-vega``; empty when the folder has
    no usable name. *tags* maps folder slugs to words (default: the instance's seed)."""
    slug = folder_slug(working_dir)
    if not slug:
        return ""
    icon = (load_icons() if icons is None else icons).get(slug, DEFAULT_ICON)
    tag = (seeded_tags() if tags is None else tags).get(slug)
    # A word equal to the folder adds nothing ('bellatrix-bellatrix'), so it is left out.
    return f"{icon}-{slug}-{tag}" if tag and tag != slug else f"{icon}-{slug}"


def _bare(name: str) -> str:
    """A channel name without its leading icon: ``🎬-blue-harbor`` → ``blue-harbor``."""
    return re.sub(r"^[^a-z0-9]+", "", name.lower())


def _untagged(bare: str) -> str:
    """A bare name without a trailing star word: ``blue-harbor-vega`` → ``blue-harbor``."""
    head, sep, tail = bare.rpartition("-")
    return head if sep and head and tail in _tag_words() else bare


def _names_slug(channel_name: str, slug: str, *, tagged: bool) -> bool:
    bare = _bare(channel_name)
    return (_untagged(bare) if tagged else bare) == slug


def match_folders(channel_name: str, folders: Sequence[str]) -> list[str]:
    """The folders a project channel's name points at (``🎬-blue-harbor-vega`` → blue-harbor).

    A folder named exactly like the channel wins; otherwise the name without its
    trailing word counts."""
    bare = _bare(channel_name)
    if not bare:
        return []
    exact = [f for f in folders if folder_slug(f) == bare]
    if exact or _untagged(bare) == bare:
        return exact
    return [f for f in folders if folder_slug(f) == _untagged(bare)]


def _wanted_name(name: str, slug: str, icons: Mapping[str, str], tag: str | None) -> str:
    """What a reused channel should be called: the map's icon (else its own hand-picked
    one, else the default), the folder, and its word when it has one."""
    bare = _bare(name)
    if slug in icons:
        prefix = f"{icons[slug]}-"
    elif bare != name.lower():
        prefix = name[: len(name) - len(bare)]
    else:
        prefix = f"{DEFAULT_ICON}-"
    return f"{prefix}{slug}-{tag}" if tag and tag != slug else f"{prefix}{slug}"


def _eligible(working_dir: str) -> bool:
    """Real project folders only: worktrees and state under hidden folders never count."""
    parts = PurePosixPath(working_dir).parts
    return bool(folder_slug(working_dir)) and not any(p.startswith(".") for p in parts)


def _home_dir(working_dir: str) -> str:
    """A part of the Discord Bot (the Deck) uses the bot's channel, never its own."""
    try:
        from .folder_labels import home_dir
    except ImportError:  # loaded on its own by scripts/
        return working_dir
    return home_dir(working_dir)


def in_projects_category(channel: Any) -> bool:
    """Whether *channel* (or a thread's parent) sits in the PROJECTS category while on."""
    if not enabled():
        return False
    target = getattr(channel, "parent", None) if hasattr(channel, "parent_id") else channel
    if target is None:
        return False
    return getattr(target, "category_id", None) in project_category_ids()


class ProjectChannels:
    """Finds or creates a project's channel; one lock per folder so two chats make one."""

    def __init__(
        self,
        bot: Any,
        on_new_channel: Callable[[int], None] | None = None,
        store: Any = None,
    ) -> None:
        self._bot = bot
        self._on_new_channel = on_new_channel
        #: Settings store holding words given to folders not in the seed.
        self._store = store
        self._locks: dict[str, asyncio.Lock] = {}
        self._rename_tried: set[int] = set()

    async def channel_for(self, fallback: Any, working_dir: str | None) -> Any:
        """The project's channel for *working_dir*, or *fallback* when off or not a project."""
        if not enabled() or not working_dir or not _eligible(working_dir):
            return fallback
        working_dir = _home_dir(working_dir)
        try:
            found = await self._find_or_create(working_dir)
        except Exception:
            logger.warning(
                "project channel for %s failed; using fallback", working_dir, exc_info=True
            )
            return fallback
        return fallback if found is None else found

    async def existing(self, working_dir: str) -> Any:
        """The project's channel when it already exists; never creates or renames one."""
        if not enabled() or not working_dir or not _eligible(working_dir):
            return None
        working_dir = _home_dir(working_dir)
        category = await self._category()
        if category is None:
            return None
        slug = folder_slug(working_dir)
        channels = list(getattr(category, "text_channels", []))
        products = await self._products()
        if products is not None:
            channels = list(getattr(products, "text_channels", [])) + channels
        for tagged in (False, True):
            for channel in channels:
                if _names_slug(str(channel.name), slug, tagged=tagged):
                    return channel
        return None

    async def _tags(self) -> dict[str, str]:
        """Folder slug -> fixed word (seed plus stored); empty when folder words are off."""
        from . import folder_labels

        if not folder_labels.enabled():
            return {}
        return _with_bot(await folder_labels.folder_words(self._store))

    async def _category(self, cid: int | None = None, label: str = "PROJECTS") -> Any:
        cid = category_id() if cid is None else cid
        category = self._bot.get_channel(cid) if cid is not None else None
        if category is None and cid is not None:
            category = await self._bot.fetch_channel(cid)
        if category is None or not hasattr(category, "create_text_channel"):
            logger.warning("%s category %s is not a category", label, cid)
            return None
        return category

    async def _products(self) -> Any:
        """The PRODUCTS category, or None when unset or unreadable."""
        cid = products_category_id()
        if cid is None:
            return None
        try:
            return await self._category(cid, "PRODUCTS")
        except Exception:
            logger.warning("PRODUCTS category %s unreadable", cid, exc_info=True)
            return None

    async def unpark(self, working_dir: str) -> bool:
        """Move *working_dir*'s channel from PARKED back under PROJECTS; False when off,
        not parked, or the move failed (the words still go to the chat)."""
        if parked_category_id() is None or not enabled() or not working_dir:
            return False
        if not _eligible(working_dir):
            return False
        slug = folder_slug(_home_dir(working_dir))
        async with self._locks.setdefault(slug, asyncio.Lock()):
            category = await self._category()
            return category is not None and await self._move_back(category, slug) is not None

    async def _move_back(self, category: Any, slug: str) -> Any:
        """The folder's channel, moved from PARKED into *category*; None when it isn't
        parked (or PARKED is unset or unreadable, or Discord refused the move)."""
        parked_id = parked_category_id()
        if parked_id is None:
            return None
        try:
            parked = await self._category(parked_id, "PARKED")
        except Exception:
            logger.warning("PARKED category %s unreadable", parked_id, exc_info=True)
            return None
        channels = list(getattr(parked, "text_channels", []))
        for tagged in (False, True):
            for channel in channels:
                if not _names_slug(str(channel.name), slug, tagged=tagged):
                    continue
                try:
                    await channel.edit(category=category, reason=f"Back from PARKED: {slug}")
                except Exception:
                    logger.warning("could not move %s back from PARKED", slug, exc_info=True)
                    return None
                logger.info("Moved project channel %s back from PARKED", channel.name)
                self._remember(int(channel.id))
                return channel
        return None

    async def _find_or_create(self, working_dir: str) -> Any:
        category = await self._category()
        if category is None:
            return None
        slug = folder_slug(working_dir)
        tags = await self._tags()
        lock = self._locks.setdefault(slug, asyncio.Lock())
        async with lock:
            channels = list(getattr(category, "text_channels", []))
            products = await self._products()
            if products is not None:  # a product's channel lives there, never a second one
                channels = list(getattr(products, "text_channels", [])) + channels
            for tagged in (False, True):
                for channel in channels:
                    if _names_slug(str(channel.name), slug, tagged=tagged):
                        self._remember(int(channel.id))
                        await self._rename(channel, slug, tags.get(slug))
                        return channel
            moved = await self._move_back(category, slug)
            if moved is not None:  # parked: the same channel comes back, never a second
                await self._rename(moved, slug, tags.get(slug))
                return moved
            created = await category.create_text_channel(
                channel_name(working_dir, tags=tags), reason=f"Project channel for {slug}"
            )
            logger.info("Created project channel %s for %s", created.name, working_dir)
            self._remember(int(created.id))
            return created

    async def add_tags(self) -> list[tuple[str, str]]:
        """Rename each project channel once so it carries its folder's word (on start).

        Only channels in the PROJECTS category whose name (without icon and word)
        is a folder with a word; ids stay the same. Returns ``(before, after)``."""
        if not enabled():
            return []
        tags = await self._tags()
        if not tags:
            return []
        category = await self._category()
        if category is None:
            return []
        done: list[tuple[str, str]] = []
        products = await self._products()
        everything = list(getattr(category, "text_channels", []))
        if products is not None:
            everything += list(getattr(products, "text_channels", []))
        for channel in everything:
            bare = _bare(str(channel.name))
            slug = bare if bare in tags else _untagged(bare)
            if slug not in tags:
                continue
            before = str(channel.name)
            if (after := await self._rename(channel, slug, tags[slug])) is not None:
                done.append((before, after))
        return done

    async def _rename(self, channel: Any, slug: str, tag: str | None) -> str | None:
        """Rename a channel once to icon + folder (+ word) when its name differs;
        the new name, or None when nothing was renamed."""
        name = str(channel.name)
        wanted = _wanted_name(name, slug, load_icons(), tag)
        if name == wanted or int(channel.id) in self._rename_tried:
            return None
        self._rename_tried.add(int(channel.id))
        try:
            await channel.edit(name=wanted, reason=f"Project channel name for {slug}")
        except Exception:
            logger.warning("could not rename project channel %s to %s", name, wanted, exc_info=True)
            return None
        logger.info("Renamed project channel %s to %s", name, wanted)
        return wanted

    def _remember(self, channel_id: int) -> None:
        if self._on_new_channel is not None:
            self._on_new_channel(channel_id)


async def existing_channel_id(cog: Any, working_dir: str) -> int | None:
    """The id of *working_dir*'s project channel when it exists (via the chat cog's
    manager); None when project channels are off, it isn't made yet, or unreadable."""
    manager = getattr(cog, "project_channels", None)
    if not enabled() or not isinstance(manager, ProjectChannels):
        return None
    try:
        found = await manager.existing(working_dir)
    except Exception:
        logger.warning("project channel for %s unreadable", working_dir, exc_info=True)
        return None
    channel_id = getattr(found, "id", None)
    return channel_id if isinstance(channel_id, int) else None


async def unpark(cog: Any, working_dir: str) -> bool:
    """Before Ultraplan's words reach *working_dir*'s chat: its channel back from PARKED
    under PROJECTS (via the chat cog's manager). Never raises; False when nothing moved."""
    manager = getattr(cog, "project_channels", None)
    if parked_category_id() is None or not isinstance(manager, ProjectChannels):
        return False
    try:
        return await manager.unpark(working_dir)
    except Exception:
        logger.warning(
            "project channel for %s not moved back from PARKED", working_dir, exc_info=True
        )
        return False
