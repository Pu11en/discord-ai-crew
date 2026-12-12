"""Each project folder keeps the same spoken tag, whichever chat is open there.

The user wanted each folder to keep a name they can remember. Tags belong to
sessions and go back to the pool when a chat closes (``voice_labels``), so a
reopened project used to come back under a new
name. A folder word fixes that: the main (non-helper) chat in a folder always
gets its folder's word, and no other chat ever gets it, open or not.

Where the words come from:

- The instance's seed, ``CCDB_FOLDER_LABELS="blue-harbor=vega,..."``
  (folder name, not path; compared lowercase). Setting it switches this on;
  without it tags work exactly as before.
- A folder not in the seed gets the next free word the first time a main chat
  opens there, stored as ``folder_label:<folder name>`` in the settings store,
  and keeps it. Only while at least ``MIN_FREE_WORDS`` stay unreserved, so
  helpers and side chats always have words left.

The Discord Bot's own folder (``CCDB_ULTRAPLAN_BOT_FOLDER``, else
``discord-ai-crew``) never takes a pool word: its chat is Ultraplan, whose word
is ``ULTRAPLAN_LABEL`` (The owner, 5 Dec 2026). A word seeded or stored for it is
ignored and the stored one cleared, so it goes back to the pool.

Some folders are parts of the Discord Bot, not projects (``CCDB_BOT_PART_FOLDERS``,
``"grill-with-ui=Deck"``: folder name = the part's name). The owner asked "what is Grill
with ui (Menkar)?" (5 Dec 2026): such a folder takes no word of its own (a seeded or
stored one is dropped), shows the bot's word, and lives in the bot's folder
(:func:`home_dir`), so its chats, cards and builds show as the Discord Bot's.

The rules for who holds a folder word live in ``VoiceTagger``; this module only
reads and writes the map.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

from .voice_labels import SPOKEN_LABELS, owned_labels

logger = logging.getLogger(__name__)

__all__ = [
    "BOT_FOLDER_ENV",
    "BOT_PARTS_ENV",
    "DEFAULT_BOT_FOLDER",
    "FOLDER_LABEL_PREFIX",
    "MIN_FREE_WORDS",
    "SEED_ENV",
    "DECK_CREWS_FILE",
    "bot_folder",
    "bot_part",
    "bot_parts",
    "crew_words",
    "enabled",
    "folder_name",
    "folder_words",
    "home_dir",
    "remember",
    "seeded",
    "write_deck_crews",
]

SEED_ENV = "CCDB_FOLDER_LABELS"
BOT_FOLDER_ENV = "CCDB_ULTRAPLAN_BOT_FOLDER"
BOT_PARTS_ENV = "CCDB_BOT_PART_FOLDERS"
DEFAULT_BOT_FOLDER = "discord-ai-crew"
FOLDER_LABEL_PREFIX = "folder_label:"
#: The Deck reads this file in its home to show each tab's crew word ("blue-harbor (Vega)").
DECK_CREWS_FILE = "crews.json"
#: Words never reserved by new folders, so helpers and side chats still get one.
MIN_FREE_WORDS = 10

_POOL = frozenset(SPOKEN_LABELS)


def enabled() -> bool:
    """Are folder words switched on for this instance? (A seed or an owned word.)"""
    return bool(os.environ.get(SEED_ENV, "").strip()) or bool(owned_labels())


def folder_name(working_dir: Any) -> str | None:
    """The key a folder's word is kept under: its lowercase folder name."""
    if not isinstance(working_dir, str) or not working_dir.strip():
        return None
    name = os.path.basename(os.path.normpath(os.path.expanduser(working_dir.strip())))
    return name.lower() or None


def bot_folder() -> str:
    """The Discord Bot's own folder name, whose word is always Ultraplan's."""
    return folder_name(os.environ.get(BOT_FOLDER_ENV, "")) or DEFAULT_BOT_FOLDER


def bot_parts() -> dict[str, str]:
    """Folder name (lowercase) -> part name, for folders that belong to the Discord Bot."""
    parts: dict[str, str] = {}
    for pair in os.environ.get(BOT_PARTS_ENV, "").split(","):
        folder, sep, label = pair.partition("=")
        folder = folder_name(folder) or ""
        if folder and folder != bot_folder():
            parts.setdefault(folder, (label.strip() if sep else "") or folder)
    return parts


def bot_part(working_dir: Any) -> str:
    """The part's name when ``working_dir`` is part of the Discord Bot, else ""."""
    name = folder_name(working_dir)
    return bot_parts().get(name, "") if name else ""


def home_dir(working_dir: str) -> str:
    """The folder whose chats, cards and builds ``working_dir``'s count as: the bot's
    folder (beside it) for a part of the Discord Bot, else ``working_dir`` itself."""
    if not bot_part(working_dir):
        return working_dir
    parent = os.path.dirname(os.path.normpath(os.path.expanduser(working_dir.strip())))
    return os.path.join(parent, bot_folder())


def _not_a_project(folder: str) -> bool:
    return folder == bot_folder() or folder in bot_parts()


def seeded() -> dict[str, str]:
    """The instance's seed map; unknown words and repeated words are skipped.

    Owned words come first (``voice_labels.owned_labels``: Bellatrix is the
    bellatrix folder's), so no seed line can give one to another folder.
    """
    words: dict[str, str] = owned_labels()
    for pair in os.environ.get(SEED_ENV, "").split(","):
        folder, sep, word = pair.partition("=")
        folder, word = folder.strip().lower(), word.strip().lower()
        if not sep or not folder or _not_a_project(folder):
            continue
        if word not in _POOL or word in words.values():
            continue
        words.setdefault(folder, word)
    return words


async def folder_words(store: Any) -> dict[str, str]:
    """Folder name -> word: the seed, plus words new folders were given."""
    words = seeded()
    if store is None:
        return words
    try:
        stored = await store.get_all()
    except Exception:
        logger.warning("Could not read folder words", exc_info=True)
        return words
    for key, value in sorted(stored.items()):
        if not key.startswith(FOLDER_LABEL_PREFIX):
            continue
        folder = key[len(FOLDER_LABEL_PREFIX) :]
        if _not_a_project(folder):
            try:  # the bot's folders are Ultraplan's: an old pool word goes back
                await store.delete(key)
            except Exception:
                logger.warning("Could not clear the bot folder's old word", exc_info=True)
            continue
        if folder and folder not in words and value in _POOL and value not in words.values():
            words[folder] = value
    return words


async def crew_words(store: Any) -> dict[str, str]:
    """Every crew word to show next to a folder name: the folder words, plus the
    Discord Bot's own folder under Ultraplan's word (The owner, 5 Dec: "whenever you show
    the project folder name, the tag needs to be right next to it")."""
    from .voice_labels import ULTRAPLAN_LABEL

    words = await folder_words(store)
    if enabled():  # an instance that names its folders also names the bot's
        for folder in (bot_folder(), *bot_parts()):
            words[folder] = ULTRAPLAN_LABEL
    return words


async def remember(store: Any, folder: str, word: str) -> bool:
    """Store ``folder``'s new word; False when the store refused it."""
    try:
        await store.set(f"{FOLDER_LABEL_PREFIX}{folder}", word)
    except Exception:
        logger.warning("Could not store folder word for %s", folder, exc_info=True)
        return False
    return True


def write_deck_crews(home: str | os.PathLike[str], words: dict[str, str]) -> bool:
    """Save folder name -> crew word (capitalized) as ``crews.json`` in the Deck's home,
    so its tabs show the word next to each folder name. Written only when it changed,
    atomically; False when nothing was written."""
    target = Path(home) / DECK_CREWS_FILE
    data = {k: v.strip().capitalize() for k, v in sorted(words.items()) if k and v.strip()}
    text = json.dumps(data, indent=1, sort_keys=True) + "\n"
    try:
        if not target.parent.is_dir():
            return False
        if target.is_file() and target.read_text(encoding="utf-8") == text:
            return False
        part = target.with_name(f".{DECK_CREWS_FILE}.{os.getpid()}.tmp")
        part.write_text(text, encoding="utf-8")
        os.replace(part, target)
    except OSError:
        logger.warning("Could not write the Deck's crew words", exc_info=True)
        return False
    return True
