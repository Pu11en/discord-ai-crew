"""One main session per folder; the other sessions there are listed under it.

The owner (3 Dec 2026): every chat opened in one folder works together. The main one
is the oldest open session in that folder that has done a turn — not a scheduled
run, not a helper. A newer session opened there is told who the main is, and is
listed under the main (the same children list helpers use, so "close them all"
includes it). When the main closes, the next oldest takes over by itself.

How it is computed, without any model call:

- A session takes a *seat* in its folder on its first chat turn (the per-turn
  hint path, which scheduled runs never reach). Helpers never take one. The seat
  remembers when the session started; a "part 2" thread inherits its
  predecessor's seat, so a handoff keeps its place as main.
- The main is the open session with the oldest seat in that folder that has a
  stored session (it has finished a turn). Closing a session removes it from the
  candidates, so the next oldest is main on the next turn anyone takes.
- On each turn, the main adopts the folder's other sessions into its children
  list, and a non-main session adds itself under the main.
- Workflow workers and reviewers (``voice_addressable`` false) take no seat.
  The seat also carries the session's title, so the main's list can name it;
  the helpers' own family record (``thread_meta``) is never written here.

Off unless the instance sets ``CCDB_FOLDER_MAIN=1``.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
from typing import Any, Protocol

from .session_family import (
    FOLDER_SEAT_KEY,
    add_child,
    child_ids,
    is_helper,
    load_meta,
)
from .ultraplan import is_ultraplan

logger = logging.getLogger(__name__)

SEAT_KEY = FOLDER_SEAT_KEY
#: Set by ``VoiceTagger.exclude_thread`` for workflow workers and reviewers.
_WORKER_KEY = "voice_addressable:{thread_id}"

#: Bounds for what the hints show.
MAX_TITLE_CHARS = 100
MAX_SIBLINGS_IN_HINT = 8

_TRUE = frozenset({"1", "true", "yes", "on"})


class _Store(Protocol):
    async def get(self, key: str, *, default: str | None = None) -> str | None: ...

    async def set(self, key: str, value: str) -> None: ...

    async def delete(self, key: str) -> bool: ...


def enabled() -> bool:
    """Is the one-main-per-folder rule switched on for this instance?"""
    return os.environ.get("CCDB_FOLDER_MAIN", "").strip().lower() in _TRUE


def normalize(folder: str | None) -> str | None:
    """A folder as compared here: absolute, no trailing slash; ``None`` if unusable."""
    if not isinstance(folder, str) or not folder.strip():
        return None
    return os.path.normpath(os.path.expanduser(folder.strip()))


async def load_seat(store: _Store | None, thread_id: int) -> dict[str, str] | None:
    if store is None:
        return None
    raw = await store.get(SEAT_KEY.format(thread_id=int(thread_id)))
    if not raw:
        return None
    try:
        seat = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(seat, dict) or not isinstance(seat.get("folder"), str):
        return None
    if not isinstance(seat.get("since"), str):
        return None
    return seat


async def take_seat(
    store: _Store,
    thread_id: int,
    folder: str,
    *,
    since: str | None = None,
    title: str | None = None,
) -> dict[str, str]:
    """Give ``thread_id`` a seat in ``folder`` (kept if it already has one there)."""
    norm = normalize(folder) or folder
    clean = " ".join((title or "").split())[:MAX_TITLE_CHARS] or None
    seat = await load_seat(store, thread_id)
    if seat is not None and seat["folder"] == norm:
        if clean is None or seat.get("title") == clean:
            return seat
        seat = {**seat, "title": clean}  # renamed: keep the place, update the name
    else:
        seat = {
            "folder": norm,
            "since": since or dt.datetime.now().isoformat(sep=" ", timespec="seconds"),
        }
        if clean:
            seat["title"] = clean
    await store.set(SEAT_KEY.format(thread_id=int(thread_id)), json.dumps(seat, sort_keys=True))
    return seat


async def _is_worker(store: _Store, thread_id: int) -> bool:
    return await store.get(_WORKER_KEY.format(thread_id=int(thread_id))) == "false"


async def inherit_seat(store: _Store | None, old_id: int, new_id: int, folder: str) -> None:
    """A continuation ("part 2") keeps its predecessor's place in the folder.

    The new seat counts from part 2's very first turn (before it has a stored
    session), and the old seat is marked as moved, so the old thread — still open
    for a moment, or longer if it is finishing a reply — never stays main.
    """
    if store is None:
        return
    seat = await load_seat(store, old_id)
    if seat is None or seat["folder"] != (normalize(folder) or folder) or seat.get("moved_to"):
        return
    new_seat = {"folder": seat["folder"], "since": seat["since"], "inherited": "1"}
    await store.set(SEAT_KEY.format(thread_id=int(new_id)), json.dumps(new_seat, sort_keys=True))
    moved = {**seat, "moved_to": str(int(new_id))}
    await store.set(SEAT_KEY.format(thread_id=int(old_id)), json.dumps(moved, sort_keys=True))


async def seated_sessions(store: _Store, repo: Any, folder: str) -> list[tuple[str, int]]:
    """``(since, thread_id)`` of every open, seated, non-helper session in ``folder``.

    Oldest first. Only sessions that have finished a turn (a stored session id),
    or a part 2 that inherited its seat; never a seat that moved to a part 2.
    """
    norm = normalize(folder)
    if norm is None or repo is None:
        return []
    seated: list[tuple[str, int]] = []
    for row in await repo.open_rows():
        if normalize(row.working_dir) != norm:
            continue
        seat = await load_seat(store, row.thread_id)
        if seat is None or seat["folder"] != norm or seat.get("moved_to"):
            continue
        if not row.session_id and not seat.get("inherited"):
            continue
        if is_helper(await load_meta(store, row.thread_id)):
            continue
        if await _is_worker(store, row.thread_id) or is_ultraplan(row.thread_id):
            continue
        seated.append((seat["since"], int(row.thread_id)))
    seated.sort()
    return seated


async def folder_main(store: _Store, repo: Any, folder: str) -> int | None:
    """The folder's main session: the oldest open seated one, or ``None``."""
    seated = await seated_sessions(store, repo, folder)
    return seated[0][1] if seated else None


_MEMBER = """\
## Main session in this folder
<#{main_id}>{main_title} is the main session for this folder ({folder}). This \
session is listed under it: it can see this session and may close it with \
"close them all". Keep to the task the person gives you here; when something \
belongs to the main session's work, say so and point them to <#{main_id}>."""

_MAIN = """\
## Other sessions in this folder
This is the main session for {folder}. These other sessions were opened in the \
same folder; they are their own chats (not helpers) and are listed with your \
helpers, so "close them all" includes them:
{rows}"""


async def folder_hints(
    *,
    store: _Store,
    repo: Any,
    thread_id: int,
    folder: str,
    title: str | None,
    created_at: str | None,
    main_title: Any = None,
) -> list[str]:
    """Take this session's seat, keep the family list current, and return its hint.

    ``main_title`` is an optional ``async (thread_id) -> str | None`` that names
    the main session in a member's hint (e.g. its goal card's purpose).
    """
    norm = normalize(folder)
    if norm is None or is_helper(await load_meta(store, thread_id)):
        return []
    if await _is_worker(store, thread_id) or is_ultraplan(thread_id):
        return []  # Ultraplan serves every folder and is no folder's main
    await take_seat(store, thread_id, norm, since=created_at, title=title)
    main_id = await folder_main(store, repo, norm)
    if main_id is None or main_id == int(thread_id):
        return await _adopt(store, repo, int(thread_id), norm)
    await add_child(store, main_id, int(thread_id))
    named = await main_title(main_id) if main_title is not None else None
    return [
        _MEMBER.format(
            main_id=main_id,
            main_title=f" ({' '.join(str(named).split())[:MAX_TITLE_CHARS]})" if named else "",
            folder=norm,
        )
    ]


async def _adopt(store: _Store, repo: Any, main_id: int, folder: str) -> list[str]:
    """The main lists every other seated session in its folder as its child."""
    others = [tid for _since, tid in await seated_sessions(store, repo, folder) if tid != main_id]
    if not others:
        return []
    known = set(await child_ids(store, main_id))
    rows = []
    for other in others:
        if other not in known:
            await add_child(store, main_id, other)
        meta = await load_meta(store, other) or {}
        seat = await load_seat(store, other) or {}
        name = meta.get("title") or seat.get("title") or f"thread {other}"
        rows.append(f"- <#{other}> {name}")
    if len(rows) > MAX_SIBLINGS_IN_HINT:
        rows = [*rows[:MAX_SIBLINGS_IN_HINT], f"- …and {len(rows) - MAX_SIBLINGS_IN_HINT} more"]
    return [_MAIN.format(folder=folder, rows="\n".join(rows))]
