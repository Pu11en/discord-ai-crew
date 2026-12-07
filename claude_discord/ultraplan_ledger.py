"""What each of the owner's Ultraplan messages did: their words, where they went, done or not.

Sorter fix G (7 Dec 2026 audit): 8 of the 29 misses were the Ultraplan chat's own
(Atlas's): turns cut off, things decided and never built, a point nobody checked.
Atlas only ever saw the bot talk handed to it, never what happened to the rest of a
message. Now every Atlas turn starts with a short list from the sorter record:

    - 09:12 "Blue Harbor wants the new logo by Friday…" → Blue Harbor (Vega) ✅ sent
    - 09:12 "Look at that video channel again…" → which-project card 🟡 the owner answers
    - 10:30 "For the Acme folder, what did you name that?" → The Acme ❌ didn't get through

Messages since the last list are shown, plus any older one (last 24 hours) with a
piece still on its way or failed, until it is done. No model call, no Discord post,
no extra turn: the list rides on the turn Atlas takes anyway.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Mapping
from pathlib import Path

from . import ultraplan_sorters as us

logger = logging.getLogger(__name__)

MARK_FILE = "ledger.json"
WINDOW_SECONDS = 24 * 3600
MAX_MESSAGES = 8
MAX_WORDS = 10

_STATE = {
    us.POSTED: "✅ sent",
    us.TODO: "⏳ on its way",
    us.SENDING: "⏳ on its way",
    us.FAILED: "❌ didn't get through",
    us.UNDONE: "↩ pulled back before it went",
}


def _short(text: str) -> str:
    words = " ".join(text.replace("\n…\n", " … ").split()).split(" ")
    shown = " ".join(words[:MAX_WORDS])
    return f"“{shown}…”" if len(words) > MAX_WORDS else f"“{shown}”"


def _old_card(piece: us.Piece) -> bool:
    """A said-again piece from before 7 Dec, when they were Deck cards for the owner."""
    return piece.kind == us.REPEAT and (piece.place or {}).get("kind") == "deck"


def _where(piece: us.Piece, crews: Mapping[str, str]) -> str:
    if piece.kind == us.HERE:
        return "you (bot talk)" if not piece.extra.get("whole") else "you, to pass on by hand"
    if piece.kind == us.CARD:
        if piece.extra.get("make"):
            return f"new folder {piece.project}"
        return "which-project card" if piece.extra.get("card") != "new" else "new-project card"
    if piece.kind == us.REPEAT:
        return "said-again card" if _old_card(piece) else "said again"
    word = (crews or {}).get(os.path.basename(os.path.normpath(piece.folder)).lower(), "")
    name = f"{piece.project} ({word})" if word and word not in piece.project else piece.project
    return f"undo sent to {name}" if piece.kind == us.UNDO else name


def _done(piece: us.Piece) -> str:
    if piece.kind == us.REPEAT and piece.state == us.POSTED and not _old_card(piece):
        # Since 7 Dec it is posted in this chat for Atlas; no card waits on the owner.
        return "✅ sent to Atlas (you) to check it got done"
    if piece.kind in (us.CARD, us.REPEAT) and piece.state == us.POSTED:
        return "🟡 the owner answers" if not piece.extra.get("make") else "✅ made"
    if piece.kind == us.HERE and piece.state == us.POSTED:
        return "✅ handed to you"
    return _STATE.get(piece.state, piece.state)


def piece_line(stamp: str, piece: us.Piece, crews: Mapping[str, str]) -> str:
    return f"- {stamp} {_short(piece.text)} → {_where(piece, crews)} {_done(piece)}"


def open_piece(piece: us.Piece) -> bool:
    return piece.state in (us.TODO, us.SENDING, us.FAILED)


def build(
    store: us.SorterStore,
    *,
    shown_upto: int,
    now: float,
    crews: Mapping[str, str] | None = None,
) -> tuple[str | None, int]:
    """(the list, the newest message id in it); ``None`` when there is nothing to show."""
    lines: list[str] = []
    newest = shown_upto
    rows = store.since(now - WINDOW_SECONDS)
    picked = [
        (intake, state, note, pieces)
        for intake, state, note in rows
        if (pieces := store.pieces_of(intake.id)) is not None
        and (intake.id > shown_upto or any(open_piece(p) for p in pieces))
    ][-MAX_MESSAGES:]
    for intake, state, note, pieces in picked:
        stamp = time.strftime("%H:%M", time.localtime(intake.said_at))
        newest = max(newest, intake.id)
        if note:
            lines.append(f"- {stamp} {note}")
        if state == "new":
            lines.append(f"- {stamp} {_short(intake.text)} → ⏳ still being sorted")
            continue
        lines.extend(piece_line(stamp, p, crews or {}) for p in pieces)
    if not lines:
        return None, newest
    head = (
        "## What the owner's latest messages did (sorter record: their words → where → done?)\n"
        "Check nothing he said is missing. Anything ❌, or ⏳ for long, is yours to fix "
        "or pass on now; never tell them it happened unless it shows ✅ here or you did it."
    )
    return head + "\n" + "\n".join(lines), newest


def hint(state_dir: Path | None = None, *, now: float | None = None) -> str | None:
    """The list for the Ultraplan chat's next turn (marks what it showed)."""
    from . import ultraplan_workers

    folder = state_dir or ultraplan_workers.state_dir()
    db = folder / "sorters.db"
    if not db.exists():
        return None
    mark = folder / MARK_FILE
    try:
        shown = int(json.loads(mark.read_text(encoding="utf-8")).get("shown_upto") or 0)
    except (OSError, ValueError, AttributeError):
        shown = 0
    text, newest = build(us.SorterStore(db), shown_upto=shown, now=now or time.time())
    if newest != shown:
        try:
            tmp = mark.with_suffix(".tmp")
            tmp.write_text(json.dumps({"shown_upto": newest}), encoding="utf-8")
            os.replace(tmp, mark)
        except OSError:
            logger.warning("Ultraplan ledger: %s not saved", mark)
    return text
