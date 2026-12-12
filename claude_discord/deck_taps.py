"""What the owner tapped on the Deck, read back from the Deck's own record (q1187 A).

The owner: "Tapping an answer on the Deck leaves no record, so 'I answered it' can't be
checked." The Deck already appends every Send to its tab session's
``events.jsonl`` with a time (``{type: send, at, actions: [{q, type: answer,
option | options | text}]}``); this module only reads those lines back for one
card across every tab. Card numbers never repeat across tabs, so the card
number alone finds it. Nothing here writes to the Deck.

``CCDB_DECK_TAP_ANSWERS`` (off by default) turns on ``GET /api/deck/answers`` and
the one hint line that tells chats to check it when he says he answered.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from .deck_status import MAX_STATE_BYTES, project_name

ENV = "CCDB_DECK_TAP_ANSWERS"

HINT = (
    "## Deck taps\n"
    "When the owner says he answered a card on the Deck, check before you say it isn't: "
    'curl -s "$CCDB_API_URL/api/deck/answers?card=q123" '
    '-H "Authorization: Bearer $CCDB_API_SECRET" lists when and what he tapped '
    "(an empty list means no tap reached the Deck)."
)


def enabled() -> bool:
    """Whether tap answers can be read back (``CCDB_DECK_TAP_ANSWERS``, off)."""
    return os.environ.get(ENV, "").strip().lower() in {"1", "true", "on", "yes"}


def _project(session: Path) -> str:
    """The tab's project name, from the session's ``state.json`` (else the tab folder)."""
    try:
        state_file = session / "state.json"
        if state_file.stat().st_size <= MAX_STATE_BYTES:
            folder = json.loads(state_file.read_text(encoding="utf-8")).get("project")
            if isinstance(folder, str) and folder:
                return project_name(folder)
    except (OSError, ValueError, AttributeError):
        pass
    return session.parent.name


def answers(home: Path, card: str) -> list[dict[str, str]]:
    """Every tap answer for *card* (``q900``) on any tab, oldest first.

    Each is ``{at, option, text, project}``: ``option`` is the tapped letter (several
    joined by ", "), ``text`` a typed answer; the other is empty.
    """
    out: list[dict[str, str]] = []
    for events in sorted((home / "sessions").glob("*/*/events.jsonl")):
        try:
            lines = events.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        project: str | None = None
        for line in lines:
            try:
                send = json.loads(line)
            except ValueError:
                continue  # a partial or corrupt line: the Deck skips it too
            if not isinstance(send, dict) or send.get("type") != "send":
                continue
            for action in send.get("actions") or []:
                if not (
                    isinstance(action, dict)
                    and action.get("q") == card
                    and action.get("type") == "answer"
                ):
                    continue
                if project is None:
                    project = _project(events.parent)
                letters = action.get("options")
                option = (
                    ", ".join(str(o) for o in letters)
                    if isinstance(letters, list)
                    else str(action.get("option") or "")
                )
                out.append(
                    {
                        "at": str(send.get("at") or ""),
                        "option": option,
                        "text": str(action.get("text") or ""),
                        "project": project,
                    }
                )
    out.sort(key=lambda tap: tap["at"])
    return out


__all__ = ["ENV", "HINT", "answers", "enabled"]
