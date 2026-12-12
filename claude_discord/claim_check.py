"""Deck read-back footer: the Deck's real state next to the cards a reply names (q888 A).

A chat once told the owner "your four answers are saved" while they weren't. Reading free
prose for claims turned out to be open-ended (three failed checks), so this does not
read what a reply *says* about cards at all. It only collects the card numbers a reply
names in written form and puts one footer line under the reply with each card's actual
Deck state, e.g. ``-# Deck now: 555 ✅ A · 558 ✅ B · 560 ⏳ open``. No interpretation,
no correction, no repair turn: the truth sits next to whatever the chat said.

Card numbers read (digits only, at most :data:`MAX_CARDS`):
``q1234`` / ``Q555``, ``card 555`` / ``card #555``, ``cards 555, 558 and 560``, and a
plain 3-4 digit number with an answer right after it (``555 yes``, ``560 B``), and a
bold card label (``**561:**``, ``**824 A:**``, ``**884, extra chats:**``), the ways
card answers are written back. Spoken numbers ("five fifty
five"), money, times, decimals and other numbers are never read.

Read-only: nothing here writes to the Deck or runs a subprocess. An unreadable Deck
gives no footer (better none than a wrong one).
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from .deck_status import MAX_STATE_BYTES

MAX_CARDS = 8

_Q_ID = re.compile(r"(?<![\w$#])[qQ](\d{1,5})\b")
_CARDS = re.compile(
    r"\b[Cc]ards?\s+#?(\d{1,5}(?:\s*(?:,|and|&)\s*#?\d{1,5})*)\b",
)
#: "555 yes", "560 B", "**824 A:**": a written-back card answer.
_ANSWERED = re.compile(
    r"(?<![\w$#.,:/-])(\d{3,4})\s+(?:(?i:yes|no|my\s+pick)|[A-L])(?![\w'’-])",
)

#: "**561:**", "**884, extra chats:**", "**560**:": a bold card label.
_BOLD_LABEL = re.compile(
    r"\*\*\s*(\d{3,4})(?:\s+[A-L]|,[^*\n]{0,40})?\s*:\s*\*\*|\*\*\s*(\d{3,4})\s*\*\*\s*:"
)

Deck = dict[str, list[tuple[str, dict[str, object]]]]


def card_refs(text: str | None) -> list[str]:
    """The card ids *text* names in written form, in order, each once, at most 8."""
    found: list[tuple[int, str]] = []
    for m in _Q_ID.finditer(text or ""):
        found.append((m.start(), m.group(1)))
    for m in _CARDS.finditer(text or ""):
        found.extend((m.start(1) + d.start(), d.group()) for d in re.finditer(r"\d+", m.group(1)))
    for m in _ANSWERED.finditer(text or ""):
        found.append((m.start(), m.group(1)))
    for m in _BOLD_LABEL.finditer(text or ""):
        found.append((m.start(), m.group(1) or m.group(2)))
    out: list[str] = []
    for _, digits in sorted(found):
        card = f"q{int(digits)}"
        if card not in out:
            out.append(card)
    return out[:MAX_CARDS]


def _tab_name(state: dict[str, object], state_file: Path) -> str:
    project = state.get("project")
    if isinstance(project, str) and project.strip("/"):
        return Path(project.rstrip("/")).name
    return state_file.parent.parent.name


def load_deck(home: str | os.PathLike[str]) -> Deck | None:
    """Every card on every tab by id, with its tab, or None when the Deck can't be read."""
    sessions = Path(home) / "sessions"
    if not sessions.is_dir():
        return None
    cards: Deck = {}
    try:
        # Newest session first on each tab, and only its copy of a card counts (the same
        # rule as DeckWriter.card): an old session's copy is history, not the current card.
        seen: set[tuple[str, str]] = set()
        state_files = sessions.glob("*/*/state.json")
        for state_file in sorted(state_files, key=lambda f: f.parent.name, reverse=True):
            if state_file.stat().st_size > MAX_STATE_BYTES:
                return None
            state = json.loads(state_file.read_text(encoding="utf-8"))
            questions = state.get("questions") if isinstance(state, dict) else None
            if not isinstance(state, dict) or not isinstance(questions, list):
                return None  # not a Deck state we understand
            tab = _tab_name(state, state_file)
            for q in questions:
                if isinstance(q, dict) and isinstance(q.get("id"), str):
                    if (state_file.parent.parent.name, q["id"]) in seen:
                        continue
                    seen.add((state_file.parent.parent.name, q["id"]))
                    cards.setdefault(q["id"], []).append((tab, q))
    except (OSError, ValueError):
        return None
    return cards


def _state(card: dict[str, object]) -> str:
    status = str(card.get("status") or "")
    if status == "answered":
        answer = card.get("answer")
        if isinstance(answer, dict):
            option = answer.get("option")
            options = answer.get("options")
            if isinstance(option, str) and option:
                return f"✅ {option}"
            if isinstance(options, list) and options:
                return "✅ " + "+".join(sorted(str(o) for o in options))
            if answer.get("kind") == "text":
                return "✅ your words"
        return "✅"
    if status == "deferred":
        return "⏸ parked"
    if status in {"open", "reopened", ""}:
        return "⏳ open"
    return status


def readback_line(text: str | None, home: str | os.PathLike[str]) -> str | None:
    """The footer for a reply, or None when it names no card that is on the Deck."""
    refs = card_refs(text)
    if not refs:
        return None
    deck = load_deck(home)
    if deck is None:
        return None
    parts: list[str] = []
    for card in refs:
        hits = deck.get(card, [])
        tabs = {tab for tab, _ in hits}
        for tab, q in sorted(hits, key=lambda hit: hit[0]):
            where = f" ({tab})" if len(tabs) > 1 else ""
            part = f"{card[1:]} {_state(q)}{where}"
            if part not in parts:
                parts.append(part)
    if not parts:
        return None
    return "-# Deck now: " + " · ".join(parts)
