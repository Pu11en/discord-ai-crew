"""Safety net: anything a project chat asks the owner ends up on its Deck tab.

The owner (6 Dec 2026): "everything I need to see must be on the Deck at all times".
Chats are told to put every ask on their Deck tab as a card (:data:`HINT`), but a
chat can forget. So when a project chat's turn ends with a reply that asks them
something (a question, an approval, a link to look at) and its Deck tab got no
new or changed card during that turn, the bot puts one info card there itself.

No model call: the ask is spotted by plain text rules (:func:`ask_lines`), and the
tab is compared by a fingerprint of the card fields a chat writes
(:func:`tab_fingerprint`) taken before and after the turn. Cards are written
through the Deck's own CLI (:class:`claude_discord.deck_cards.DeckWriter`).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping

from .deck_cards import DeckWriter
from .deck_status import project_name, project_root

#: One line added to every project chat's per-turn hints.
HINT = (
    "## Deck\n"
    "Anything the owner must see or answer goes on your Deck tab as a card this turn; "
    "your reply here is never the only copy."
)

#: The Deck topic of a tab session the net has to make (a tab with no open session).
TOPIC = "Asked in chat"
#: Bounds for the card, so a long reply never makes a wall of text.
MAX_TITLE_CHARS = 200
MAX_LINE_CHARS = 300
MAX_BODY_LINES = 6

_URL = re.compile(r"https?://\S+")
_ASK_WORDS = re.compile(r"\b(approve|approval|do you want|can you send)\b", re.IGNORECASE)
#: "which" alone is too common ("which means..."): it counts when it opens a sentence.
_WHICH = re.compile(r"^\W*which\b", re.IGNORECASE)
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=\S)")
#: Bold, code and strike marks, and a line's leading quote, heading or bullet marks;
#: single ``*``/``_`` stay so links keep their characters.
_MARKUP = re.compile(r"\*\*|__|`+|~~|^\s*(?:[>#]+|[-*•]|\d+[.)])\s+")
#: The bot's own "cards waiting" cue is not an ask of its own.
_CARDS_WAITING = re.compile(r"cards? waiting on the deck", re.IGNORECASE)


def _plain(text: str) -> str:
    return " ".join(_MARKUP.sub("", text.strip()).split())


def _sentences(text: str) -> list[str]:
    out: list[str] = []
    for line in text.splitlines():
        plain = _plain(line)
        if plain:
            out.extend(s for s in _SENTENCE.split(plain) if s)
    return out


def _is_ask(sentence: str) -> bool:
    if _CARDS_WAITING.search(sentence):
        return False
    return bool(
        sentence.rstrip().endswith("?")
        or _ASK_WORDS.search(sentence)
        or _WHICH.search(sentence)
        or _URL.search(sentence)
    )


def ask_lines(text: str | None) -> list[str]:
    """The sentences of *text* that ask the owner something or show them something; [] if none.

    An ask is a sentence ending in "?", one that says approve, "do you want" or
    "can you send", one that opens with "Which", or one with a link to look at.
    """
    return [s for s in _sentences(text or "") if _is_ask(s)]


def _cut(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = text[: limit - 1].rsplit(" ", 1)[0] or text[: limit - 1]
    return head + "…"


def build_card(text: str, *, folder: str, thread_url: str | None) -> dict[str, object] | None:
    """The info card for a reply that asks something, or ``None`` when it asks nothing."""
    asks = ask_lines(text)
    if not asks:
        return None
    lines = [_cut(s, MAX_LINE_CHARS) for s in asks[:MAX_BODY_LINES]]
    body = [f"The {project_name(folder)} chat asked you this in Discord:", *lines]
    if thread_url:
        body.append(f"Thread: {thread_url}")
    return {
        "title": _cut(asks[0], MAX_TITLE_CHARS),
        "body": "\n".join(body),
        "level": "careful",
        "levelReason": "Copied from the chat so it is not missed.",
        "options": [{"k": "A", "text": "Got it"}],
        "rec": {"option": "A", "why": "Answer it in that chat or here."},
        "status": "open",
    }


def _card_print(card: Mapping[str, object]) -> str:
    """What a chat writes on a card; the owner's answer (status, answer) is left out."""
    agent_notes = [
        t.get("text")
        for t in (card.get("thread") or [])  # type: ignore[union-attr]
        if isinstance(t, dict) and t.get("who") == "agent"
    ]
    mine = {
        k: card.get(k) for k in ("title", "body", "options", "rec", "updated", "level", "urgent")
    }
    mine["notes"] = agent_notes
    return hashlib.sha256(json.dumps(mine, sort_keys=True, default=str).encode()).hexdigest()


def tab_fingerprint(writer: DeckWriter, folder: str) -> dict[str, str]:
    """Card id -> fingerprint of what a chat wrote on it, for *folder*'s Deck tab."""
    prints: dict[str, str] = {}
    for _, state in writer._sessions(project_root(folder)):
        questions = state.get("questions")
        if not isinstance(questions, list):
            continue
        for q in questions:
            if isinstance(q, dict) and isinstance(q.get("id"), str):
                prints.setdefault(q["id"], _card_print(q))
    return prints


def _open_titles(writer: DeckWriter, folder: str) -> set[str]:
    titles: set[str] = set()
    for _, state in writer._sessions(project_root(folder)):
        for q in state.get("questions") or []:  # type: ignore[union-attr]
            if isinstance(q, dict) and q.get("status") in ("open", "reopened"):
                titles.add(_plain(str(q.get("title") or "")))
    return titles


def ensure_on_deck(
    writer: DeckWriter,
    folder: str,
    *,
    before: Mapping[str, str],
    text: str | None,
    thread_url: str | None,
) -> str | None:
    """Put the reply's ask on *folder*'s tab unless the turn already carded it.

    Returns the new card's id, or ``None`` when nothing was needed: the reply asks
    nothing, a card on the tab was added or changed during the turn, or an open card
    with the same title is already there.
    """
    card = build_card(text or "", folder=folder, thread_url=thread_url)
    if card is None:
        return None
    if tab_fingerprint(writer, folder) != dict(before):
        return None
    if _plain(str(card["title"])) in _open_titles(writer, folder):
        return None
    ids = writer.add_cards(folder, [card], topic=TOPIC)
    return ids[0] if ids else None


__all__ = ["HINT", "ask_lines", "build_card", "ensure_on_deck", "tab_fingerprint"]
