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

Strict mode (``CCDB_DECK_NET_STRICT``, off in the library; the owner, q1187 A, 7 Dec: "junk
cards copied from chat replies (a bare link, a question already answered)" and "cards
landing on the wrong project's tab"). Their need: the Deck only shows real questions for
them, on the right project's tab. With it on:

- a link never makes an ask by itself, and a quoted line (a form field, an email
  subject), a heading, or a question answered right after ("Why? Because ...") is not
  an ask (:func:`ask_lines`);
- an ask whose title is already a card on the tab, open or answered, is left out;
- a chat watches its own tab and the tabs of projects inside its folder, so a chat
  working from the folder that holds every project (whose tab keeps Ultraplan's
  "which project?" cards) no longer copies there what it put on the project's tab;
- Ultrabuild part, check and merge chats get no card (:func:`is_build_session`).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .deck_cards import DeckWriter
from .deck_status import deck_key, project_name, project_root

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

#: Strict mode's switch (off unless the instance turns it on).
STRICT_ENV = "CCDB_DECK_NET_STRICT"
#: A Markdown link or a bare address: never an ask by itself in strict mode.
_LINK = re.compile(r"\[[^\]]*\]\([^)]*\)|https?://\S+")
#: Someone else's words: a line opening with a quote mark or an email header.
_QUOTED = re.compile(r"^\W*?[\"“”‘’«]|^(?:subject|re|fwd?)\s*:", re.IGNORECASE)
#: The question's own answer, right after it on the same line.
_ANSWER = re.compile(r"^(?:because\b|answer\s*:)", re.IGNORECASE)
_HEADING = re.compile(r"^\s*#+\s")


def strict_enabled() -> bool:
    """Is strict mode on (``CCDB_DECK_NET_STRICT``)?"""
    return os.environ.get(STRICT_ENV, "").strip().lower() in {"1", "true", "on", "yes"}


def _plain(text: str) -> str:
    return " ".join(_MARKUP.sub("", text.strip()).split())


def _lines(text: str) -> list[tuple[str, list[str]]]:
    """Each non-empty line as (raw line, its plain sentences)."""
    out: list[tuple[str, list[str]]] = []
    for line in text.splitlines():
        plain = _plain(line)
        if plain:
            out.append((line, [s for s in _SENTENCE.split(plain) if s]))
    return out


def _sentences(text: str) -> list[str]:
    return [s for _, sentences in _lines(text) for s in sentences]


def _is_ask(sentence: str, *, strict: bool = False) -> bool:
    if _CARDS_WAITING.search(sentence):
        return False
    if strict:
        if _QUOTED.search(sentence):
            return False
        words = _LINK.sub(" ", sentence)
        return bool(
            words.rstrip(" )").endswith("?") or _ASK_WORDS.search(words) or _WHICH.search(words)
        )
    return bool(
        sentence.rstrip().endswith("?")
        or _ASK_WORDS.search(sentence)
        or _WHICH.search(sentence)
        or _URL.search(sentence)
    )


def _strict_asks(text: str) -> list[str]:
    asks: list[str] = []
    for raw, sentences in _lines(text):
        if _HEADING.match(raw):
            continue
        for index, sentence in enumerate(sentences):
            following = sentences[index + 1] if index + 1 < len(sentences) else ""
            if _is_ask(sentence, strict=True) and not _ANSWER.match(following):
                asks.append(sentence)
    return asks


def ask_lines(text: str | None, *, strict: bool | None = None) -> list[str]:
    """The sentences of *text* that ask the owner something or show them something; [] if none.

    An ask is a sentence ending in "?", one that says approve, "do you want" or
    "can you send", one that opens with "Which", or one with a link to look at.
    In strict mode (default: :func:`strict_enabled`) a link alone is not an ask, nor
    a quoted line, a heading, or a question answered right after it.
    """
    if strict is None:
        strict = strict_enabled()
    if strict:
        return _strict_asks(text or "")
    return [s for s in _sentences(text or "") if _is_ask(s)]


def _cut(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = text[: limit - 1].rsplit(" ", 1)[0] or text[: limit - 1]
    return head + "…"


def _same(title: str) -> str:
    """A title as compared with the tab's cards: plain words, any case."""
    return _plain(title).casefold()


def build_card(
    text: str,
    *,
    folder: str,
    thread_url: str | None,
    skip: frozenset[str] = frozenset(),
) -> dict[str, object] | None:
    """The info card for a reply that asks something, or ``None`` when it asks nothing.

    Asks whose title is in *skip* (see :func:`_same`) are left out.
    """
    asks = [a for a in ask_lines(text) if _same(_cut(a, MAX_TITLE_CHARS)) not in skip]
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


def _inside(project: object, root: Path) -> bool:
    """Is a tab session's project folder (the Deck keeps it) a folder inside *root*?"""
    if not isinstance(project, str) or not project:
        return False
    path = Path(os.path.realpath(project))
    return path != root and path.is_relative_to(root)


def _watched(writer: DeckWriter, folder: str) -> list[tuple[Path, dict[str, object]]]:
    """*folder*'s tab, and in strict mode the tabs of projects inside *folder*."""
    root = project_root(folder)
    sessions = writer._sessions(root)
    tabs = writer.home / "sessions"
    if not strict_enabled() or not tabs.is_dir():
        return sessions
    # A tab's key starts with its folder's key; the Deck's own project path then
    # tells a folder inside (a-b/c) from a look-alike name (a-b-c).
    prefix = deck_key(root) + "-"
    for tab in sorted(tabs.iterdir()):
        if tab.name.startswith(prefix) and tab.is_dir():
            inner = writer._sessions(Path(tab.name))  # a tab's name is its own key
            if any(_inside(state.get("project"), root) for _, state in inner):
                sessions.extend(inner)
    return sessions


def tab_fingerprint(writer: DeckWriter, folder: str) -> dict[str, str]:
    """Card id -> fingerprint of what a chat wrote on it, for *folder*'s Deck tab.

    In strict mode also the tabs of projects inside *folder* (card ids never repeat
    across tabs).
    """
    prints: dict[str, str] = {}
    for _, state in _watched(writer, folder):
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


def _all_titles(writer: DeckWriter, folder: str) -> frozenset[str]:
    """Every card title on *folder*'s tab, open, answered or put aside (see :func:`_same`)."""
    return frozenset(
        _same(str(q.get("title") or ""))
        for _, state in writer._sessions(project_root(folder))
        for q in state.get("questions") or []  # type: ignore[union-attr]
        if isinstance(q, dict)
    )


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
    with the same title is already there (strict mode: any card, answered too).
    """
    skip = _all_titles(writer, folder) if strict_enabled() else frozenset()
    card = build_card(text or "", folder=folder, thread_url=thread_url, skip=skip)
    if card is None:
        return None
    if tab_fingerprint(writer, folder) != dict(before):
        return None
    if _plain(str(card["title"])) in _open_titles(writer, folder):
        return None
    ids = writer.add_cards(folder, [card], topic=TOPIC)
    return ids[0] if ids else None


#: Ultrabuild's own record keys (``ultrabuild._INDEX_KEY`` / ``_BUILD_KEY``).
_BUILD_INDEX = "ultrabuild:index"
_BUILD_KEY = "ultrabuild:build:{build_id}"


_SESSION_FIELDS = ("thread_id", "check_thread_id", "merge_thread_id")


async def is_build_session(store: Any, thread_id: int) -> bool:
    """Is *thread_id* an Ultrabuild part, check, merge or whole-try session?

    Read from Ultrabuild's saved builds; an unreadable record is skipped.
    """
    raw = await store.get(_BUILD_INDEX)
    try:
        build_ids = json.loads(raw) if raw else []
    except ValueError:
        return False
    for build_id in build_ids if isinstance(build_ids, list) else []:
        try:
            build = json.loads(await store.get(_BUILD_KEY.format(build_id=build_id)) or "{}")
        except ValueError:
            continue
        if not isinstance(build, dict):
            continue
        if build.get("final_thread_id") == thread_id:
            return True
        for part in build.get("parts") or []:
            if isinstance(part, dict) and thread_id in (part.get(f) for f in _SESSION_FIELDS):
                return True
    return False


__all__ = [
    "HINT",
    "STRICT_ENV",
    "ask_lines",
    "build_card",
    "ensure_on_deck",
    "is_build_session",
    "strict_enabled",
    "tab_fingerprint",
]
