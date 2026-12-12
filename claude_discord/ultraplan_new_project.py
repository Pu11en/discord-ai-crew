"""A yes to a "Start a new project for X?" card makes the project and opens its chat.

The owner (7 Dec 2026): "i awnered 601 and 602 ??? why is discord bot haveing
issues". Ultraplan put up a new-project card for "streaming"; when he then said "So
yeah, streaming. Yeah, streaming. Yeah. I would say, hey, just go." the sorter put up
a second card for it, and nothing made the folder on any yes.

- **Yes** (a spoken "601 A" / "601 yes" through the fixed rules, the Ultraplan chat's
  ``POST /api/ultraplan/new-project``, an answer clicked on the Deck, or saying the
  project's name again with a yes or go): ``<root>/<name>`` is made (``git init`` and a
  short AGENTS.md, each only when missing), the project's main chat gets their exact
  words from the card, the card is marked answered with the folder, and Ultraplan
  gets one line. ``root`` is ``CCDB_ULTRAPLAN_NEW_PROJECT_ROOT``, else the folder of
  the tab the card sits on (Ultraplan's, i.e. projects).
- **Said again** without a yes: their new words are added to the waiting card (marked
  new info), never a second card. A project already started gets their words in its chat.

The card's ``started`` field is the record: a started card is never started again, and
``refs`` holds the pieces already merged into it, so a retried post does nothing.

**Right away, no card** (q318 A, 9 Dec 2026: "make the new project and start planning it,
tell you in one line"): with ``CCDB_ULTRAPLAN_NEW_PROJECT_ROOT`` set, a sorter piece for
a project that does not exist yet is made at once (:func:`make_now`, the same folder
start as a yes) and their words go to its new chat as that message's piece; the line
under their message is :data:`STARTED_LINE`. Unset: a yes card, as before.
No model call; the Deck is written only through its own CLI (``deck_cards``).
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import logging
import os
import re
import subprocess
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from typing import Any

from .ultraplan import new_project_name
from .ultraplan_sorters import new_project_root, slug

logger = logging.getLogger(__name__)

#: ``open_chat(name, folder, words, key)`` posts their words in the project's main chat
#: (opening one when there is none) once per ``key`` (a piece id, ``"<int>-<int>"``);
#: returns the chat id.
OpenChat = Callable[[str, str, str, str], Awaitable[int | None]]
Say = Callable[[str], Awaitable[None]]

#: A piece id's ``n`` for the words sent when a card is started (a card number is the
#: intake part, far below any Discord id).
START_N = 900
#: How much of what he said again is shown in the card's thread.
MAX_SHOWN = 300
_WAITING = frozenset({"open", "reopened", "deferred"})

#: Words that make a repeat mention a yes ("just go", "yeah, streaming") ...
_YES = re.compile(
    r"\b(?:yes|yeah|yep|yup|sure|ok(?:ay)?|go|do it|make it|start it|build it)\b",
    re.IGNORECASE,
)
#: ... unless he holds it back.
_HOLD = re.compile(
    r"\b(?:not now|not yet|hold off|later|never ?mind|"
    r"(?:don'?t|do not) (?:make|start|create|build|do) (?:it|that|this|one|a|the))\b",
    re.IGNORECASE,
)


def is_yes(text: str) -> bool:
    """Saying a waiting project's name again with a yes or go word is a yes."""
    words = (text or "").replace("’", "'")
    return bool(_YES.search(words)) and not _HOLD.search(words)


_PIECE_ID = re.compile(r"\d+-\d+")
_SAID = re.compile(r'You said: "(.*)"', re.DOTALL)


def said_words(card: Mapping[str, Any]) -> str:
    """Their words on the card: the first message, then whatever he said again."""
    found = _SAID.search(str(card.get("body") or ""))
    first = found.group(1).strip() if found else ""
    again = [w for w in card.get("said_again") or [] if isinstance(w, str) and w.strip()]
    return "\n…\n".join(w.strip() for w in [first, *again] if w.strip())


AGENTS_MD = """\
# {name}

Started {date} {how}. Their words:

{quoted}

Project facts, decisions and progress notes go here.
"""


FROM_CARD = "from the owner's yes to a new-project card in Ultraplan"
FROM_WORDS = "from the owner's words in Ultraplan (a new project, started right away)"
#: The line under their message when a new project was started from it (q318 A).
STARTED_LINE = "🆕 Started a new project: {name}"


def make_folder(root: str, name: str, words: str, *, how: str = FROM_CARD) -> str:
    """``<root>/<name>`` with ``git init`` and a short AGENTS.md; existing ones are kept."""
    folder_name = slug(name)
    if not folder_name:
        raise ValueError(f"no folder name in {name!r}")
    folder = os.path.join(os.path.expanduser(root), folder_name)
    os.makedirs(folder, exist_ok=True)
    if not os.path.exists(os.path.join(folder, ".git")):
        # Only HOME and PATH: no relay or provider credentials reach git.
        env = {"HOME": os.environ.get("HOME", ""), "PATH": os.environ.get("PATH", "/usr/bin:/bin")}
        subprocess.run(
            ["git", "init", "-q", folder], check=True, capture_output=True, timeout=30, env=env
        )
    agents = Path(folder) / "AGENTS.md"
    if not agents.exists():
        quoted = "\n".join(f"> {line}" for line in words.splitlines()) or "> (none)"
        agents.write_text(
            AGENTS_MD.format(name=name, date=dt.date.today().isoformat(), how=how, quoted=quoted),
            encoding="utf-8",
        )
    return folder


def make_now(name: str, words: str) -> str | None:
    """The folder for a brand-new project their message names, made right away under
    ``CCDB_ULTRAPLAN_NEW_PROJECT_ROOT``; ``None`` when that is unset or there is no
    usable name (a yes card instead)."""
    root = new_project_root()
    if root is None or not slug(name):
        return None
    return make_folder(root, name, words, how=FROM_WORDS)


class NewProjects:
    """Starts new projects from their cards and keeps one card per project."""

    def __init__(
        self,
        deck: Any,
        *,
        open_chat: OpenChat,
        say: Say,
        clicks_file: Path | None = None,
    ) -> None:
        self.deck = deck
        self.open_chat = open_chat
        self.say = say
        self.clicks_file = clicks_file
        self._locks: dict[str, asyncio.Lock] = {}

    # -- yes -------------------------------------------------------------------------

    async def start(self, card_id: str, *, words: str = "", ref: str | None = None) -> str | None:
        """Make the project for card *card_id*; the line said, or ``None`` when it is not
        a new-project card. ``words``: what he said with this yes (added to the card's)."""
        async with self._locks.setdefault(card_id, asyncio.Lock()):
            found = await asyncio.to_thread(self.deck.card, card_id)
            if found is None:
                return None
            session, card, tab = found
            name = new_project_name(str(card.get("title") or ""))
            if name is None:
                return None
            started = card.get("started")
            if isinstance(started, str) and started:
                return f"✅ {name} is already started ({started})."
            root = new_project_root() or tab
            if not root:
                raise RuntimeError("no folder to make the project in")
            said = "\n…\n".join(w for w in [said_words(card), words.strip()] if w)
            folder = await asyncio.to_thread(make_folder, root, name, said)
            chat = await self.open_chat(name, folder, said, f"{_number(card)}-{START_N}")
            fields: dict[str, object] = {
                "id": card_id,
                "status": "answered",
                "answer": {"kind": "option", "option": "A"},
                "started": folder,
                "thread": [
                    {"who": "agent", "text": f"Yes: {folder} made, its chat has your words."}
                ],
            }
            if ref:
                fields["refs"] = [*_refs(card), ref]
            await asyncio.to_thread(self.deck.patch_card, session, fields)
            where = f" → <#{chat}>" if chat else ""
            line = f"🆕 Started {name}: folder made, its chat opened with your words{where}"
            await self.say(line)
            return line

    # -- said again ------------------------------------------------------------------

    async def said_again(self, tab: str, name: str, text: str, ref: str) -> str | None:
        """A new-project piece for *name*: if the tab already has its card, answer or
        update that card and return its id; ``None`` = no card yet, make one."""
        found = await asyncio.to_thread(self._card_for, tab, name)
        if found is None:
            return None
        session, card = found
        card_id = str(card["id"])
        if ref in _refs(card):
            return card_id  # this piece was merged already (a retried post)
        started = card.get("started")
        if isinstance(started, str) and started:
            # Made already (maybe not in the catalog yet): their words go to its chat.
            key = ref if _PIECE_ID.fullmatch(ref) else f"{_number(card)}-{START_N + 1}"
            await self.open_chat(name, started, text, key)
            await asyncio.to_thread(
                self.deck.patch_card, session, {"id": card_id, "refs": [*_refs(card), ref]}
            )
            return card_id
        if is_yes(text):
            await self.start(card_id, words=text, ref=ref)
            return card_id
        shown = text if len(text) <= MAX_SHOWN else text[:MAX_SHOWN] + "…"
        fields: dict[str, object] = {
            "id": card_id,
            "said_again": [*(card.get("said_again") or []), text],
            "refs": [*_refs(card), ref],
            "updated": True,
            "thread": [{"who": "agent", "text": f'New info, you said it again: "{shown}"'}],
        }
        if card.get("status") not in _WAITING:
            fields["status"] = "reopened"
        await asyncio.to_thread(self.deck.patch_card, session, fields)
        return card_id

    def _card_for(self, tab: str, name: str) -> tuple[Path, dict[str, Any]] | None:
        """The tab's card for *name* (same folder name): a waiting one first, newest first."""
        want = slug(name)
        if not want:
            return None
        hits = [
            (session, card)
            for session, card in self.deck.tab_cards(tab)
            if slug(new_project_name(str(card.get("title") or "")) or "") == want
        ]
        hits.sort(key=lambda h: (h[1].get("status") in _WAITING, _number(h[1])), reverse=True)
        return hits[0] if hits else None

    # -- clicked on the Deck ---------------------------------------------------------

    async def clicked(self, tab: str) -> list[str]:
        """Start the projects whose card got an "A" clicked on the Deck since last time.

        The Deck records a click as a ``send`` line in the tab session's
        ``events.jsonl``; the last line read per session is kept in ``clicks_file``.
        The very first look only notes where each session is (old clicks are history).
        """
        if self.clicks_file is None:
            return []
        try:
            seen = json.loads(self.clicks_file.read_text(encoding="utf-8"))
            first = False
        except (OSError, ValueError):
            seen, first = {}, True
        if not isinstance(seen, dict):
            seen, first = {}, True
        sessions = {str(s) for s, _ in await asyncio.to_thread(self.deck.tab_cards, tab)}
        yes: list[str] = []
        for session in sorted(sessions):
            top = int(seen.get(session, 0) or 0)
            for event in _events(Path(session) / "events.jsonl"):
                seq = event.get("seq")
                if not isinstance(seq, int) or seq <= top:
                    continue
                top = seq
                if not first:
                    yes += [a["q"] for a in event.get("actions") or [] if _clicked_a(a)]
            seen[session] = top
        self.clicks_file.parent.mkdir(parents=True, exist_ok=True)
        self.clicks_file.write_text(json.dumps(seen), encoding="utf-8")
        lines: list[str] = []
        for card_id in dict.fromkeys(yes):
            try:
                line = await self.start(card_id)
            except Exception:
                logger.warning("Ultraplan: project for clicked %s not made", card_id, exc_info=True)
                continue
            if line:
                lines.append(line)
        return lines


def _refs(card: Mapping[str, Any]) -> list[str]:
    return [r for r in card.get("refs") or [] if isinstance(r, str)]


def _number(card: Mapping[str, Any]) -> int:
    raw = str(card.get("id") or "").lstrip("q")
    return int(raw) if raw.isdigit() else 0


def _clicked_a(action: object) -> bool:
    if not isinstance(action, dict) or action.get("type") != "answer":
        return False
    if not isinstance(action.get("q"), str):
        return False
    return action.get("option") == "A" or action.get("options") == ["A"]


def _events(path: Path) -> list[dict[str, Any]]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    out: list[dict[str, Any]] = []
    for line in lines:
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict) and event.get("type") == "send":
            out.append(event)
    return out
