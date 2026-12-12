"""Put cards on a Deck tab from the bot, through the Deck's own command line.

The Deck (an optional, separate question page) keeps one tab per project
folder; ``deck_status`` reads it. Ultraplan also needs to *write* to it: a
piece of the owner's rant whose project is unclear, or is a project that doesn't
exist yet, becomes a card on Ultraplan's own tab instead of being sent.

Cards are only ever written by the Deck's own CLI (``server.mjs new`` and
``server.mjs patch``), which validates and writes ``state.json`` atomically, so
a bad card is refused and never half-written. The CLI runs as an argv
subprocess with a clean environment (``HOME``, ``PATH``, ``GRILL_HOME`` only):
no relay or provider credentials reach it.

Settings (all unset = no writer):

- ``CCDB_DECK_HOME``: the Deck's home folder (the same one Jog reads).
- ``CCDB_DECK_SERVER``: path to the Deck's ``server.mjs``.
- ``CCDB_DECK_NODE``: the node binary (default: ``node`` on ``PATH``).
- ``CCDB_DECK_REFUSED_ALERT``: a card the Deck refuses sends one line through the
  hook set with :func:`set_refused_alert` (the bot posts it in Alerts). Off by default.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from .deck_status import (
    MAX_STATE_BYTES,
    _js_truthy,
    deck_key,
    is_info_card,
    project_name,
    project_root,
)
from .ultraplan_rules import CardHit

ENV_HOME = "CCDB_DECK_HOME"
ENV_SERVER = "CCDB_DECK_SERVER"
ENV_NODE = "CCDB_DECK_NODE"

#: The Deck CLI answers in well under a second; past this it is stuck.
TIMEOUT_SECONDS = 30
_ID = re.compile(r"q(\d+)")
#: Card ids are read, then written: one writer at a time in this process.
_LOCK = threading.Lock()


#: Card numbers handed out but maybe not written yet, shared with the plan-mode skill's
#: ``deck.py next-id``: one file lock + one counter in the Deck's home, so two writers
#: (two processes, the bot and a planning session) never get the same number.
IDS_LOCK = ".card-ids.lock"
IDS_FILE = ".card-ids.json"


@contextlib.contextmanager
def ids_locked(home: Path) -> Iterator[None]:
    """Hold the Deck's card-id lock (across processes) for the block."""
    with open(home / IDS_LOCK, "a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


class DeckError(RuntimeError):
    """The Deck refused or could not take the cards (nothing was written)."""


logger = logging.getLogger(__name__)

#: the owner (q1187 A): a card the Deck refuses never just disappears (the Chris email card).
#: The bot sets this at setup to post one plain line in Alerts; ``None`` = no sender.
_refused_alert: Callable[[str], None] | None = None
#: The Deck CLI's own prefix on a refusal; the reason after it is what matters.
_BOILERPLATE = re.compile(r"^(grill:\s*)?(patch rejected \(state\.json unchanged\):\s*)?")


def set_refused_alert(send: Callable[[str], None] | None) -> None:
    """Who hears about refused cards (one plain line each time); ``None`` stops it."""
    global _refused_alert
    _refused_alert = send


def _alert_refused(folder: str, cards: list[dict[str, object]], reason: str) -> None:
    """One line naming the project and the card titles, when ``CCDB_DECK_REFUSED_ALERT``."""
    send = _refused_alert
    on = os.environ.get("CCDB_DECK_REFUSED_ALERT", "").strip().lower() in {"1", "true", "on", "yes"}
    if send is None or not on:
        return
    titles = " / ".join(f"\u201c{str(c.get('title') or '').strip()}\u201d" for c in cards)
    why = _BOILERPLATE.sub("", " ".join(reason.split()))[:200]
    try:
        send(f"\u26a0\ufe0f The Deck refused a card for {project_name(folder)}: {titles} ({why})")
    except Exception:
        logger.warning("could not send the refused-card alert", exc_info=True)


def writer_from_env() -> DeckWriter | None:
    """The instance's Deck writer, or ``None`` when no Deck is configured."""
    home = os.environ.get(ENV_HOME, "").strip()
    server = os.environ.get(ENV_SERVER, "").strip()
    if not home or not server:
        return None
    home_path = Path(home).expanduser()
    server_path = Path(server).expanduser()
    node = os.environ.get(ENV_NODE, "").strip() or shutil.which("node")
    if not home_path.is_dir() or not server_path.is_file() or not node:
        return None
    return DeckWriter(home=home_path, server=server_path, node=node)


#: The plan-mode note (The owner, q466 C; 4 Dec lesson): cards that clearly match their usual
#: answers are answered for them, marked so the Deck shows a yellow tag, and named in one
#: reply line. Given to chats with a Deck tab and Ultraplan when CCDB_ANSWERED_FOR_YOU is on.
ANSWERED_FOR_YOU_HINT = (
    "## Answered for you\n"
    "A card that clearly matches the owner's usual answers is answered for them: write it with "
    '"answered_for_you": true and "status": "answered" (the Deck shows a yellow tag), and '
    "add one line to your reply naming each such card in plain words, e.g. "
    '"Answered for you: plain words in replies (A)." No card numbers in that line.'
)


def answered_for_you_enabled() -> bool:
    """Whether chats get :data:`ANSWERED_FOR_YOU_HINT` (``CCDB_ANSWERED_FOR_YOU``, off)."""
    return os.environ.get("CCDB_ANSWERED_FOR_YOU", "").strip().lower() in {"1", "true", "on", "yes"}


def _for_you(card: dict[str, object]) -> dict[str, object]:
    """A card marked ``answered_for_you`` goes on answered, with their usual pick (the rec)."""
    if card.get("answered_for_you") is not True:
        return card
    out: dict[str, object] = {**card, "status": "answered"}
    rec = card.get("rec")
    if "answer" not in out and isinstance(rec, dict) and rec.get("option"):
        out["answer"] = {"kind": "option", "option": str(rec["option"])}
    return out


def _rec_of(card: dict[str, object]) -> str:
    rec = card.get("rec")
    option = rec.get("option") if isinstance(rec, dict) else None
    return option if isinstance(option, str) else ""


@dataclass(frozen=True)
class DeckWriter:
    home: Path
    server: Path
    node: str

    def _env(self) -> dict[str, str]:
        return {
            "HOME": os.environ.get("HOME", str(Path.home())),
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "GRILL_HOME": str(self.home),
        }

    def _run(self, args: list[str], *, cwd: Path) -> str:
        try:
            done = subprocess.run(
                [self.node, str(self.server), *args],
                cwd=cwd,
                env=self._env(),
                capture_output=True,
                text=True,
                timeout=TIMEOUT_SECONDS,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise DeckError(f"the Deck did not answer: {exc}") from exc
        if done.returncode != 0:
            raise DeckError((done.stderr or done.stdout).strip()[:500] or "the Deck failed")
        return done.stdout

    def _sessions(self, root: Path) -> list[tuple[Path, dict[str, object]]]:
        """The tab's sessions, newest first (unreadable ones skipped, like the Deck)."""
        out: list[tuple[Path, dict[str, object]]] = []
        tab = self.home / "sessions" / deck_key(root)
        if not tab.is_dir():
            return out
        for session in sorted(tab.iterdir(), reverse=True):
            state_file = session / "state.json"
            try:
                if state_file.stat().st_size > MAX_STATE_BYTES:
                    continue
                state = json.loads(state_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(state, dict):
                out.append((session, state))
        return out

    def _all_sessions(self) -> list[tuple[Path, dict[str, object]]]:
        """Every session on every tab (unreadable ones skipped)."""
        out: list[tuple[Path, dict[str, object]]] = []
        tabs = self.home / "sessions"
        if not tabs.is_dir():
            return out
        for tab in sorted(tabs.iterdir()):
            if not tab.is_dir():
                continue
            for session in sorted(tab.iterdir(), reverse=True):
                state_file = session / "state.json"
                try:
                    if state_file.stat().st_size > MAX_STATE_BYTES:
                        continue
                    state = json.loads(state_file.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if isinstance(state, dict):
                    out.append((session, state))
        return out

    def top_id(self) -> int:
        """The highest card number on any tab: card numbers never repeat across projects."""
        return max(
            (
                int(m.group(1))
                for _, state in self._all_sessions()
                if isinstance(state.get("questions"), list)
                for q in state["questions"]  # type: ignore[union-attr]
                if isinstance(q, dict) and (m := _ID.fullmatch(str(q.get("id"))))
            ),
            default=0,
        )

    def _reserved(self) -> int:
        try:
            data = json.loads((self.home / IDS_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return 0
        top = data.get("top") if isinstance(data, dict) else None
        return top if isinstance(top, int) and top > 0 else 0

    def _reserve(self, count: int) -> int:
        """Hand out *count* numbers (call with :func:`ids_locked` held); the first one."""
        first = max(self.top_id(), self._reserved()) + 1
        tmp = self.home / f"{IDS_FILE}.{os.getpid()}.tmp"
        tmp.write_text(json.dumps({"top": first + count - 1}), encoding="utf-8")
        os.replace(tmp, self.home / IDS_FILE)
        return first

    def reserve_ids(self, count: int = 1) -> int:
        """Reserve *count* card numbers across every tab and writer; the first one."""
        with _LOCK, ids_locked(self.home):
            return self._reserve(max(1, count))

    def find_card(self, card: str) -> list[CardHit]:
        """Every tab session holding card *card* (``q372``); one per tab."""
        hits: list[CardHit] = []
        seen_tabs: set[str] = set()
        for session, state in self._all_sessions():
            questions = state.get("questions")
            if not isinstance(questions, list):
                continue
            for q in questions:
                if isinstance(q, dict) and q.get("id") == card:
                    tab = session.parent.name
                    if tab in seen_tabs:
                        break
                    seen_tabs.add(tab)
                    folder = state.get("project")
                    hits.append(
                        CardHit(
                            card=card,
                            folder=str(folder) if isinstance(folder, str) and folder else tab,
                            session=str(session),
                            title=str(q.get("title") or ""),
                            status=str(q.get("status") or ""),
                            options=tuple(
                                str(o["k"])
                                for o in (q.get("options") or [])
                                if isinstance(o, dict) and isinstance(o.get("k"), str)
                            ),
                            rec=_rec_of(q),
                            info=is_info_card(q),
                        )
                    )
                    break
        return hits

    def card(self, card: str) -> tuple[Path, dict[str, object], str] | None:
        """Card *card* (``q601``): its tab session, the card and the tab's project folder."""
        for session, state in self._all_sessions():
            for q in state.get("questions") or []:  # type: ignore[union-attr]
                if isinstance(q, dict) and q.get("id") == card:
                    folder = state.get("project")
                    tab = str(folder) if isinstance(folder, str) and folder else ""
                    return session, q, tab
        return None

    def tab_cards(self, folder: str) -> list[tuple[Path, dict[str, object]]]:
        """Every card on *folder*'s tab with its session, newest session first."""
        return [
            (session, q)
            for session, state in self._sessions(project_root(folder))
            for q in state.get("questions") or []  # type: ignore[union-attr]
            if isinstance(q, dict)
        ]

    def patch_card(self, session: Path, fields: dict[str, object]) -> None:
        """Change one card (``fields`` has its ``id``) through the Deck's own ``patch``."""
        with _LOCK, tempfile.TemporaryDirectory(prefix="ccdb-deck-") as tmp:
            patch_file = Path(tmp) / "patch.json"
            patch_file.write_text(json.dumps({"questions": [fields]}), encoding="utf-8")
            self._run(["patch", "--session", str(session), "--file", str(patch_file)], cwd=session)

    def answer_card(
        self, hit: CardHit, options: Sequence[str], note: str, *, for_you: bool = False
    ) -> None:
        """Write their lettered answer onto the card (the Deck's own ``patch``).

        ``for_you``: the answer was picked for them (it matches their usual answers), so the
        card carries ``answered_for_you: true`` and the Deck shows its tag.
        """
        letters = [str(o) for o in options]
        answer: dict[str, object] = (
            {"kind": "option", "option": letters[0]}
            if len(letters) == 1
            else {"kind": "option", "options": letters}
        )
        patch = {
            "questions": [
                {
                    "id": hit.card,
                    "status": "answered",
                    "answer": answer,
                    "thread": [{"who": "agent", "text": note}],
                    **({"answered_for_you": True} if for_you else {}),
                }
            ]
        }
        session = Path(hit.session)
        with _LOCK, tempfile.TemporaryDirectory(prefix="ccdb-deck-") as tmp:
            patch_file = Path(tmp) / "patch.json"
            patch_file.write_text(json.dumps(patch), encoding="utf-8")
            self._run(["patch", "--session", str(session), "--file", str(patch_file)], cwd=session)

    def defer_card(self, hit: CardHit, note: str) -> None:
        """ "677 no": the card waits for later (``deferred``); no answer is written."""
        self.patch_card(
            Path(hit.session),
            {"id": hit.card, "status": "deferred", "thread": [{"who": "agent", "text": note}]},
        )

    def add_cards(
        self,
        folder: str,
        cards: list[dict[str, object]],
        *,
        topic: str,
        extra: dict[str, object] | None = None,
    ) -> list[str]:
        """Put ``cards`` (without ``id``/``round``) on *folder*'s tab; returns their ids.

        Uses the tab's newest unfinished session, or makes one. The cards get the
        next free ids across every tab and one new round, in one patch. A refusal
        raises :class:`DeckError` and, when on, sends one refused-card alert.
        """
        try:
            return self._add_cards(folder, cards, topic=topic, extra=extra)
        except DeckError as exc:
            _alert_refused(folder, cards, str(exc))
            raise

    def _add_cards(
        self,
        folder: str,
        cards: list[dict[str, object]],
        *,
        topic: str,
        extra: dict[str, object] | None,
    ) -> list[str]:
        root = project_root(folder)
        with _LOCK, ids_locked(self.home):
            sessions = self._sessions(root)
            questions = [
                q
                for _, state in sessions
                if isinstance(state.get("questions"), list)
                for q in state["questions"]  # type: ignore[union-attr]
                if isinstance(q, dict)
            ]
            # Card numbers never repeat across projects (q339): reserved across every tab
            # and every writer (the lock is held until the cards are written).
            top = self._reserve(len(cards)) - 1
            rounds = [q["round"] for q in questions if isinstance(q.get("round"), int)]
            next_round = max(rounds, default=0) + 1
            live = [s for s, state in sessions if not _js_truthy(state.get("finished"))]
            if live:
                session = live[0]
            else:
                made = self._run(["new", "--topic", topic], cwd=root)
                try:
                    session = Path(json.loads(made)["session"])
                except (ValueError, KeyError, TypeError) as exc:
                    raise DeckError("the Deck made no tab session") from exc
            ids = [f"q{top + n + 1}" for n in range(len(cards))]
            patch: dict[str, object] = {
                "questions": [
                    {**_for_you(card), "id": qid, "round": next_round}
                    for qid, card in zip(ids, cards, strict=True)
                ],
                "agent": {"status": "waiting"},
                **(extra or {}),
            }
            with tempfile.TemporaryDirectory(prefix="ccdb-deck-") as tmp:
                patch_file = Path(tmp) / "patch.json"
                patch_file.write_text(json.dumps(patch), encoding="utf-8")
                self._run(["patch", "--session", str(session), "--file", str(patch_file)], cwd=root)
        return ids
