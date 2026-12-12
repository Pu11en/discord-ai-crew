"""Ultraplan sorters: one quick Opus sorter per free-form message, side by side.

The owner (cards q336, q350-q354, q337, q352, q317/q318, 5 Dec 2026): every free-form
message he sends in Ultraplan gets its own sorter the moment it lands; sorters run in
their own lane (default 10 at once), never behind project workers or builds; each
sees their last few messages and where they went; one that leans on the message before
("no wait", "that one", "also") waits a few seconds for that one's sort. Pieces reach
each project word for word and in their order. Research:
``design/plan-mode-20261203/research/sorters.md`` (incl. "Posting to project chats:
never twice") and ``research/one-chat-holes.md`` §1-2.

What the bot does here, model call aside:

- **Key.** The Discord message id is the intake id (snowflakes grow with time, so
  ids are their order). Seeing the same id twice (a retry, the intake door's
  catch-up) never sorts it twice.
- **Frozen manifest.** The sorter's answer is checked word for word against their
  recent messages, then saved in one transaction as the message's pieces (piece id =
  ``<intake id>-<n>``). A later re-sort of the same id reuses it, never re-splits.
- **Posting.** Per project one piece at a time, in intake order, never before every
  earlier message is sorted. A piece is marked ``sending`` on disk before its post
  and ``posted`` (with a receipt) right after; a piece found ``sending`` (a crash or
  a lost answer) is first looked for in the project's chat by its piece id and only
  posted when it is not there.
- **Corrections** ("no wait, I meant the email one"): the sorter names the earlier
  message and the wrong project. A piece not posted yet is dropped in the same
  transaction; one already posted gets an undo message to the wrong project, and
  the right project gets their words. One line tells them.
- **Said again:** a repeat never becomes a second job; it puts one Deck card asking
  whether it counts as extra weight.
- **One line per message** in Ultraplan, like ``→ Acme email, Blue Harbor``. Sorting
  never starts an Ultraplan turn; only bot talk ("here" pieces) is handed to the
  Ultraplan chat itself, as plan-mode bot talk always was.

Off unless ``CCDB_ULTRAPLAN_SORTERS=on``. The lane size is
``CCDB_ULTRAPLAN_SORTER_LANE`` (default 10).

With ``CCDB_ULTRAPLAN_SUMMARY=on`` (q412 A, q416 A, 9 Dec) a piece sent to a project
carries the sorter's one plain sentence ("Wants the menu prices bigger."), shown on
top of their exact words; the same sorter call writes it, no extra model call.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import sqlite3
import time
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from . import card_answer_save, spoken_cards, ultraplan_rules
from .ultraplan import CARD_KINDS, MAX_PIECES, SUMMARY_CHARS, clean_summary, missing_excerpts
from .ultraplan_history import RoutingHistory
from .voice_labels import ULTRAPLAN_LABEL

logger = logging.getLogger(__name__)

ENV = "CCDB_ULTRAPLAN_SORTERS"
ENV_LANE = "CCDB_ULTRAPLAN_SORTER_LANE"
ENV_NEW_ROOT = "CCDB_ULTRAPLAN_NEW_PROJECT_ROOT"
ENV_SUMMARY = "CCDB_ULTRAPLAN_SUMMARY"
DEFAULT_LANE = 10
MAX_LANE = 50
#: the owner's rule: Opus for every model call (sorters.md §3).
MODEL = "opus"
#: What each sorter sees besides its own message.
CONTEXT_MESSAGES = 6
CONTEXT_SECONDS = 30 * 60
#: A sorter that takes longer than this is cut off and tried once more.
SORT_TIMEOUT = 120.0
SORT_TRIES = 2
#: Tries per post before a piece counts as failed (each try reconciles first).
POST_TRIES = 3
POST_BACKOFF = (2.0, 5.0)
#: After a restart, missing "→ ..." lines are posted for messages this recent.
LINE_CATCH_UP = 24 * 3600
#: Every catalog project fits (a cap of 80 once cut the last ones).
MAX_PROJECTS_IN_PROMPT = 150
#: A message longer than this is sorted in parts, side by side (sorter fix C: a
#: 10,000+ character voice message once failed whole on one bad piece).
#: 12 Dec (The owner, 08:23: "you're putting too much stuff in one worker session"): parts of
#: 3,500 still failed whole 3 times in 48 h, so each sorter gets about 1,500 characters.
LONG_CHARS = 1500
#: Most parts one message is cut into (the rest stays with the last part); 40 parts of
#: 1,500 hold 60,000 characters, far past their longest (35,215 on 10 Dec).
MAX_PARTS = 40
#: A part's sorter sees each earlier message cut to this many characters (where it
#: went is what it needs), so no sorter gets a long earlier message whole.
EARLIER_CHARS_IN_PART = 600
#: A card's Deck tabs, once looked up, are reused this long: a message's cards are read
#: once (each lookup reads every tab, about 0.3 s on their Deck), not once per check.
TABS_MEMO_SECONDS = 30.0
GAVE_UP_LINE = "⚠️ I couldn't sort that, so the whole message went to the bot (here)."

#: Words a message starts with when it leans on the one before.
_LEANS = re.compile(
    r"^\W*(no+,? wait|wait|actually|sorry|oops|scratch that|not that|no,? i meant|i meant|"
    r"that one|that too|same (?:for|with)|also|and also|plus|too\b|do that|that'?s for|"
    r"no,? (?:the|it'?s|that)|wrong (?:one|project))",
    re.IGNORECASE,
)

#: Piece kinds in a manifest.
SEND, CARD, HERE, UNDO, REPEAT = "send", "card", "here", "undo", "repeat"
#: Piece states; only ``todo``->``sending``->``posted`` posts anything.
TODO, SENDING, POSTED, UNDONE, FAILED = "todo", "sending", "posted", "undone", "failed"
_DONE = (POSTED, UNDONE, FAILED)


def enabled() -> bool:
    return os.environ.get(ENV, "").strip().lower() in {"1", "on", "true", "yes"}


def summary_enabled() -> bool:
    """Does a passed-on piece carry the sorter's one-line summary on top? (Off by default.)"""
    return os.environ.get(ENV_SUMMARY, "").strip().lower() in {"1", "on", "true", "yes"}


def lane_size() -> int:
    raw = os.environ.get(ENV_LANE, "").strip()
    if raw.isdigit() and int(raw) > 0:
        return min(int(raw), MAX_LANE)
    return DEFAULT_LANE


def new_project_root() -> str | None:
    """Where a brand-new project's folder is made (q318 A); unset = a Deck card instead."""
    raw = os.environ.get(ENV_NEW_ROOT, "").strip()
    return os.path.expanduser(raw) if raw else None


#: The bot's ``take(message)`` (set by the API server when sorters are on).
_taker: Callable[[Any], bool] | None = None


def register_taker(take: Callable[[Any], bool] | None) -> None:
    global _taker  # noqa: PLW0603
    _taker = take


def took_message(message: Any) -> bool:
    """The chat cog's hook: ``True`` when a sorter took this Ultraplan message (the
    Ultraplan session then gets no turn for it)."""
    if _taker is None or not enabled():
        return False
    try:
        return bool(_taker(message))
    except Exception:
        logger.exception("Ultraplan sorters could not take a message; Ultraplan handles it")
        return False


def leans_on_previous(text: str) -> bool:
    return bool(_LEANS.search(text or ""))


def piece_id(intake: int, n: int) -> str:
    return f"{int(intake)}-{int(n)}"


def marker(pid: str) -> str:
    """The small footer a posted piece carries, so a reconcile can find it."""
    return f"ultraplan piece {pid}"


_MARKER = re.compile(r"ultraplan piece (\d+-\d+)(?![\d-])")


def has_marker(text: str, pid: str) -> bool:
    """``text`` carries exactly piece ``pid``'s marker (``100-1`` never matches ``100-10``)."""
    return pid in _MARKER.findall(text or "")


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:60]


# -- the data -------------------------------------------------------------------


@dataclass(frozen=True)
class Intake:
    id: int
    text: str
    said_at: float


@dataclass
class Piece:
    intake: int
    n: int
    kind: str
    project: str
    folder: str
    text: str
    extra: dict[str, Any] = field(default_factory=dict)
    state: str = TODO
    receipt: str | None = None
    #: Where the post goes and since when (saved before the first post).
    place: dict[str, Any] | None = None

    @property
    def id(self) -> str:
        return piece_id(self.intake, self.n)


@dataclass(frozen=True)
class Project:
    name: str
    folder: str


@dataclass
class Sorted:
    """What one sorter decided for one message (already checked)."""

    pieces: list[dict[str, Any]]
    pull_back: list[dict[str, Any]] = field(default_factory=list)
    repeats: list[dict[str, Any]] = field(default_factory=list)
    #: The folders the sorter was shown; a piece for any other folder is not sent.
    allowed: set[str] = field(default_factory=set)
    #: The bot's own folders (paths or bare names): a piece for one stays "here".
    here: set[str] = field(default_factory=set)
    #: The projects the sorter was shown and their crew words (to read "choices").
    projects: list[Project] = field(default_factory=list)
    crews: Mapping[str, str] = field(default_factory=dict)
    #: Parts of their message no sorter could split (go to the Ultraplan chat whole, to
    #: pass on by hand) and the projects whose pieces were dropped from them.
    rest: list[str] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)
    #: How many parts their message was sorted in (1 = one sorter for all of it).
    parts: int = 1


class SortError(RuntimeError):
    """The sorter's answer could not be used (bad JSON, not their words)."""


# -- the store ------------------------------------------------------------------

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sorter_intake(
    id INTEGER PRIMARY KEY,
    text TEXT NOT NULL,
    said_at REAL NOT NULL,
    state TEXT NOT NULL DEFAULT 'new',
    line_posted INTEGER NOT NULL DEFAULT 0,
    note TEXT,
    line TEXT
);
CREATE TABLE IF NOT EXISTS sorter_piece(
    intake_id INTEGER NOT NULL,
    n INTEGER NOT NULL,
    kind TEXT NOT NULL,
    project TEXT NOT NULL,
    folder TEXT NOT NULL,
    text TEXT NOT NULL,
    extra TEXT NOT NULL DEFAULT '{}',
    state TEXT NOT NULL DEFAULT 'todo',
    receipt TEXT,
    place TEXT,
    PRIMARY KEY(intake_id, n)
);
CREATE INDEX IF NOT EXISTS sorter_piece_folder ON sorter_piece(folder, state);
"""


class SorterStore:
    """One small SQLite file. Every write is one short transaction (WAL, busy timeout),
    and every state change is conditional, so two writers can never both post."""

    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.executescript(_SCHEMA)
            for table, column in (("sorter_intake", "line"), ("sorter_piece", "place")):
                names = {r[1] for r in db.execute(f"PRAGMA table_info({table})")}
                if column not in names:
                    db.execute(f"ALTER TABLE {table} ADD COLUMN {column} TEXT")

    @contextlib.contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        try:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA busy_timeout=30000")
            yield db
        finally:
            db.close()

    # intake

    def add(self, intake: Intake) -> bool:
        """Save a message; ``False`` when its id was seen before (never sorted twice)."""
        with self._db() as db:
            cur = db.execute(
                "INSERT OR IGNORE INTO sorter_intake(id, text, said_at) VALUES (?, ?, ?)",
                (intake.id, intake.text, intake.said_at),
            )
            return cur.rowcount == 1

    def intake(self, intake_id: int) -> tuple[Intake, str, bool] | None:
        with self._db() as db:
            row = db.execute(
                "SELECT id, text, said_at, state, line_posted FROM sorter_intake WHERE id = ?",
                (intake_id,),
            ).fetchone()
        if row is None:
            return None
        return Intake(int(row[0]), str(row[1]), float(row[2])), str(row[3]), bool(row[4])

    def recent(self, before: int, *, limit: int, since: float) -> list[Intake]:
        """Their messages before ``before`` (newest last), within the time window."""
        with self._db() as db:
            rows = db.execute(
                "SELECT id, text, said_at FROM sorter_intake WHERE id < ? AND said_at >= ? "
                "ORDER BY id DESC LIMIT ?",
                (before, since, limit),
            ).fetchall()
        return [Intake(int(r[0]), str(r[1]), float(r[2])) for r in reversed(rows)]

    def unsorted(self) -> list[int]:
        with self._db() as db:
            rows = db.execute("SELECT id FROM sorter_intake WHERE state = 'new' ORDER BY id")
            return [int(r[0]) for r in rows.fetchall()]

    def blocked(self, intake_id: int) -> bool:
        """An earlier message is not sorted yet, so a later piece must not jump it."""
        with self._db() as db:
            row = db.execute(
                "SELECT 1 FROM sorter_intake WHERE id < ? AND state = 'new' LIMIT 1",
                (intake_id,),
            ).fetchone()
        return row is not None

    def is_sorted(self, intake_id: int) -> bool:
        found = self.intake(intake_id)
        return found is None or found[1] != "new"

    def fail(self, intake_id: int, note: str, line: str) -> bool:
        with self._db() as db:
            cur = db.execute(
                "UPDATE sorter_intake SET state = 'failed', note = ?, line = ? "
                "WHERE id = ? AND state = 'new'",
                (note[:500], line, intake_id),
            )
            return cur.rowcount == 1

    def line_of(self, intake_id: int) -> str | None:
        with self._db() as db:
            row = db.execute("SELECT line FROM sorter_intake WHERE id = ?", (intake_id,)).fetchone()
        return str(row[0]) if row and row[0] else None

    def unlined(self, since: float) -> list[int]:
        """Sorted messages whose one line was never posted (a crash in between)."""
        with self._db() as db:
            rows = db.execute(
                "SELECT id FROM sorter_intake WHERE state != 'new' AND line IS NOT NULL "
                "AND line_posted = 0 AND said_at >= ? ORDER BY id",
                (since,),
            ).fetchall()
        return [int(r[0]) for r in rows]

    def set_note(self, intake_id: int, note: str) -> None:
        """A short note on the message (the card answers the fixed rules wrote in it)."""
        with self._db() as db:
            db.execute("UPDATE sorter_intake SET note = ? WHERE id = ?", (note[:500], intake_id))

    def since(self, said_at: float) -> list[tuple[Intake, str, str]]:
        """Their messages since then, oldest first: (message, state, note)."""
        with self._db() as db:
            rows = db.execute(
                "SELECT id, text, said_at, state, note FROM sorter_intake WHERE said_at >= ? "
                "ORDER BY id",
                (said_at,),
            ).fetchall()
        return [(Intake(int(r[0]), str(r[1]), float(r[2])), str(r[3]), r[4] or "") for r in rows]

    def line_posted(self, intake_id: int) -> None:
        with self._db() as db:
            db.execute("UPDATE sorter_intake SET line_posted = 1 WHERE id = ?", (intake_id,))

    # manifest

    def freeze(
        self,
        intake_id: int,
        pieces: list[Piece],
        pull_back: list[tuple[int, str]],
        line: Callable[[list[Piece]], str] | None = None,
    ) -> list[Piece]:
        """Save the message's manifest once; a second call returns the first one.

        ``pull_back`` names (earlier message, wrong folder) pairs: in the same
        transaction their pieces that were not posted yet are dropped, and an undo
        piece is added only for the ones that were (or may have been) posted.
        """
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                row = db.execute(
                    "SELECT state FROM sorter_intake WHERE id = ?", (intake_id,)
                ).fetchone()
                if row is None or row[0] != "new":
                    db.execute("COMMIT")
                    return self.pieces_of(intake_id)
                planned = list(pieces)
                for earlier, folder in pull_back:
                    olds = db.execute(
                        "SELECT n, state, project, text FROM sorter_piece "
                        "WHERE intake_id = ? AND folder = ? AND kind = ? ORDER BY n",
                        (earlier, folder, SEND),
                    ).fetchall()
                    for n, state, project, text in olds:
                        if state == TODO:
                            db.execute(
                                "UPDATE sorter_piece SET state = ? WHERE intake_id = ? "
                                "AND n = ? AND state = ?",
                                (UNDONE, earlier, n, TODO),
                            )
                        elif state in (SENDING, POSTED):
                            planned.append(
                                Piece(
                                    intake_id,
                                    0,
                                    UNDO,
                                    str(project),
                                    folder,
                                    str(text),
                                    {"of": piece_id(earlier, n)},
                                )
                            )
                for n, piece in enumerate(planned):
                    piece.intake, piece.n = intake_id, n
                    db.execute(
                        "INSERT INTO sorter_piece"
                        "(intake_id, n, kind, project, folder, text, extra) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (
                            intake_id,
                            n,
                            piece.kind,
                            piece.project,
                            piece.folder,
                            piece.text,
                            json.dumps(piece.extra),
                        ),
                    )
                db.execute(
                    "UPDATE sorter_intake SET state = 'frozen', line = ? WHERE id = ?",
                    (line(planned) if line is not None else None, intake_id),
                )
                db.execute("COMMIT")
            except BaseException:
                db.execute("ROLLBACK")
                raise
        return self.pieces_of(intake_id)

    def pieces_of(self, intake_id: int) -> list[Piece]:
        with self._db() as db:
            rows = db.execute(
                "SELECT intake_id, n, kind, project, folder, text, extra, state, receipt, place "
                "FROM sorter_piece WHERE intake_id = ? ORDER BY n",
                (intake_id,),
            ).fetchall()
        return [_piece(r) for r in rows]

    def routed(self, intake_ids: list[int]) -> dict[int, list[Piece]]:
        out: dict[int, list[Piece]] = {i: [] for i in intake_ids}
        for intake_id in intake_ids:
            out[intake_id] = self.pieces_of(intake_id)
        return out

    def next_for(self, folder: str) -> Piece | None:
        """The folder's next piece to post, in their order."""
        with self._db() as db:
            row = db.execute(
                "SELECT intake_id, n, kind, project, folder, text, extra, state, receipt, place "
                "FROM sorter_piece WHERE folder = ? AND state IN (?, ?) "
                "ORDER BY intake_id, n LIMIT 1",
                (folder, TODO, SENDING),
            ).fetchone()
        return _piece(row) if row else None

    def open_folders(self) -> list[str]:
        with self._db() as db:
            rows = db.execute(
                "SELECT DISTINCT folder FROM sorter_piece WHERE state IN (?, ?)", (TODO, SENDING)
            ).fetchall()
        return [str(r[0]) for r in rows]

    def claim(self, piece: Piece) -> str | None:
        """Mark a piece ``sending`` before its post. Returns the state it had
        (``todo`` or ``sending``), or ``None`` when it must not be posted (dropped)."""
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT state FROM sorter_piece WHERE intake_id = ? AND n = ?",
                (piece.intake, piece.n),
            ).fetchone()
            if row is None or row[0] not in (TODO, SENDING):
                db.execute("COMMIT")
                return None
            db.execute(
                "UPDATE sorter_piece SET state = ? WHERE intake_id = ? AND n = ?",
                (SENDING, piece.intake, piece.n),
            )
            db.execute("COMMIT")
            return str(row[0])

    def set_place(self, piece: Piece, place: dict[str, Any]) -> None:
        """Saved before the first post, so a reconcile knows where and since when to look."""
        with self._db() as db:
            db.execute(
                "UPDATE sorter_piece SET place = ? WHERE intake_id = ? AND n = ? AND state = ?",
                (json.dumps(place), piece.intake, piece.n, SENDING),
            )
        piece.place = place

    def finish(self, piece: Piece, state: str, receipt: str | None = None) -> None:
        with self._db() as db:
            db.execute(
                "UPDATE sorter_piece SET state = ?, receipt = ? WHERE intake_id = ? AND n = ? "
                "AND state = ?",
                (state, receipt, piece.intake, piece.n, SENDING),
            )


def _piece(row: Any) -> Piece:
    try:
        extra = json.loads(row[6] or "{}")
    except ValueError:
        extra = {}
    return Piece(
        int(row[0]),
        int(row[1]),
        str(row[2]),
        str(row[3]),
        str(row[4]),
        str(row[5]),
        extra if isinstance(extra, dict) else {},
        str(row[7]),
        row[8],
        _place(row[9] if len(row) > 9 else None),
    )


def _place(raw: Any) -> dict[str, Any] | None:
    if not raw:
        return None
    try:
        value = json.loads(raw)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


# -- the sorter's prompt and answer --------------------------------------------

_PROMPT = """\
You are one quick sorter in the owner's Ultraplan chat. Split ONE message of their into pieces,
one per project, copying their exact sentences (never retell, summarise or fix them; the
only words of your own are each piece's one-line "summary").
Reply with JSON only, no prose, no code fence.

Projects (name = folder):
(a word in brackets after a name is its crew name)
{projects}
Bot talk (how the bot, Ultraplan, the Deck, Jog, threads, cards, sessions or routing
work) is "here", even when it names a project:
{here}

Their earlier messages, oldest first, with where their pieces went:
{context}
{around}
THE MESSAGE TO SORT (id {intake_id}):
{text}
{handled}{owners}
Rules:
- Card answers listed right under the message ("already written on the Deck") are
  done: leave those words out of every piece.
- Each piece's text = whole sentences copied exactly from THE MESSAGE (or, for a
  correction, from the earlier message it corrects). Sentences that sat apart: put a
  line "…" between them. A sentence about two projects goes into both pieces.
- One piece per project. Chit-chat for no project: leave it out.
- Each piece also gets "summary": ONE plain sentence, under {summary_chars} characters,
  saying what he wants from that project in plain words, like their own example:
  "Wants the menu prices bigger and hours at the top."
  It sits on top of their words; "text" stays their exact words.
- Bot talk: a piece with "folder": "here". A sentence about how the bot, Jog,
  Ultraplan, threads, cards or routing work is bot talk even when it names a project;
  it goes to that project only if it also asks for work on the project itself.
  Example, all "here", nothing for Blue Harbor: "I said something about blue harbor and I
  see it in that thread but I don't see it in the jog and here in this plan. There's
  nothing on the jog for me to know what's open."
- A crew name (the word in brackets, e.g. Vega) or "for <project>" addresses that
  project; Atlas (also Ultraplan, "the Discord bot") is the bot itself, so "here".
  Other things named in the same sentence are what it is about, not more projects.
- Talking to the bot is "here", even right after messages for a project: questions
  about its own state ("still at 6?", "is it running?", "did you get my thing about
  blue harbor?", "why did it miss that?"), restarts, nudges ("?", "hello", "going?"),
  replies to what the bot just said ("what do you mean?"), and card answers for the
  Discord Bot's own Deck tab or the projects tab.
- Two folders could fit (blue-harbor and bh-video): use the one with a crew name.
- Project unclear: if their notes or earlier messages point clearly to one, use it.
  He names a project or its crew word anywhere in the piece, or says you pick
  ("put it in whatever folder you think"): use that one, or your best one. A card
  number he says ("six oh five") belongs to that card's project: "Card owners"
  right under the message says which project owns each card he said (the bot sends
  each card's words to its owner itself; sort the talk around it by what it is
  about). Only when you truly can't tell: "card": "unclear" with "choices" (likely
  project names, best first).
- A project that does not exist yet: "card": "new" and "project": the name he used
  (the folder name when he says one: "name that folder streaming" -> "streaming").
- A correction of an earlier message ("no wait, I meant the email one", "that was for
  Atlas, not Vega"): add "pull_back": [{{"message": <earlier id>, "folder": "<wrong
  folder>"}}] (the folder that earlier message went to; a crew name tells you which)
  and a piece for the right project with their words from the earlier message.
- Something they already said in an earlier message, said again: do NOT make a piece for
  it; add "repeats": [{{"message": <earlier id>, "text": "<their words in THIS message>"}}].

Example messages and where they belong:
- "vega blue harbor" with a link -> Blue Harbor only.
- "for acme business i need a few tips to choose from for a customer message" ->
  acme-business only.
- "still at 6?", "?", "ok what now", "Yes restart" -> here.
- "What do you mean? Blue Harbor stays out of it. We can still do stuff with Blue Harbor." ->
  here (they answer the bot), nothing for Blue Harbor.
- "No, that was for Atlas. That wasn't for Vega." right after a message that went to
  here and blue-harbor -> pull_back that message from blue-harbor's folder; their words from it
  go "here".
- "ok clear the cards from acme gaming ... and then we are done with acme
  business, send the message" -> Acme-gaming and acme-business.

Answer shape:
{{"pieces": [{{"project": "<name>", "folder": "<folder or here>", "text": "<their words>",
  "summary": "<one plain sentence: what he wants>", "card": null, "choices": [],
  "small": false}}], "pull_back": [], "repeats": []}}
"""


def _crew(folder: str, crews: Mapping[str, str] | None) -> str:
    word = (crews or {}).get(os.path.basename(os.path.normpath(folder or "")).lower(), "")
    return word.strip().capitalize()


def build_prompt(
    intake: Intake,
    context: list[tuple[Intake, list[Piece]]],
    projects: list[Project],
    *,
    here: str | None,
    crews: Mapping[str, str] | None = None,
    handled: Sequence[str] = (),
    part: tuple[int, int] | None = None,
    around: tuple[str, str] | None = None,
    owners: Sequence[str] = (),
) -> str:
    """``crews``: lowercase folder name -> crew word (The owner addresses projects by it).
    ``handled``: their words for card answers the fixed rules already wrote (left out).
    ``owners``: "q1681 = blockcraft character design (folder)" per card he said (q1693 A).
    ``part``/``around``: one part of a long message (k, n) and the parts right before
    and after it, for context; each earlier message is then cut short too."""

    def named(p: Project) -> str:
        word = _crew(p.folder, crews)
        return f"{p.name} ({word})" if word and f"({word})" not in p.name else p.name

    listed = "\n".join(f"- {named(p)} = {p.folder}" for p in projects[:MAX_PROJECTS_IN_PROMPT])
    words = {_crew(f.strip(), crews) for f in (here or "").split(",")} - {""}
    first = ULTRAPLAN_LABEL.capitalize()  # Ultraplan's own word leads (Atlas)
    here_word = ", ".join(sorted(words, key=lambda w: (w != first, w)))
    lines: list[str] = []
    for earlier, pieces in context:
        went = ", ".join(
            f"{p.project} ({p.folder})" for p in pieces if p.kind in (SEND, HERE, CARD)
        )
        said = earlier.text
        if part and len(said) > EARLIER_CHARS_IN_PART:
            said = said[:EARLIER_CHARS_IN_PART].rstrip() + " … (cut short)"
        lines.append(f"[id {earlier.id}] {said}\n  -> {went or 'not sorted yet'}")
    before, after = around or ("", "")
    return _PROMPT.format(
        summary_chars=SUMMARY_CHARS,
        projects=listed or "- (none listed)",
        here=(f"- here ({here_word}) = {here}" if here_word else f"- here = {here}")
        if here
        else "- here",
        context="\n".join(lines) or "(none)",
        intake_id=(
            f"{intake.id}, part {part[0]} of {part[1]} of one long message; the other parts "
            "are sorted on their own"
            if part
            else intake.id
        ),
        text=intake.text,
        around=(
            "\nTHE TALK AROUND YOUR PART, for context only (their message is long, so each "
            "part has its own sorter; what he says just before and after tells you which "
            "project a sentence of your part is about, but copy words ONLY from your part "
            "below):\n"
            + (f"Just before your part: {before}\n" if before else "")
            + (f"Just after your part: {after}\n" if after else "")
            if part and (before or after)
            else ""
        ),
        handled=(
            "\nCard answers in it already written on the Deck (leave these words out):\n"
            + "\n".join(f'- "{words}"' for words in handled)
            + "\n"
            if handled
            else ""
        ),
        owners=(
            "\nCard owners (the project whose Deck tab holds each card he said):\n"
            + "\n".join(f"- {line}" for line in owners)
            + "\n"
            if owners
            else ""
        ),
    )


def is_here_folder(folder: str, here: set[str] | frozenset[str]) -> bool:
    """Is ``folder`` the bot's own (its repo, or the folder Ultraplan sits in)?

    ``here`` holds absolute paths (matched exactly) and bare folder names (matched by
    the folder's last part, any case). Such a piece is bot talk, handled in the
    Ultraplan chat; it is never sent to, or opens, another chat (The owner, 5 Dec).
    """
    if not folder or folder == "here" or not here:
        return False
    norm = os.path.normpath(os.path.expanduser(folder))
    name = os.path.basename(norm).lower()
    for item in here:
        if os.path.isabs(item):
            if os.path.normpath(item) == norm:
                return True
        elif item.strip().lower() == name:
            return True
    return False


def _json_from(reply: str) -> dict[str, Any]:
    text = (reply or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-z]*\s*|\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise SortError("the sorter gave no JSON")
    try:
        data = json.loads(text[start : end + 1])
    except ValueError as exc:
        raise SortError("the sorter's JSON did not parse") from exc
    if not isinstance(data, dict):
        raise SortError("the sorter's JSON is not an object")
    return data


def _folder_named(name: str, projects: list[Project] | None) -> str | None:
    """A folder the sorter gave by name ("blue-harbor", "Blue Harbor"), if one project fits."""
    want = re.sub(r"[^a-z0-9]+", "", name.lower())
    if not want or not projects:
        return None
    hits = {
        os.path.normpath(p.folder)
        for p in projects
        if want
        in (
            re.sub(r"[^a-z0-9]+", "", os.path.basename(os.path.normpath(p.folder)).lower()),
            re.sub(r"[^a-z0-9]+", "", p.name.lower()),
        )
    }
    return hits.pop() if len(hits) == 1 else None


def parse_reply(
    reply: str,
    *,
    intake: Intake,
    sources: list[Intake],
    known: dict[int, list[Piece]],
    projects: list[Project] | None = None,
    lenient: bool = False,
) -> Sorted:
    """Check a sorter's answer: shape, word for word, corrections only of messages it saw.

    ``projects``: a folder given by name instead of path is looked up there (a name no
    project has becomes a which-project card). ``lenient`` (the last try): a piece that
    is not their words is dropped and named in ``dropped`` instead of failing the whole
    message, and two pieces for one project are joined."""
    data = _json_from(reply)
    raw = data.get("pieces") or []
    if not isinstance(raw, list) or len(raw) > MAX_PIECES:
        raise SortError(f"pieces must be a list of at most {MAX_PIECES}")
    texts = [s.text for s in sources] + [intake.text]
    pieces: list[dict[str, Any]] = []
    seen: dict[str, dict[str, Any]] = {}
    dropped: list[str] = []
    for item in raw:
        if not isinstance(item, dict):
            raise SortError("every piece must be an object")
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        missing = missing_excerpts(text, texts)
        if missing:
            if lenient:
                dropped.append(str(item.get("project") or item.get("folder") or "a project"))
                continue
            raise SortError(f"not their exact words: {missing[0][:80]!r}")
        card = item.get("card") or None
        if card is not None and card not in CARD_KINDS:
            raise SortError("card must be unclear or new")
        folder = str(item.get("folder") or "").strip()
        if card is None and not folder:
            raise SortError("a piece needs a folder")
        choices = item.get("choices") or []
        if folder and folder != "here":
            path = os.path.normpath(os.path.expanduser(folder))
            if not os.path.isabs(path):
                if projects is None:
                    raise SortError("folder must be an absolute path")
                found = _folder_named(folder, projects)
                if found is None:
                    # A name no project has: asked on the Deck, never the whole message lost.
                    card = card or "unclear"
                    choices = [folder]
                    path = ""
                else:
                    path = found
            folder = path
        key = folder or f"card:{len(pieces)}"
        summary = clean_summary(item.get("summary"))
        if key in seen:
            if not lenient:
                raise SortError("one piece per project")
            seen[key]["text"] += "\n…\n" + text
            seen[key]["summary"] = _both_summaries(seen[key]["summary"], summary)
            continue
        pieces.append(
            {
                "project": " ".join(str(item.get("project") or "").split())[:80],
                "folder": folder,
                "text": text,
                "card": card,
                "choices": [str(c)[:80] for c in choices if isinstance(c, str)][:5]
                if isinstance(choices, list)
                else [],
                "small": item.get("small") is True,
                "summary": summary,
            }
        )
        seen[key] = pieces[-1]
    pull_back: list[dict[str, Any]] = []
    for item in data.get("pull_back") or []:
        if not isinstance(item, dict):
            continue
        try:
            earlier = int(item.get("message"))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            continue
        folder = os.path.normpath(os.path.expanduser(str(item.get("folder") or "")))
        # A message not sorted when the sorter looked is checked again after its sort.
        if earlier in known and (
            not known[earlier] or any(p.folder == folder for p in known[earlier])
        ):
            pull_back.append({"message": earlier, "folder": folder})
    repeats: list[dict[str, Any]] = []
    for item in data.get("repeats") or []:
        if not isinstance(item, dict):
            continue
        try:
            earlier = int(item.get("message"))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            continue
        text = str(item.get("text") or "").strip() or intake.text
        if earlier in known:
            repeats.append({"message": earlier, "text": text})
    out = Sorted(pieces, pull_back, repeats)
    if dropped:
        out.rest = [intake.text]
        out.dropped = dropped
    return out


# -- the lane ---------------------------------------------------------------------


class Poster(Protocol):
    """How pieces reach a project (a worker or its main chat) and how to find them.

    ``prepare`` names the place (which chat, and a point in time before any post)
    and is saved before the first post; ``find`` must then look at EVERYTHING in
    that place since that point, so "not found" really means "never posted"; ``post``
    must be one atomic post that the place itself refuses to take twice (Discord: one
    message with the piece id as its enforced nonce).
    """

    async def prepare(self, piece: Piece) -> dict[str, Any]:
        """Where ``piece`` goes and since when to look (may open the project's chat)."""
        ...

    async def find(self, piece: Piece, place: dict[str, Any]) -> str | None:
        """The receipt of an earlier post of ``piece`` in ``place``, or None."""
        ...

    async def post(self, piece: Piece, place: dict[str, Any]) -> str:
        """Post ``piece`` once (an undo piece: interrupt the work); returns a receipt."""
        ...


#: ``sort(prompt) -> reply text`` (one Opus run).
SortFn = Callable[[str], Awaitable[str]]
#: ``say(text, reply_to)`` posts one plain line in Ultraplan.
SayFn = Callable[[str, int | None], Awaitable[None]]
#: ``projects()`` -> the catalog the sorter picks from.
ProjectsFn = Callable[[], Awaitable[list[Project]]]
#: ``crews()`` -> lowercase folder name -> crew word, shown next to project names.
CrewsFn = Callable[[], Awaitable[Mapping[str, str]]]
#: ``here_folders()`` -> the bot's own folders (paths or bare names), never projects.
HereFn = Callable[[], Awaitable[set[str]]]
#: ``answers(intake)`` -> (lines to say, their words for each card answer written): the
#: fixed rules' turn with the message (``answers_inside``; it writes only from a message
#: that is nothing but card answers).
AnswersFn = Callable[[Intake], Awaitable[tuple[list[str], list[str]]]]
#: ``card_tabs("q605")`` -> [(the tab's project folder, the card's status)] on the Deck.
CardTabsFn = Callable[[str], Awaitable[list[tuple[str, str]]]]

#: He leaves the folder to the bot ("put it in whatever folder you think").
_YOU_PICK = re.compile(
    r"\b(?:whatever|whichever|any|which(?:ever)?) (?:folder|project)(?: you think)?\b|"
    r"\byou (?:pick|choose|decide)\b|\bi don'?t know (?:what|which) folder\b|"
    r"\bput it (?:wherever|anywhere)\b",
    re.IGNORECASE,
)
#: He asks for a new folder in so many words ("let's make a folder... name that folder
#: streaming", "Put this idea in a folder called skit", "Can we make a folder Bellatrix").
_MAKE_FOLDER = re.compile(
    r"\b(?:make|create|start|set up|open)\s+(?:me\s+)?(?:a|the|another)\s+(?:new\s+)?"
    r"(?:folder|project)\b|\bname (?:that|the|this|it|the new) folder\b|"
    r"\bput (?:this|it|that)(?: idea)? in a (?:new )?folder\b|\ba (?:new )?folder "
    r"(?:called|named)\b",
    re.IGNORECASE,
)
_HOLD_FOLDER = re.compile(
    r"\b(?:not now|not yet|hold off|later|never ?mind|"
    r"(?:don'?t|do not) (?:make|start|create))\b",
    re.IGNORECASE,
)


def wants_new_folder(text: str, name: str) -> bool:
    """He asked for a folder by name, so a yes card would only make them say it twice
    (q601/q602): the folder name must be in their words, and nothing holds it back."""
    joined = re.sub(r"[^a-z0-9]+", "", (text or "").lower())
    wanted = re.sub(r"[^a-z0-9]+", "", (name or "").lower())
    return (
        bool(wanted)
        and wanted in joined
        and bool(_MAKE_FOLDER.search(text or ""))
        and not _HOLD_FOLDER.search(text or "")
    )


_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+")
#: Heads the words sent to the Ultraplan chat for a number that names a card.
POSSIBLE_ANSWER = "possible card answer ({cards}): check the card and save it if he answered"


def split_long(text: str, limit: int = LONG_CHARS) -> list[str]:
    """Their message in parts of about ``limit`` characters, cut only between sentences
    (or, in a sentence with no stop that long, between words). Short: one part."""
    if len(text) <= limit:
        return [text]
    parts: list[str] = []
    current = ""
    for sentence in _SENTENCE_END.split(text.strip()):
        while len(sentence) > limit:  # no full stop for that long: cut at a space
            cut = sentence.rfind(" ", 0, limit)
            cut = cut if cut > 0 else limit
            if current:
                parts.append(current)
                current = ""
            parts.append(sentence[:cut].strip())
            sentence = sentence[cut:].strip()
        if current and len(current) + 1 + len(sentence) > limit:
            parts.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        parts.append(current)
    if len(parts) > MAX_PARTS:
        parts = [*parts[: MAX_PARTS - 1], " ".join(parts[MAX_PARTS - 1 :])]
    return parts


def parts_around(parts: Sequence[str], i: int) -> tuple[str, str]:
    """The parts right before and after part ``i`` ("" at either end): all a part's
    sorter sees of the rest of their message, so no sorter gets a huge message."""
    before = parts[i - 1] if i > 0 else ""
    after = parts[i + 1] if i + 1 < len(parts) else ""
    return before, after


def _plain(text: str) -> str:
    """For "does a piece hold this sentence": case, curly quotes and spacing aside."""
    flat = text.lower().translate(str.maketrans("\u2018\u2019\u201c\u201d", "''\"\""))
    return " ".join(flat.split())


def leftovers(text: str, held: Sequence[str]) -> list[str]:
    """Their sentences that no piece in ``held`` holds, as runs of sentences that sat
    together, in their order (a run said again is kept once)."""
    pieces = [_plain(h) for h in held]
    runs: list[str] = []
    run: list[str] = []
    for sentence in _SENTENCE_END.split(text.strip()):
        if sentence and not any(_plain(sentence) in p for p in pieces):
            run.append(sentence)
        elif run:
            runs.append(" ".join(run))
            run = []
    if run:
        runs.append(" ".join(run))
    return list(dict.fromkeys(runs))


#: Heads the sentences of a long message no project's piece holds, sent to Atlas.
LEFTOVER = (
    "the rest of their long message (sorted in parts; no project's piece holds these words): "
    "answer what asks the bot, pass on with /api/ultraplan/route any words that ask a "
    "project for work; chit-chat needs nothing"
)


def _both_summaries(first: str, second: str) -> str:
    """One summary for two joined pieces: both when they fit on one line, else the first."""
    if not first or not second:
        return first or second
    both = f"{first} {second}"
    return both if len(both) <= SUMMARY_CHARS else first


def _join(a: Sorted, b: Sorted) -> Sorted:
    """Two parts' sorts as one: pieces for the same project joined in their order."""
    pieces = [dict(p) for p in a.pieces]
    by_folder = {p["folder"]: p for p in pieces if p["folder"]}
    for item in b.pieces:
        same = by_folder.get(item["folder"]) if item["folder"] else None
        if same is not None:
            same["text"] += "\n…\n" + item["text"]
            same["small"] = same["small"] and item["small"]
            same["summary"] = _both_summaries(
                str(same.get("summary") or ""), str(item.get("summary") or "")
            )
        else:
            pieces.append(dict(item))
            if item["folder"]:
                by_folder[item["folder"]] = pieces[-1]
    out = Sorted(
        pieces,
        [*a.pull_back, *b.pull_back],
        [*a.repeats, *b.repeats],
        allowed=a.allowed | b.allowed,
        here=a.here | b.here,
        projects=a.projects or b.projects,
        crews=a.crews or b.crews,
        rest=[*a.rest, *b.rest],
        dropped=[*a.dropped, *b.dropped],
    )
    return out


def _spoken_names(project: Project, crews: Mapping[str, str]) -> set[str]:
    """How he says a project: its folder name in words, its name, its crew word."""
    base = os.path.basename(os.path.normpath(project.folder)).lower()
    names = {re.sub(r"[-_]+", " ", base).strip(), project.name.lower().strip()}
    crew = (crews or {}).get(base, "").strip().lower()
    if crew:
        names.add(crew)
    return {n for n in names if len(n) >= 4}


def _named_in(text: str, name: str) -> bool:
    pattern = r"\b" + r"\s+".join(re.escape(w) for w in name.split()) + r"\b"
    return re.search(pattern, text, re.IGNORECASE) is not None


def _squashed(text: str) -> str:
    return " ".join(text.split())


def _sentence_around(text: str, start: int, end: int) -> str:
    """Their whole sentence around ``text[start:end]``."""
    lo = 0
    for stop in _SENTENCE_END.finditer(text, 0, start):
        lo = stop.end()
    stop = _SENTENCE_END.search(text, end)
    return text[lo : stop.start() if stop is not None else len(text)].strip()


# -- card numbers go to the chat that owns the card (q1693 A) -----------------------

#: One card's words as its owner's chat gets them (their words after the colon).
CARD_ANSWER = "card answer for {cards}: {words}"


@dataclass(frozen=True)
class CardOwner:
    """A card number he said, their words about it and the chat that owns the card."""

    cards: tuple[str, ...]
    #: The owning tab's project folder, or ``"here"`` (the bot's own tab, the Ultraplan
    #: tab, a card on two tabs, a tab whose folder is gone): Atlas.
    folder: str
    start: int  #: their words about the card: ``text[start:end]``
    end: int


def owner_of(where: Sequence[tuple[str, str]], here: set[str] | frozenset[str]) -> str | None:
    """The chat that owns a card on these tabs ``[(folder, status)]``; ``None`` = no
    such card. The bot's own tab and the Ultraplan tab are Atlas ("here"), and so is a
    card that sits on two tabs (nobody can tell which) or on a tab whose folder is gone."""
    folders = {os.path.normpath(os.path.expanduser(f)) for f, _ in where if f}
    if not folders:
        return None
    if len(folders) > 1:
        return "here"
    (folder,) = folders
    if folder == "here" or is_here_folder(folder, here) or not os.path.isdir(folder):
        return "here"
    return folder


def card_owners(
    text: str,
    tabs_of: Callable[[str], Sequence[tuple[str, str]]],
    here: set[str] | frozenset[str],
    *,
    allowed: set[str] | frozenset[str] | None = None,
) -> list[CardOwner]:
    """Every card number in their words that is surely a card (``spoken_cards.Clause.sure``)
    and the chat that owns it, by lookup on the Deck (``tabs_of(card)`` -> its tabs). No
    model: the sorter only sorts the talk around it (q1693 A). ``allowed``: the project
    folders the sorter is shown; a tab for any other folder goes to Atlas, so a piece
    never opens a chat for a folder that is no project on the list (as before)."""

    def exists(card: str) -> bool:
        return bool(tabs_of(card))

    out: list[CardOwner] = []
    for clause in spoken_cards.clauses(text, exists=exists):
        if not clause.sure or clause.end <= clause.start:
            continue
        where = [w for card in clause.cards for w in tabs_of(card)]
        owners = {owner_of(tabs_of(card), here) for card in clause.cards} - {None}
        folder = owner_of(where, here) if len(owners) == 1 else "here"
        if folder not in (None, "here") and allowed is not None and folder not in allowed:
            folder = "here"
        if folder is not None:
            out.append(CardOwner(clause.cards, folder, clause.start, clause.end))
    return out


def _alnum(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def add_owner_pieces(
    intake_id: int,
    text: str,
    out: list[Piece],
    owners: Sequence[CardOwner],
    *,
    names: Mapping[str, str] | None = None,
    written: Sequence[str] = (),
) -> list[CardOwner]:
    """Give every card's words to the chat that owns the card, unless that chat's piece
    holds them already (another chat holding them is not enough: 115 card numbers went
    only to the wrong chat by 12 Dec). Added to the owner's piece, or one new piece for
    it; Atlas's when the owner is "here". ``written``: their words for answers the fixed
    rules already saved (left out). Returns the cards added."""
    added: list[CardOwner] = []
    saved = [_alnum(w) for w in written]
    for owner in owners:
        words = text[owner.start : owner.end].strip()
        number = _alnum(words)
        if not number or any(number in w or w in number for w in saved if w):
            continue

        def owns(p: Piece, folder: str = owner.folder) -> bool:
            if folder == "here":
                return p.kind == HERE
            return p.kind == SEND and os.path.normpath(p.folder) == folder

        mine = [p for p in out if owns(p)]
        if any(number in _alnum(p.text) for p in mine):
            continue
        line = CARD_ANSWER.format(cards=" or ".join(owner.cards), words=words)
        if mine:
            mine[0].text += "\n…\n" + line
            mine[0].extra.setdefault("cards", []).extend(owner.cards)
        elif owner.folder == "here":
            out.append(Piece(intake_id, 0, HERE, "here", "here", line, {"cards": [*owner.cards]}))
        else:
            name = (names or {}).get(owner.folder) or os.path.basename(owner.folder)
            extra = {"small": True, "cards": [*owner.cards]}
            out.append(Piece(intake_id, 0, SEND, name, owner.folder, line, extra))
        added.append(owner)
    whole = next((p for p in out if p.kind == HERE and p.extra.get("whole")), None)
    if whole is not None:
        # Atlas gets the whole message: he is told which card's words went where already.
        sent = list(whole.extra.get("sent") or [])
        for owner in added:
            if owner.folder != "here":
                name = (names or {}).get(owner.folder) or os.path.basename(owner.folder)
                sent.append(f"{name} (card {' or '.join(owner.cards)})")
        whole.extra["sent"] = list(dict.fromkeys(sent))
    return added


def owner_lines(owners: Sequence[CardOwner], projects: Sequence[Project]) -> list[str]:
    """ "q1681 = blockcraft character design (/home/.../blockcraft-character-design)" per card,
    for the sorter's prompt."""
    names = {os.path.normpath(p.folder): p.name for p in projects}
    lines: list[str] = []
    for owner in owners:
        for card in owner.cards:
            if owner.folder == "here":
                lines.append(f"{card} = here (the bot's own tab)")
            else:
                name = names.get(owner.folder) or os.path.basename(owner.folder)
                lines.append(f"{card} = {name} ({owner.folder})")
    return list(dict.fromkeys(lines))


class SorterLane:
    """Takes messages, sorts each in its own task (lane-limited), posts in their order."""

    def __init__(
        self,
        store: SorterStore,
        *,
        sort: SortFn,
        poster: Poster,
        say: SayFn,
        projects: ProjectsFn,
        here: str | None = None,
        size: int | None = None,
        sort_timeout: float = SORT_TIMEOUT,
        post_backoff: tuple[float, ...] = POST_BACKOFF,
        crews: CrewsFn | None = None,
        here_folders: HereFn | None = None,
        history: RoutingHistory | None = None,
        answers: AnswersFn | None = None,
        card_tabs: CardTabsFn | None = None,
    ) -> None:
        self.store = store
        #: Where a card he names sits; ``None`` = the live fixed rules' Deck, if on.
        self._card_tabs = card_tabs
        #: The fixed rules' turn with a message; ``None`` = the live fixed rules, if on.
        self._answers = answers
        #: Intake id -> their words for card answers already written (left out of pieces).
        self._handled: dict[int, list[str]] = {}
        #: Intake id -> the card numbers in it and the chats owning them (q1693 A).
        self._owners: dict[int, list[CardOwner]] = {}
        #: Card -> (when looked up, its tabs): see :data:`TABS_MEMO_SECONDS`.
        self._tabs_memo: dict[str, tuple[float, list[tuple[str, str]]]] = {}
        #: the owner's history (6 Dec): every message, what was decided, corrections.
        self.history = history
        self._here_folders = here_folders
        self._crews = crews
        self._sort = sort
        self.poster = poster
        self._say = say
        self._projects = projects
        self.here = here
        self.size = size or lane_size()
        self.lane = asyncio.Semaphore(self.size)
        self.sort_timeout = sort_timeout
        self.post_backoff = post_backoff
        self._changed = asyncio.Condition()
        self._tasks: set[asyncio.Task[Any]] = set()
        self._pumps: dict[str, asyncio.Task[None]] = {}
        #: Started/finished sorts, for tests and status ("3 sorting").
        self.running = 0
        self.peak = 0

    # -- in ----------------------------------------------------------------------

    def take(self, intake: Intake) -> bool:
        """Start sorting a message now; ``False`` when its id was seen before."""
        if not self.store.add(intake):
            return False
        self._spawn(self._sort_one(intake))
        return True

    def resume(self) -> int:
        """After a restart: sort every saved, unsorted message and post every piece left.
        Returns how many messages are sorted again."""
        ids = self.store.unsorted()
        for intake_id in ids:
            found = self.store.intake(intake_id)
            if found is not None:
                self._spawn(self._sort_one(found[0]))
        for folder in self.store.open_folders():
            self._kick(folder)
        for intake_id in self.store.unlined(time.time() - LINE_CATCH_UP):
            self._spawn(self._line(intake_id))
        return len(ids)

    async def drain(self) -> None:
        """Wait until every sort and post started so far is done (tests, shutdown)."""
        while True:
            pending = [t for t in (*self._tasks, *self._pumps.values()) if not t.done()]
            if not pending:
                return
            await asyncio.gather(*pending, return_exceptions=True)

    async def stop(self) -> None:
        for task in [*self._tasks, *self._pumps.values()]:
            task.cancel()
        await asyncio.gather(*self._tasks, *self._pumps.values(), return_exceptions=True)

    def _spawn(self, coro: Awaitable[Any]) -> None:
        task = asyncio.ensure_future(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _notify(self) -> None:
        async with self._changed:
            self._changed.notify_all()

    async def _wait_change(self, timeout: float) -> None:
        async with self._changed:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._changed.wait(), timeout)

    # -- sorting -----------------------------------------------------------------

    async def _sort_one(self, intake: Intake) -> None:
        frozen: list[Piece] = []
        try:
            if leans_on_previous(intake.text):
                await self._wait_sorted(self._earlier(intake))
            await self._card_answers(intake)
            self._owners[intake.id] = await self._owners_in(intake.text)
            # The owner 12 Dec: their card answers are saved on their cards now, beside the sort,
            # and always before any piece is made or sent (card_answer_save).
            saving = asyncio.ensure_future(
                card_answer_save.save_now(intake.text, self._owners[intake.id])
            )
            sorted_, error = None, "no answer"
            tries, waited = 0, False
            while tries < SORT_TRIES:
                tries += 1
                try:
                    sorted_, unsorted = await self._run_sort(intake, lenient=tries == SORT_TRIES)
                except (SortError, TimeoutError) as exc:
                    error = str(exc) or type(exc).__name__
                    logger.warning("Ultraplan sorter for %s: %s", intake.id, error)
                    continue
                except Exception as exc:
                    error = str(exc) or type(exc).__name__
                    logger.exception("Ultraplan sorter for %s failed", intake.id)
                    continue
                late = [int(p["message"]) for p in sorted_.pull_back if p["message"] in unsorted]
                if late and not waited:
                    # A correction of a message that was still being sorted: wait for
                    # it, then sort again with where it went (never a silent drop).
                    await self._wait_sorted(late)
                    sorted_, waited, tries = None, True, tries - 1
                    continue
                break
            await saving
            if sorted_ is None:
                # Never dropped (The owner, 5 Dec): the whole message, unchanged, goes to the
                # Ultraplan chat as bot talk, which answers them and can pass it on.
                logger.warning("Ultraplan sorter gave up on %s (%s): sent whole", intake.id, error)
                whole = Piece(intake.id, 0, HERE, "here", "here", intake.text, {"whole": True})
                planned = [whole]
                # Its card numbers still reach the chats owning those cards (q1693 A).
                if await self._route_cards(intake, planned, await self._project_names()):
                    crews = await self._crew_words()
                    line = lambda planned, c=crews: self.line_for(planned, crews=c)  # noqa: E731
                else:
                    planned = [Piece(intake.id, 0, HERE, "here", "here", intake.text)]
                    line = lambda _planned: GAVE_UP_LINE  # noqa: E731
                frozen = self.store.freeze(intake.id, planned, [], line=line)
            else:
                pieces = await self._plan(intake, sorted_)
                crews = await self._crew_words()
                frozen = self.store.freeze(
                    intake.id,
                    pieces,
                    [(int(p["message"]), str(p["folder"])) for p in sorted_.pull_back],
                    line=lambda planned, s=sorted_, c=crews: self.line_for(planned, s, crews=c),
                )
            self._remember(intake, frozen, sorted_)
            await self._line(intake.id)
        finally:
            self._handled.pop(intake.id, None)
            self._owners.pop(intake.id, None)
            await self._notify()
        for folder in dict.fromkeys(p.folder for p in frozen if p.state in (TODO, SENDING)):
            self._kick(folder)

    async def _card_answers(self, intake: Intake) -> None:
        """The fixed rules' turn: a message that is nothing but spoken card answers
        ("Six twenty seven, yes.") is written first and said; the sorter then leaves
        those words out. From a longer message they write nothing (the answers in it
        are passed on: :meth:`_keep_card_answers`)."""
        try:
            if self._answers is not None:
                lines, handled = await self._answers(intake)
            else:
                rules = ultraplan_rules.current()
                if rules is None:
                    return
                inside = await rules.answers_inside(intake.text, key=str(intake.id))
                lines, handled = inside.lines, inside.handled
        except Exception:
            logger.warning(
                "Ultraplan sorter: card answers in %s not read", intake.id, exc_info=True
            )
            return
        self._handled[intake.id] = list(handled)
        if lines:
            # The ledger (fix G) shows them beside the message's pieces.
            self.store.set_note(intake.id, "card answers: " + "; ".join(lines))
            try:
                await self._say("\n".join(lines), intake.id)
            except Exception:
                logger.warning("Ultraplan sorter: card lines for %s not posted", intake.id)

    def _remember(self, intake: Intake, frozen: list[Piece], sorted_: Sorted | None) -> None:
        """Save the message, what was decided and any correction to the owner's history."""
        if self.history is None:
            return
        self.history.note_sorted(
            intake_id=intake.id,
            said_at=intake.said_at,
            text=intake.text,
            pieces=frozen,
            line=self.store.line_of(intake.id),
            failed=sorted_ is None,
        )
        if sorted_ is None:
            return
        to = list(dict.fromkeys(p.folder for p in frozen if p.kind in (SEND, HERE)))
        for item in sorted_.pull_back:
            self.history.note_correction(
                int(item["message"]),
                from_folder=str(item["folder"]),
                to=to,
                by=intake.id,
                how="sorter",
            )

    def _earlier(self, intake: Intake) -> list[int]:
        since = intake.said_at - CONTEXT_SECONDS
        return [s.id for s in self.store.recent(intake.id, limit=CONTEXT_MESSAGES, since=since)]

    async def _wait_sorted(self, ids: list[int]) -> None:
        """Wait until these messages are sorted (or failed). Each sort is bounded by its
        own timeout and tries, so this always ends; it is never cut short."""
        while not all(self.store.is_sorted(i) for i in ids):
            await self._wait_change(1.0)

    async def _run_sort(self, intake: Intake, *, lenient: bool = False) -> tuple[Sorted, set[int]]:
        """One message's sort. A long one is cut into parts at sentence ends, each part
        sorted side by side (each with its own tries), and their pieces joined per
        project; a part that still fails goes to the Ultraplan chat whole."""
        by_crew = await self._by_crew_name(intake)
        if by_crew is not None:
            return by_crew, set()
        parts = split_long(intake.text)
        if len(parts) == 1:
            return await self._sort_text(intake, lenient=lenient)
        results = await asyncio.gather(
            *(
                self._sort_part(intake, part, k, len(parts), parts_around(parts, k - 1))
                for k, part in enumerate(parts, 1)
            )
        )
        unsorted: set[int] = set()
        merged: Sorted | None = None
        for part, (sorted_, part_unsorted) in zip(parts, results, strict=True):
            unsorted |= part_unsorted
            if sorted_ is None:
                sorted_ = Sorted([], rest=[part])
            merged = sorted_ if merged is None else _join(merged, sorted_)
        assert merged is not None
        merged.parts = len(parts)
        return merged, unsorted

    async def _by_crew_name(self, intake: Intake) -> Sorted | None:
        """q376 A (``CCDB_ULTRAPLAN_CREW_ROUTING``): a message that starts with a
        project's crew name goes there by fixed rule, no sorter call
        (``ultraplan_rules.crew_pieces``); ``None`` = unclear, the sorter's turn."""
        if not ultraplan_rules.crew_routing_enabled():
            return None
        here_set = await self._here_set()
        projects = [p for p in await self._projects() if not is_here_folder(p.folder, here_set)]
        crews = await self._crew_words()
        since = intake.said_at - CONTEXT_SECONDS
        recent = self.store.recent(intake.id, limit=CONTEXT_MESSAGES, since=since)
        cards = {c for c in spoken_cards.numbers(intake.text) if await self._tabs_of(c)}
        pieces = ultraplan_rules.crew_pieces(
            intake.text,
            projects,
            crews,
            recent=[s.text for s in recent],
            on_deck=cards.__contains__,
        )
        if pieces is None:
            return None
        logger.info("Ultraplan: message %s routed by crew name", intake.id)
        return Sorted(
            pieces,
            allowed={os.path.normpath(p.folder) for p in projects},
            here=here_set,
            projects=projects,
            crews=crews,
        )

    async def _sort_part(
        self, intake: Intake, part: str, k: int, n: int, around: tuple[str, str]
    ) -> tuple[Sorted | None, set[int]]:
        piece = Intake(intake.id, part, intake.said_at)
        for attempt in range(1, SORT_TRIES + 1):
            try:
                return await self._sort_text(
                    piece,
                    lenient=attempt == SORT_TRIES,
                    part=(k, n),
                    whole=intake.text,
                    around=around,
                )
            except (SortError, TimeoutError) as exc:
                logger.warning("Ultraplan sorter for %s part %d/%d: %s", intake.id, k, n, exc)
            except Exception:
                logger.exception("Ultraplan sorter for %s part %d/%d failed", intake.id, k, n)
        return None, set()

    async def _sort_text(
        self,
        intake: Intake,
        *,
        lenient: bool = False,
        part: tuple[int, int] | None = None,
        whole: str | None = None,
        around: tuple[str, str] | None = None,
    ) -> tuple[Sorted, set[int]]:
        """``whole``: their whole message when ``intake`` is one part of it (its card
        numbers are looked up in it); the sorter is shown only ``around`` it."""
        since = intake.said_at - CONTEXT_SECONDS
        sources = self.store.recent(intake.id, limit=CONTEXT_MESSAGES, since=since)
        unsorted = {s.id for s in sources if not self.store.is_sorted(s.id)}
        known = self.store.routed([s.id for s in sources])
        here_set = await self._here_set()
        projects = [p for p in await self._projects() if not is_here_folder(p.folder, here_set)]
        here_text = self.here or ", ".join(sorted(here_set)) or None
        crews = await self._crew_words()
        said = whole if whole is not None else intake.text
        owners = [
            o
            for o in self._owners.get(intake.id, ())
            if whole is None or said[o.start : o.end] in intake.text
        ]
        prompt = build_prompt(
            intake,
            [(s, known[s.id]) for s in sources],
            projects,
            here=here_text,
            crews=crews,
            handled=[
                w for w in self._handled.get(intake.id, ()) if whole is None or w in intake.text
            ],
            part=part,
            around=around,
            owners=owner_lines(owners, projects),
        )
        async with self.lane:
            self.running += 1
            self.peak = max(self.peak, self.running)
            try:
                reply = await asyncio.wait_for(self._sort(prompt), self.sort_timeout)
            finally:
                self.running -= 1
        sorted_ = parse_reply(
            reply, intake=intake, sources=sources, known=known, projects=projects, lenient=lenient
        )
        sorted_.allowed = {os.path.normpath(p.folder) for p in projects}
        sorted_.here = here_set
        sorted_.projects = projects
        sorted_.crews = crews
        return sorted_, unsorted

    async def _here_set(self) -> set[str]:
        if self._here_folders is None:
            return set()
        try:
            return {str(f) for f in await self._here_folders() if f}
        except Exception:
            logger.warning("Ultraplan sorter: the bot's own folders unreadable", exc_info=True)
            return set()

    async def _plan(self, intake: Intake, sorted_: Sorted) -> list[Piece]:
        out: list[Piece] = []
        for item in sorted_.pieces:
            folder, card = item["folder"], item["card"]
            if card is None and is_here_folder(folder, sorted_.here):
                folder = "here"  # the Discord Bot / Ultraplan's own folder: bot talk
            if card == "new":
                made = await self._make_project(item["project"], item["text"])
                if made is not None:
                    folder, card = made, None
                    item = {**item, "new": True}  # q318 A: started now, said in one line
            elif card is None and folder != "here" and not os.path.isdir(folder):
                card = "new"
            elif card is None and folder != "here" and folder not in sorted_.allowed:
                # Only projects from the list it was shown: anything else is asked.
                card = "unclear"
                item = {**item, "choices": [item["project"]] if item["project"] else []}
            if card == "unclear":
                # A project he clearly named never waits on a which-project card (B).
                clear = await self._clear_project(item, sorted_)
                if clear is not None:
                    folder, card = clear, None
                    names = {os.path.normpath(p.folder): p.name for p in sorted_.projects}
                    item = {**item, "project": names.get(clear, os.path.basename(clear))}
            if card == "new" and wants_new_folder(item["text"], item["project"]):
                item = {**item, "make": True}  # he asked for the folder: made, no card
            if folder == "here":
                out.append(Piece(intake.id, 0, HERE, "here", "here", item["text"]))
            elif card is not None:
                extra: dict[str, Any] = {"card": card, "choices": item["choices"]}
                if item.get("make"):
                    extra["make"] = True
                out.append(Piece(intake.id, 0, CARD, item["project"], "deck", item["text"], extra))
            else:
                name = item["project"] or os.path.basename(folder)
                facts: dict[str, Any] = {"small": item["small"]}
                summary = clean_summary(item.get("summary"))
                if summary and summary_enabled():
                    facts["summary"] = summary  # shown on top of their words (q412 A)
                if item.get("new"):
                    facts["new"] = True
                out.append(Piece(intake.id, 0, SEND, name, folder, item["text"], facts))
        for repeat in sorted_.repeats:
            out.append(
                Piece(
                    intake.id,
                    0,
                    REPEAT,
                    "said again",
                    "deck",
                    repeat["text"],
                    {"of": int(repeat["message"])},
                )
            )
        if sorted_.rest:
            # Never dropped: what no sorter could split goes to the Ultraplan chat whole,
            # which is told what already went where and passes the rest on.
            sent = sorted({p.project for p in out if p.kind == SEND})
            texts = [p.text for p in out if p.kind == HERE] + sorted_.rest
            out = [p for p in out if p.kind != HERE]
            extra = {"whole": True, "sent": sent, "dropped": sorted_.dropped}
            out.append(Piece(intake.id, 0, HERE, "here", "here", "\n…\n".join(texts), extra))
        if not out and not sorted_.pull_back:
            # Nothing for any project ("Yo"): he still gets an answer, from the Ultraplan chat.
            out.append(Piece(intake.id, 0, HERE, "here", "here", intake.text))
        await self._keep_card_answers(intake, sorted_, out)
        if sorted_.parts > 1:
            self._keep_leftovers(intake, out)
        return out

    def _keep_leftovers(self, intake: Intake, out: list[Piece]) -> None:
        """A long message sorted in parts loses no sentence (12 Dec): what no piece holds
        (chit-chat, or words a part's sorter could not place) goes to Atlas, who passes
        on any of it that asks a project for work. Card answers the fixed rules already
        wrote stay out."""
        written = [_plain(w) for w in self._handled.get(intake.id, ())]
        runs = [
            run
            for run in leftovers(intake.text, [p.text for p in out])
            if not any(_plain(run) in w for w in written if w)
        ]
        if not runs:
            return
        words = LEFTOVER + "\n" + "\n…\n".join(runs)
        here = next((p for p in out if p.kind == HERE), None)
        if here is None:
            out.append(Piece(intake.id, 0, HERE, "here", "here", words))
        else:
            here.text += "\n…\n" + words

    async def _card_talk(
        self, text: str, sorted_: Sorted
    ) -> tuple[list[tuple[spoken_cards.Spoken, str]], list[tuple[spoken_cards.Named, str, bool]]]:
        """What in their talk is about cards that are on the Deck, and where it belongs.

        First the card answers ("... Six twenty seven, yes. ..."), each with its place:
        the chat that owns the card (:func:`owner_of`, q1693 A), else the Ultraplan chat
        ("here": the bot's own or Ultraplan tab, two tabs). Then every other number that
        names a card, with the
        words after it ("Question one zero three two. A.": a full stop between them is
        no answer to the strict reader, but he answered a card), its place, and whether
        a card it names still waits on them.

        Nothing is written on a card here; this only says where their words belong."""
        tabs: dict[str, list[tuple[str, str]]] = {}
        for card in spoken_cards.numbers(text):
            tabs[card] = await self._tabs_of(card)

        def on_deck(card: str) -> bool:
            return bool(tabs.get(card))

        def place(card: str) -> str:
            # q1693 A: the chat that owns the card (the bot's own or Ultraplan tab: here),
            # when it is a project on the list (as before); else Atlas checks.
            owner = owner_of(tabs[card], sorted_.here) or "here"
            return owner if owner in sorted_.allowed else "here"

        def waits(card: str) -> bool:
            return any(status in ultraplan_rules.WAITING for _, status in tabs[card])

        # A number with no such card on the Deck is a number in their talk, nothing more.
        answers = [s for s in spoken_cards.in_talk(text, exists=on_deck) if on_deck(s.card)]
        named: list[tuple[spoken_cards.Named, str, bool]] = []
        for name in spoken_cards.named(text, exists=on_deck):
            if any(s.start <= name.start and name.end <= s.end for s in answers):
                continue  # read as an answer already
            places = {place(card) for card in name.cards}
            target = places.pop() if len(places) == 1 else "here"
            named.append((name, target, any(waits(card) for card in name.cards)))
        return [(s, place(s.card)) for s in answers], named

    async def _keep_card_answers(self, intake: Intake, sorted_: Sorted, out: list[Piece]) -> None:
        """A card answer inside a longer message is never left out (7 Dec 2026: the fixed
        rules save nothing from such a message, so the chat that reads it is the only
        way it gets answered). Where the sorter put its words in a piece for a chat,
        that chat reads them with the talk around them. Where it left them out as
        chit-chat, or only on a which-project card, the answer's sentence goes to the
        Ultraplan chat (Atlas), which answers Deck cards for every project.

        The same goes for a number that names a card when no answer is read next to it
        ("Question one zero three two. A."): the number and the words after it go to
        Atlas, marked as a possible answer to check, unless a chat already reads them.

        First of all (q1693 A, 12 Dec): every number that is surely a card goes to the
        chat that OWNS the card (:func:`add_owner_pieces`), whichever chat the sorter put
        it in; the net below is only for numbers that may be a time or a price."""
        written = list(self._handled.get(intake.id, ()))
        text = intake.text
        owners = self._owners.get(intake.id)
        if owners is None:
            owners = await self._owners_in(text)
        names = {os.path.normpath(p.folder): p.name for p in sorted_.projects}
        add_owner_pieces(intake.id, text, out, owners, names=names, written=written)

        def owned(lo: int, hi: int) -> bool:
            return any(o.start <= lo and hi <= o.end for o in owners) or any(
                lo <= o.start < hi for o in owners
            )

        def read_by_a_chat(lo: int, hi: int) -> bool:
            words = _squashed(text[lo:hi])
            return any(p.kind in (HERE, SEND) and words in _squashed(p.text) for p in out)

        def to_atlas(words: str) -> None:
            here = next((p for p in out if p.kind == HERE), None)
            if here is None:
                out.append(Piece(intake.id, 0, HERE, "here", "here", words))
            else:
                here.text += "\n…\n" + words

        answers, named = await self._card_talk(text, sorted_)
        for spoken, _ in answers:
            if spoken.said in written or read_by_a_chat(spoken.start, spoken.end):
                continue
            if owned(spoken.start, spoken.end):
                continue  # with the chat that owns its card already
            to_atlas(_sentence_around(text, spoken.start, spoken.end))
        for name, _, waiting in named:
            if owned(name.start, name.end):
                continue
            number = _squashed(text[name.start : name.end])
            if any(number in _squashed(said) for said in written):
                continue  # the fixed rules saved it
            if read_by_a_chat(name.start, name.upto):
                continue
            apart = read_by_a_chat(name.start, name.end) and read_by_a_chat(name.after, name.upto)
            if apart and not waiting:
                # Every word is with a chat ("... start at six forty." for one project,
                # the next sentence for another) and no card waits on that number.
                continue
            cards = " or ".join(name.cards)
            sentence = _sentence_around(text, name.start, name.upto)
            to_atlas(f"{POSSIBLE_ANSWER.format(cards=cards)}\n{sentence}")

    async def _clear_project(self, item: dict[str, Any], sorted_: Sorted) -> str | None:
        """The one project an "unclear" piece is clearly about ("here" for the bot), or
        ``None``: the card he answers in it ("six twenty seven, yes"), a card he names
        ("six oh five", "Question one zero three two. A."), the only offered choice he
        names ("blue harbor video"), or the first choice when he says "you pick"."""
        text = str(item.get("text") or "")
        # A card answer ("Six twenty seven, yes.") never waits on a which-project card:
        # it goes to its card's project, or to the Ultraplan chat when that can't be told.
        # So do words that name a card on the Deck, which may be an answer to it.
        answers, named = await self._card_talk(text, sorted_)
        targets = {target for _, target in answers} or {target for _, target, _ in named}
        if targets:
            return targets.pop() if len(targets) == 1 else "here"
        choices = [c for c in (self._choice_folder(c, sorted_) for c in item["choices"]) if c]
        by_folder = {os.path.normpath(p.folder): p for p in sorted_.projects}
        named_choices = [
            c
            for c in dict.fromkeys(choices)
            if c != "here"
            and c in by_folder
            and any(_named_in(text, n) for n in _spoken_names(by_folder[c], sorted_.crews))
        ]
        if len(named_choices) == 1:
            return named_choices[0]
        if choices and _YOU_PICK.search(text):
            return choices[0]
        return None

    @staticmethod
    def _choice_folder(choice: str, sorted_: Sorted) -> str | None:
        """A sorter's choice ("blue-harbor", "Blue Harbor", "here") as a folder it may use."""
        want = str(choice or "").strip()
        if not want:
            return None
        if want.lower() == "here" or is_here_folder(want, sorted_.here):
            return "here"
        norm = os.path.normpath(os.path.expanduser(want))
        if norm in sorted_.allowed:
            return norm
        for p in sorted_.projects:
            folder = os.path.normpath(p.folder)
            if folder in sorted_.allowed and want.lower() in (
                os.path.basename(folder).lower(),
                p.name.lower(),
            ):
                return folder
        return None

    async def _owners_in(self, text: str) -> list[CardOwner]:
        """The card numbers in their words and the chats owning them (Deck lookup)."""
        tabs = {card: await self._tabs_of(card) for card in spoken_cards.numbers(text)}
        if not any(tabs.values()):
            return []
        here = await self._here_set()
        allowed = set(await self._project_names())
        return card_owners(text, lambda card: tabs.get(card, []), here, allowed=allowed)

    async def _project_names(self) -> dict[str, str]:
        try:
            return {os.path.normpath(p.folder): p.name for p in await self._projects()}
        except Exception:
            logger.warning("Ultraplan sorter: project names unreadable", exc_info=True)
            return {}

    async def _route_cards(
        self, intake: Intake, out: list[Piece], names: Mapping[str, str]
    ) -> list[CardOwner]:
        """Every card number's words to the chat owning the card (q1693 A)."""
        owners = self._owners.get(intake.id)
        if owners is None:
            owners = await self._owners_in(intake.text)
        written = list(self._handled.get(intake.id, ()))
        return add_owner_pieces(intake.id, intake.text, out, owners, names=names, written=written)

    async def _tabs_of(self, card: str) -> list[tuple[str, str]]:
        """Where card *card* sits on the Deck and its status (empty when unknown)."""
        now = time.monotonic()
        kept = self._tabs_memo.get(card)
        if kept is not None and now - kept[0] < TABS_MEMO_SECONDS:
            return list(kept[1])
        try:
            if self._card_tabs is not None:
                found = list(await self._card_tabs(card))
            else:
                rules = ultraplan_rules.current()
                if rules is None or rules.cards is None:
                    return []
                hits = await asyncio.to_thread(rules.cards.find_card, card)
                found = [(h.folder, h.status) for h in hits]
            if len(self._tabs_memo) > 1000:
                self._tabs_memo.clear()
            self._tabs_memo[card] = (now, found)
            return list(found)
        except Exception:
            logger.warning("Ultraplan sorter: card %s not looked up", card, exc_info=True)
            return []

    async def _make_project(self, name: str, words: str) -> str | None:
        """q318 A: the new project's folder made now (git init + a short AGENTS.md, the
        yes card's start path); ``None`` = no root set or not made (a card instead)."""
        from .ultraplan_new_project import make_now

        try:
            return await asyncio.to_thread(make_now, name, words)
        except Exception:
            logger.warning("Ultraplan could not make the new project %r", name, exc_info=True)
            return None

    async def _crew_words(self) -> Mapping[str, str]:
        if self._crews is None:
            return {}
        try:
            return await self._crews()
        except Exception:
            logger.warning("Ultraplan sorter: crew words unreadable", exc_info=True)
            return {}

    @staticmethod
    def line_for(
        pieces: list[Piece],
        sorted_: Sorted | None = None,
        *,
        crews: Mapping[str, str] | None = None,
    ) -> str:
        """The one line under their message: where each piece went, each project with
        its crew word right next to it ("→ Blue Harbor (Vega)", the owner 5 Dec)."""

        def named(p: Piece) -> str:
            word = (crews or {}).get(os.path.basename(os.path.normpath(p.folder or "")).lower())
            word = (word or "").strip().capitalize()
            return f"{p.project} ({word})" if word and f"({word})" not in p.project else p.project

        from .ultraplan_new_project import STARTED_LINE

        started = [p.project for p in pieces if p.kind == SEND and p.extra.get("new")]
        names = list(
            dict.fromkeys(
                "the bot (here)"
                if p.kind == HERE
                else (f"{p.project} (new folder)" if p.kind == CARD else named(p))
                for p in pieces
                if (p.kind in (SEND, HERE) and not p.extra.get("new"))
                or (p.kind == CARD and p.extra.get("make"))
            )
        )
        parts: list[str] = []
        if names:
            parts.append("→ " + ", ".join(names))
        if started:
            parts.append(STARTED_LINE.format(name=", ".join(dict.fromkeys(started))))
        moved = [named(p) for p in pieces if p.kind == UNDO]
        if sorted_ is not None and sorted_.pull_back and not moved:
            moved = ["the wrong project (before it started)"]
        if moved:
            parts.append("↩ pulled back from " + ", ".join(dict.fromkeys(moved)))
        if any(p.kind == CARD and not p.extra.get("make") for p in pieces):
            parts.append("which project? card on the Deck")
        if any(p.kind == REPEAT for p in pieces):
            parts.append("said again: Atlas checks it got done")
        if any(p.kind == HERE and p.extra.get("whole") for p in pieces):
            if not any(p.kind in (SEND, CARD, REPEAT) for p in pieces):
                return GAVE_UP_LINE
            parts.append("⚠️ part of it couldn't be split, so the bot passes it on")
        return " · ".join(parts) or "→ nothing for a project (just talk)"

    async def _line(self, intake_id: int) -> None:
        """Post the message's saved line once (also after a crash before it went out)."""
        found = self.store.intake(intake_id)
        text = self.store.line_of(intake_id)
        if found is None or found[2] or not text:
            return
        try:
            await self._say(text, intake_id)
        except Exception:
            logger.warning("Ultraplan sorter line for %s not posted", intake_id, exc_info=True)
            return
        self.store.line_posted(intake_id)

    # -- posting -------------------------------------------------------------------

    def _kick(self, folder: str) -> None:
        pump = self._pumps.get(folder)
        if pump is not None and not pump.done():
            return
        task = asyncio.ensure_future(self._pump(folder))
        self._pumps[folder] = task

        def done(_t: asyncio.Task[None], folder: str = folder) -> None:
            if self._pumps.get(folder) is _t:
                self._pumps.pop(folder, None)

        task.add_done_callback(done)

    async def _pump(self, folder: str) -> None:
        """Post the folder's pieces one at a time, in their order."""
        while True:
            piece = self.store.next_for(folder)
            if piece is None:
                return
            if self.store.blocked(piece.intake):
                await self._wait_change(1.0)
                continue
            await self._deliver(piece)

    async def _deliver(self, piece: Piece) -> None:
        had = self.store.claim(piece)
        if had is None:
            return  # pulled back before it went out
        for attempt in range(POST_TRIES):
            try:
                place = piece.place
                if place is None:
                    place = await self.poster.prepare(piece)
                    self.store.set_place(piece, place)
                # Before EVERY post: is it out already (a crash, a lost answer)?
                receipt = await self.poster.find(piece, place)
                if receipt is None and piece.kind == REPEAT and place.get("kind") == "deck":
                    # Saved before 7 Dec, when said-again pieces were Deck cards, and its
                    # card never went up: it goes where they go now (the Ultraplan chat,
                    # for Atlas to check), never onto the Deck as some other card.
                    place = await self.poster.prepare(piece)
                    self.store.set_place(piece, place)
                    receipt = await self.poster.find(piece, place)
                if receipt is None:
                    receipt = await self.poster.post(piece, place)
                self.store.finish(piece, POSTED, receipt)
                rules = ultraplan_rules.current()
                if rules is not None and piece.kind == SEND:
                    rules.note_project(piece.folder)  # "undo" / bare "stop" mean this one now
                return
            except Exception:
                logger.warning(
                    "Ultraplan piece %s to %s: try %d failed",
                    piece.id,
                    piece.project,
                    attempt + 1,
                    exc_info=True,
                )
                if attempt < len(self.post_backoff):
                    await asyncio.sleep(self.post_backoff[attempt])
        self.store.finish(piece, FAILED)
        with contextlib.suppress(Exception):
            await self._say(
                f"⚠️ Your words for {piece.project} didn't get through after "
                f"{POST_TRIES} tries; say them again to resend.",
                piece.intake,
            )
