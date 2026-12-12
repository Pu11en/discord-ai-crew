"""Ultraplan workers: each project's work runs in one hidden worker.

The owner (4-5 Dec 2026, Ultraplan cards q313/q314/q315/q329-q333/q342): he talks
only in Ultraplan. With ``CCDB_ULTRAPLAN_WORKERS=on`` a piece Ultraplan routes
no longer opens a visible project thread. Instead:

- each project folder gets one hidden worker (a headless Claude session, see
  :mod:`claude_discord.ultrabuild_headless`) that keeps that project's notes in
  ``<project>/.planning/ultraplan/``; more words for a busy project feed the same
  worker, and an idle worker is resumed with its memory;
- usually up to 4 workers run at once, up to 8 when the extra ones are small
  jobs; the rest wait in line and start as others finish;
- a worker hands back over ``POST /api/ultraplan/report`` a full report (saved in
  the project's notes) and a short version it writes itself; the bot posts the
  short one in Ultraplan unchanged, one message per result, with a ping;
  "tell me more" reads the newest full report (:meth:`WorkerPool.latest_report`);
- a worker that needs the owner mid-job guesses, carries on and puts a Deck card
  "I did this, is it right?"; one that needs their yes (client, publishing, money)
  puts a red urgent card, pings, and waits until :meth:`WorkerPool.yes` wakes it
  with exactly the text he approved. A vague yes with two waiting is read back,
  one line each, and approves nothing;
- with ``CCDB_ULTRAPLAN_SPOKEN_YES=on`` (The owner, 7 Dec 2026: Chris's email took four
  yeses) their spoken yes to a project the sorter picked goes to :meth:`WorkerPool.yes`
  scoped to that project ("For Castor, yes", "Yes pls"); two waiting there are read
  back in one line and their next words ("the first one", "both", a name) pick; every
  email waiting on them is posted whole in Ultraplan;
- a running worker quiet for 30 minutes is restarted once from its notes; if it
  is still quiet, Ultraplan gets one line.

The bot does all of this without a model call; the worker's own brief
(:func:`worker_brief`) tells it how to report. Off by default.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import hashlib
import json
import logging
import os
import re
import secrets
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from . import folder_labels
from .ultraplan_resume import JobLedger, Resumed

logger = logging.getLogger(__name__)

ENV = "CCDB_ULTRAPLAN_WORKERS"
ENV_DIR = "CCDB_ULTRAPLAN_WORKERS_DIR"
#: Their spoken yes reaches the waiting email; the whole email is shown in Ultraplan.
SPOKEN_YES_ENV = "CCDB_ULTRAPLAN_SPOKEN_YES"
#: A read-back of waiting emails is answered by their words within this long.
READ_BACK_SECONDS = 15 * 60
#: Discord's limit is 2000; a little room for safety.
CHUNK = 1900
#: Where a worker keeps the project's notes and the bot saves full reports.
NOTES_DIR = ".planning/ultraplan"
REPORTS_DIR = f"{NOTES_DIR}/reports"
USUAL_LIMIT = 4
SMALL_LIMIT = 8
QUIET_SECONDS = 30 * 60
MAX_SHORT_CHARS = 1800
MAX_FULL_CHARS = 400_000
MAX_PICTURE_BYTES = 8 * 1024 * 1024
MAX_KEPT_REPORTS = 200
MAX_ACCEPTED = 500
#: Ledger kind of a sorter's hand-off of pieces to the workers ("sorter" is the
#: sorters' own job, registered by that part).
HANDOFF = "handoff"
#: A piece its worker saved but could not hand to a session yet (retried by itself).
WAITING = "waiting"
PICTURE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp"})
ASK_KINDS = frozenset({"guess", "yes"})
YES_TOPIC = "Needs your yes"
GUESS_TOPIC = "I did this, is it right?"

_ON = frozenset({"1", "on", "true", "yes"})
_WORD = re.compile(r"[a-z0-9]+")
_BOTH_WORDS = frozenset({"both"})
_ALL_WORDS = frozenset({"both", "all", "everything", "every"})
#: A yes must start with one of these (or answer a read-back) before anything is approved.
_YES_WORDS = frozenset(
    {"yes", "yep", "yeah", "yup", "ok", "okay", "sure", "send", "go", "approve", "approved"}
    | {"publish", "agreed", "confirmed"}
    | _ALL_WORDS
)
#: Words a plain yes may also hold; every other word must belong to what it approves,
#: so a new name, a number or a change ("$500", "Charlie", "tomorrow") approves nothing.
_PLAIN_WORDS = frozenset(
    {"the", "a", "an", "one", "ones", "to", "for", "it", "them", "that", "this", "those"}
    | {"these", "please", "ahead", "sent", "email", "emails", "mail", "of", "and", "both"}
    | {"thanks", "thank", "you", "just", "now", "s", "its", "do", "fine", "right", "go"}
)
#: Words that never point at one waiting yes.
_GENERIC_EXTRA = frozenset(
    {"this", "that", "email", "emails", "message", "it", "hi", "hello", "dear", "thanks"}
    | {"regards", "i", "me", "my", "we", "our", "you", "your", "he", "she", "they", "them"}
    | {"in", "on", "at", "by", "from", "as", "or", "so", "be", "is", "are", "was", "of"}
    | {"reply", "draft", "send", "sent"}
)
#: A question asks, it never approves.
_QUESTION_WORDS = frozenset(
    {"can", "could", "would", "will", "should", "is", "are", "was", "what", "which", "who"}
    | {"why", "how", "when", "where", "does", "did", "show", "tell", "let", "maybe"}
)
#: A yes that changes or waits on something is not a yes to the text he saw.
_CONDITION_WORDS = frozenset(
    {"after", "if", "once", "unless", "but", "except", "only", "change", "changing"}
    | {"changed", "edit", "fix", "fixed", "instead", "first", "then", "make", "with"}
    | {"without", "until", "before", "tomorrow", "later", "soon", "new"}
)
#: Any of these and nothing is approved.
_NO_WORDS = frozenset(
    {"no", "not", "nope", "never", "don", "dont", "doesn", "isn", "shouldn", "wait", "hold"}
    | {"stop", "cancel", "without", "neither", "nor", "later", "nah"}
)
#: Never identifiers: yes/no, filler, question and condition words.
_GENERIC = (
    _PLAIN_WORDS | _YES_WORDS | _NO_WORDS | _QUESTION_WORDS | _CONDITION_WORDS | _GENERIC_EXTRA
)
#: A yes holding one of these is about the email, not some other question.
_EMAIL_WORDS = frozenset({"send", "email", "emails", "mail"})
#: Spoken filler a yes said to one project may also hold ("Yes pls").
_SPOKEN_FILLER = frozenset({"pls", "plz", "please"})
#: Words before a project's name when he speaks to it ("For Castor, yes").
_ADDRESS_LEAD = frozenset({"for", "hey", "hi", "to", "so", "oh", "um", "uh", "well"})
#: After a read-back, these pick the shown email by its place in the line.
_ORDINALS = {
    "first": 0,
    "1st": 0,
    "second": 1,
    "2nd": 1,
    "third": 2,
    "3rd": 2,
    "fourth": 3,
    "4th": 3,
    "last": -1,
}
#: Their spoken yes must start with one of these words or pairs (The owner, 8 Dec 2026:
#: "Thanks, that's all" and "ok that's everything" sent two emails); "ok" alone is not one.
_SPOKEN_YES_START = frozenset({"yes", "yeah", "yep", "yup", "sure"})
_SPOKEN_YES_PAIRS = frozenset(
    {("ok", "send"), ("okay", "send"), ("send", "it"), ("go", "ahead"), ("do", "it")}
)
#: Right after a read-back, a reply that is exactly one of these (and nothing else) picks.
_PICK_PHRASES = frozenset(
    {"both", "all", "all of them", "send both", "send all"}
    | set(_ORDINALS)
    | {f"the {place} one" for place in _ORDINALS}
)


def enabled(env: Mapping[str, str] | None = None) -> bool:
    values = os.environ if env is None else env
    return values.get(ENV, "").strip().lower() in _ON


def spoken_yes_enabled(env: Mapping[str, str] | None = None) -> bool:
    values = os.environ if env is None else env
    return values.get(SPOKEN_YES_ENV, "").strip().lower() in _ON


def _starts_yes(tokens: list[str]) -> bool:
    """Does their spoken reply start with a yes ("yes", "yeah", "go ahead", "send it")?"""
    return bool(tokens) and (
        tokens[0] in _SPOKEN_YES_START or tuple(tokens[:2]) in _SPOKEN_YES_PAIRS
    )


def chunks(text: str, size: int = CHUNK) -> list[str]:
    """Split ``text`` into Discord-sized messages, at line ends where possible."""
    out: list[str] = []
    rest = text.strip()
    while len(rest) > size:
        cut = rest.rfind("\n", 0, size)
        if cut <= 0:
            cut = size
        out.append(rest[:cut].rstrip())
        rest = rest[cut:].lstrip("\n")
    if rest:
        out.append(rest)
    return out


def state_dir(env: Mapping[str, str] | None = None) -> Path:
    values = os.environ if env is None else env
    configured = values.get(ENV_DIR, "").strip()
    if configured:
        return Path(configured).expanduser()
    return Path.home() / ".local" / "state" / "ccdb" / "ultraplan-workers"


class Sessions(Protocol):
    """What the pool needs from :class:`~claude_discord.ultrabuild_headless.HeadlessSessions`."""

    def new_id(self) -> int: ...

    async def start(
        self,
        *,
        folder: str,
        title: str,
        prompt: str,
        working_dir: str,
        backend: str,
        model: str,
        sid: int | None = None,
        piece: str | None = None,
    ) -> int: ...

    async def message(self, sid: int, prompt: str, *, piece: str | None = None) -> None: ...

    async def resend_unanswered(self, sid: int) -> bool: ...

    async def restart(self, sid: int, prompt: str) -> None: ...

    def is_running(self, sid: int) -> bool: ...

    def last_seen(self, sid: int) -> float | None: ...


class DeckLike(Protocol):
    def add_cards(
        self,
        folder: str,
        cards: list[dict[str, object]],
        *,
        topic: str,
        extra: dict[str, object] | None = None,
    ) -> list[str]: ...


#: ``post(text, picture paths)`` → the Ultraplan message id (or ``None``).
Post = Callable[[str, list[str]], Awaitable[int | None]]
#: Quiet record of a finished result in the project's channel: (folder, project, short, files).
Record = Callable[[str, str, str, list[str]], Awaitable[None]]


# -- the worker's brief --------------------------------------------------------

_BRIEF = """\
You are the hidden worker for the project "{project}" (folder {folder}).
The owner talks only in their Ultraplan chat; Ultraplan passed their words on to you word for word \
(they are at the end). You have no Discord thread and nobody reads what you print, so \
everything he must see goes through the report below.

- Do the work he asked for in this folder, following its AGENTS.md and their usual rules.
- Keep this project's notes in {folder}/{notes}/notes.md: what he asked, what you did, \
what is left. A fresh worker must be able to carry on from them alone.
- More of their words for this project may arrive while you work: take them in.

When a job is done (or you cannot go on), report once:
1. Write the FULL report (what you did, proof, what's left, how to undo) to \
{folder}/{notes}/report-draft.md.
2. Write the SHORT version yourself: 2-4 plain lines for their phone, starting with \
"{project}:", outcome first, a link if there is one. It is posted in Ultraplan exactly as \
you write it.
3. Put both in a JSON file (so quotes in the text are safe) and send it:
{{"worker": "<your $DISCORD_THREAD_ID>", "short": "<short>", \
"full_file": "{folder}/{notes}/report-draft.md", "picture": "<optional image path in the folder>"}}
curl -s -X POST "$CCDB_API_URL/api/ultraplan/report" -H "Authorization: Bearer $CCDB_API_SECRET" \
-H "Content-Type: application/json" --data @<that json file>

If you need their answer mid-job: make your best guess, carry on, and put a card the same way \
(a JSON file sent to "$CCDB_API_URL/api/ultraplan/ask"):
{{"worker": "<your $DISCORD_THREAD_ID>", "kind": "guess", "title": "I did <this>, is it right?", \
"options": ["Yes, keep it", "<real alternative>"]}}

If it needs their yes (a client's live system or email, publishing, money): do NOT do it. Send \
this to "$CCDB_API_URL/api/ultraplan/ask", with the exact text or change he is approving in \
"what", then stop that part and end your turn; you are woken with their answer. A yes covers \
exactly that text; any change needs a new yes.
{{"worker": "<your $DISCORD_THREAD_ID>", "kind": "yes", "title": "Send this email to <who>?", \
"to": "<who it goes to>", "subject": "<its subject, with any amount>", "what": "<the exact email>"}}
The owner picks among waiting yeses by "to" and "subject" (and the title), never by the email's body.
The owner says yes out loud in Ultraplan: their spoken yes is the yes. Never tell them to tap, click \
or press anything (no "tap Yes on the card"); ask them to say yes. Never write "tap for the \
whole text" (or "full text"): the bot shows them the whole email in Ultraplan itself.
Never show a sample or example password, not even as an illustration: only the 🔒 button \
or Chrome's suggested one.
The answer gives a "draft_id": keep it with that draft. When woken with their yes, send only the \
draft whose id it names, and first POST {{"worker", "draft_id", "to", "subject", "what"}} to \
"$CCDB_API_URL/api/ultraplan/verify"; send only if it answers "ok": true, else send nothing.

Their words:
{words}
"""

_MORE = "📨 More of the owner's own words for this project, passed on word for word:\n{words}"
_RESTART = (
    "You went quiet for 30 minutes and were restarted. Read your notes in {folder}/{notes}/ "
    "and carry on with the job, then report as your brief says."
)
_CRASHED = (
    "Your last run failed and was restarted. Read your notes in {folder}/{notes}/ "
    "and carry on with the job, then report as your brief says."
)
_RESUMED = (
    "The bot restarted while you were working. Read your notes in {folder}/{notes}/ "
    "and carry on with the job where you left off, then report as your brief says."
)
_APPROVED = (
    "✅ the owner said yes to exactly ONE email:\n"
    "card: {card}\nto: {to}\nsubject: {subject}\ndraft id: {draft}\n"
    "(the card '{title}'), text:\n{what}\n\n"
    "Send only the draft you filed with draft id {draft}, unchanged. Right before sending, "
    "check it with POST /api/ultraplan/verify (worker, draft_id, to, subject, what); send only "
    'if it answers "ok": true. If the recipient, subject or text differ in any way, send '
    "nothing and file a new yes card. Then report as your brief says."
)


def worker_brief(*, project: str, folder: str, words: str) -> str:
    return _BRIEF.format(project=project, folder=folder, notes=NOTES_DIR, words=words)


# -- state ---------------------------------------------------------------------


@dataclass
class Worker:
    folder: str
    project: str
    sid: int | None = None
    small: bool = False
    restarts: int = 0
    told_stuck: bool = False
    needs_yes: bool = False
    #: Mid-job right now. Saved as work starts and cleared when it ends, so a
    #: restart or a hard kill knows exactly whom to resume.
    busy: bool = False
    #: Ids of pieces this worker took (a replayed hand-off with the same id is skipped).
    accepted: list[str] = field(default_factory=list)
    #: Prompts accepted for this worker's session, saved before they are handed to it
    #: and removed once it has them: ``{"id", "prompt", "start"}``. The session skips
    #: an id it already holds, so a crash anywhere in between sends each one once.
    outbox: list[dict[str, Any]] = field(default_factory=list)
    #: Words waiting for a free worker slot, in their order.
    pending: list[str] = field(default_factory=list)
    queued_at: float | None = None
    #: the owner said stop: its turn was stopped with the work kept; nothing resumes or starts
    #: it (new words wait in ``pending``) until he says go on.
    paused: bool = False
    #: When it last put an "I did this, is it right?" card up (a bare yes after it is
    #: about that question, not an older email).
    guessed_at: float | None = None


@dataclass
class _Yes:
    sid: int
    folder: str
    project: str
    title: str
    what: str
    card_id: str | None
    at: float
    #: Who it goes to and what it is about: with the title, the only words that
    #: identify it. Its body never does (a name mentioned in it is not its scope).
    to: str = ""
    subject: str = ""
    #: Short hash of the exact email (recipient, subject, text); a yes covers only it.
    draft_id: str = ""

    def __post_init__(self) -> None:
        if not self.draft_id:
            self.draft_id = draft_id(self.to, self.subject, self.what)


def _words(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


def _inside(path: str, folder: str) -> Path:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_relative_to(Path(folder).resolve()) or not resolved.is_file():
        raise ValueError(f"{path} is not a file inside the project folder")
    return resolved


def _letters(texts: list[str]) -> list[dict[str, str]]:
    return [{"k": chr(ord("A") + n), "text": text} for n, text in enumerate(texts)]


class WorkerPool:
    """One hidden worker per project folder (see the module docstring)."""

    def __init__(
        self,
        sessions: Sessions,
        *,
        root: str,
        post: Post,
        deck: DeckLike | None = None,
        backend: str = "claude",
        model: str = "opus",
        usual: int = USUAL_LIMIT,
        small: int = SMALL_LIMIT,
        quiet: float = QUIET_SECONDS,
        clock: Callable[[], float] = time.time,
        owner_id: int | None = None,
        jobs: JobLedger | None = None,
        record: Record | None = None,
    ) -> None:
        self.sessions = sessions
        self.record = record
        self.root = Path(root)
        self.post = post
        self.deck = deck
        self.backend = backend
        self.model = model
        self.usual = usual
        self.small = small
        self.quiet = quiet
        self.clock = clock
        self.owner_id = owner_id
        self._lock = asyncio.Lock()
        self._workers: dict[str, Worker] = {}
        self._yeses: list[_Yes] = []
        self._reports: list[dict[str, Any]] = []
        #: Drafts the owner said yes to (worker id + draft id), for :meth:`verify`.
        self._approved: list[dict[str, Any]] = []
        #: The last reply about yeses was read back: a bare name now answers it.
        self._read_back = False
        #: The last read-back of one project's emails, for their next words ("the first
        #: one"): ``{"folder", "drafts": [draft ids in the order shown], "at"}``.
        self._shown: dict[str, Any] | None = None
        #: Sorter pieces already answered as a yes (a retried post never repeats one).
        self._yes_pieces: list[str] = []
        #: The bot is shutting down: turns ending now are cut off, not finished.
        self._stopping = False
        #: the owner said stop everything: new workers start held until go on (saved).
        self._hold_new = False
        #: Sorter hand-offs on their way to the workers, on disk while they run.
        self.jobs = jobs if jobs is not None else JobLedger(self.root / "jobs.json")
        self._load()

    def stopping(self) -> None:
        """The bot is shutting down: keep every busy worker marked busy for the resume,
        and don't restart or report jobs the shutdown cuts off."""
        self._stopping = True

    # -- feeding ---------------------------------------------------------------

    async def feed(
        self,
        folder: str,
        project: str,
        words: str,
        *,
        small: bool = False,
        piece: str | None = None,
    ) -> str:
        """Hand their words to the project's worker: ``started``, ``fed`` or ``queued``
        (``already`` when this ``piece`` id was handed over before)."""
        folder = os.path.normpath(folder)
        async with self._lock:
            worker = self._workers.get(folder)
            if worker is None:
                worker = Worker(folder=folder, project=project or os.path.basename(folder))
                # The owner said stop everything: a project that starts now waits too.
                worker.paused = self._hold_new
                self._workers[folder] = worker
            if piece is not None and piece in worker.accepted:
                return "already"
            if piece is not None:
                worker.accepted = [*worker.accepted, piece][-MAX_ACCEPTED:]
            worker.small = small
            if worker.paused:
                # The owner stopped this project: words (e.g. a piece already on its way) wait,
                # saved, until he says go on.
                worker.pending.append(words)
                worker.queued_at = worker.queued_at or self.clock()
                self._save()
                return "queued"
            if worker.sid is not None and self.sessions.is_running(worker.sid):
                worker.busy = True
                self._queue(worker, _MORE.format(words=words), piece)
                action = "fed"
            elif worker.pending or not self._has_room(small):
                worker.pending.append(words)
                worker.queued_at = worker.queued_at or self.clock()
                action = "queued"
            else:
                action = self._prepare(worker, [words], piece)
            # One write: the piece is accepted and its words are on their way.
            self._save()
            await self._send(worker)
        return action

    def _queue(self, worker: Worker, prompt: str, piece: str | None, start: bool = False) -> None:
        # No piece id (words from a waiting line, a restart note): a fresh one, saved
        # with the prompt, so the hand-off is still skipped if it is replayed.
        pid = piece or f"own:{secrets.token_hex(8)}"
        worker.outbox.append({"id": pid, "prompt": prompt, "start": start})

    async def _send(self, worker: Worker) -> None:
        """Hand every saved outbox prompt to the worker's session, each removed only
        once the session has it (the session skips ids it already took)."""
        while worker.outbox:
            item = worker.outbox[0]
            if item.get("start"):
                worker.sid = await self.sessions.start(
                    folder=str(self.root / _slug(worker.folder) / "sessions"),
                    title=f"Ultraplan worker: {worker.project}",
                    prompt=str(item["prompt"]),
                    working_dir=worker.folder,
                    backend=self.backend,
                    model=self.model,
                    sid=worker.sid,
                    piece=str(item["id"]),
                )
            else:
                assert worker.sid is not None
                await self.sessions.message(worker.sid, str(item["prompt"]), piece=str(item["id"]))
            worker.outbox.pop(0)
            self._save()

    def _running(self) -> list[Worker]:
        return [
            w
            for w in self._workers.values()
            if w.sid is not None and self.sessions.is_running(w.sid)
        ]

    def _has_room(self, small: bool) -> bool:
        """Up to ``usual`` normal jobs at once; small jobs fill up to ``small`` in all."""
        running = self._running()
        if len(running) >= self.small:
            return False
        return small or sum(not w.small for w in running) < self.usual

    async def _run(self, worker: Worker, words: list[str]) -> str:
        action = self._prepare(worker, words, None)
        self._save()
        await self._send(worker)
        return action

    def _prepare(self, worker: Worker, words: list[str], piece: str | None) -> str:
        """Put the words in the worker's outbox (a new session gets its id now, so the
        id is saved before the session exists). The caller saves, then sends."""
        text = "\n\n".join(words)
        worker.restarts = 0
        worker.told_stuck = False
        worker.needs_yes = False
        worker.busy = True
        if worker.sid is not None:
            self._queue(worker, _MORE.format(words=text), piece)
            return "fed"
        worker.sid = self.sessions.new_id()
        brief = worker_brief(project=worker.project, folder=worker.folder, words=text)
        self._queue(worker, brief, piece, start=True)
        return "started"

    async def on_idle(self, sid: int) -> None:
        """A worker's turn ended: a crash is restarted once (then told), and
        whoever waits in line starts, oldest first."""
        tell: list[str] = []
        if self._stopping:
            return
        async with self._lock:
            error = getattr(self.sessions, "last_error", lambda _sid: None)(sid)
            owed = getattr(self.sessions, "unanswered", lambda _sid: [])
            crashed = next((w for w in self._workers.values() if w.sid == sid), None)
            # A prompt still without a real result counts as a failure even when a later
            # turn went well: the worker is owed it, so it is retried (once) like a crash.
            failed = bool(error) or bool(owed(sid))
            if failed and crashed is not None and not crashed.told_stuck:
                if crashed.restarts == 0:
                    crashed.restarts = 1
                    crashed.busy = True
                    tell.append(f"⚠️ {crashed.project}'s worker failed; restarting it once.")
                    # The exact prompt that failed goes again; a note only if none is left.
                    if not await self.sessions.resend_unanswered(sid):
                        await self.sessions.message(
                            sid, _CRASHED.format(folder=crashed.folder, notes=NOTES_DIR)
                        )
                else:
                    crashed.told_stuck = True
                    tell.append(
                        f"⚠️ {crashed.project}'s worker is still failing after a restart; "
                        "it waits for new words."
                    )
            if crashed is not None:
                # Busy while it runs or anything is still owed: a restart resumes it then.
                crashed.busy = self.sessions.is_running(sid) or bool(owed(sid))
            waiting = sorted(
                (w for w in self._workers.values() if w.pending and not w.paused),
                key=lambda w: w.queued_at or 0.0,
            )
            for worker in waiting:
                if not self._has_room(worker.small):
                    continue
                words, worker.pending, worker.queued_at = worker.pending, [], None
                await self._run(worker, words)
            self._save()
        for line in tell:
            await self.post(line, [])

    async def resume(self) -> Resumed:
        """After a restart or a hard kill: every worker that was mid-job carries on in
        its own session (its notes and memory), and words waiting in line start.
        Returns the projects that resumed (``.failed``: those that could not start yet;
        their words stay saved and :meth:`check_quiet` retries them). A worker waiting
        for their yes stays waiting."""
        resumed: list[str] = []
        failed: list[str] = []
        async with self._lock:
            for worker in self._workers.values():
                # Busy wins over a yes still waiting: approved work goes on meanwhile.
                if not worker.busy or worker.paused:
                    continue
                if worker.sid is not None and self.sessions.is_running(worker.sid):
                    continue
                prompt = _RESUMED.format(folder=worker.folder, notes=NOTES_DIR)
                try:
                    if worker.outbox:
                        # Accepted but maybe never handed over: hand it over (once; a
                        # session that already took it skips it).
                        await self._send(worker)
                    if worker.sid is None:
                        raise RuntimeError("no session yet")
                    if self.sessions.is_running(worker.sid):
                        pass
                    elif not await self.sessions.resend_unanswered(worker.sid):
                        # Every prompt got its real result: just carry on from the notes.
                        await self.sessions.message(worker.sid, prompt)
                except Exception:
                    if worker.outbox:
                        # Its words could not be handed over (the CLI would not start):
                        # they stay saved and the background check retries them.
                        logger.warning(
                            "Ultraplan worker %s could not resume yet",
                            worker.project,
                            exc_info=True,
                        )
                        failed.append(worker.project)
                        continue
                    # Its session record is gone: a fresh worker carries on from the notes.
                    logger.warning(
                        "Ultraplan worker %s: session %s cannot resume, starting fresh",
                        worker.project,
                        worker.sid,
                        exc_info=True,
                    )
                    worker.sid = None
                    try:
                        await self._run(worker, [prompt])
                    except Exception:
                        logger.exception("Ultraplan worker %s could not resume", worker.project)
                        failed.append(worker.project)
                        continue
                resumed.append(worker.project)
            waiting = sorted(
                (w for w in self._workers.values() if w.pending and not w.paused),
                key=lambda w: w.queued_at or 0.0,
            )
            for worker in waiting:
                if not self._has_room(worker.small):
                    continue
                words, worker.pending, worker.queued_at = worker.pending, [], None
                try:
                    await self._run(worker, words)
                except Exception:
                    logger.exception("Ultraplan worker %s could not start", worker.project)
                    failed.append(worker.project)
                    continue
                resumed.append(worker.project)
            self._save()
        return Resumed(list(dict.fromkeys(resumed)), list(dict.fromkeys(failed)))

    # -- stop / go on (The owner's fixed words) -------------------------------------------

    async def stop(self, folder: str | None) -> list[str]:
        """Stop the worker in *folder* (``None`` = every worker), keeping its work.
        Returns the projects whose running job stopped."""
        stopped: list[str] = []
        async with self._lock:
            if folder is None:
                # Stop everything also holds projects with no worker yet (a piece on its way).
                self._hold_new = True
            else:
                folder = os.path.normpath(folder)
                if folder not in self._workers:
                    self._workers[folder] = Worker(folder=folder, project=os.path.basename(folder))
            for worker in self._workers.values():
                if folder is not None and worker.folder != folder:
                    continue
                # Held even when idle: words arriving later wait for go on.
                worker.paused = True
                running = worker.sid is not None and self.sessions.is_running(worker.sid)
                pause = getattr(self.sessions, "pause", None)
                if running and pause is not None and await pause(worker.sid):
                    worker.busy = True  # its work is owed: go on picks it back up
                if running or worker.pending:
                    stopped.append(worker.project)
            self._save()
        return stopped

    async def go_on(self, folder: str | None) -> list[str]:
        """Pick stopped workers back up (``None`` = all): their kept work goes again."""
        back: list[str] = []
        async with self._lock:
            if folder is None:
                self._hold_new = False
            for worker in self._workers.values():
                if not worker.paused:
                    continue
                if folder is not None and worker.folder != os.path.normpath(folder):
                    continue
                worker.paused = False
                try:
                    sid = worker.sid
                    idle = sid is not None and not self.sessions.is_running(sid)
                    if (
                        sid is not None
                        and idle
                        and not await self.sessions.resend_unanswered(sid)
                        and worker.busy
                    ):
                        await self.sessions.message(
                            sid, _RESUMED.format(folder=worker.folder, notes=NOTES_DIR)
                        )
                    if worker.pending and self._has_room(worker.small):
                        words, worker.pending, worker.queued_at = worker.pending, [], None
                        await self._run(worker, words)
                except Exception:
                    logger.exception("Ultraplan worker %s could not go on", worker.project)
                    continue
                back.append(worker.project)
            self._save()
        return back

    # -- sorter hand-offs ---------------------------------------------------------

    async def deliver(self, key: str, pieces: list[dict[str, Any]]) -> list[str | None]:
        """A sorter hands its pieces to the workers, in order. The job is on disk before
        the first piece; each piece has a stable id (``<key>:<n>``) that its worker
        saves in the same write as the words, so a replay after a crash at any point
        hands each piece over exactly once. The job ends in the same write as its
        receipt. Returns each piece's ``feed`` result, ``None`` where it failed."""
        label = ", ".join(dict.fromkeys(str(p.get("project") or "") for p in pieces))
        old = next((j for j in self.jobs.open(HANDOFF) if j.key == key), None)
        done = [n for n in (old.payload.get("done", []) if old else []) if isinstance(n, int)]
        self.jobs.begin(HANDOFF, key, label, {"pieces": pieces, "done": done})
        states = await self._hand_over(key, pieces, done)
        self.jobs.finish(key, _receipt(pieces, states))
        return states

    async def _hand_over(
        self, key: str, pieces: list[dict[str, Any]], done: list[int]
    ) -> list[str | None]:
        states: list[str | None] = []
        for n, piece in enumerate(pieces):
            if n in done:
                states.append("already")
                continue
            try:
                states.append(
                    await self.feed(
                        str(piece["folder"]),
                        str(piece.get("project") or ""),
                        str(piece["text"]),
                        small=bool(piece.get("small")),
                        piece=f"{key}:{n}",
                    )
                )
            except Exception:
                logger.exception(
                    "Ultraplan could not reach the worker for %s", piece.get("project")
                )
                # Saved by the worker already (its outbox): it arrives by itself later,
                # so the sorter must not resend it. Otherwise it failed.
                kept = self._accepted(str(piece["folder"]), f"{key}:{n}")
                states.append(WAITING if kept else None)
            # Marked even when it failed: the sorter is told and resends it, never both.
            done = [*done, n]
            self.jobs.update(key, {"pieces": pieces, "done": done})
        return states

    async def resume_deliveries(self) -> Resumed:
        """Hand over the rest of every sorter hand-off a restart or kill cut off. Only
        pieces that reached their worker count as resumed; one whose worker could not
        start is named as not resumed (it stays saved and is retried by itself)."""
        resumed: list[str] = []
        failed: list[str] = []
        for job in self.jobs.open(HANDOFF):
            pieces = [p for p in job.payload.get("pieces", []) if isinstance(p, dict)]
            done = [n for n in job.payload.get("done", []) if isinstance(n, int)]
            states = await self._hand_over(job.key, pieces, done)
            self.jobs.finish(job.key, {**_receipt(pieces, states), "resumed": True})
            for n, (piece, state) in enumerate(zip(pieces, states, strict=True)):
                if n in done:
                    continue
                name = f"your words for {piece.get('project') or ''}"
                if state is None:
                    failed.append(name)
                elif state == WAITING:
                    failed.append(f"{name} (retrying by itself)")
                else:
                    resumed.append(name)
        return Resumed(list(dict.fromkeys(resumed)), list(dict.fromkeys(failed)))

    def _accepted(self, folder: str, piece: str) -> bool:
        worker = self._workers.get(os.path.normpath(folder))
        return worker is not None and piece in worker.accepted

    # -- reports -----------------------------------------------------------------

    def _by_sid(self, sid: int) -> Worker:
        for worker in self._workers.values():
            if worker.sid == int(sid):
                return worker
        raise KeyError(f"no Ultraplan worker {sid}")

    async def report(
        self,
        sid: int,
        *,
        short: str,
        full: str | None = None,
        full_file: str | None = None,
        picture: str | None = None,
    ) -> dict[str, Any]:
        """Save the full report in the project, post the short one in Ultraplan unchanged."""
        worker = self._by_sid(sid)
        short = short.strip()
        if not short or len(short) > MAX_SHORT_CHARS:
            raise ValueError(f"short must be 1-{MAX_SHORT_CHARS} characters")
        if full_file:
            source = _inside(full_file, worker.folder)
            if source.stat().st_size > MAX_FULL_CHARS:
                raise ValueError("the full report is too long")
            full = source.read_text(encoding="utf-8", errors="replace")
        if not full or not full.strip() or len(full) > MAX_FULL_CHARS:
            raise ValueError("full (or full_file) is required")
        files: list[str] = []
        if picture:
            image = _inside(picture, worker.folder)
            if image.suffix.lower() not in PICTURE_SUFFIXES:
                raise ValueError("picture must be an image file")
            if image.stat().st_size > MAX_PICTURE_BYTES:
                raise ValueError("picture is too big")
            files.append(str(image))
        reports = Path(worker.folder) / REPORTS_DIR
        reports.mkdir(parents=True, exist_ok=True)
        stamp = dt.datetime.fromtimestamp(self.clock()).strftime("%Y%m%d-%H%M%S")
        path = reports / f"{stamp}-{_slug(worker.project)}.md"
        n = 1
        while path.exists():
            n += 1
            path = reports / f"{stamp}-{_slug(worker.project)}-{n}.md"
        path.write_text(full, encoding="utf-8")
        text = short if self.owner_id is None else f"{short}\n<@{self.owner_id}>"
        message_id = await self.post(text, files)
        if self.record is not None:
            # The project's channel keeps a quiet copy; a failure there never loses the result.
            try:
                await self.record(worker.folder, worker.project, short, files)
            except Exception:
                logger.warning("quiet record for %s failed", worker.project, exc_info=True)
        record = {
            "project": worker.project,
            "folder": worker.folder,
            "path": str(path),
            "short": short,
            "at": self.clock(),
            "message_id": message_id,
        }
        async with self._lock:
            worker.restarts = 0
            worker.told_stuck = False
            self._reports.append(record)
            self._reports = self._reports[-MAX_KEPT_REPORTS:]
            self._save()
        return dict(record)

    def latest_report(self, name: str | None = None) -> dict[str, Any] | None:
        """The newest full report, of the project ``name`` names when given ("tell me more")."""
        wanted = _words(name or "")
        for record in reversed(self._reports):
            if wanted and not wanted <= (
                _words(record["project"]) | _words(os.path.basename(record["folder"]))
            ):
                continue
            try:
                full = Path(record["path"]).read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            return {**record, "full": full}
        return None

    # -- asking the owner -------------------------------------------------------------

    async def ask(
        self,
        sid: int,
        *,
        kind: str,
        title: str,
        what: str = "",
        options: list[str] | None = None,
        to: str = "",
        subject: str = "",
    ) -> dict[str, Any]:
        """A worker needs the owner: a guess card (work goes on) or a red yes card (that part waits)."""
        worker = self._by_sid(sid)
        if kind not in ASK_KINDS:
            raise ValueError('kind must be "guess" or "yes"')
        title = " ".join(title.split())
        if not title:
            raise ValueError("title is required")
        if kind == "yes" and not what.strip():
            raise ValueError("a yes card needs the exact text he approves in what")
        if kind == "guess":
            choices = [o for o in (options or []) if isinstance(o, str) and o.strip()] or [
                "Yes, keep it",
                "No, change it (say how)",
            ]
            card: dict[str, object] = {
                "title": title,
                "body": f"{worker.project}: I made my best guess and carried on."
                + (f"\n{what.strip()}" if what.strip() else ""),
                "level": "yours",
                # The Deck refuses a level without its reason (7 Dec 2026).
                "levelReason": "Your project's call: I guessed so the work could go on.",
                "options": _letters(choices),
                "rec": {"option": "A", "why": "That's the guess I went with."},
                "status": "open",
            }
            card_id = self._add_card(worker.folder, card, GUESS_TOPIC)
            async with self._lock:
                worker.guessed_at = self.clock()
                if self._shown is not None and self._shown.get("folder") == worker.folder:
                    # A newer question there: "both" or "Bob" now answers it, not the
                    # emails read back before it.
                    self._shown = None
                self._save()
            return {"kind": kind, "card_id": card_id, "project": worker.project}
        to = " ".join(to.split())
        subject = " ".join(subject.split())
        label = title + "".join(
            f" ({part})" for part in (f"to {to}" if to else "", subject) if part
        )
        card = {
            "title": f"🔴 {label}",
            "body": f"{worker.project} waits for your yes on exactly this:\n{what.strip()}",
            "level": "yours",
            "levelReason": "Client, publishing or money: only your yes.",
            "urgent": True,
            "options": _letters(["Yes, exactly this", "No, don't", "Change it first (say how)"]),
            # The Deck refuses a new card without a pick (7 Dec 2026: the Chris email
            # card never showed). Nothing happens until he answers it themselves.
            "rec": {"option": "A", "why": "Checked and ready; it goes only when you say yes."},
            "status": "open",
        }
        card_id = self._add_card(worker.folder, card, YES_TOPIC)
        async with self._lock:
            worker.needs_yes = True
            entry = _Yes(
                sid,
                worker.folder,
                worker.project,
                title,
                what.strip(),
                card_id,
                self.clock(),
                to=to,
                subject=subject,
            )
            # A new yes for the same email (same chat, recipient and subject) replaces
            # the old one, so their plain "yes" points at one thing (7 Dec 2026: three
            # waiting requests for Chris's email made every "yes" approve nothing).
            if to or subject:
                self._yeses = [
                    y
                    for y in self._yeses
                    if not (y.sid == sid and y.to == to and y.subject == subject)
                ]
            # This request's own entry: another worker may add one before we return.
            self._yeses.append(entry)
            self._save()
        ping = "" if self.owner_id is None else f" <@{self.owner_id}>"
        await self.post(f"🔴 {worker.project} needs your yes: {label}{ping}", [])
        if spoken_yes_enabled():
            # He sees the whole email where he talks, never a "tap for the whole text".
            whole = (
                f"✉️ The whole email, word for word:\nTo: {to or '(not given)'}\n"
                f"Subject: {subject or '(not given)'}\n\n{what.strip()}\n\n"
                "Say yes to send it, or say what to change."
            )
            for part in chunks(whole):
                await self.post(part, [])
        return {
            "kind": kind,
            "card_id": card_id,
            "project": worker.project,
            "draft_id": entry.draft_id,
        }

    def _add_card(self, folder: str, card: dict[str, object], topic: str) -> str | None:
        if self.deck is None:
            return None
        try:
            ids = self.deck.add_cards(folder, [card], topic=topic)
        except Exception:
            logger.warning("Ultraplan worker could not put a card on the Deck", exc_info=True)
            return None
        return ids[0] if ids else None

    def verify(self, sid: int, draft: str, *, to: str, subject: str, what: str) -> bool:
        """May worker ``sid`` send this email? Only the owner's yes for exactly this draft counts."""
        if draft_id(to, subject, what) != draft:
            return False
        return any(a["sid"] == int(sid) and a["draft_id"] == draft for a in self._approved)

    def waiting_yeses(self) -> list[dict[str, Any]]:
        return [asdict(y) for y in self._yeses]

    def reports(self) -> list[dict[str, Any]]:
        """Every kept report record (project, folder, short, at), oldest first."""
        return [dict(r) for r in self._reports]

    # -- their spoken yes (CCDB_ULTRAPLAN_SPOKEN_YES) ------------------------------------

    def _address(self, folder: str) -> set[str]:
        """The words that name *folder*'s project when he speaks to it: its folder and
        project name and its crew word ("Castor"). Never a yes, no or question word."""
        words = _words(os.path.basename(folder))
        worker = self._workers.get(folder)
        if worker is not None:
            words |= _words(worker.project)
        crew = folder_labels.seeded().get(os.path.basename(folder).lower())
        if crew:
            words.add(crew)
        return words - (_YES_WORDS | _NO_WORDS | _QUESTION_WORDS | _CONDITION_WORDS)

    def _spoken_name(self, folder: str) -> str:
        """The project as he reads it: crew name plus plain project name
        ("Castor (Acme email system)"), never a folder name."""
        worker = self._workers.get(folder)
        name = worker.project if worker is not None else os.path.basename(folder)
        plain = " ".join(re.split(r"[-_\s]+", name)).strip() or name
        plain = plain[:1].upper() + plain[1:]
        crew = folder_labels.seeded().get(os.path.basename(folder).lower())
        return f"{crew.capitalize()} ({plain})" if crew else plain

    def _heard(self, text: str, scope: str | None) -> list[str]:
        """Their words, without the project's leading address ("For Castor, yes" ->
        "yes") when the yes was said to one project."""
        tokens = _WORD.findall(text.lower())
        if scope is None:
            return tokens
        address = self._address(scope)
        n = 0
        while n < len(tokens) and tokens[n] in address | _ADDRESS_LEAD:
            n += 1
        return tokens[n:] if any(t in address for t in tokens[:n]) else tokens

    def _shown_now(self, scope: str | None = None) -> dict[str, Any] | None:
        """The read-back their words may still answer (spoken yes on, shown lately)."""
        shown = self._shown
        if shown is None or not spoken_yes_enabled():
            return None
        if self.clock() - float(shown.get("at") or 0) > READ_BACK_SECONDS:
            return None
        if scope is not None and shown.get("folder") != scope:
            return None
        return shown

    def spoken_yes(self, folder: str, text: str) -> bool:
        """Is *text*, which the sorter sent to *folder*, a plain yes to an email waiting
        there? It must start with a yes word once the project's name is left off, and
        hold no question, "no", condition or word that is not that project's."""
        scope = os.path.normpath(folder)
        waiting = [y for y in self._yeses if y.folder == scope]
        tokens = self._heard(text, scope)
        if not waiting or not _starts_yes(tokens) or "?" in text:
            return False
        said = set(tokens)
        if said & (_NO_WORDS | _CONDITION_WORDS | _QUESTION_WORDS):
            return False
        address = self._address(scope)
        names: set[str] = set()
        for y in waiting:
            names |= _ids(y)
        names -= address
        if said - (set(_GENERIC) | _SPOKEN_FILLER | address | names):
            return False
        # A bare yes ("Yes pls") is about the email only while it is the newest thing
        # asked there; after a newer "is it right?" card it answers that question.
        worker = self._workers.get(scope)
        guessed = worker.guessed_at if worker is not None else None
        bare = not said & (_EMAIL_WORDS | names)
        return not (bare and guessed is not None and guessed > max(y.at for y in waiting))

    def _exact_pick(self, text: str, scope: str) -> bool:
        """Is the whole reply exactly a pick and nothing else: "both", "all", "the first
        one", or a name or subject word only one of *scope*'s waiting emails has ("Bob",
        "the one to Bob")?"""
        said = " ".join(_WORD.findall(text.lower()))
        if said in _PICK_PHRASES:
            return True
        name = said.removeprefix("the one to ")
        if not name or " " in name or name in _GENERIC:
            return False
        address = self._address(scope)
        return sum(1 for y in self._yeses if y.folder == scope and name in _ids(y) - address) == 1

    def _spoken_approval(self, text: str, scope: str, shown: dict[str, Any] | None) -> bool:
        """An approval he spoke needs a reply that starts with a yes word, or (right after
        a read-back) one that is exactly a pick. No filler: "Thanks, that's all" is not one."""
        return _starts_yes(self._heard(text, scope)) or (
            shown is not None and self._exact_pick(text, scope)
        )

    def read_back_folder(self, text: str) -> str | None:
        """The project whose read-back *text* answers ("the first one", "both", a
        name in it), else ``None``. Only soon after it was shown, and only a reply that
        is exactly a pick, or starts with a yes and holds only words that pick (no
        question, "no", or anything else)."""
        shown = self._shown_now()
        if shown is None:
            return None
        scope = str(shown["folder"])
        if not self._spoken_approval(text, scope, shown):
            return None
        address = self._address(scope)
        said = set(self._heard(text, scope))
        names: set[str] = set()
        for y in self._yeses:
            if y.folder == scope:
                names |= _ids(y)
        names -= address
        if "?" in text or not said & (set(_ORDINALS) | _ALL_WORDS | names):
            return None
        if said & (_NO_WORDS | _QUESTION_WORDS | (_CONDITION_WORDS - set(_ORDINALS))):
            return None
        known = set(_GENERIC) | _SPOKEN_FILLER | set(_ORDINALS) | address | names
        return None if said - known else scope

    def took_yes(self, piece: str) -> bool:
        """Was this sorter piece answered as a yes already?"""
        return piece in self._yes_pieces

    async def yes(
        self,
        text: str,
        *,
        card_id: str | None = None,
        folder: str | None = None,
        piece: str | None = None,
    ) -> dict[str, Any]:
        """The owner said yes: approve exactly what he meant, or read back what waits.

        A vague yes never sends anything: generic words ("it", "this", "send it",
        "yes") point at nothing. With two or more waiting, only "both"/"all" or a
        word that only one waiting item has (a name, subject or amount) approves;
        otherwise each is read back in one line and nobody is woken. Questions,
        changes, conditions, "no"/"wait" and any word that is not part of what it
        approves ("Charlie", "$500") approve nothing.

        ``folder``: their spoken yes the sorter sent to that project; only its emails
        count and its leading name ("For Castor, yes") is left off. After such a
        read-back "the first one" or "both" picks the emails shown, unless one of them
        changed since (then it is read back again). ``piece``: the sorter piece, kept so
        a retried post never answers twice.
        """
        async with self._lock:
            if piece is not None and piece in self._yes_pieces:
                return {"status": "already"}
            if piece is not None:
                self._yes_pieces = [*self._yes_pieces, piece][-MAX_ACCEPTED:]
                self._save()
            scope = os.path.normpath(folder) if folder else None
            waiting = [y for y in self._yeses if scope is None or y.folder == scope]
            if not waiting:
                return {"status": "none"}
            tokens = self._heard(text, scope)
            said = set(tokens)
            shown = self._shown_now(scope)
            ordinals = [t for t in dict.fromkeys(tokens) if t in _ORDINALS] if shown else []
            # An ordinal answering a read-back is a pick, not a condition ("first").
            picks = set(ordinals)
            extra = (_SPOKEN_FILLER | self._address(scope)) if scope is not None else set()
            asked = "?" in text or (bool(tokens) and tokens[0] in _QUESTION_WORDS)
            refused = bool((said - picks) & (_NO_WORDS | _CONDITION_WORDS | _QUESTION_WORDS))
            if scope is None:
                agreed = bool(tokens) and tokens[0] in _YES_WORDS
            else:
                # Spoken (The owner, 8 Dec 2026): a yes word first, or exactly a pick below.
                agreed = _starts_yes(tokens)
            spoken_ok = scope is None or self._spoken_approval(text, scope, shown)
            ids = {id(y): _ids(y) for y in waiting}
            # The words must pick out one definite set: naming words narrow the
            # waiting items to those that have them all; then the count must fit:
            # "both" = exactly two, "all" = every one picked, no count word = one.
            naming = said - _GENERIC - extra - picks
            picked = [y for y in waiting if naming <= ids[id(y)]] if naming else list(waiting)
            if said & _BOTH_WORDS:
                fits = len(picked) == 2
            elif said & _ALL_WORDS:
                fits = len(picked) >= 1
            else:
                fits = len(picked) == 1
            chosen: list[_Yes] = []
            if card_id:
                chosen = [y for y in waiting if y.card_id == card_id]
            elif fits and not (said & _BOTH_WORDS and said & (_ALL_WORDS - _BOTH_WORDS)):
                chosen = picked
            # A shown email that changed since the read-back: read back again.
            current = {y.draft_id for y in waiting}
            changed = shown is not None and any(d not in current for d in shown.get("drafts", []))
            if ordinals and not card_id:
                chosen = [] if changed else _by_place(shown, ordinals, waiting)
                agreed = bool(chosen)
            # After a read-back, "both", "all" or a name that picks a set is the answer.
            agreed = agreed or (
                (self._read_back or shown is not None)
                and bool(chosen)
                and bool(naming or said & _ALL_WORDS)
            )
            known = set(_GENERIC) | extra | picks
            for picked in chosen:
                known |= ids[id(picked)]
            if asked or refused or not agreed or said - known or changed or not spoken_ok:
                chosen = []
            if not chosen and scope is not None:
                # One line (The owner, q1189 A), their next words pick: kept for them.
                self._read_back = True
                self._shown = {
                    "folder": scope,
                    "drafts": [y.draft_id for y in waiting],
                    "at": self.clock(),
                }
                self._save()
                readback = _one_line(waiting, self._spoken_name(scope))
            elif not chosen:
                self._read_back = True
                self._shown = None
                shown = waiting
                lines = [
                    f"{len(shown)} things wait for your yes:"
                    if len(shown) > 1
                    else "This waits for your yes:"
                ]
                lines += [f"• {y.project}: {_label(y)}" for y in shown]
                if len(shown) > 1:
                    lines.append(
                        "Say 'both' or a name." if len(shown) == 2 else "Say 'all' or a name."
                    )
                else:
                    lines.append("Say 'yes' to go ahead.")
                readback = "\n".join(lines)
            else:
                readback = ""
                self._read_back = False
                self._shown = None
                for picked in chosen:
                    self._yeses.remove(picked)
                    still = any(y.folder == picked.folder for y in self._yeses)
                    worker = self._workers.get(picked.folder)
                    if worker is not None:
                        worker.needs_yes = still
                    self._approved.append({"sid": picked.sid, "draft_id": picked.draft_id})
                    self._approved = self._approved[-MAX_KEPT_REPORTS:]
                    approved = _APPROVED.format(
                        card=picked.card_id or "(no card)",
                        to=picked.to or "(not given)",
                        subject=picked.subject or "(not given)",
                        draft=picked.draft_id,
                        title=picked.title,
                        what=picked.what,
                    )
                    if worker is not None and worker.sid == picked.sid:
                        # Sending what he approved: saved first, resumes after a restart.
                        worker.busy = True
                        self._queue(worker, approved, f"yes:{picked.draft_id}:{picked.at}")
                    else:
                        await self.sessions.message(picked.sid, approved)
                self._save()
                for worker in self._workers.values():
                    if worker.outbox:
                        await self._send(worker)
        if readback:
            await self.post(readback, [])
            return {"status": "ask", "readback": readback}
        return {
            "status": "approved",
            "approved": [
                {
                    "project": y.project,
                    "title": y.title,
                    "card_id": y.card_id,
                    "to": y.to,
                    "subject": y.subject,
                    "draft_id": y.draft_id,
                }
                for y in chosen
            ],
        }

    # -- quiet watch --------------------------------------------------------------

    async def check_quiet(self) -> list[tuple[str, str]]:
        """Restart a worker quiet for 30 minutes once; tell the owner once if still quiet."""
        now = self.clock()
        done: list[tuple[str, str]] = []
        tell: list[str] = []
        back: list[str] = []
        async with self._lock:
            # Words saved for a worker that could not take them yet (its CLI would not
            # start): hand them over now; a session that already has them skips them.
            for worker in self._workers.values():
                if not worker.outbox or worker.paused:
                    continue
                try:
                    await self._send(worker)
                except Exception:
                    logger.warning(
                        "Ultraplan worker %s still cannot start", worker.project, exc_info=True
                    )
                    continue
                back.append(worker.project)
                done.append((worker.project, "resumed"))
            for worker in self._running():
                assert worker.sid is not None
                seen = self.sessions.last_seen(worker.sid)
                if seen is None or now - seen < self.quiet:
                    continue
                if worker.restarts == 0:
                    worker.restarts = 1
                    await self.sessions.restart(
                        worker.sid, _RESTART.format(folder=worker.folder, notes=NOTES_DIR)
                    )
                    done.append((worker.project, "restarted"))
                elif not worker.told_stuck:
                    worker.told_stuck = True
                    tell.append(worker.project)
                    done.append((worker.project, "told"))
            if done:
                self._save()
        for project in tell:
            await self.post(
                f"⚠️ {project}'s worker is still stuck after a restart (quiet 30 min).", []
            )
        if back:
            await self.post(f"🔄 Resumed: {', '.join(back)}", [])
        return done

    async def watch(self, every: float = 60.0) -> None:
        """Run :meth:`check_quiet` forever (the bot's background task)."""
        while True:
            await asyncio.sleep(every)
            try:
                await self.check_quiet()
            except Exception:
                logger.exception("Ultraplan worker quiet check failed")

    # -- status -------------------------------------------------------------------

    def status(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for worker in self._workers.values():
            if worker.needs_yes:
                state = "needs your yes"
            elif worker.told_stuck:
                state = "stuck"
            elif worker.sid is not None and self.sessions.is_running(worker.sid):
                state = "working"
            elif worker.pending:
                state = "waiting in line"
            else:
                state = "idle"
            running = worker.sid is not None and self.sessions.is_running(worker.sid)
            # ``state`` is the one most urgent word; ``running`` and ``pending`` stay true
            # beside it (a running worker that waits for a yes is still working).
            out[worker.project] = {
                "folder": worker.folder,
                "sid": worker.sid,
                "state": state,
                "running": running,
                "pending": bool(worker.pending),
            }
        return out

    # -- disk ---------------------------------------------------------------------

    @property
    def _file(self) -> Path:
        return self.root / "workers.json"

    def _save(self) -> None:
        data = {
            "workers": [asdict(w) for w in self._workers.values()],
            "yeses": [asdict(y) for y in self._yeses],
            "reports": self._reports,
            "approved": self._approved,
            "hold_new": self._hold_new,
            "shown": self._shown,
            "yes_pieces": self._yes_pieces,
        }
        try:
            self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
            tmp = self._file.with_suffix(".tmp")
            tmp.write_text(json.dumps(data), encoding="utf-8")
            os.replace(tmp, self._file)
        except OSError:
            logger.warning("Ultraplan workers: could not save %s", self._file)

    def _load(self) -> None:
        try:
            data = json.loads(self._file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        try:
            for raw in data.get("workers", []):
                worker = Worker(**raw)
                self._workers[worker.folder] = worker
            self._yeses = [_Yes(**raw) for raw in data.get("yeses", [])]
            self._reports = [r for r in data.get("reports", []) if isinstance(r, dict)]
            self._approved = [a for a in data.get("approved", []) if isinstance(a, dict)]
            self._hold_new = data.get("hold_new") is True
            shown = data.get("shown")
            self._shown = shown if isinstance(shown, dict) else None
            self._yes_pieces = [p for p in data.get("yes_pieces", []) if isinstance(p, str)]
        except TypeError:
            logger.warning("Ultraplan workers: %s is unreadable, starting empty", self._file)
            self._workers.clear()
            self._yeses = []
            self._reports = []


def _receipt(pieces: list[dict[str, Any]], states: list[str | None]) -> dict[str, Any]:
    """What a same-request retry gets back instead of a second hand-off."""
    failed = any(s is None for s in states)
    return {
        "status": "partly failed" if failed else "routed",
        "pieces": [
            {
                "project": p.get("project"),
                "folder": p.get("folder"),
                "action": "failed" if s is None else "worker",
                "worker": s,
            }
            for p, s in zip(pieces, states, strict=True)
        ],
    }


def draft_id(to: str, subject: str, what: str) -> str:
    """The exact email's id: recipient, subject and text, normalised the way cards store them."""
    exact = "\n".join((" ".join(to.split()), " ".join(subject.split()), what.strip()))
    return hashlib.sha256(exact.encode("utf-8")).hexdigest()[:16]


def _label(waiting: _Yes) -> str:
    """``Send this email? (to Bob) (Quote $400)``: the title with who and what."""
    extra = (f"to {waiting.to}" if waiting.to else "", waiting.subject)
    return waiting.title + "".join(f" ({part})" for part in extra if part)


def _one_line(waiting: list[_Yes], project: str) -> str:
    """One project's waiting emails read back in one line, numbered in the order a
    following "the first one" picks them."""
    if len(waiting) == 1:
        label = _label(waiting[0])
        return f"{project} waits for your yes on one email: {label}. Say 'yes' to send it."
    places = ("first", "second", "third", "fourth")
    shown = " · ".join(f"{n}) {_label(y)}" for n, y in enumerate(waiting, 1))
    names = ", ".join(f"'the {places[n]} one'" for n in range(min(len(waiting), len(places))))
    count = "'both'" if len(waiting) == 2 else "'all'"
    return (
        f"{project} has {len(waiting)} emails waiting for your yes: {shown}. "
        f"Say {names}, {count} or a name."
    )


def _by_place(shown: dict[str, Any] | None, ordinals: list[str], waiting: list[_Yes]) -> list[_Yes]:
    """The one shown email their ordinal names ("the first one"); two ordinals ("the
    second one first") are unclear and pick nothing."""
    drafts = list((shown or {}).get("drafts") or [])
    if len(ordinals) != 1 or not drafts:
        return []
    n = _ORDINALS[ordinals[0]]
    if not -len(drafts) <= n < len(drafts):
        return []
    return [y for y in waiting if y.draft_id == drafts[n]][:1]


def _ids(waiting: _Yes) -> set[str]:
    """The words that can point at a waiting yes: its project, title, recipient, subject
    and card. Never its body: a name mentioned in an email is not who it goes to."""
    words = _words(
        f"{waiting.project} {waiting.title} {waiting.to} {waiting.subject} {waiting.card_id or ''}"
    )
    return (words | _words(os.path.basename(waiting.folder))) - _GENERIC


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:50] or "project"
