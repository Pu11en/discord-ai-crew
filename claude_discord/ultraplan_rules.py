"""Ultraplan's fixed rules: messages that go straight to the right place, no AI.

The owner's cards (5 Dec 2026): card answers like "102 A", stop / pause / go on /
undo, and anything typed in a project's own channel are routed by fixed rules,
instantly, with no model in the path. Only free-form talk goes to a sorter.

- **Card answers** ("372 A", "q54 B", "372 A, 340 B", "102 A and C"): card
  numbers never repeat across projects, so the number alone names the card and
  its project tab. The answer is written onto that card and the project's worker
  is told. A number on no tab, or on two tabs, is said in one line; nothing is
  guessed.
- **Spoken card answers** (7 Dec 2026, :mod:`spoken_cards`): "Six twenty seven,
  yes.", "four nine four A", "A for five o two", "620 seen" (an info card he read),
  "677 no" (skip it for now: the card is deferred). A message that is nothing but
  those is handled here like typed answers. Inside a longer voice message,
  :meth:`FixedRules.answers_inside` writes them before the sorter runs, and the
  sorter is told to leave those words out; there, a "yes", "seen" or "no" only
  counts for a card still waiting on them, and a letter only one the card offers.
- **Stop / pause** ("stop the email one", "pause Acme gaming", "stop
  everything"): stops only the named project's work, or all work including
  builds; each keeps its work so far. **Go on** ("go on", "resume everything")
  picks it back up. A bare "stop" or "go on" means the project he was just
  talking about.
- **Undo**: the last thing in the project he was just talking about; the
  project's worker is told to undo its last change.
- **Switches** (7 Dec 2026, :mod:`ultraplan_switches`): "turn off recording", "stop
  streaming", "turn the recording back on" run the instance's own on/off command
  (Streaming's recording switch) and say what it printed. A switch word wins over a
  project of the same name, so "stop streaming" never pauses the Streaming chat.
- **Project channel**: a message typed in a project's own channel goes to that
  project's worker.
- "What's running?" stays with :mod:`ultraplan_status` (its own fixed words).

The Discord message id is the key: the same message handled again (a catch-up
after a restart) does nothing the second time. A stop or undo whose project
can't be named falls through to the sorter (it may just be talk).

Off unless ``CCDB_ULTRAPLAN_FIXED_RULES=on``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from . import spoken_cards, ultraplan_switches
from .ultraplan import new_project_name

logger = logging.getLogger(__name__)

ENV = "CCDB_ULTRAPLAN_FIXED_RULES"
_ON = frozenset({"1", "on", "true", "yes"})
#: How many handled message ids are remembered (a catch-up never reaches further back).
MAX_HANDLED = 2000
#: Longest message read as card answers or a command (anything longer is talk).
MAX_RULE_CHARS = 400
#: How long a worker may take to accept words before it counts as not told (retried).
DELIVER_TIMEOUT = 20.0


def enabled(env: Mapping[str, str] | None = None) -> bool:
    return (env if env is not None else os.environ).get(ENV, "").strip().lower() in _ON


# -- reading the words ----------------------------------------------------------

_SAME = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})
_LETTER = r"[a-h](?![a-z0-9])"
#: "601 yes": yes takes the card's marked pick ("yes is always what you recommend", 7 Dec).
_YES = r"(?:yes|yeah|yep|yup|ok(?:ay)?)(?![a-z0-9])"
_ANSWER = re.compile(
    rf"(?:card\s+)?q?\s*(\d{{1,6}})\s*[:.)\-]?\s*"
    rf"({_YES}|{_LETTER}(?:\s*(?:\+|&|/|,|and)\s*{_LETTER})*)"
)
#: The option a "yes" stands for until the card's pick is looked up.
YES = spoken_cards.YES
#: "620 seen": closes an info card (its "Got it"); a decision card stays open.
SEEN = spoken_cards.SEEN
#: "677 no": skip it for now; the card is deferred, never answered.
DEFER = spoken_cards.DEFER
#: Card states that still wait on them (a spoken yes/seen/no inside a rant needs one).
WAITING = frozenset({"open", "reopened", "deferred"})
_GAP = re.compile(r"\s*(?:,|;|\.|&|\band\b|\n)*\s*")


@dataclass(frozen=True)
class Answer:
    card: str  #: ``q372``
    options: tuple[str, ...]  #: ``("A",)`` or several


def parse_answers(text: str) -> list[Answer] | None:
    """The card answers when the whole message is nothing but card answers."""
    words = text.translate(_SAME).strip().lower().rstrip("!.")
    if not words or len(words) > MAX_RULE_CHARS:
        return None
    out: list[Answer] = []
    at = 0
    while at < len(words):
        found = _ANSWER.match(words, at)
        if found is None:
            return None
        letters = (
            (YES,)
            if re.fullmatch(_YES, found.group(2))
            else tuple(
                dict.fromkeys(
                    c.upper() for c in re.findall(r"(?<![a-z])[a-h](?![a-z])", found.group(2))
                )
            )
        )
        # "372 A and 340 B": the letters stop before the next number.
        out.append(Answer(card=f"q{int(found.group(1))}", options=letters))
        at = found.end()
        gap = _GAP.match(words, at)
        if gap is not None:
            at = gap.end()
    merged: dict[str, Answer] = {}
    for answer in out:
        merged[answer.card] = answer  # the same card twice: the later answer wins
    return list(merged.values()) or None


def parse_spoken(text: str) -> list[Answer] | None:
    """The answers when a short message is nothing but spoken card answers
    ("Six twenty seven, yes.", "yes to six twenty-two")."""
    found = spoken_cards.only_answers(text)
    if not found:
        return None
    return [Answer(card=s.card, options=s.options) for s in found]


@dataclass(frozen=True)
class Inside:
    """Card answers found inside a longer message (:meth:`FixedRules.answers_inside`)."""

    lines: list[str]  #: what to say in Ultraplan (empty for a repeat)
    #: Their words for each answer written on the Deck: the sorter leaves them out.
    handled: list[str]


STOP = "stop"
GO_ON = "go_on"
UNDO = "undo"

_ALL = r"(?:everything|all(?: of it| work| the work| jobs)?|it all|every(?:thing| project| job))"
_POLITE = r"(?:(?:ok(?:ay)?|hey|please|ultraplan)[,\s]+)*"
_STOP_WORDS = r"(?:stop|pause|halt|hold)"
_GO_WORDS = r"(?:go on|resume|continue|unpause|carry on|keep going|start again)"
_TAIL = r"(?:\s+(?:please|now|for now))*"
_COMMANDS = [
    (STOP, re.compile(rf"^{_POLITE}{_STOP_WORDS}\s+{_ALL}{_TAIL}$")),
    (GO_ON, re.compile(rf"^{_POLITE}{_GO_WORDS}\s+(?:with\s+)?{_ALL}{_TAIL}$")),
]
_NAMED = [
    (
        STOP,
        re.compile(
            rf"^{_POLITE}{_STOP_WORDS}(?:\s+(?:work\s+on|working\s+on))?(?:\s+(.+?))?{_TAIL}$"
        ),
    ),
    (GO_ON, re.compile(rf"^{_POLITE}{_GO_WORDS}(?:\s+(?:with|on))?(?:\s+(.+?))?{_TAIL}$")),
    (
        UNDO,
        re.compile(
            rf"^{_POLITE}undo(?:\s+(?:that|it|this|the last (?:thing|change)))?"
            rf"(?:\s+(?:in|on|for)\s+(.+?))?{_TAIL}$"
        ),
    ),
]


@dataclass(frozen=True)
class Command:
    verb: str  #: :data:`STOP`, :data:`GO_ON` or :data:`UNDO`
    everything: bool = False
    #: The project as he said it ("the email one"); empty = the one he was just on.
    name: str = ""


def parse_command(text: str) -> Command | None:
    words = re.sub(r"\s+", " ", text.translate(_SAME).strip().lower()).rstrip("!.")
    if not words or len(words) > MAX_RULE_CHARS:
        return None
    for verb, pattern in _COMMANDS:
        if pattern.match(words):
            return Command(verb, everything=True)
    for verb, pattern in _NAMED:
        found = pattern.match(words)
        if found:
            return Command(verb, name=(found.group(1) or "").strip())
    return None


_FILLER = frozenset(
    {
        "the",
        "one",
        "project",
        "projects",
        "work",
        "worker",
        "build",
        "job",
        "on",
        "for",
        "in",
        "of",
        "my",
        "that",
        "chat",
    }
)


def _words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _FILLER]


def match_projects(name: str, folders: Sequence[str]) -> list[str]:
    """Every folder the spoken name fits: all its words are in the folder's name."""
    want = _words(name)
    if not want:
        return []
    hits = []
    for folder in dict.fromkeys(os.path.normpath(f) for f in folders):
        have = re.findall(r"[a-z0-9]+", Path(folder).name.lower())
        joined = "".join(have)
        if all(w in have or (len(w) > 3 and w in joined) for w in want):
            hits.append(folder)
    exact = [
        f for f in hits if "".join(re.findall(r"[a-z0-9]+", Path(f).name.lower())) == "".join(want)
    ]
    return exact or hits


def channel_folder(channel_name: str, folders: Sequence[str]) -> str | None:
    """The project a project channel belongs to (``🎬-blue-harbor`` → ``.../blue-harbor``).

    Matched the way project channels are named (icon + folder slug + word); ``None`` when
    no project, or more than one, has that name."""
    from .project_channels import match_folders

    hits = match_folders(channel_name, list(dict.fromkeys(os.path.normpath(f) for f in folders)))
    return hits[0] if len(hits) == 1 else None


def pretty(folder: str) -> str:
    """``acme-email-system`` → ``Acme email system``."""
    words = re.sub(r"[-_]+", " ", Path(folder).name).strip()
    return words[:1].upper() + words[1:] if words else folder


# -- where things go ------------------------------------------------------------


@dataclass(frozen=True)
class CardHit:
    card: str
    folder: str  #: the project folder the tab belongs to
    session: str  #: the Deck session folder holding the card
    title: str = ""
    status: str = ""
    #: The letters the card offers (``("A", "B")``); an answer must use only these.
    options: tuple[str, ...] = ()
    #: The card's marked pick (what "yes" means), ``""`` when none.
    rec: str = ""
    #: An info card: its only choice is "Got it" (a note to read, nothing to decide).
    info: bool = False


class Cards(Protocol):
    def find_card(self, card: str) -> list[CardHit]: ...

    def answer_card(self, hit: CardHit, options: Sequence[str], note: str) -> None: ...

    # Optional: ``defer_card(hit, note)`` marks a card "skip for now" ("677 no").


#: ``new_project("q601")`` -> the line to say (``None`` = nothing to say).
NewProjectFn = Callable[[str], Awaitable[str | None]]


class Work(Protocol):
    def projects(self) -> list[str]: ...

    async def stop(self, folder: str | None) -> list[str]: ...

    async def go_on(self, folder: str | None) -> list[str]: ...

    async def deliver(self, folder: str, words: str, *, key: str) -> bool: ...


UNDO_WORDS = (
    '↩️ the owner said "undo" in Ultraplan: undo the last thing you did in this project '
    "(revert your last commit or put back your last change), keep everything else, then "
    "say in one line what you undid."
)
GO_ON_HINT = 'Say "go on" to pick it back up.'
HELD_HINT = 'New work there waits until you say "go on".'
#: Card states for a yes to a new-project card: the project is still to be made / was.
START, STARTED = "start", "started"
CARD_WORDS = (
    "🗳️ the owner answered on the Deck by number in Ultraplan: {answers}. Carry on with them."
)


@dataclass
class Handled:
    """What a message did: the lines to post back (empty for a repeat)."""

    lines: list[str]
    repeat: bool = False


class FixedRules:
    """Route one message by fixed rules; ``None`` = not a rule message (sorter's turn).

    - Card answers are written one message at a time (a short lock around the Deck
      writes only). Each card-answer message keeps a small saved record: each card
      written, each project's worker told, so a message handled again after a crash
      finishes only what is missing.
    - A card remembers the newest message that answered it (Discord ids grow with
      time). An older message never overwrites a newer answer on the Deck, and its
      answer is never sent to the worker once a newer one exists: the worker only ever
      hears a card's newest answer.
    - Telling a worker happens outside that lock, with a time limit: a worker that
      stalls never holds up stop, go on or the next answer. One that did not take it
      is said in one line and told again beside the next message (never twice: each
      telling is in flight at most once).
    """

    def __init__(
        self,
        cards: Cards | None,
        work: Work,
        *,
        state_file: str | None = None,
        deliver_timeout: float = DELIVER_TIMEOUT,
    ) -> None:
        self.cards = cards
        self.work = work
        self.state_file = Path(state_file) if state_file else None
        self.deliver_timeout = deliver_timeout
        self._handled: list[str] = []
        #: Card-answer messages not finished yet: key -> {"cards": {q: {state, folder,
        #: said}}, "told": [folders]}.
        self._open: dict[str, dict[str, Any]] = {}
        #: Card -> the newest message id that answered it.
        self._card_by: dict[str, int] = {}
        self.last_project: str | None = None
        self._cards_lock = asyncio.Lock()
        #: Messages being handled right now (the same message twice at once runs once).
        self._busy: set[str] = set()
        #: (message, folder) tellings in flight.
        self._telling: set[tuple[str, str]] = set()
        self._tasks: set[asyncio.Task[Any]] = set()
        #: ``new_project(card)`` makes the project for a yes to a "Start a new project
        #: for X?" card and returns one line (set by the bot; ``None`` = just save it).
        self.new_project: NewProjectFn | None = None
        #: The instance's on/off switches ("turn off recording"); none by default.
        self.switches: list[ultraplan_switches.Switch] = []
        self._load()

    # -- memory ------------------------------------------------------------------

    def note_project(self, folder: str) -> None:
        """He just talked about *folder* (a routed piece, a card answer, a channel)."""
        self.last_project = os.path.normpath(folder)
        self._save()

    def seen(self, key: str) -> bool:
        return key in self._handled

    def _mark(self, key: str) -> None:
        self._handled = [*self._handled, key][-MAX_HANDLED:]
        self._open.pop(key, None)
        self._save()

    def _load(self) -> None:
        if self.state_file is None:
            return
        try:
            data = json.loads(self.state_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(data, dict):
            return
        handled = data.get("handled")
        if isinstance(handled, list):
            self._handled = [str(h) for h in handled][-MAX_HANDLED:]
        last = data.get("last_project")
        self.last_project = last if isinstance(last, str) and last else None
        opened = data.get("open")
        if isinstance(opened, dict):
            self._open = {str(k): v for k, v in opened.items() if isinstance(v, dict)}
        card_by = data.get("card_by")
        if isinstance(card_by, dict):
            self._card_by = {str(k): v for k, v in card_by.items() if isinstance(v, int)}

    def _save(self) -> None:
        if self.state_file is None:
            return
        data = {
            "handled": self._handled,
            "last_project": self.last_project,
            "open": self._open,
            "card_by": self._card_by,
        }
        try:
            self.state_file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            tmp = self.state_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(data), encoding="utf-8")
            os.replace(tmp, self.state_file)
        except OSError:
            logger.warning("Ultraplan fixed rules: could not save %s", self.state_file)

    async def drain(self) -> None:
        """Wait for background retries (tests, shutdown)."""
        while self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)

    # -- Ultraplan messages --------------------------------------------------------

    async def handle(self, text: str, *, key: str) -> Handled | None:
        """A message typed in Ultraplan. ``key`` = its Discord message id."""
        flipped = ultraplan_switches.parse(text, self.switches)
        if flipped is not None:
            if self.seen(key) or key in self._busy:
                return Handled([], repeat=True)
            self._busy.add(key)
            try:
                line = await ultraplan_switches.flip(*flipped)
                self._mark(key)
            finally:
                self._busy.discard(key)
            return Handled([line])
        answers = (parse_answers(text) or parse_spoken(text)) if self.cards is not None else None
        command = parse_command(text) if answers is None else None
        if answers is None and command is None:
            return None
        if self.seen(key) or key in self._busy:
            self._retry_owed(skip=key)  # a catch-up still finishes what others owe
            return Handled([], repeat=True)
        self._busy.add(key)
        try:
            if answers is not None:
                async with self._cards_lock:
                    if self.seen(key):
                        return Handled([], repeat=True)
                    lines = self._write_cards(answers, key)
                lines += await self._tell(key)
            else:
                assert command is not None
                found = await self._command(command, key)
                if found is None:
                    return None
                lines = found
                self._mark(key)
        finally:
            self._busy.discard(key)
        self._retry_owed(skip=key)
        return Handled(lines)

    async def answers_inside(self, text: str, *, key: str) -> Inside:
        """Spoken card answers inside a longer message (the sorter's turn): each one a
        card still waiting on them confirms (or a letter the card offers) is written and
        its project's worker told, once per message. Returns the lines to say and their
        words for each written answer, which the sorter then leaves out."""
        if self.cards is None:
            return Inside([], [])
        found = spoken_cards.find(text, strict=True)
        if not found:
            return Inside([], [])
        mine = f"inside:{key}"
        usable: list[tuple[spoken_cards.Spoken, CardHit]] = []
        for spoken in found:
            try:
                hits = self.cards.find_card(spoken.card)
            except Exception:
                logger.warning("Ultraplan fixed rules: Deck unreadable", exc_info=True)
                return Inside([], [])
            if len({h.folder for h in hits}) != 1:
                continue
            hit = hits[0]
            option = spoken.options[0]
            if option in (YES, SEEN, DEFER):
                if hit.status not in WAITING:
                    continue  # a "yeah" in talk never changes an answered card
            elif option not in hit.options:
                continue
            usable.append((spoken, hit))
        handled = [spoken.said for spoken, _ in usable]
        if not usable or self.seen(mine) or mine in self._busy:
            return Inside([], handled)
        self._busy.add(mine)
        try:
            answers = [Answer(s.card, s.options) for s, _ in usable]
            async with self._cards_lock:
                if self.seen(mine):
                    return Inside([], handled)
                lines = self._write_cards(answers, mine)
            lines += await self._tell(mine)
        finally:
            self._busy.discard(mine)
        return Inside(lines, handled)

    @staticmethod
    def _order(key: str) -> int | None:
        return int(key) if key.isdigit() else None

    def _key_order(self, key: str) -> int | None:
        """A message's place in time: its id (``inside:<id>`` for answers in a rant)."""
        return self._order(key.removeprefix("inside:"))

    def _newer_than(self, card: str, key: str) -> bool:
        """A later message already answered *card* (this one is an old catch-up)."""
        mine, theirs = self._key_order(key), self._card_by.get(card)
        return mine is not None and theirs is not None and theirs > mine

    def _write_cards(self, answers: list[Answer], key: str) -> list[str]:
        """Write each answer onto its card (the caller holds the cards lock)."""
        assert self.cards is not None
        record = self._open.setdefault(key, {"cards": {}, "told": []})
        lines: list[str] = []
        for answer in answers:
            number = answer.card[1:]
            letters = "+".join(answer.options)
            done = record["cards"].get(answer.card)
            if isinstance(done, dict) and done.get("state") == "deferred":
                lines.append(f"⏭️ Card {number} skipped for now ({pretty(done['folder'])})")
                continue
            if isinstance(done, dict) and done.get("state") in ("saved", START, STARTED):
                lines.append(
                    f"✅ Card {number} → {done['said'].split()[-1]} ({pretty(done['folder'])})"
                )
                continue
            if self._newer_than(answer.card, key):
                record["cards"][answer.card] = {"state": "newer"}
                self._save()
                lines.append(f"↩️ Card {number}: a newer answer of yours is on it; kept that one.")
                continue
            try:
                hits = self.cards.find_card(answer.card)
            except Exception:
                logger.warning("Ultraplan fixed rules: Deck unreadable", exc_info=True)
                lines.append(
                    f"⚠️ Card {number}: I couldn't read the Deck just now; say it again in a minute."
                )
                record["cards"][answer.card] = {"state": "failed"}
                continue
            if not hits:
                lines.append(f"❓ Card {number} isn't on any Deck tab; nothing was changed.")
                record["cards"][answer.card] = {"state": "none"}
                continue
            if len({h.folder for h in hits}) > 1:
                tabs = " and ".join(pretty(h.folder) for h in hits)
                lines.append(
                    f"❓ Card {number} is on two tabs ({tabs}); say which, nothing was changed."
                )
                record["cards"][answer.card] = {"state": "none"}
                continue
            hit = hits[0]
            if answer.options == (DEFER,):
                lines.append(self._defer(hit, number, record, key))
                continue
            if answer.options == (SEEN,):
                # "Seen" only means he read it: it closes a note, never picks for them.
                if not hit.info or not hit.options:
                    lines.append(
                        f"👀 Card {number} ({pretty(hit.folder)}) is a question, so "
                        "\"seen\" didn't answer it; it's still open. Say a letter to pick."
                    )
                    record["cards"][answer.card] = {"state": "none"}
                    continue
                answer = Answer(answer.card, (hit.options[0],))
                letters = hit.options[0]
            if answer.options == (YES,):
                if not hit.rec:
                    lines.append(f"❓ Card {number} has no pick to say yes to; say a letter.")
                    record["cards"][answer.card] = {"state": "none"}
                    continue
                answer = Answer(answer.card, (hit.rec,))
                letters = hit.rec
            if not hit.options or not set(answer.options) <= set(hit.options):
                offered = (
                    f"{', '.join(hit.options[:-1])} or {hit.options[-1]}"
                    if len(hit.options) > 1
                    else (hit.options[0] if hit.options else "no lettered choices")
                )
                lines.append(f"❓ Card {number} offers {offered}; nothing was changed.")
                record["cards"][answer.card] = {"state": "none"}
                continue
            order = self._key_order(key)
            before = self._card_by.get(answer.card)
            if order is not None:
                # Saved before the write: a later replay of an older message sees it.
                self._card_by[answer.card] = max(order, before or 0)
            record["cards"][answer.card] = {"state": "writing", "folder": hit.folder}
            self._save()
            try:
                self.cards.answer_card(
                    hit, answer.options, f"From your message in Ultraplan: {letters}."
                )
            except Exception as exc:
                logger.warning(
                    "Ultraplan fixed rules: card %s not written", answer.card, exc_info=True
                )
                if before is None:
                    self._card_by.pop(answer.card, None)
                else:
                    self._card_by[answer.card] = before
                record["cards"][answer.card] = {"state": "failed"}
                self._save()
                lines.append(
                    f"⚠️ Card {number} ({pretty(hit.folder)}): "
                    f"the Deck refused it ({str(exc)[:120]})."
                )
                continue
            # A yes to "Start a new project for X?" makes the project (the hook does it,
            # in _tell) instead of telling the tab's chat.
            starts = (
                self.new_project is not None
                and answer.options == ("A",)
                and new_project_name(hit.title) is not None
            )
            record["cards"][answer.card] = {
                "state": START if starts else "saved",
                "folder": hit.folder,
                "said": f"{answer.card} {letters}",
            }
            self._save()
            lines.append(f"✅ Card {number} → {letters} ({pretty(hit.folder)})")
            self.note_project(hit.folder)
        return lines

    def _defer(self, hit: CardHit, number: str, record: dict[str, Any], key: str) -> str:
        """ "677 no": the card waits for later (deferred), no answer is written."""
        assert self.cards is not None
        defer = getattr(self.cards, "defer_card", None)
        if defer is None:
            record["cards"][hit.card] = {"state": "none"}
            return f"❓ Card {number}: skipping isn't possible on this Deck; say a letter."
        try:
            defer(hit, "From your message in Ultraplan: skip it for now.")
        except Exception as exc:
            logger.warning("Ultraplan fixed rules: card %s not deferred", hit.card, exc_info=True)
            record["cards"][hit.card] = {"state": "failed"}
            return (
                f"⚠️ Card {number} ({pretty(hit.folder)}): the Deck refused it ({str(exc)[:120]})."
            )
        order = self._key_order(key)
        if order is not None:
            self._card_by[hit.card] = max(order, self._card_by.get(hit.card) or 0)
        record["cards"][hit.card] = {"state": "deferred", "folder": hit.folder}
        self._save()
        return f"⏭️ Card {number} skipped for now ({pretty(hit.folder)})"

    def _owed(self, key: str) -> dict[str, list[str]]:
        """Per folder, this message's answers its worker still needs: saved, and still the
        card's newest answer (a newer message's answer replaces it)."""
        record = self._open.get(key) or {"cards": {}, "told": []}
        order = self._key_order(key)
        by_folder: dict[str, list[str]] = {}
        for card, done in record["cards"].items():
            if not isinstance(done, dict) or done.get("state") != "saved":
                continue
            newest = self._card_by.get(card)
            if order is not None and newest is not None and newest != order:
                continue
            by_folder.setdefault(done["folder"], []).append(done["said"])
        return {f: said for f, said in by_folder.items() if f not in record["told"]}

    async def _deliver(self, folder: str, words: str, key: str) -> bool:
        """Hand words to a worker, ``False`` when it did not take them in time."""
        try:
            return bool(
                await asyncio.wait_for(
                    self.work.deliver(folder, words, key=key), self.deliver_timeout
                )
            )
        except TimeoutError:
            logger.warning("Ultraplan fixed rules: %s did not take %s in time", folder, key)
        except Exception:
            logger.warning("Ultraplan fixed rules: %s not told %s", folder, key, exc_info=True)
        return False

    async def _tell(self, key: str) -> list[str]:
        """Tell each project's worker its answers; finish the message when nothing is owed."""
        record = self._open.get(key)
        if record is None:
            return []
        lines: list[str] = []
        for card, done in list(record["cards"].items()):
            if isinstance(done, dict) and done.get("state") == START:
                lines += await self._start_project(card, done)
        for folder, said in self._owed(key).items():
            if (key, folder) in self._telling:
                continue
            self._telling.add((key, folder))
            try:
                words = CARD_WORDS.format(answers=", ".join(said))
                ok = await self._deliver(folder, words, f"cards:{key}:{folder}")
            finally:
                self._telling.discard((key, folder))
            if ok:
                record["told"].append(folder)
                self._save()
            else:
                lines.append(
                    f"⚠️ {pretty(folder)}: the card is saved, but its worker didn't get it yet; "
                    "I'll tell it again with your next message."
                )
        settled = all(
            isinstance(c, dict) and c.get("state") != "writing" for c in record["cards"].values()
        )
        if settled and not self._owed(key):
            self._mark(key)
        return lines

    async def _start_project(self, card: str, done: dict[str, Any]) -> list[str]:
        """Run the new-project hook once for a yes; the answer is saved either way."""
        if (key := ("start", card)) in self._telling or self.new_project is None:
            return []
        self._telling.add(key)
        try:
            line = await self.new_project(card)
        except Exception as exc:
            logger.warning("Ultraplan fixed rules: new project for %s failed", card, exc_info=True)
            line = f"⚠️ Card {card[1:]} is saved, but the project wasn't made ({str(exc)[:120]})."
        finally:
            self._telling.discard(key)
        done["state"] = STARTED
        self._save()
        return [line] if line else []

    def _retry_owed(self, *, skip: str) -> None:
        """Beside the message just handled: tell workers still owed earlier answers,
        oldest message first. Never in the way of the message itself."""
        waiting = [
            k
            for k, record in self._open.items()
            if k != skip
            and all(
                isinstance(c, dict) and c.get("state") != "writing"
                for c in record.get("cards", {}).values()
            )
        ]
        if not waiting:
            return
        waiting.sort(key=lambda k: (self._key_order(k) is None, self._key_order(k) or 0))

        async def run() -> None:
            for k in waiting:
                if k in self._open:
                    await self._tell(k)

        task = asyncio.get_running_loop().create_task(run())
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def _target(self, command: Command) -> tuple[str | None, str | None]:
        """(folder, problem line). A name that fits no project = not a command."""
        if not command.name:
            if self.last_project is None:
                return None, '❓ Which project? Say it with the name, e.g. "stop Acme email".'
            return self.last_project, None
        hits = match_projects(command.name, self.work.projects())
        if not hits:
            return None, None
        if len(hits) > 1:
            names = ", ".join(pretty(h) for h in hits)
            return None, f'❓ "{command.name}" fits {names}; say which, nothing was changed.'
        return hits[0], None

    async def _command(self, command: Command, key: str) -> list[str] | None:
        if command.everything:
            if command.verb == STOP:
                stopped = await self.work.stop(None)
                if not stopped:
                    return ["⏹️ Stopped everything (nothing was running). " + HELD_HINT]
                return [f"⏹️ Stopped everything, work kept: {', '.join(stopped)}. " + GO_ON_HINT]
            back = await self.work.go_on(None)
            return [f"▶️ Going on: {', '.join(back)}." if back else "▶️ Nothing was stopped."]
        folder, problem = self._target(command)
        if folder is None:
            return [problem] if problem else None
        name = pretty(folder)
        self.note_project(folder)
        if command.verb == STOP:
            stopped = await self.work.stop(folder)
            if not stopped:
                return [f"⏹️ Stopped {name} (nothing was running). " + HELD_HINT]
            return [f"⏹️ Stopped {name}, work kept: {', '.join(stopped)}. " + GO_ON_HINT]
        if command.verb == GO_ON:
            back = await self.work.go_on(folder)
            return [
                f"▶️ {name} goes on: {', '.join(back)}."
                if back
                else f"▶️ Nothing was stopped in {name}."
            ]
        sent = await self._deliver(folder, UNDO_WORDS, f"undo:{key}")
        if not sent:
            return [f"⚠️ Couldn't reach {name}'s worker to undo; nothing was changed."]
        return [f"↩️ Undo sent to {name}: its last change gets put back."]

    # -- a project's own channel ---------------------------------------------------

    async def channel_message(self, folder: str, text: str, *, key: str) -> bool:
        """A message typed in *folder*'s own channel: straight to its worker."""
        if self.seen(key) or key in self._busy:
            return True
        self._busy.add(key)
        try:
            sent = await self._deliver(folder, text, key)
            if sent:
                self._mark(key)
                self.note_project(folder)
            return sent
        finally:
            self._busy.discard(key)


# -- the live router (registered by the bot when the setting is on) -----------------

_CURRENT: FixedRules | None = None


def register(rules: FixedRules | None) -> None:
    global _CURRENT
    _CURRENT = rules


def current() -> FixedRules | None:
    return _CURRENT if enabled() else None
