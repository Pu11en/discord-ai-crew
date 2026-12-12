"""Jog: the card after every reply that jogs the person's memory.

Off by default. An instance turns it on with ``CCDB_JOG=on``; then the finished-turn
notice becomes a short card instead of the technical "Done" line:

- the project folder's name, and one line of what the project is,
- this chat's goal (the goal card's ``purpose``), or "none yet" when it has none,
- where we are, the last thing done and what's next (written by the session itself
  through the goal-card API: ``about``, ``now``, ``add_done``, ``next``),
- the next-step choices (the goal card's ``choices``, a few short lines),
- how many Deck cards wait on the person (read-only from ``CCDB_DECK_HOME``),
- the Discord Bot's own main chat and Ultraplan only (``CCDB_DECISIONS_JOG=on``): how
  many of the owner's yeses are not built yet (build decisions still decided or building, from
  the decision store), and new answers nobody has sorted yet, on their own line (q886 A),
- Ultraplan only: a status line, every busy project with 🟢 and every project chat
  that finished their piece lately with 🟡 (cards wait) or ✅, or "⚪ Nothing running
  right now" when the live data was read and nothing runs (The owner, 5 Dec),
- with ``CCDB_JOG_BY_FOLDER=on``, every chat (not only Ultraplan): the folder he
  just talked about in full, then one short line per other folder with something
  going on, under "Your other folders" (The owner, 5 Dec, picture A "Spotlight"); a
  chat or helper shows only under its own working folder,
- with ``CCDB_JOG_CLAUDE_USE=on``, today's Claude use in one line, a bold warning at
  70%, and a note when one project uses far more than normal (see claude_use),
- links to the Deck (``CCDB_DECK_URL`` for the computer, ``CCDB_DECK_PHONE_URL``),
- the old technical line, small, at the bottom.

Every value is real data or omitted: a line with nothing true to say is left out.
"""

from __future__ import annotations

import asyncio
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from claude_code_core.frontend import Notice, NoticeLevel

from .deck_status import count_open_cards, project_name

if TYPE_CHECKING:
    from .goal_card import GoalCard

_TRUE = frozenset({"1", "on", "true", "yes"})
#: Reading the folder and the Deck must not hold up a reply (a hung mount): past
#: this, the turn shows the plain "Done" card instead.
GATHER_TIMEOUT_S = 3.0
#: Characters that would turn agent-written text into Markdown (links, emphasis,
#: code, quotes, headings) inside the card.
_MARKDOWN = re.compile(r"([\\*_~`|\[\]()<>#])")
#: Plain http(s) links only, with nothing that could break out of a Markdown link.
_SAFE_URL = re.compile(r"^https?://[^\s()<>\[\]]+$")
#: The goal line of a chat that has no goal card yet.
NO_GOAL = "**Goal: none yet, let's plan one**"
#: Next-step choices built from other projects' cards, at most.
MAX_CHOICES = 3
#: Each busy project's dot: green means running (The owner, 5 Dec).
RUNNING = "🟢"
#: Ultraplan's status line when the live data says nothing is running.
NOTHING_RUNNING = "⚪ **Nothing running right now**"
#: Lines that already carry their own dot (a finished project: 🟡 cards wait, ✅ done).
_DOTS = ("🟡", "✅", "🔴", RUNNING)
#: Jog grouped by folder (picture A), off unless the instance turns it on.
BY_FOLDER_ENV = "CCDB_JOG_BY_FOLDER"
#: The heading over the other folders' one-line entries.
OTHER_FOLDERS = "**Your other folders:**\n"


def by_folder(env: Mapping[str, str] | None = None) -> bool:
    values = os.environ if env is None else env
    return values.get(BY_FOLDER_ENV, "").strip().lower() in _TRUE


def _folder_line(line: str) -> str:
    """One other folder: ``🟡 **Acme email (Vega)** · needs you: Go live?``."""
    first = line.split("\n", 1)[0]
    dot = next((d for d in _DOTS if first.startswith(d)), RUNNING)
    rest = first[len(dot) :].strip() if first.startswith(dot) else first
    name, sep, fact = rest.partition(": ")
    return f"{dot} **{_plain(name)}**" + (f" · {_plain(fact)}" if sep else "")


def _dotted(line: str) -> str:
    """One busy entry: a single line, or a project's plain-words block (first line its
    name, then what it did, needs and does next; the owner, 5 Dec) with the name in bold."""
    head, _, rest = line.partition("\n")
    if not rest:
        return _plain(line) if line.startswith(_DOTS) else f"{RUNNING} {_plain(line)}"
    dot = next((d for d in _DOTS if head.startswith(d)), RUNNING)
    name = head[len(dot) :].strip() if head.startswith(dot) else head
    return "\n".join([f"{dot} **{_plain(name)}**", *(_plain(r) for r in rest.split("\n"))])


def _joined(lines: list[str]) -> str:
    """Busy entries one per line; blocks get a blank line between them."""
    return ("\n\n" if any("\n" in line for line in lines) else "\n").join(lines)


def _url(value: str | None) -> str | None:
    text = (value or "").strip()
    return text if _SAFE_URL.match(text) else None


@dataclass(frozen=True)
class JogSettings:
    """The instance's Jog configuration; ``from_env`` returns None when Jog is off."""

    deck_home: Path | None
    deck_url: str | None
    #: The phone link usually carries an access token: kept out of repr and logs.
    deck_phone_url: str | None = field(repr=False)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> JogSettings | None:
        values = os.environ if env is None else env
        if values.get("CCDB_JOG", "").strip().lower() not in _TRUE:
            return None
        home = values.get("CCDB_DECK_HOME", "").strip()
        return cls(
            deck_home=Path(home).expanduser() if home else None,
            deck_url=_url(values.get("CCDB_DECK_URL")),
            deck_phone_url=_url(values.get("CCDB_DECK_PHONE_URL")),
        )

    @staticmethod
    def enabled(env: Mapping[str, str] | None = None) -> bool:
        return JogSettings.from_env(env) is not None


@dataclass(frozen=True)
class JogFacts:
    """Everything one Jog shows; empty strings and None mean "leave the line out"."""

    folder: str
    about: str
    #: This chat's goal (the goal card's purpose); "" when the chat has none yet.
    goal: str
    now: str
    last: str
    next: str
    #: Open Deck cards for this project; None when there is no Deck or it can't be read.
    waiting: int | None
    #: The reply itself ends with a question to the person.
    asks_question: bool
    deck_url: str | None
    deck_phone_url: str | None = field(repr=False)
    #: Helpers still working for this chat, in plain words (hidden helpers have no
    #: thread to look at, so Jog is where the person sees them; see hidden_helpers).
    helpers: tuple[str, ...] = ()
    #: Ultraplan only: every busy project in one line each, plus what waits on the
    #: person across all projects (see ultraplan_status), read fresh.
    busy: tuple[str, ...] = ()
    #: Ultraplan only: what waits on the person across every project ("" = nothing).
    #: When set it replaces this chat's own tab count in the waiting line.
    waiting_all: str | None = None
    #: Ultraplan only: the live status was read, so an empty ``busy`` truly means
    #: nothing runs and the card says so instead of leaving the status line out.
    status_read: bool = False
    #: Next-step choices the person could pick (the goal card's ``choices``).
    choices: tuple[str, ...] = ()
    #: Build decisions still decided or building (q886 A); None = not shown here.
    yeses_open: int | None = None
    #: Answered cards waiting to be sorted (build / preference / info / deferred).
    yeses_unsorted: int = 0
    #: ``busy`` holds one line per other folder (Jog by folder, picture A).
    by_folder: bool = False
    #: Jog by folder: other chats and helpers running in this chat's own folder.
    here: tuple[str, ...] = ()
    #: Today's Claude use in one line (``CCDB_JOG_CLAUDE_USE=on``, see claude_use);
    #: written by the bot, not the agent, so it may carry its own bold warning.
    claude_use: str = ""


def _plain(text: str) -> str:
    """Agent-written text shown as written: no fake links or stray formatting."""
    return _MARKDOWN.sub(r"\\\1", text)


def _project_and_count(settings: JogSettings, working_dir: str) -> tuple[str, int | None]:
    name = project_name(working_dir)
    if settings.deck_home is None:
        return name, None
    return name, count_open_cards(settings.deck_home, working_dir)


async def gather_jog_facts(
    settings: JogSettings,
    *,
    working_dir: str,
    card: GoalCard | None,
    asks_question: bool,
    helpers: tuple[str, ...] = (),
    busy: tuple[str, ...] = (),
    waiting_all: str | None = None,
    status_read: bool = False,
    folder: str | None = None,
    crew: str = "",
    crews: Mapping[str, str] | None = None,
    more_choices: tuple[str, ...] = (),
    yeses_open: int | None = None,
    yeses_unsorted: int = 0,
    by_folder: bool = False,
    here: tuple[str, ...] = (),
) -> JogFacts:
    """Read the folder, the Deck count (off the event loop) and the goal card's story.

    ``folder`` names the project instead of the working folder's own name
    (Ultraplan works in projects but is the Discord Bot's chat); ``crew`` is
    shown right next to it ("Blue harbor (Vega)", the owner 5 Dec); without it the folder's
    word is looked up in ``crews`` (lowercase folder name -> word). ``more_choices``
    (Ultraplan: what other projects' cards ask them)
    stand in when the goal card has no choices of its own (up to :data:`MAX_CHOICES`).
    """
    shown, waiting = await asyncio.wait_for(
        asyncio.to_thread(_project_and_count, settings, working_dir), GATHER_TIMEOUT_S
    )
    name = folder or shown
    if not crew and crews:
        crew = crews.get(shown.lower(), "")
    crew = crew.strip().capitalize()
    own = tuple(card.choices) if card is not None else ()
    choices = own or tuple(dict.fromkeys(more_choices))[:MAX_CHOICES]
    return JogFacts(
        folder=f"{name} ({crew})" if crew else name,
        about=card.about if card is not None else "",
        goal=card.purpose if card is not None else "",
        now=card.now if card is not None else "",
        last=card.done[-1] if card is not None and card.done else "",
        next=card.next if card is not None else "",
        choices=choices,
        waiting=waiting,
        asks_question=asks_question,
        deck_url=settings.deck_url,
        deck_phone_url=settings.deck_phone_url,
        helpers=helpers,
        busy=busy,
        waiting_all=waiting_all,
        status_read=status_read,
        yeses_open=yeses_open,
        yeses_unsorted=yeses_unsorted,
        by_folder=by_folder,
        here=here,
        claude_use=await _claude_use_line(crews),
    )


async def _claude_use_line(crews: Mapping[str, str] | None) -> str:
    """Today's Claude use (The owner, 9 Dec), or "" when off or unreadable."""
    from . import claude_use  # it uses this module's text helpers

    if not claude_use.enabled():
        return ""
    db_path, logs_root, state_path = claude_use.paths_from_env()
    return await claude_use.jog_line(
        db_path=db_path, logs_root=logs_root, state_path=state_path, crews=crews
    )


def _waiting_line(facts: JogFacts) -> str | None:
    parts: list[str] = []
    if facts.asks_question:
        parts.append("your answer to the question above")
    if facts.waiting_all is not None:
        if facts.waiting_all:
            parts.append(_plain(facts.waiting_all))
        return f"**Waiting on you: {', and '.join(parts) or 'nothing right now'}**"
    if facts.waiting:
        noun = "question" if facts.waiting == 1 else "questions"
        parts.append(f"{facts.waiting} {noun} on the Deck")
    if parts:
        return f"**Waiting on you: {', and '.join(parts)}**"
    if facts.waiting == 0:
        return "**Waiting on you: nothing right now**"
    return None


def _yeses_lines(facts: JogFacts) -> list[str | None]:
    """'N of your yeses not built yet', then new unsorted answers on their own line."""
    if facts.yeses_open is None:
        return []
    unsorted = None
    if facts.yeses_unsorted:
        noun = "answer" if facts.yeses_unsorted == 1 else "answers"
        unsorted = f"{facts.yeses_unsorted} new {noun} not sorted yet"
    return [f"{facts.yeses_open} of your yeses not built yet", unsorted]


def _choices_line(facts: JogFacts, story: int) -> str | None:
    if not facts.choices:
        return None
    return "**Next choices:**\n" + "\n".join(
        f"• {_plain(_short(choice, story))}" for choice in facts.choices
    )


def _helpers_line(facts: JogFacts) -> str | None:
    if not facts.helpers:
        return None
    return f"**Helpers working:** {' · '.join(_plain(h) for h in facts.helpers)}"


def _here_line(facts: JogFacts) -> str | None:
    if not facts.here:
        return None
    return f"**Also working here:** {' · '.join(_plain(h) for h in facts.here)}"


def _runs_here(facts: JogFacts) -> bool:
    """Jog by folder: this folder's own helpers or other chats are running."""
    return facts.by_folder and bool(facts.helpers or facts.here)


def _busy_head(facts: JogFacts) -> str:
    """The list's heading; when none of the projects is running (they wait on them or
    finished), the white "nothing running" dot comes first, so it is never wrong."""
    running = _runs_here(facts) or any(
        not line.startswith(_DOTS) or line.startswith(RUNNING) for line in facts.busy
    )
    head = OTHER_FOLDERS if facts.by_folder else "**Busy projects:**\n"
    return head if running or not facts.status_read else f"{NOTHING_RUNNING}\n\n{head}"


def _busy_line(facts: JogFacts) -> str | None:
    if not facts.busy:
        return NOTHING_RUNNING if facts.status_read and not _runs_here(facts) else None
    return _busy_head(facts) + _joined([_entry(facts, line) for line in facts.busy])


def _entry(facts: JogFacts, line: str) -> str:
    return _folder_line(line) if facts.by_folder else _dotted(line)


def _deck_line(facts: JogFacts) -> str | None:
    links = [
        f"[{label}]({url})"
        for label, url in (
            ("on your computer", facts.deck_url),
            ("on your phone", facts.deck_phone_url),
        )
        if url
    ]
    return f"**Deck:** {' · '.join(links)}" if links else None


#: Discord shows at most this much of a card's text (embed description).
MAX_BODY = 4096
#: Story lines the agent writes get shorter, in steps, until the card fits.
_STORY_LIMITS: tuple[int, ...] = (0, 400, 160, 60)
#: Last resort, after helpers and busy lines: story lines down to "…".
_STORY_FLOOR = 1


def _short(text: str, limit: int) -> str:
    if not limit or len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def _helpers_fit(facts: JogFacts, shown: int | None) -> str | None:
    if not facts.helpers:
        return None
    if shown is None or shown >= len(facts.helpers):
        return _helpers_line(facts)
    names = [_plain(h) for h in facts.helpers[:shown]]
    names.append(f"+{len(facts.helpers) - shown} helpers")
    return f"**Helpers working:** {' · '.join(names)}"


def _busy_fit(facts: JogFacts, shown: int | None) -> str | None:
    if not facts.busy or shown is None or shown >= len(facts.busy):
        return _busy_line(facts)
    lines = [_entry(facts, line) for line in facts.busy[:shown]]
    more = "folders" if facts.by_folder else "busy"
    lines.append(f"• +{len(facts.busy) - shown} more {more} (ask what's running)")
    return _busy_head(facts) + _joined(lines)


def _body(
    facts: JogFacts,
    *,
    story: int = 0,
    helpers: int | None = None,
    busy: int | None = None,
    deck: bool = True,
) -> str:
    lines = [
        f"**{_plain(_short(facts.about, story))}**" if facts.about else None,
        # Always shown: the goal is what the chat is for (The owner, 4 Dec).
        f"**Goal: {_plain(_short(facts.goal, story))}**" if facts.goal else NO_GOAL,
        f"**Where we are:** {_plain(_short(facts.now, story))}" if facts.now else None,
        f"**Last thing done:** {_plain(_short(facts.last, story))}" if facts.last else None,
        _waiting_line(facts),
        *_yeses_lines(facts),
        f"**Next:** {_plain(_short(facts.next, story))}" if facts.next else None,
        _choices_line(facts, story),
        _helpers_fit(facts, helpers),
        _here_line(facts),
        _busy_fit(facts, busy),
        facts.claude_use or None,
        _deck_line(facts) if deck else None,
    ]
    # A blank line between story lines (The owner, 4 Dec): easier to read on their phone.
    return "\n\n".join(line for line in lines if line)


def fit_body(facts: JogFacts, limit: int = MAX_BODY) -> str:
    """The whole card's text, fitted to ``limit`` so Discord never slices it.

    Priority (The owner, 5 Dec): busy projects and what waits on them come first and are
    never dropped silently; then the story lines are trimmed with "…"; then the
    helpers collapse to "+N helpers"; then the story goes down to "…"; only if the
    busy list alone still overflows does it show as many as fit plus "+N more busy".
    """
    for story in _STORY_LIMITS:
        body = _body(facts, story=story)
        if len(body) <= limit:
            return body
    tight = _STORY_LIMITS[-1]
    for shown in range(len(facts.helpers) - 1, -1, -1):
        body = _body(facts, story=tight, helpers=shown)
        if len(body) <= limit:
            return body
    # Every busy line still before any is hidden: the story goes down to "…" first.
    body = _body(facts, story=_STORY_FLOOR, helpers=0)
    if len(body) <= limit:
        return body
    for shown in range(len(facts.busy) - 1, -1, -1):
        body = _body(facts, story=_STORY_FLOOR, helpers=0, busy=shown)
        if len(body) <= limit:
            return body
    # Only very long Deck links are left: the waiting line still says what waits.
    body = _body(facts, story=_STORY_FLOOR, helpers=0, busy=0, deck=False)
    assert len(body) <= limit, "Jog must fit Discord's limit"
    return body


def build_jog_notice(
    facts: JogFacts, *, level: NoticeLevel, footer: str, last_line: str = ""
) -> Notice:
    """The card: folder on top, the story in plain words, the technical line small.

    ``last_line`` (the cards-waiting cue) ends the card and is never trimmed away.
    """
    if last_line:
        body = fit_body(facts, MAX_BODY - len(last_line) - 2)
        body = f"{body}\n\n{last_line}" if body else last_line
    else:
        body = fit_body(facts)
    # Checked here, before send_notice, so Discord never slices the card.
    assert len(body) <= MAX_BODY
    return Notice(
        level=level,
        title=f"📁 {facts.folder}"[:256],
        body=body or None,
        footer=footer or None,
    )
