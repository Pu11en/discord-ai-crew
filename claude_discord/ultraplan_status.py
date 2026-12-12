"""Ultraplan status: what every project is doing, read fresh from live data.

The owner (4 Dec 2026, Ultraplan cards q320 C, q321 A): he asks "what's running?"
any time, a pinned board in Ultraplan keeps itself current grouped
**needs you / working / done**, and Ultraplan's Jog shows every busy project in
one line each plus what waits on them.

One status view serves all three. It is built only from live data, never from
chat memory and never with a model call:

- Ultraplan's hidden project workers (:mod:`claude_discord.ultraplan_workers`):
  working, waiting in line, stuck, waiting for their yes, and their recent reports;
- visible chat sessions with a turn running or queued right now;
- Ultrabuild builds (running, paused, stuck, finished recently);
- the Deck: open cards on every project's tab (read-only, like Jog).

The bot gathers those facts (:func:`register` a source, see
``ext/ultraplan_status_api.py``); everything here is pure text work so it can be
tested without Discord. Off by default: ``CCDB_ULTRAPLAN_STATUS=on``.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import logging
import os
import re
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .deck_status import MAX_STATE_BYTES, project_root, waits_on_answer
from .ultrabuild import dot_of
from .ultrabuild_progress import closed_unfinished
from .voice_labels import ULTRAPLAN_LABEL

logger = logging.getLogger(__name__)

ENV = "CCDB_ULTRAPLAN_STATUS"
ENV_EVERY = "CCDB_ULTRAPLAN_STATUS_EVERY"
#: The pinned board's message id, per Ultraplan thread (settings store).
BOARD_KEY = "ultraplan_status_board:{thread_id}"
#: How often the board re-reads the live data (seconds).
DEFAULT_EVERY = 30.0
#: A result stays under "Done" this long.
DONE_SECONDS = 12 * 3600
#: A project chat that finished one of their Ultraplan pieces stays in Ultraplan's Jog
#: this long ("done" with its waiting cards; the owner, 5 Dec).
FINISHED_SECONDS = 3 * 3600
#: Reading the live data must never hold up a reply or a Jog.
GATHER_TIMEOUT_S = 3.0
#: Discord's limit is 2000 characters per message.
MAX_MESSAGE = 1900
MAX_FACT = 120

_ON = frozenset({"1", "on", "true", "yes"})
#: The fixed reply when the live data can't be read (still no model call).
UNREADABLE = "I couldn't read what's running just now. Ask again in a minute."

NEEDS = "needs"
WORKING = "working"
DONE = "done"
ICONS = {NEEDS: "🔴", WORKING: "🟢", DONE: "✅"}
#: A project chat finished their piece and left cards for them (Jog line).
DONE_WAITING = "🟡"
HEADINGS = {NEEDS: "Needs you", WORKING: "Working", DONE: "Done"}
#: The board with dots (q417 A, ``CCDB_JOG_DOTS=on``): 🟢 working, 🟡 needs you,
#: 🔴 stuck, ⚪ quiet. Stuck facts move out of "Needs you"; "Done" becomes "Quiet".
DOTS_ENV = "CCDB_JOG_DOTS"
STUCK = "stuck"
QUIET = "quiet"
DOT_GROUPS = (NEEDS, STUCK, WORKING, QUIET)
DOT_ICONS = {NEEDS: "🟡", STUCK: "🔴", WORKING: "🟢", QUIET: "⚪"}
DOT_HEADINGS = {NEEDS: "Needs you", STUCK: "Stuck", WORKING: "Working", QUIET: "Quiet"}


def enabled(env: Mapping[str, str] | None = None) -> bool:
    values = os.environ if env is None else env
    return values.get(ENV, "").strip().lower() in _ON


def every(env: Mapping[str, str] | None = None) -> float:
    values = os.environ if env is None else env
    try:
        return max(5.0, float(values.get(ENV_EVERY, "") or DEFAULT_EVERY))
    except ValueError:
        return DEFAULT_EVERY


# -- "what's running?" ------------------------------------------------------------

_SAME = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})
_QUESTIONS = (
    r"what'?s running",
    r"what is running",
    r"what'?s going on",
    r"what is going on",
    r"what'?s happening",
    r"what is happening",
    r"what are (?:you|they|we|the workers|the projects|everyone) (?:all )?(?:doing|working on)",
    r"what'?s everyone doing",
    r"status",
    r"status board",
    r"show (?:me )?(?:the )?status",
    r"anything running",
    r"is anything running",
    r"what'?s busy",
)
_STATUS = re.compile(
    r"^(?:hey |ok |okay |so )?(?:" + ULTRAPLAN_LABEL + r"[, ]+)?(?:" + "|".join(_QUESTIONS) + r")"
    r"(?: right now| now)?[?!. ]*$"
)


def is_status_question(text: str) -> bool:
    """A fixed-words "what's running?" (no model decides this)."""
    plain = " ".join(text.translate(_SAME).lower().split())
    return bool(plain) and _STATUS.match(plain) is not None


# -- the view ---------------------------------------------------------------------


@dataclass
class ProjectStatus:
    """One project's facts, by group; a project may sit in several groups."""

    name: str
    key: str
    needs: list[str] = field(default_factory=list)
    working: list[str] = field(default_factory=list)
    done: list[str] = field(default_factory=list)
    #: The folder's crew name (its spoken word, "Vega"); "" when it has none.
    crew: str = ""
    #: Its chat finished one of their Ultraplan pieces lately (``FINISHED_SECONDS``).
    finished: bool = False
    #: Open Deck cards on its tab.
    cards: int = 0
    #: Open card titles on its tab, newest first (what it asks them).
    titles: list[str] = field(default_factory=list)
    #: Its main chat's goal card, in its own words (see :func:`tell_story`).
    last: str = ""
    next: str = ""
    #: Its open main chat and existing project channel (ids), linked when cards wait.
    chat: int | None = None
    channel: int | None = None
    #: Its builds paused or stuck on them ("build paused: <title>").
    builds_waiting: list[str] = field(default_factory=list)
    #: The ``needs`` facts that mean something is stopped (worker stuck, build part
    #: stopped, build paused or stuck): the dotted board shows them under Stuck.
    stuck: list[str] = field(default_factory=list)
    #: Running builds with nothing building or being checked (parts passed or merged,
    #: waiting on a merge or go-live): its ``working`` fact -> the dotted board's words.
    builds_done: dict[str, str] = field(default_factory=dict)

    def dot_facts(self, group: str) -> list[str]:
        """This project's facts under one of the dotted board's groups."""
        if group == NEEDS:
            waiting = [self.builds_done[f] for f in self.working if f in self.builds_done]
            return [f for f in self.needs if f not in self.stuck] + waiting
        if group == STUCK:
            return [f for f in self.needs if f in self.stuck]
        if group == WORKING:
            return [f for f in self.working if f not in self.builds_done]
        busy = any(self.dot_facts(g) for g in (NEEDS, STUCK, WORKING))
        return [] if busy else self.done

    @property
    def group(self) -> str | None:
        """The most urgent group this project is in."""
        for name in (NEEDS, WORKING, DONE):
            if getattr(self, name):
                return name
        return None

    def facts(self) -> list[str]:
        return [*self.needs, *self.working, *self.done]


@dataclass
class Snapshot:
    projects: list[ProjectStatus]
    #: Open Deck cards across every tab; None when there is no Deck.
    cards: int | None = None
    yeses: int = 0
    #: Known projects with nothing going on (only the dotted board shows them).
    quiet: list[ProjectStatus] = field(default_factory=list)

    def in_group(self, group: str) -> list[ProjectStatus]:
        return [p for p in self.projects if getattr(p, group)]


def pretty(name: str) -> str:
    """A folder name as words: ``acme-email-system`` -> ``Acme email system``."""
    words = re.sub(r"[-_]+", " ", name).strip()
    return (words[:1].upper() + words[1:]) if words else name


def _key(folder: str) -> str:
    try:
        return str(project_root(folder))
    except (OSError, ValueError):
        return os.path.normpath(folder)


def _plural(n: int, one: str, many: str | None = None) -> str:
    return f"{n} {one if n == 1 else (many or one + 's')}"


def _short(text: str) -> str:
    line = " ".join((text or "").strip().splitlines()[0].split()) if text.strip() else ""
    return line if len(line) <= MAX_FACT else line[: MAX_FACT - 1].rstrip() + "…"


def _when(value: Any) -> float | None:
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str) and value:
        try:
            parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.astimezone()
        return parsed.timestamp()
    return None


def collect(
    *,
    now: float,
    workers: Mapping[str, Mapping[str, Any]] | None = None,
    yeses: Iterable[Mapping[str, Any]] = (),
    reports: Iterable[Mapping[str, Any]] = (),
    sessions: Iterable[Mapping[str, Any]] = (),
    builds: Iterable[Mapping[str, Any]] = (),
    deck: Iterable[Mapping[str, Any]] = (),
    done_seconds: float = DONE_SECONDS,
    finished: Iterable[Mapping[str, Any]] = (),
    crews: Mapping[str, str] | None = None,
    finished_seconds: float = FINISHED_SECONDS,
) -> Snapshot:
    """Group the live facts per project (see the module docstring).

    ``workers``: ``WorkerPool.status()``; ``yeses``: ``WorkerPool.waiting_yeses()``;
    ``reports``: the pool's report records; ``sessions``: running or queued chats
    (``working_dir``, ``state``, optional ``now``: the chat's goal-card words);
    ``builds``: Ultrabuild builds as dicts; ``deck``: one entry per Deck tab
    (``folder``, ``open``); ``finished``: open project chats that finished one of
    their Ultraplan pieces (``folder``, ``at``, ``words``, see :func:`note_finished`);
    ``crews``: folder name (lowercase) -> its crew word.
    """
    by_key: dict[str, ProjectStatus] = {}

    def project(folder: str, name: str | None = None) -> ProjectStatus:
        key = _key(folder)
        found = by_key.get(key)
        if found is None:
            found = ProjectStatus(name=name or pretty(Path(key).name or key), key=key)
            by_key[key] = found
        elif name and found.name == pretty(Path(key).name or key):
            found.name = name
        return found

    # Workers first: their project names are the ones the owner uses.
    for name, info in (workers or {}).items():
        folder = str(info.get("folder") or "")
        if folder:
            project(folder, str(name))
    yes_list = [y for y in yeses if y.get("folder")]
    per_yes: dict[str, list[Mapping[str, Any]]] = {}
    for item in yes_list:
        per_yes.setdefault(_key(str(item["folder"])), []).append(item)
    for item in yes_list:
        p = project(str(item["folder"]), str(item.get("project") or "") or None)
        mine = per_yes.pop(p.key, None)
        if not mine:
            continue
        if len(mine) == 1:
            title = _short(str(mine[0].get("title") or "")) or "a job"
            p.needs.append(f"waits for your yes: {title}")
        else:
            p.needs.append(f"{len(mine)} things wait for your yes")
    for name, info in (workers or {}).items():
        folder = str(info.get("folder") or "")
        if not folder:
            continue
        p = project(folder, str(name))
        state = info.get("state")
        # Each fact on its own: a running worker that waits for a yes (or is stuck)
        # is still working, so it shows under Working too.
        running = info.get("running", state == "working")
        pending = info.get("pending", state == "waiting in line")
        if state == "stuck":
            p.needs.append("its worker is stuck")
            p.stuck.append("its worker is stuck")
        if running:
            p.working.append("worker on it")
        elif pending:
            p.working.append("waiting for a free worker")
    chats: dict[str, list[int]] = {}
    said: dict[str, list[str]] = {}
    for session in sessions:
        folder = session.get("working_dir")
        if not isinstance(folder, str) or not folder:
            continue
        key = project(folder).key
        counts = chats.setdefault(key, [0, 0])
        words = _short(str(session.get("now") or ""))
        if words and session.get("state") != "queued":
            # A running chat that says what it is doing: its own words, not a count.
            if words not in said.setdefault(key, []):
                said[key].append(words)
            continue
        counts[0 if session.get("state") != "queued" else 1] += 1
    for key, (running, queued) in chats.items():
        p = by_key[key]
        mine = said.get(key, [])
        p.working.extend(mine)
        if running:
            p.working.append(f"{_plural(running, 'other chat' if mine else 'chat')} working")
        if queued:
            p.working.append(f"{_plural(queued, 'chat')} waiting to start")
    for build in builds:
        folder = str(build.get("project_dir") or "")
        if not folder:
            continue
        title = _short(str(build.get("title") or "")) or "a build"
        parts = [x for x in build.get("parts") or [] if isinstance(x, Mapping)]
        merged = sum(1 for x in parts if x.get("state") == "merged")
        stopped = sum(1 for x in parts if x.get("state") == "stopped")
        state = build.get("state")
        if state == "running":
            p = project(folder)
            p.working.append(f"building {title} ({merged}/{len(parts)} parts done)")
            states = [str(x.get("state") or "") for x in parts]
            if dot_of(state, str(build.get("final") or ""), states) == "🟡":
                p.builds_done[p.working[-1]] = f"build {title} done, waiting to merge or go live"
            if stopped:
                p.needs.append(f"{_plural(stopped, 'build part')} stopped")
                p.stuck.append(p.needs[-1])
        elif state in {"paused", "stuck"}:
            p = project(folder)
            p.needs.append(f"build {state}: {title}")
            p.stuck.append(p.needs[-1])
            p.builds_waiting.append(f"build {state}: {title}")
        elif state == "finished" and not closed_unfinished(build.get("final_note")):
            ended = _when(build.get("finished_at"))
            if ended is not None and now - ended <= done_seconds:
                project(folder).done.append(f"build finished: {title}")
    newest: dict[str, Mapping[str, Any]] = {}
    for record in reports:
        at = _when(record.get("at"))
        folder = str(record.get("folder") or "")
        if not folder or at is None or now - at > done_seconds:
            continue
        key = _key(folder)
        if key not in newest or (_when(newest[key].get("at")) or 0) <= at:
            newest[key] = record
    for record in newest.values():
        p = project(str(record["folder"]), str(record.get("project") or "") or None)
        if not p.working:
            p.done.append(f"done: {_short(str(record.get('short') or ''))}")
    latest: dict[str, tuple[float, Mapping[str, Any]]] = {}
    for record in finished:
        at = _when(record.get("at"))
        folder = str(record.get("folder") or "")
        if not folder or at is None or now - at > finished_seconds:
            continue
        key = _key(folder)
        if key not in latest or latest[key][0] <= at:
            latest[key] = (at, record)
    for _, record in latest.values():
        p = project(str(record["folder"]))
        p.finished = True
        if not p.working:
            words = _short(str(record.get("words") or ""))
            p.done.append(f"done: {words}" if words else "done")
    total: int | None = None
    for tab in deck:
        folder = str(tab.get("folder") or "")
        count = tab.get("open")
        if not folder or not isinstance(count, int):
            continue
        total = (total or 0) + count
        p = project(folder)  # known even at zero cards: the dotted board shows it as quiet
        if count:
            p.cards += count
            titles = tab.get("titles")
            if isinstance(titles, list):
                p.titles.extend(str(t) for t in titles if isinstance(t, str) and t.strip())
            p.needs.append(f"{_plural(count, 'card')} on the Deck")
    _fold_bot_parts(by_key)
    for name, word in (crews or {}).items():
        for p in by_key.values():
            if Path(p.key).name.lower() == name.lower() and word.strip():
                p.crew = word.strip().capitalize()
    order = {NEEDS: 0, WORKING: 1, DONE: 2}
    projects = sorted(
        (p for p in by_key.values() if p.group is not None),
        key=lambda p: (order[p.group or DONE], p.name.lower()),
    )
    quiet = sorted((p for p in by_key.values() if p.group is None), key=lambda p: p.name.lower())
    return Snapshot(projects=projects, cards=total, yeses=len(yes_list), quiet=quiet)


def _tag(label: str, facts: list[str]) -> list[str]:
    return [f"{label}: {f}" for f in facts]


def _fold_bot_parts(by_key: dict[str, ProjectStatus]) -> None:
    """Folders that are parts of the Discord Bot (``folder_labels.bot_parts``, e.g. the
    Deck) show inside the bot's own project, each fact labelled with the part's name
    ("Deck: 2 cards on the Deck"), never as a project of their own (The owner, 5 Dec)."""
    from .folder_labels import bot_part, home_dir

    for key in [k for k in by_key if bot_part(k)]:
        part, label = by_key.pop(key), bot_part(key)
        home_key = _key(home_dir(key))
        home = by_key.get(home_key)
        if home is None:
            home = ProjectStatus(name=pretty(Path(home_key).name or home_key), key=home_key)
            by_key[home_key] = home

        cards = home.cards + part.cards
        home.needs = [f for f in home.needs if f != _card_fact(home)]
        home.needs.extend(_tag(label, [f for f in part.needs if f != _card_fact(part)]))
        if cards:
            home.needs.append(_card_fact(ProjectStatus(name="", key="", cards=cards)))
        home.cards = cards
        home.working.extend(_tag(label, part.working))
        home.done.extend(_tag(label, part.done))
        home.titles.extend(_tag(label, part.titles))
        home.builds_waiting.extend(_tag(label, part.builds_waiting))
        home.stuck.extend(_tag(label, part.stuck))
        home.builds_done.update(
            {f"{label}: {k}": f"{label}: {v}" for k, v in part.builds_done.items()}
        )
        home.finished = home.finished or part.finished


# -- the three ways he sees it ------------------------------------------------------


def _cut(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: max(1, limit - 1)].rstrip() + "…"


def _facts(facts: list[str], limit: int | None) -> str:
    return " · ".join(facts if limit is None else [_cut(f, limit) for f in facts])


def answer_text(snapshot: Snapshot) -> str:
    """The reply to "what's running?": one line per project, most urgent first (full text)."""
    if not snapshot.projects:
        return "Nothing running right now, and nothing waits on you."
    return "\n".join(
        f"{ICONS[p.group or DONE]} **{_named(p, None)}:** {_facts(p.facts(), None)}"
        for p in snapshot.projects
    )


def split_message(text: str, size: int = MAX_MESSAGE) -> list[str]:
    """Discord-sized messages, cut at line ends, nothing dropped."""
    out: list[str] = []
    current = ""
    for line in text.split("\n"):
        while len(line) > size:  # one huge line: hard cut, the rest follows
            if current:
                out.append(current)
                current = ""
            out.append(line[:size])
            line = line[size:]
        candidate = f"{current}\n{line}" if current else line
        if len(candidate) > size:
            out.append(current)
            current = line
        else:
            current = candidate
    if current or not out:
        out.append(current)
    return out


def answer_messages(snapshot: Snapshot) -> list[str]:
    """The answer as one or more messages: every project's line is sent."""
    return split_message(answer_text(snapshot))


#: Shorter and shorter facts until the board fits one message; 0 = names only.
_FACT_LIMITS: tuple[int | None, ...] = (None, 80, 40, 0)


def dots_on(env: Mapping[str, str] | None = None) -> bool:
    return (os.environ if env is None else env).get(DOTS_ENV, "").strip().lower() in _ON


def _groups(dots: bool) -> list[tuple[str, str, Any]]:
    """(icon, heading, facts-of-project) for each board group, in order."""
    if dots:
        return [(DOT_ICONS[g], DOT_HEADINGS[g], lambda p, g=g: p.dot_facts(g)) for g in DOT_GROUPS]
    return [(ICONS[g], HEADINGS[g], lambda p, g=g: getattr(p, g)) for g in (NEEDS, WORKING, DONE)]


#: The dotted board's words for a known project with nothing going on.
NOTHING_GOING_ON = "nothing going on"


def _members(snapshot: Snapshot, heading: str, facts_of: Any) -> list[ProjectStatus]:
    members = [p for p in snapshot.projects if facts_of(p)]
    return members + snapshot.quiet if heading == DOT_HEADINGS[QUIET] else members


def _board(snapshot: Snapshot, stamp: str, limit: int | None, dots: bool = False) -> str:
    out = [f"📋 **What every project is doing** (updated {stamp})"]
    for icon, heading, facts_of in _groups(dots):
        members = (
            _members(snapshot, heading, facts_of)
            if dots
            else [p for p in snapshot.projects if facts_of(p)]
        )
        out.append("")
        out.append(f"{icon} **{heading}**")
        if not members:
            out.append("• nothing")
        for p in members:
            facts = facts_of(p) or [NOTHING_GOING_ON]
            out.append(
                f"• **{_named(p, limit)}**"
                if limit == 0
                else f"• **{_named(p, limit)}:** {_facts(facts, limit)}"
            )
    return "\n".join(out)


def board_text(snapshot: Snapshot, *, now: float, dots: bool | None = None) -> str:
    """The pinned board: needs you / working / done, always in one message.

    Every project and every heading stays: when it is too long, facts get shorter,
    then only names are shown, and only past that does a group end with
    "…and N more (ask "what's running?")". ``dots`` (default ``CCDB_JOG_DOTS``):
    🟡 needs you / 🔴 stuck / 🟢 working / ⚪ quiet instead.
    """
    dots = dots_on() if dots is None else dots
    groups = _groups(dots)
    stamp = dt.datetime.fromtimestamp(now).strftime("%-I:%M %p").lower()
    for limit in _FACT_LIMITS:
        text = _board(snapshot, stamp, limit, dots)
        if len(text) <= MAX_MESSAGE:
            return text
    # Names only is still too long: each group keeps an equal share and says what's left out.
    out = [f"📋 **What every project is doing** (updated {stamp})"]
    share = (MAX_MESSAGE - len(out[0])) // len(groups) - 60
    for icon, heading, facts_of in groups:
        members = (
            _members(snapshot, heading, facts_of)
            if dots
            else [p for p in snapshot.projects if facts_of(p)]
        )
        out.append("")
        out.append(f"{icon} **{heading}**")
        if not members:
            out.append("• nothing")
            continue
        used = 0
        for shown, p in enumerate(members):
            line = f"• **{_named(p, 0)}**"
            if used + len(line) + 1 > share:
                out.append(f'• …and {len(members) - shown} more (ask "what\'s running?")')
                break
            out.append(line)
            used += len(line) + 1
    return "\n".join(out)


def board_body(text: str) -> str:
    """The board without its time stamp: it only changes when this does."""
    first, _, rest = text.partition("\n")
    return re.sub(r" \(updated [^)]*\)$", "", first) + "\n" + rest


#: Room for Jog's busy block, so the whole Jog stays inside Discord's 4096 characters.
JOG_BUSY_CHARS = 1500


def _named(p: ProjectStatus, limit: int | None) -> str:
    name = _cut(p.name, 60) if limit == 0 else p.name
    return f"{name} ({p.crew})" if p.crew else name


def _jog_line(p: ProjectStatus, limit: int | None) -> str:
    if p.working:
        facts = "working" if limit == 0 else _facts(p.working, limit)
        return f"{_named(p, limit)}: {facts}"
    if p.cards:
        return f"{DONE_WAITING} {_named(p, limit)}: done, {_plural(p.cards, 'card')} waiting"
    return f"{ICONS[DONE]} {_named(p, limit)}: done"


def jog_lines(snapshot: Snapshot, max_chars: int = JOG_BUSY_CHARS) -> tuple[str, ...]:
    """Ultraplan's Jog: every busy project in one line each, then every project
    whose chat finished one of their pieces lately (The owner, 5 Dec).

    A running line has no dot (Jog adds the green one); a finished one carries its
    own: 🟡 when cards wait on them, else ✅. Too long for ``max_chars``: facts get
    shorter, then only names are shown. No line is dropped here; the Jog card
    itself fits the whole card to Discord's limit and ends the list with
    "+N more busy" if it must (``jog.build_jog_notice``).
    """
    shown = [p for p in snapshot.projects if p.working] + [
        p for p in snapshot.projects if p.finished and not p.working
    ]
    lines: tuple[str, ...] = ()
    for limit in _FACT_LIMITS:
        lines = tuple(_jog_line(p, limit) for p in shown)
        if sum(len(line) + 3 for line in lines) <= max_chars:
            break
    return lines


def jog_waiting(snapshot: Snapshot) -> str:
    """What waits on them across every project ("" = nothing)."""
    waits: list[str] = []
    if snapshot.yeses:
        waits.append(_plural(snapshot.yeses, "yes", "yeses"))
    if snapshot.cards:
        waits.append(f"{_plural(snapshot.cards, 'card')} across all tabs")
    return ", and ".join(waits)


# -- each busy project in plain words (The owner, 5 Dec) -----------------------------
#
# "Blue Harbor one chat working doesn't help me. I need to know what's going on ... up to
# date on each project in actual language." Ultraplan's Jog shows one short block per
# project with something going on: what it did last, what it needs from them, what's
# next, from that project's own goal card and its Deck tab. Quiet projects are left out.

#: Each block line gets shorter, in steps, until all blocks fit; 0 = one line each.
_BLOCK_LIMITS: tuple[int, ...] = (160, 100, 60, 0)
#: Next choices built from projects with open cards (Ultraplan's Jog).
MAX_PROJECT_CHOICES = 3


def tell_story(p: ProjectStatus, card: Any) -> None:
    """Copy the project's main-chat goal card words (``last`` done, ``next``) onto it."""
    if card is None:
        return
    done = list(getattr(card, "done", None) or [])
    p.last = str(done[-1]) if done else ""
    p.next = str(getattr(card, "next", "") or "")


def _card_fact(p: ProjectStatus) -> str:
    return f"{_plural(p.cards, 'card')} on the Deck"


def _asks(p: ProjectStatus, limit: int) -> str:
    """What it needs from them: its newest open card, how many, and other waits."""
    other = [f for f in p.needs if f != _card_fact(p)]
    parts: list[str] = []
    if p.cards:
        title = _cut(p.titles[0], limit) if p.titles else ""
        more = p.cards - 1
        count = f"+{_plural(more, 'more card')}" if title and more else _plural(p.cards, "card")
        parts.append(f"{title} ({count})" if title else f"{count} on the Deck")
    parts.extend(_cut(f, limit) for f in other)
    return " · ".join(parts)


def links(chat: int | None, channel: int | None) -> str:
    """' · <#chat> · <#channel>' (clickable in Discord), only for the ids that exist."""
    return "".join(f" · <#{i}>" for i in (chat, channel) if i)


def _asks_linked(p: ProjectStatus, limit: int) -> str:
    """What it needs from them, plus its chat and channel links when cards or a build
    wait on them (The owner, 5 Dec)."""
    asks = _asks(p, limit)
    waits = p.cards or p.builds_waiting
    return f"{asks}{links(p.chat, p.channel)}" if asks and waits else asks


def _dot(p: ProjectStatus) -> str:
    if p.working:
        return ICONS[WORKING]
    if p.needs or p.cards:
        return DONE_WAITING
    return ICONS[DONE]


def _last(p: ProjectStatus) -> str:
    if p.last:
        return p.last
    for fact in reversed(p.done):
        words = fact.split(": ", 1)[1] if ": " in fact else ""
        if words:
            return words
    return ""


def project_block(p: ProjectStatus, limit: int) -> str:
    """One project in plain words: name (crew), then doing / last done / needs you / next.

    ``limit`` 0 gives the one-line form (name and its most useful fact).
    """
    head = f"{_dot(p)} {_named(p, limit)}"
    asks = _asks_linked(p, limit or 60)
    if limit == 0:
        fact = (
            _facts(p.working, 60)
            if p.working
            else (f"needs you: {asks}" if asks else _cut(_last(p), 60) or "done")
        )
        return f"{head}: {fact}"
    lines = [head]
    if p.working:
        lines.append(f"Doing now: {_facts(p.working, limit)}")
    last = _last(p)
    if last:
        lines.append(f"Last done: {_cut(last, limit)}")
    lines.append(f"Needs you: {asks or 'nothing'}")
    if p.next:
        lines.append(f"Next: {_cut(p.next, limit)}")
    return "\n".join(lines)


def _shown(snapshot: Snapshot, skip: Iterable[str]) -> list[ProjectStatus]:
    """The projects not in ``skip`` (folder paths, or bare folder names)."""
    paths = [f for f in skip if f and os.sep in f]
    names = {f.lower() for f in skip if f and os.sep not in f}
    hidden = {_key(f) for f in paths} | {os.path.normpath(f) for f in paths}
    return [
        p
        for p in snapshot.projects
        if p.key not in hidden and Path(p.key).name.lower() not in names
    ]


def project_blocks(
    snapshot: Snapshot, *, skip: Iterable[str] = (), max_chars: int = JOG_BUSY_CHARS
) -> tuple[str, ...]:
    """Ultraplan's Jog: a short plain-words block per project with something going on
    (running, finished lately, waiting on them); running first, then waiting on them,
    then done. ``skip``: folders not shown (the Discord Bot's own story is the
    Ultraplan goal card). Too long: lines get shorter, then one line each."""
    skip = tuple(skip)
    shown = _shown(snapshot, skip)
    order = {ICONS[WORKING]: 0, DONE_WAITING: 1, ICONS[DONE]: 2}
    shown.sort(key=lambda p: order[_dot(p)])
    blocks: tuple[str, ...] = ()
    for limit in _BLOCK_LIMITS:
        blocks = tuple(project_block(p, limit) for p in shown)
        if sum(len(b) + 2 for b in blocks) <= max_chars:
            break
    return blocks


def project_choices(
    snapshot: Snapshot, *, skip: Iterable[str] = (), limit: int = MAX_PROJECT_CHOICES
) -> tuple[str, ...]:
    """Next choices from projects whose cards wait on them: '<Project> (<crew>): <newest
    card> (N cards)', the projects with the most cards first."""
    waiting = [p for p in _shown(snapshot, tuple(skip)) if p.cards and p.titles]
    waiting.sort(key=lambda p: (-p.cards, p.name.lower()))
    return tuple(
        f"{_named(p, None)}: {_cut(p.titles[0], 100)} ({_plural(p.cards, 'card')})"
        for p in waiting[:limit]
    )


# -- a project chat answered their piece (The owner, 5 Dec) ---------------------------

#: Folder key -> the newest finished piece there. Kept in memory: after a restart
#: Jog no longer shows a "done" from before it (never a made-up one).
_finished: dict[str, dict[str, Any]] = {}
_MENTION = re.compile(r"<@[!&]?\d+>")
MAX_RESULT = 200


def note_finished(folder: str, *, chat: int, words: str, at: float | None = None) -> None:
    """A project chat finished the turn that answered one of their Ultraplan pieces."""
    import time

    _finished[_key(folder)] = {
        "folder": folder,
        "chat": int(chat),
        "words": words,
        "at": time.time() if at is None else at,
    }


def finished_pieces() -> list[dict[str, Any]]:
    return [dict(record) for record in _finished.values()]


def forget_finished() -> None:
    _finished.clear()


def first_line(text: str | None) -> str:
    """The first line with words in it, mentions taken out."""
    for line in (text or "").splitlines():
        plain = " ".join(_MENTION.sub("", line).split())
        if plain:
            return _cut(plain, MAX_RESULT)
    return ""


MAX_SUMMARY = 250
MIN_SUMMARY_WORDS = 15
#: Lines that say nothing on their own ("Got it:", "Done.", "On it!").
_OPENER = re.compile(
    r"^(?:got it|done|all done|ok(?:ay)?|on it|sure|yes|yep|noted|understood|will do|"
    r"all set|right|great|perfect|thanks)\W*$",
    re.IGNORECASE,
)
_BULLET = re.compile(r"^(?:[-*•>]+|\d+[.)]|#+)\s+")
_SENTENCE = re.compile(r"(?<=[.!?…])\s+")


def summary(text: str | None) -> str:
    """The reply's first sentences, enough to say what was done: skips openers like
    "Got it:" and lines that only lead into a list, takes sentences until about
    15 words, and cuts cleanly near 250 characters. Mentions are taken out."""
    sentences: list[str] = []
    for line in (text or "").splitlines():
        plain = " ".join(_MENTION.sub("", line).split())
        plain = _BULLET.sub("", plain).strip()
        if not plain or plain.startswith("```") or plain.endswith(":"):
            continue
        if _OPENER.match(plain):
            continue
        sentences.extend(part for part in _SENTENCE.split(plain) if part)
    out = ""
    for sentence in sentences:
        joined = f"{out} {sentence}".strip()
        if len(joined) > MAX_SUMMARY:
            if not out:
                cut = joined[:MAX_SUMMARY].rsplit(" ", 1)[0].rstrip(",;:-–— ")
                out = (cut or joined[:MAX_SUMMARY]) + "…"
            break
        out = joined
        if len(out.split()) >= MIN_SUMMARY_WORDS:
            break
    return out


def result_line(
    crew: str,
    project: str,
    result: str | None,
    *,
    cards: int = 0,
    chat: int | None = None,
    channel: int | None = None,
) -> str | None:
    """The one line back in Ultraplan: '<project> (<crew>): <words>' (+ cards, then
    links to its chat and channel when cards wait); None when there is nothing true
    to say."""
    words = summary(result)
    if not words:
        return None
    who = f"{project} ({crew})" if crew else project
    tail = f" · {_plural(cards, 'card')} waiting{links(chat, channel)}" if cards else ""
    return f"{who}: {words}{tail}"


# -- the Deck, every tab -------------------------------------------------------------


def deck_tabs(home: str | os.PathLike[str] | None) -> list[dict[str, Any]]:
    """Each Deck tab's project folder and open-card count, the way the Deck counts them."""
    if not home:
        return []
    sessions = Path(home) / "sessions"
    if not sessions.is_dir():
        return []
    out: list[dict[str, Any]] = []
    try:
        tabs = sorted(sessions.iterdir())
    except OSError:
        return []
    for tab in tabs:
        folder: str | None = None
        count = 0
        titles: list[str] = []
        try:
            states = sorted(tab.iterdir()) if tab.is_dir() else []
        except OSError:
            continue
        for session in states:
            state_file = session / "state.json"
            try:
                if not state_file.is_file() or state_file.stat().st_size > MAX_STATE_BYTES:
                    continue
                data = json.loads(state_file.read_text(encoding="utf-8"))
            except (OSError, ValueError, UnicodeDecodeError):
                continue
            if not isinstance(data, dict):
                continue
            if isinstance(data.get("project"), str) and data["project"]:
                folder = folder or data["project"]
            # A finished session's open cards stay on the Deck tab (and in its
            # Everything list), so they still wait on them.
            questions = data.get("questions")
            if isinstance(questions, list):
                waiting = [q for q in questions if waits_on_answer(q)]
                count += len(waiting)
                titles.extend(str(q.get("title") or "") for q in waiting)
        if folder:
            # Newest first: the Deck adds cards at the end, sessions oldest first.
            newest = [t for t in reversed(titles) if t.strip()]
            out.append({"folder": folder, "open": count, "titles": newest})
    return out


# -- the live source -------------------------------------------------------------------

Source = Callable[[], Awaitable[Snapshot]]
_source: Source | None = None


def register(source: Source | None) -> None:
    """The bot's live-data reader (set by the API server when status is on)."""
    global _source
    _source = source


async def snapshot() -> Snapshot | None:
    """A fresh snapshot, or None when status is off or the data can't be read in time."""
    if _source is None or not enabled():
        return None
    try:
        return await asyncio.wait_for(_source(), GATHER_TIMEOUT_S)
    except Exception:
        logger.warning("Ultraplan status: live data unreadable", exc_info=True)
        return None
