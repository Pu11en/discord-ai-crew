"""Morning card: the day's first Ultraplan reply starts with a short catch-up.

The owner (7 Dec 2026, Deck cards q400 A, q409 A, q420 A, q430 B): the first time he
talks to Ultraplan each day, the reply starts with a short morning card: what
waits on them first, then what finished, then what broke and got fixed, ending
with the cards-waiting count.

No extra AI call: the facts come from live data the bot already reads (the
Ultraplan status view, the saved Ultrabuild records, the Deck) and go into the
turn as a hint the reply follows. One per-day key in the settings store marks
that today's card was given. Off by default: ``CCDB_MORNING_CARD=on``.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import logging
import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

logger = logging.getLogger(__name__)

ENV = "CCDB_MORNING_CARD"
#: The local date (YYYY-MM-DD) of the last morning card (settings store).
DAY_KEY = "morning_card:last_day"
#: How far back "finished" and "broke and got fixed" reach for build parts.
LOOKBACK_SECONDS = 24 * 3600
#: Lines per section, so the card stays short on their phone.
MAX_LINES = 5
#: Open Deck card titles shown per project under "waits on you".
TITLES_PER_PROJECT = 2

_ON = frozenset({"1", "on", "true", "yes"})
_DONE_PARTS = frozenset({"passed", "merging", "merged"})
#: Ultrabuild's own record keys (see ``ultrabuild._INDEX_KEY`` / ``_BUILD_KEY``).
_BUILD_INDEX = "ultrabuild:index"
_BUILD_KEY = "ultrabuild:build:{build_id}"
_CARD_FACT = re.compile(r"^(?:.*: )?\d+ cards? on the Deck$")


class Store(Protocol):
    async def get(self, key: str) -> str | None: ...

    async def set(self, key: str, value: str) -> None: ...


def enabled(env: Mapping[str, str] | None = None) -> bool:
    values = os.environ if env is None else env
    return values.get(ENV, "").strip().lower() in _ON


@dataclass
class MorningFacts:
    """What the card says, already in the owner's order."""

    waits: list[str] = field(default_factory=list)
    finished: list[str] = field(default_factory=list)
    fixed: list[str] = field(default_factory=list)
    #: Open Deck cards across every tab; None when there is no Deck.
    cards: int | None = None


def _when(value: Any) -> float | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.astimezone()
    return parsed.timestamp()


def _words(text: str, limit: int = 90) -> str:
    """The first sentence of a part's goal, short enough for one line."""
    return _cut(re.split(r"(?<=[.!?])\s", " ".join(text.split()), maxsplit=1)[0], limit)


def _cut(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _label(project: Any) -> str:
    crew = str(getattr(project, "crew", "") or "")
    name = str(getattr(project, "name", "") or "")
    return f"{crew} ({name})" if crew and name else name


def from_snapshot(snapshot: Any, facts: MorningFacts) -> None:
    """Waits-on-you and finished facts from an Ultraplan status snapshot."""
    if snapshot is None:
        return
    for project in getattr(snapshot, "projects", []) or []:
        label = _label(project)
        for fact in getattr(project, "needs", []) or []:
            if not _CARD_FACT.match(fact):  # the count closes the card instead
                facts.waits.append(f"{label}: {fact}")
        # What its open Deck cards ask them, in their own words (newest first).
        titles = [t for t in getattr(project, "titles", []) or [] if str(t).strip()]
        for title in titles[:TITLES_PER_PROJECT]:
            facts.waits.append(f"{label} asks: {_words(str(title), 120)}")
        if len(titles) > TITLES_PER_PROJECT:
            facts.waits.append(f"{label}: {len(titles) - TITLES_PER_PROJECT} more on the Deck")
        for fact in getattr(project, "done", []) or []:
            facts.finished.append(f"{label}: {fact}")
    cards = getattr(snapshot, "cards", None)
    if isinstance(cards, int):
        facts.cards = cards


def from_builds(builds: Iterable[Mapping[str, Any]], facts: MorningFacts, *, now: float) -> None:
    """Build parts done lately; the ones that failed a check or stopped first count as fixed."""
    for build in builds:
        title = str(build.get("title") or "a build")
        events = [str(e) for e in build.get("events") or []]
        for part in build.get("parts") or []:
            if not isinstance(part, Mapping) or part.get("state") not in _DONE_PARTS:
                continue
            # A part that just passed its check has no end time until it is merged.
            ended = _when(part.get("ended_at")) or _when(build.get("finished_at"))
            if ended is None:
                if part.get("state") == "merged":
                    continue
            elif now - ended > LOOKBACK_SECONDS:
                continue
            name = str(part.get("name") or "a part")
            words = _words(str(part.get("goal") or "")) or name  # plain words, not its id
            broke = int(part.get("rounds") or 0) > 0 or any(
                f" {name} failed check" in e or f" {name} stopped" in e for e in events
            )
            if broke:
                facts.fixed.append(f"{title}: {words} (broke, fixed, now passed)")
            else:
                facts.finished.append(f"{title}: {words} (passed)")


def hint(facts: MorningFacts) -> str:
    """The hint the day's first Ultraplan reply follows (sections in the owner's order)."""

    def section(head: str, lines: list[str]) -> list[str]:
        shown = lines[:MAX_LINES] or ["nothing"]
        more = len(lines) - MAX_LINES
        return [f"{head}:", *(f"- {line}" for line in shown)] + (
            [f"- and {more} more"] if more > 0 else []
        )

    count = "unknown (no Deck)" if facts.cards is None else str(facts.cards)
    body = [
        *section("1. Waits on you", facts.waits),
        *section("2. Finished", facts.finished),
        *section("3. Broke and got fixed", facts.fixed),
        f"4. Cards waiting on the Deck: {count}",
    ]
    return (
        "## Morning card (first message today)\n"
        "Start this reply with a short morning card, before anything else: what waits "
        "on them first, then what finished, then what broke and got fixed, ending with "
        "the cards-waiting count. Plain words, one short line each, skip empty sections, "
        "no ids or file names. Then answer their message as usual. Today's facts:\n"
        + "\n".join(body)
    )


async def _builds(store: Store) -> list[dict[str, Any]]:
    try:
        raw = await store.get(_BUILD_INDEX)
        ids = json.loads(raw) if raw else []
        out = []
        for build_id in ids:
            text = await store.get(_BUILD_KEY.format(build_id=build_id))
            if text:
                out.append(json.loads(text))
        return out
    except (ValueError, TypeError):
        logger.warning("Morning card: build records unreadable", exc_info=True)
        return []


async def _deck_count() -> int | None:
    from .ultraplan_status import deck_tabs

    home = os.environ.get("CCDB_DECK_HOME", "").strip()
    if not home:
        return None
    tabs = await asyncio.to_thread(deck_tabs, home)
    counts = [t["open"] for t in tabs if isinstance(t.get("open"), int)]
    return sum(counts) if tabs else None


async def gather(store: Store, *, now: float) -> MorningFacts:
    """Today's facts from live data (never a model call)."""
    from . import ultraplan_status

    facts = MorningFacts()
    from_snapshot(await ultraplan_status.snapshot(), facts)
    from_builds(await _builds(store), facts, now=now)
    if facts.cards is None:
        facts.cards = await _deck_count()
    return facts


async def claim_today(store: Store, today: str) -> bool:
    """True once per local day: the first caller marks the day as given."""
    if await store.get(DAY_KEY) == today:
        return False
    await store.set(DAY_KEY, today)
    return True


def with_morning_card(prompt: str, card: str | None) -> str:
    """The prompt with today's morning card hint in front of it (unchanged without one)."""
    return f"{card}\n\n---\n\n{prompt}" if card else prompt


def card_text(facts: MorningFacts) -> str:
    """The morning card as the bot posts it (fixed words, the owner's order, short lines).

    It always fits one Discord message: on a busy morning each section shows fewer
    items ("and N more"), never losing a heading or the closing cards-waiting count.
    """
    sections = [
        ("Waits on you", facts.waits),
        ("Finished", facts.finished),
        ("Broke and got fixed", facts.fixed),
    ]
    if facts.cards:
        end = [f"**🟡 {facts.cards} card{'s' if facts.cards != 1 else ''} waiting on the Deck**"]
    elif facts.cards == 0:
        end = ["No cards waiting on the Deck."]
    else:
        end = []

    def build(shown: list[int]) -> str:
        lines = ["☀️ **Morning card**"]
        for (head, items), count in zip(sections, shown, strict=True):
            if not items:
                continue
            lines.append(f"**{head}**")
            lines.extend(f"• {_cut(item, MAX_LINE)}" for item in items[:count])
            if len(items) > count:
                lines.append(f"• and {len(items) - count} more")
        return "\n".join([*lines, *end])

    shown = [min(len(items), MAX_LINES) for _, items in sections]
    text = build(shown)
    while len(text) > MAX_MESSAGE and any(shown):
        shown[shown.index(max(shown))] -= 1  # the longest list gives one up
        text = build(shown)
    return text


#: One short line per fact, and the whole card within one Discord message.
MAX_LINE = 160
MAX_MESSAGE = 1900
TURN_NOTE = (
    "## Morning card (first message today)\n"
    "The bot already posted today's morning card just above your reply, with these facts. "
    "Don't repeat it; answer their message as usual.\n"
)
_store: Store | None = None
#: The turn hint for the message that got today's card, by message id.
_given: dict[int, str] = {}


def use_store(store: Store | None) -> None:
    """The settings store that keeps the per-day key (set by the chat cog)."""
    global _store
    if store is not None:
        _store = store


async def greet(message: Any, *, now: float | None = None) -> bool:
    """Post today's morning card before the day's first Ultraplan message is answered.

    Called first on every route an Ultraplan message can take (the "what's running?"
    answer, the fixed rules, the Ultraplan turn), so whichever answers, the card comes
    first. True when this call posted it.
    """
    from .ultraplan import is_ultraplan, old_thread_id

    channel = getattr(message, "channel", None)
    channel_id = getattr(channel, "id", None)
    if (
        _store is None
        or not enabled()
        or channel_id is None
        or not (is_ultraplan(channel_id) or channel_id == old_thread_id())
    ):
        return False
    stamp = dt.datetime.now().timestamp() if now is None else now
    today = dt.datetime.fromtimestamp(stamp).date().isoformat()
    try:
        if not await claim_today(_store, today):
            return False
        from . import trying_cards

        # CCDB_TRYING_READBACK: tried answers due today come back first (never raises).
        await trying_cards.reopen_due_now(dt.date.fromtimestamp(stamp))
        facts = await gather(_store, now=stamp)
        await channel.send(card_text(facts))  # type: ignore[union-attr]
    except Exception:
        logger.warning("Morning card: skipped", exc_info=True)
        return False
    _given.clear()  # only today's first message keeps one
    message_id = getattr(message, "id", None)
    if isinstance(message_id, int):
        _given[message_id] = TURN_NOTE + hint(facts).split("Today's facts:\n", 1)[-1]
    return True


def turn_hint(message_id: Any) -> str | None:
    """For the Ultraplan turn answering the message that got today's card: its facts."""
    return _given.pop(message_id, None) if isinstance(message_id, int) else None
