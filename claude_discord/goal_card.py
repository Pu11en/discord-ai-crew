"""A pinned card in every session thread: purpose, in scope, done when.

The person forgets what each thread was for and drifts out of scope; the agent
forgets too once the conversation is long. The card fixes both with three short
lines kept at the top of the thread and fed back into every turn.

The agent fills the card in itself from the first message, without asking, via
``PUT /api/threads/{id}/goal`` (the bot posts and pins it, then edits the same
message on later updates). This module is the shared part: validation, storage
in the existing settings store (no new table) and the per-turn hint, built the
same way as the close and spawn hints.

An instance that shows the goal in Jog instead sets ``CCDB_GOAL_CARD_PIN=off``:
the card is still saved, served by the API and fed into every turn, but no
message is posted or pinned in the thread.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

logger = logging.getLogger(__name__)

#: Settings-store key for one thread's card, beside the spawn metadata keys.
_KEY = "goal_card:{thread_id}"

#: Field limits keep the pinned message and the per-turn hint small.
LIMITS = {"purpose": 300, "in_scope": 500, "done_when": 300}
#: Optional story lines Jog shows after each reply (what the project is, where we
#: are, what's next). Empty means not set; sending "" clears one.
STORY_LIMITS = {"about": 200, "now": 300, "next": 300}
#: Jog's next-step choices (The owner's rulebook: the choices live in Jog): a few short
#: lines. A list replaces them; [] clears them.
MAX_CHOICES = 3
MAX_CHOICE_CHARS = 100
MAX_DONE_ITEMS = 8
MAX_DONE_CHARS = 150
#: Discord rejects messages over 2,000 characters; oldest finished items go first.
MAX_MESSAGE_CHARS = 1900


_OFF = frozenset({"0", "off", "false", "no"})


def goal_card_pin_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Post and pin the card in the thread (default); ``CCDB_GOAL_CARD_PIN=off`` stops it."""
    values = os.environ if env is None else env
    return values.get("CCDB_GOAL_CARD_PIN", "").strip().lower() not in _OFF


class _Store(Protocol):
    async def get(self, key: str, *, default: str | None = None) -> str | None: ...

    async def set(self, key: str, value: str) -> None: ...


@dataclass
class GoalCard:
    purpose: str
    in_scope: str
    done_when: str
    done: list[str] = field(default_factory=list)
    message_id: int | None = None
    pinned: bool = False
    about: str = ""
    now: str = ""
    next: str = ""
    choices: list[str] = field(default_factory=list)

    def public(self) -> dict[str, Any]:
        """The card as the API returns it (message id as a string, like thread ids)."""
        data = asdict(self)
        data["message_id"] = None if self.message_id is None else str(self.message_id)
        return data


def _clean(value: object, limit: int) -> str:
    """One line, trimmed and clipped: a card field is a sentence, not a document."""
    text = " ".join(str(value).split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def merge_update(current: GoalCard | None, data: dict[str, Any]) -> tuple[GoalCard | None, str]:
    """Apply a PUT body to *current*; returns ``(card, error)``.

    The first PUT needs all three fields; later PUTs may send only what changed.
    ``done`` replaces the finished list; ``add_done`` appends one item. Only the
    newest :data:`MAX_DONE_ITEMS` are kept.
    """
    values: dict[str, str] = {}
    for name, limit in LIMITS.items():
        raw = data.get(name)
        if raw is None:
            if current is None:
                return None, f"{name} is required for a new card"
            values[name] = getattr(current, name)
            continue
        if not isinstance(raw, str) or not raw.strip():
            return None, f"{name} must be a non-empty string"
        values[name] = _clean(raw, limit)

    story: dict[str, str] = {}
    for name, limit in STORY_LIMITS.items():
        raw = data.get(name)
        if raw is None:
            story[name] = getattr(current, name) if current is not None else ""
            continue
        if not isinstance(raw, str):
            return None, f"{name} must be a string"
        story[name] = _clean(raw, limit)

    choices = list(current.choices) if current is not None else []
    if "choices" in data:
        raw_choices = data["choices"]
        if not isinstance(raw_choices, list) or not all(isinstance(i, str) for i in raw_choices):
            return None, "choices must be a list of strings"
        choices = [_clean(i, MAX_CHOICE_CHARS) for i in raw_choices if i.strip()][:MAX_CHOICES]

    done = list(current.done) if current is not None else []
    if "done" in data:
        raw_done = data["done"]
        if not isinstance(raw_done, list) or not all(isinstance(i, str) for i in raw_done):
            return None, "done must be a list of strings"
        done = [_clean(i, MAX_DONE_CHARS) for i in raw_done if i.strip()]
    add = data.get("add_done")
    if add is not None:
        if not isinstance(add, str) or not add.strip():
            return None, "add_done must be a non-empty string"
        item = _clean(add, MAX_DONE_CHARS)
        if not done or done[-1] != item:  # the same piece reported twice counts once
            done.append(item)
    return (
        GoalCard(
            done=done[-MAX_DONE_ITEMS:],
            message_id=current.message_id if current is not None else None,
            pinned=current.pinned if current is not None else False,
            choices=choices,
            **values,
            **story,
        ),
        "",
    )


async def load_goal_card(store: _Store | None, thread_id: int) -> GoalCard | None:
    """The thread's card, or None when there is none (or it can't be read)."""
    if store is None:
        return None
    raw = await store.get(_KEY.format(thread_id=int(thread_id)))
    if not raw:
        return None
    try:
        data = json.loads(raw)
        message_id = data.get("message_id")
        return GoalCard(
            purpose=str(data["purpose"]),
            in_scope=str(data["in_scope"]),
            done_when=str(data["done_when"]),
            done=[str(i) for i in data.get("done") or []],
            message_id=int(message_id) if message_id else None,
            pinned=bool(data.get("pinned", False)),
            **{name: str(data.get(name) or "") for name in STORY_LIMITS},
            choices=[str(i) for i in data.get("choices") or []][:MAX_CHOICES],
        )
    except (ValueError, KeyError, TypeError, AttributeError):
        logger.warning("unreadable goal card for thread %s", thread_id)
        return None


async def save_goal_card(store: _Store, thread_id: int, card: GoalCard) -> None:
    await store.set(_KEY.format(thread_id=int(thread_id)), json.dumps(asdict(card)))


def goal_card_message(card: GoalCard) -> str:
    """The pinned message text: short lines the person can read at a glance."""
    head = [
        "📌 **Goal card**",
        f"**Purpose:** {card.purpose}",
        f"**In scope:** {card.in_scope}",
        f"**Done when:** {card.done_when}",
    ]
    done = [f"✅ {item}" for item in card.done]
    while done and len("\n".join([*head, "**Finished:**", *done])) > MAX_MESSAGE_CHARS:
        done.pop(0)
    lines = [*head, "**Finished:**", *done] if done else head
    return "\n".join(lines)


_ENDPOINT = """\
```bash
curl -s -X PUT "$CCDB_API_URL/api/threads/{thread_id}/goal" \\
  -H "Authorization: Bearer $CCDB_API_SECRET" -H "Content-Type: application/json" \\
  --data @- <<'JSON'
{body}
JSON
```"""

_NEW = """\
## Goal card
This thread has no goal card yet. Before starting the work, fill it in yourself \
from the person's message — do not ask them; make your best guess and they can \
correct it. The bot pins it at the top of the thread:
{endpoint}
Each field is one short plain sentence. Skip it only for small talk."""

_EXISTING = """\
## Goal card (pinned in this thread)
Purpose: {purpose}
In scope: {in_scope}
Done when: {done_when}
Finished: {done}
When a piece of the work is finished, add it in one short line:
{endpoint}
If the person asks for something outside "In scope", say so in one line and offer \
to open a new session for it (see "Starting another session"). If they want it \
here instead, widen `in_scope` with the same call."""

_NEW_JOG = """\
## Goal card
This thread has no goal card yet. Before starting the work, fill it in yourself \
from the person's message — do not ask them; make your best guess and they can \
correct it. Its purpose shows as the Goal line in Jog after each reply:
{endpoint}
Each field is one short plain sentence. Skip it only for small talk."""

_EXISTING_JOG = """\
## Goal card (its purpose shows as the Goal line in Jog after each reply)
Purpose: {purpose}
In scope: {in_scope}
Done when: {done_when}
Finished: {done}
When a piece of the work is finished, add it in one short line:
{endpoint}
If the goal of this chat changes, send a new `"purpose"` with the same call so the \
Goal line stays true. If the person asks for something outside "In scope", say so in \
one line and offer to open a new session for it (see "Starting another session"). \
If they want it here instead, widen `in_scope` with the same call."""


_JOG = """\
## Jog (the card the bot shows the person after each reply)
It is built from this thread's goal card. What it shows now:
About (what the project is): {about}
Where we are: {now}
Next: {next}
Next choices: {choices}
Last thing done: the newest finished item (`add_done` above).
Before your final reply, if any of these lines is missing or no longer true, fix \
them in one call to the same endpoint{first}:
{endpoint}
Send only the lines that change. Use plain words the person would say, one short line \
each (under ~20 words); no card numbers, ids, file names or jargon. "" clears a line.
`"choices"` is a list of 2-3 short next steps the person could pick (real new work, \
never a break); it replaces the old list, and [] clears it."""


def build_jog_hint(*, thread_id: int, card: GoalCard | None) -> str:
    """The per-turn Jog hint: the story lines as they stand, and how to fix them.

    Quoting the current values lets the session see a stale line; it is kept under its
    own hint key so a change re-sends only this block (claude_discord.turn_updates).
    """
    thread_id = int(thread_id)
    unset = "(not set)"
    return _JOG.format(
        about=(card.about if card is not None and card.about else unset),
        now=(card.now if card is not None and card.now else unset),
        next=(card.next if card is not None and card.next else unset),
        choices=(" · ".join(card.choices) if card is not None and card.choices else unset),
        first=" (or together with the first goal-card call)" if card is None else "",
        endpoint=_ENDPOINT.format(
            thread_id=thread_id,
            body='{"about": "…", "now": "…", "next": "…", "choices": ["…", "…"]}',
        ),
    )


def build_goal_hint(*, thread_id: int, card: GoalCard | None, pinned: bool = True) -> str:
    """The per-turn hint: fill the card in (none yet) or keep to it (one exists).

    ``pinned=False`` (``CCDB_GOAL_CARD_PIN=off``) says the goal shows in Jog instead.
    """
    thread_id = int(thread_id)
    if card is None:
        body = '{"purpose": "…", "in_scope": "…", "done_when": "…"}'
        template = _NEW if pinned else _NEW_JOG
        return template.format(endpoint=_ENDPOINT.format(thread_id=thread_id, body=body))
    body = '{"add_done": "…"}'
    return (_EXISTING if pinned else _EXISTING_JOG).format(
        purpose=card.purpose,
        in_scope=card.in_scope,
        done_when=card.done_when,
        done="; ".join(card.done) if card.done else "nothing yet",
        endpoint=_ENDPOINT.format(thread_id=thread_id, body=body),
    )
