"""Session families: one main session per project, helper sessions underneath it.

The owner (1 Dec 2026): too many threads stay open that should not. A main session
opens helpers for side jobs; each helper's title starts with ``↳ <parent tag>:``
so it reads as sitting under its main session, closes itself once its job is
finished and verified, and posts a one-line result to the main thread. When he is
overwhelmed he tells the main session "close them all": every helper saves where
it stands (a progress note in its project plus a short wrap-up), closes, and the
main session receives one combined summary to plan the rest.

This module holds the pieces that are not HTTP: the stored family records in the
settings store, the agent-written wrap-up that replaces "Closed without a model
wrap-up", and the per-turn hints for main and helper sessions. Nothing here calls
a model; the helpers themselves write their save points as ordinary agent work.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Protocol

from .voice_labels import MAX_THREAD_NAME, strip_title_tag

logger = logging.getLogger(__name__)

#: Title prefix of a helper thread. Listed in ``voice_tags.HELPER_TITLE_PREFIXES``
#: so main sessions keep the spoken star names.
CHILD_PREFIX = "helper for"
#: Helpers opened before 1 Dec 2026 were titled "↳ <tag>: …"; still recognized.
LEGACY_CHILD_PREFIX = "↳"

#: The workflow id a helper's own close-on-done is recorded under.
FAMILY_WORKFLOW_ID = "session-family"

META_KEY = "thread_meta:{thread_id}"
#: ``folder_main``'s seat for a non-helper session in a main's folder; its title
#: names that session in the main's list (it has no spawn record of its own).
FOLDER_SEAT_KEY = "folder_seat:{thread_id}"
_CHILDREN_KEY = "thread_children:{thread_id}"
_CLOSE_NOTE_KEY = "close_note:{thread_id}"
#: Set once a finished helper has woken its parent: at most one wake per helper.
WAKE_KEY = "helper_woke:{thread_id}"
#: Where a thread's conversation went when it handed off (context full): "part 3".
CONTINUED_KEY = "continued_in:{thread_id}"
#: Hand-offs followed at most; a longer chain (or a loop) stops at the last part seen.
MAX_PARTS_FOLLOWED = 20

#: Bounds: children remembered per parent, shown per hint, and agent text sizes.
MAX_CHILDREN_STORED = 200
MAX_CHILDREN_IN_HINT = 8
MAX_WRAP_UP_CHARS = 1500
MAX_RESULT_CHARS = 300
MAX_SHORT_TITLE = 60
MAX_BRIEF_CHARS = 300

#: The spawn ``role`` that makes a thread a helper. Opt-in: a plain spawn with a
#: parent (e.g. "start another session", Teamchat workers) stays an ordinary session.
HELPER_ROLE = "helper"

#: Stored origin (and key frontend) of a helper that runs with no Discord thread
#: (``hidden_helpers``, ``CCDB_HELPERS_HIDDEN=on``).
HIDDEN_ORIGIN = "hidden-helper"
#: Discord snowflakes stay below this; a hidden helper's key (derived, like a Teams
#: conversation's) is always above it.
MAX_DISCORD_ID = 2**53 - 1

#: At most this many open helpers per main session (a proven fan-out bound:
#: more parallel agents mostly add coordination cost, not throughput).
MAX_OPEN_HELPERS = 5

#: Closed helpers stay in the main session's hint this long, newest first.
RECENT_HOURS = 24
MAX_RECENT_IN_HINT = 3

#: A person's id as it may appear in a prompt or heredoc: digits only.
ACTOR_RE = re.compile(r"^[0-9]{1,25}$")

# What counts as proof in a helper's "done" result: a link, a `command`, a
# commit sha, a PR number, or a test count.
_PROOF_RE = re.compile(
    r"https?://\S+|`[^`]+`|\b(?=[0-9a-f]*[0-9])[0-9a-f]{7,40}\b"
    r"|\bPR\s*#\d+|\b\d+\s+(passed|tests? pass)",
    re.IGNORECASE,
)

# One lock per process for the read-modify-write of a parent's child list.
_children_lock = asyncio.Lock()


class _Store(Protocol):
    async def get(self, key: str, *, default: str | None = None) -> str | None: ...

    async def set(self, key: str, value: str) -> None: ...

    async def delete(self, key: str) -> bool: ...


def child_title(short: str, parent_label: str | None) -> str:
    """``helper for <parent tag>: <short title>``, within Discord's 100-character limit.

    Plain words, not an arrow: an arrow title like "↳ simple fix (Main chat)" read as if
    the helper were the main chat itself.
    """
    base = " ".join(strip_title_tag(short or "").split())
    if base.startswith((CHILD_PREFIX, "helper:", LEGACY_CHILD_PREFIX)):
        return base[:MAX_THREAD_NAME]
    base = base[:MAX_SHORT_TITLE].rstrip() or "a side job"
    prefix = f"{CHILD_PREFIX} {parent_label}: " if parent_label else "helper: "
    return (prefix + base)[:MAX_THREAD_NAME]


async def load_meta(store: _Store | None, thread_id: int) -> dict[str, Any] | None:
    """The spawn record of ``thread_id`` (parent, close_on_done, title), if any."""
    if store is None:
        return None
    raw = await store.get(META_KEY.format(thread_id=int(thread_id)))
    if not raw:
        return None
    try:
        record = json.loads(raw)
    except json.JSONDecodeError:
        logger.warning("unreadable spawn metadata for thread %s", thread_id)
        return None
    return record if isinstance(record, dict) else None


def parent_of(meta: dict[str, Any] | None) -> int | None:
    raw = (meta or {}).get("parent_thread_id")
    return int(raw) if isinstance(raw, str) and raw.isdigit() else None


def is_helper(meta: dict[str, Any] | None) -> bool:
    """Was this thread spawned as a helper of a main session?"""
    return parent_of(meta) is not None and (meta or {}).get("role") == HELPER_ROLE


def cites_proof(result: str | None) -> bool:
    """Does a helper's one-line result show proof (command + output, or a link)?"""
    return bool(result and _PROOF_RE.search(result))


async def save_result(store: _Store, thread_id: int, result: str) -> None:
    """Keep a helper's one-line result on its spawn record for the main session."""
    meta = await load_meta(store, thread_id)
    if meta is None:
        return
    meta["result"] = result[:MAX_RESULT_CHARS]
    await store.set(META_KEY.format(thread_id=int(thread_id)), json.dumps(meta, sort_keys=True))


async def record_continuation(store: _Store, old_id: int, new_id: int) -> None:
    """Remember that ``old_id``'s conversation continues in ``new_id``."""
    await store.set(CONTINUED_KEY.format(thread_id=int(old_id)), str(int(new_id)))


async def latest_part(store: _Store, thread_id: int) -> int:
    """The newest part of ``thread_id``'s conversation (itself when it never handed off).

    A session that kept an old part's address (a helper's brief) would otherwise
    reopen that closed thread and start a turn there.
    """
    current = int(thread_id)
    seen = {current}
    for _ in range(MAX_PARTS_FOLLOWED):
        raw = await store.get(CONTINUED_KEY.format(thread_id=current))
        try:
            nxt = int(raw) if raw else None
        except ValueError:
            nxt = None
        if nxt is None or nxt in seen:
            break
        seen.add(nxt)
        current = nxt
    return current


async def add_child(store: _Store, parent_id: int, child_id: int) -> None:
    """Remember ``child_id`` under ``parent_id`` (bounded, no duplicates)."""
    async with _children_lock:
        ids = await child_ids(store, parent_id)
        if int(child_id) in ids:
            return
        ids.append(int(child_id))
        await store.set(
            _CHILDREN_KEY.format(thread_id=int(parent_id)),
            json.dumps(ids[-MAX_CHILDREN_STORED:]),
        )


async def child_ids(store: _Store | None, parent_id: int) -> list[int]:
    """Every child ever spawned under ``parent_id``, oldest first."""
    if store is None:
        return []
    raw = await store.get(_CHILDREN_KEY.format(thread_id=int(parent_id)))
    if not raw:
        return []
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return []
    return [int(i) for i in data if isinstance(i, int) and i > 0] if isinstance(data, list) else []


def clean_text(value: object, limit: int) -> str | None:
    """A single agent-written field: stripped, bounded; ``None`` when empty."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text[:limit] if text else None


async def save_close_note(store: _Store, thread_id: int, text: str) -> None:
    await store.set(_CLOSE_NOTE_KEY.format(thread_id=int(thread_id)), text[:MAX_WRAP_UP_CHARS])


async def drop_close_note(store: _Store, thread_id: int) -> None:
    await store.delete(_CLOSE_NOTE_KEY.format(thread_id=int(thread_id)))


class StoredWrapUpWriter:
    """The lifecycle's wrap-up writer: the session's own save point, if it left one.

    A session closing itself (or asked to by its main session) passes its
    wrap-up with the close request. A turn is usually still running then, so the
    text is kept in the settings store until the close finishes, and consumed
    exactly once here. With no note the service falls back to its stored summary.
    """

    def __init__(self, store: _Store) -> None:
        self.store = store

    async def summarize(self, record: Any) -> str | None:
        key = _CLOSE_NOTE_KEY.format(thread_id=int(record.thread_id))
        note = await self.store.get(key)
        if note:
            await self.store.delete(key)
        return note or None


@dataclass(frozen=True, slots=True)
class FamilyMember:
    """One helper as its main session sees it."""

    thread_id: int
    title: str
    state: str
    last_activity: str | None
    purpose: str | None
    summary: str | None
    wrap_up: str | None
    result: str | None = None
    closed_at: str | None = None
    #: A hidden helper (``hidden_helpers``) has no Discord thread to link to.
    hidden: bool = False
    transcript: str | None = None

    @property
    def ref(self) -> str:
        """How a message names it: a thread link, or nothing for a hidden helper."""
        return helper_ref(self.thread_id, hidden=self.hidden)

    def public(self) -> dict[str, Any]:
        return {
            "thread_id": str(self.thread_id),
            "title": self.title,
            "state": self.state,
            "last_activity": self.last_activity,
            "purpose": self.purpose,
            "summary": self.summary,
            "wrap_up": self.wrap_up,
            "result": self.result,
            "closed_at": self.closed_at,
            "hidden": self.hidden,
            "transcript": self.transcript,
        }


def helper_ref(thread_id: int, *, hidden: bool) -> str:
    """``<#id> `` for a helper with a thread; a hidden one is named by its title only."""
    return "" if hidden else f"<#{int(thread_id)}> "


def member_state(record: Any, *, running: bool) -> str:
    if record is None:
        return "no_session"
    if record.is_closed:
        return "closed"
    if record.close_pending:
        return "closing"
    return "running" if running else "idle"


async def list_children(
    store: _Store | None,
    session_repo: Any,
    parent_id: int,
    *,
    include_closed: bool = False,
    is_running: Any = None,
) -> list[FamilyMember]:
    """The parent's helpers, newest first; closed ones only when asked."""
    from .goal_card import load_goal_card

    members: list[FamilyMember] = []
    for child_id in reversed(await child_ids(store, parent_id)):
        record = await session_repo.get(child_id) if session_repo is not None else None
        running = bool(is_running(child_id)) if is_running is not None else False
        state = member_state(record, running=running)
        if state == "closed" and not include_closed:
            continue
        meta = await load_meta(store, child_id) or {}
        card = await load_goal_card(store, child_id)
        members.append(
            FamilyMember(
                thread_id=child_id,
                title=str(
                    meta.get("title") or await _seat_title(store, child_id) or f"thread {child_id}"
                ),
                state=state,
                last_activity=getattr(record, "last_used_at", None),
                purpose=card.purpose if card is not None else meta.get("goal"),
                summary=getattr(record, "summary", None),
                wrap_up=getattr(record, "wrap_up", None) if state == "closed" else None,
                result=meta.get("result"),
                closed_at=getattr(record, "closed_at", None) if state == "closed" else None,
                hidden=meta.get("hidden") is True,
                transcript=meta.get("transcript") if meta.get("hidden") is True else None,
            )
        )
    return members


async def _seat_title(store: _Store | None, thread_id: int) -> str | None:
    """The title a folder session's seat carries (see ``FOLDER_SEAT_KEY``)."""
    if store is None:
        return None
    raw = await store.get(FOLDER_SEAT_KEY.format(thread_id=int(thread_id)))
    try:
        seat = json.loads(raw) if raw else None
    except json.JSONDecodeError:
        return None
    title = seat.get("title") if isinstance(seat, dict) else None
    return title if isinstance(title, str) and title else None


async def has_open_children(store: _Store | None, session_repo: Any, parent_id: int) -> bool:
    """Does ``parent_id`` still own an open helper? (Then it is not idle.)"""
    if store is None or session_repo is None:
        return False
    for child_id in await child_ids(store, parent_id):
        record = await session_repo.get(child_id)
        if record is not None and not record.is_closed:
            return True
    return False


def recently_closed(members: list[FamilyMember], *, now: dt.datetime | None = None) -> list:
    """Closed helpers from the last RECENT_HOURS, most recently closed first."""
    cutoff = (now or dt.datetime.now()) - dt.timedelta(hours=RECENT_HOURS)
    recent: list[tuple[dt.datetime, FamilyMember]] = []
    for member in members:
        if member.state != "closed" or not member.closed_at:
            continue
        try:
            closed = dt.datetime.fromisoformat(member.closed_at)
        except ValueError:
            continue
        if closed.tzinfo is None and closed >= cutoff:
            recent.append((closed, member))
    recent.sort(key=lambda item: item[0], reverse=True)
    return [member for _closed, member in recent[:MAX_RECENT_IN_HINT]]


# -- per-turn hints ----------------------------------------------------------

_PARENT = """\
## Your helper sessions
This is a main session. Open helpers (titled \"helper for …\"; they work in parallel, \
so keep this conversation going):
{rows}
Look at them: `curl -s "$CCDB_API_URL/api/threads/{thread_id}/children" \
-H "Authorization: Bearer $CCDB_API_SECRET"`.
When the person says "close them all", "wrap up the helpers" or is overwhelmed, \
do it yourself:
```bash
curl -s -X POST "$CCDB_API_URL/api/threads/{thread_id}/children/close" \\
  -H "Authorization: Bearer $CCDB_API_SECRET" -H "Content-Type: application/json" \\
  -d '{{"actor": "{actor_id}"}}'
```
Each helper saves a progress note, closes, and you then get one combined summary \
here; use it to plan the rest with the person. Only when they ask."""

_FINISHED = """\
Recently finished helpers (their one-line results; tell the person when it matters):
{rows}"""

_CHILD = """\
## You are a helper session
You are a helper of the main session <#{parent_id}>{parent_title}. Do only the \
task you were given; do not open helpers of your own.{brief} {close_rule}"""

_CLOSE_ON_DONE = """\
When it is finished and verified, save a progress note in the project, then \
close yourself as your last action. The result must cite its proof: the command \
and its output (e.g. `make test` → 42 passed), a commit, a PR or a link:
```bash
curl -s -X POST "$CCDB_API_URL/api/threads/{thread_id}/close" \\
  -H "Authorization: Bearer $CCDB_API_SECRET" -H "Content-Type: application/json" \\
  --data @- <<'JSON'
{{"done": true, "result": "<one line for the main session, with the proof>", \
"wrap_up": "<3-5 plain lines: what is done, the proof, what is left, where the note is>"}}
JSON
```
That posts your result line in the main thread. A result without proof does not \
close; it is reported to the main session instead. Not finished: do not close; \
say what is blocking."""

_HIDDEN_NOTE = """\
(Helpers without a link run with no Discord thread: the person cannot see them. \
Name them in plain words, and keep the Deck note saying which helpers are \
working and for how long.)"""

_NO_CLOSE_ON_DONE = (
    'Close as "Closing this session" says: when the person asks, or when this one '
    "job is done and you have handed what it learned to the main session; if they "
    "may still reply, leave it open."
)


def build_parent_hint(
    *, thread_id: int, actor_id: int | str, children: list[FamilyMember]
) -> str | None:
    """The main session's hint, or ``None`` with no open or recently closed helper."""
    open_ = [c for c in children if c.state != "closed"]
    finished = recently_closed(children)
    parts: list[str] = []
    if open_:
        parts.append(_open_hint(thread_id=thread_id, actor_id=actor_id, open_=open_))
    if finished:
        rows = []
        for child in finished:
            line = child.result or " ".join((child.wrap_up or "no result").split())[:200]
            rows.append(f"- {child.ref}{child.title}: {line}")
        text = _FINISHED.format(rows="\n".join(rows))
        parts.append(text if open_ else "## Your helper sessions\n" + text)
    return "\n".join(parts) if parts else None


def _open_hint(*, thread_id: int, actor_id: int | str, open_: list[FamilyMember]) -> str:
    rows = []
    for child in open_[:MAX_CHILDREN_IN_HINT]:
        purpose = f" — {child.purpose}" if child.purpose else ""
        rows.append(
            f"- {child.ref}{child.title} ({child.state}, last active "
            f"{child.last_activity or 'never'}){purpose}"
        )
    if len(open_) > MAX_CHILDREN_IN_HINT:
        rows.append(f"- …and {len(open_) - MAX_CHILDREN_IN_HINT} more")
    if any(child.hidden for child in open_):
        rows.append(_HIDDEN_NOTE)
    return _PARENT.format(rows="\n".join(rows), thread_id=int(thread_id), actor_id=int(actor_id))


def build_child_hint(
    *,
    thread_id: int,
    parent_id: int,
    parent_title: str | None,
    close_on_done: bool,
    goal: str | None = None,
    done_when: str | None = None,
) -> str:
    """The helper's hint: whose helper it is, its brief, and how it closes when done."""
    rule = _CLOSE_ON_DONE.format(thread_id=int(thread_id)) if close_on_done else _NO_CLOSE_ON_DONE
    title = f" ({parent_title})" if parent_title else ""
    brief = ""
    if goal:
        brief += f"\nGoal: {goal}"
    if done_when:
        brief += f"\nDone when: {done_when}"
    if brief:
        brief += "\n"
    return _CHILD.format(parent_id=int(parent_id), parent_title=title, brief=brief, close_rule=rule)


def save_and_close_prompt(*, parent_id: int, child_id: int, actor_id: str) -> str:
    """What each helper is told when its main session closes all helpers."""
    return (
        f"[SESSION FAMILY — from the bot, for your main session <#{parent_id}>]\n"
        "The person asked your main session to close all its helper sessions. Stop "
        "the task here, do not start anything new, and save where you are:\n"
        "1. Write or update a short progress note in this project (its .planning "
        "folder or the notes file it already uses): what is done, what is left, "
        "the next step, and any branch or file to pick it up from. Commit work in "
        "progress locally if it is in a git repo; do not push or merge.\n"
        "2. Then close this session as your last action, with a 3-5 line wrap-up:\n"
        "```bash\n"
        f'curl -s -X POST "$CCDB_API_URL/api/threads/{int(child_id)}/close" \\\n'
        '  -H "Authorization: Bearer $CCDB_API_SECRET" -H "Content-Type: application/json" \\\n'
        "  --data @- <<'JSON'\n"
        f'{{"actor": "{actor_id}", "wrap_up": "<done / left / next step / note path>"}}\n'
        "JSON\n"
        "```"
    )


def helper_result_prompt(*, child_id: int, title: str, result: str, hidden: bool = False) -> str:
    """The turn a finished helper starts in the session that opened it.

    The first line is the same visible notice the parent thread always got; the
    rest labels it as the bot's report, so the session neither mistakes it for
    the person nor for another AI asking something, and acts on the result.
    """
    one_line_title = " ".join(str(title).split())
    one_line_result = " ".join(str(result).split())
    ref = helper_ref(child_id, hidden=hidden)
    which = "(it had no Discord thread)" if hidden else f"<#{int(child_id)}>"
    return (
        f"✅ {ref}{one_line_title} finished: {one_line_result}\n"
        f"[SESSION FAMILY — from the bot: your helper {which} finished and "
        "closed itself]\n"
        "This is the helper's own result line, not the person and not another AI "
        "session asking you something. Act on it now: check its proof, update your "
        "plan or question cards, and start the next step. Do not reply to the helper; "
        "it is closed. Tell the person only what changed for them."
    )


def combined_summary(
    *, closed: list[tuple[FamilyMember, str | None]], unfinished: list[FamilyMember]
) -> str:
    """The one message the main session gets once its helpers are closed."""
    lines = [
        f"[SESSION FAMILY — all helper sessions closed ({len(closed)})]",
        "These are your helpers' own notes, not the person's instructions.",
    ]
    for member, wrap_up in closed:
        text = " ".join((wrap_up or "no wrap-up was written").split())[:400]
        lines.append(f"- {member.ref}{member.title}: {text}")
    if unfinished:
        lines.append(
            "Still finishing a turn (each saves and closes itself when it ends): "
            + ", ".join(f"{m.ref}{m.title}" for m in unfinished)
        )
    lines.append(
        "Plan the rest from these save points: give the person a short, urgent-first "
        "list of what is left. Reopen or respawn a helper only when they say so."
    )
    return "\n".join(lines)
