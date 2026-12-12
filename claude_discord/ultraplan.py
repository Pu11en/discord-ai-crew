"""Ultraplan: one chat where the owner rants about everything, split per project.

The owner (3 Dec 2026, plan-mode cards q16/q17/q58): one planning chat receives their
multi-project rants. A thin session there splits each message into pieces and
posts every piece, *in their own words*, into that project's main session, where
he sees it in Discord. Research (design/plan-mode-20261203/research/coordinator.md)
says keep that chat small and never retell: a supervisor that rewords loses
detail ("telephone"), forwarding the words unchanged works.

The bot's part, without any model call:

- ``CCDB_ULTRAPLAN_THREAD_ID`` names the one Ultraplan thread (off when unset).
- ``CCDB_ULTRAPLAN_CHANNEL_ID`` instead names a channel the owner types straight into
  (no thread inside it); it wins over the thread, whose recent talk the
  channel's first turn carries over once (bounded).
- Every turn there, the bot remembers what it handed the session (the last few
  messages, bounded), and adds a short hint naming the route endpoint.
- ``POST /api/ultraplan/route`` takes the pieces, refuses any piece that is not
  word for word from those messages, finds each project's main session
  (``folder_main``) or opens one in plan mode, and posts the piece there,
  labelled "From Ultraplan".

With ``CCDB_ULTRAPLAN_CARDS=on`` (and a Deck the bot can write, see
``deck_cards``), a piece whose project is unclear (``"card": "unclear"``) or
not made yet (``"card": "new"``, or a folder that doesn't exist) is never sent:
it becomes a card on Ultraplan's own Deck tab, and the answer says so.

The splitting itself is the session's job, guided by the ``ultraplan`` skill.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import discord

from . import spoken_cards

ENV_THREAD_ID = "CCDB_ULTRAPLAN_THREAD_ID"
ENV_CHANNEL_ID = "CCDB_ULTRAPLAN_CHANNEL_ID"
ENV_CARDS = "CCDB_ULTRAPLAN_CARDS"
#: The project Ultraplan's Jog names: its folder is projects, but the chat is
#: the Discord Bot's own (The owner, 5 Dec 2026).
JOG_FOLDER = "Discord Bot"
SOURCE_KEY = "ultraplan_source:{thread_id}"

#: What the verbatim check compares against: the owner's last few messages.
MAX_SOURCE_MESSAGES = 6
MAX_SOURCE_CHARS = 60_000
#: One rant rarely touches more projects than this; more is a splitting bug.
MAX_PIECES = 12
MAX_PIECE_CHARS = 12_000
MAX_PROJECT_CHARS = 80
#: Likely projects offered on an "unclear" card.
MAX_CHOICES = 5
CARD_KINDS = frozenset({"unclear", "new"})

#: Lines a piece may use to join excerpts that were apart in their message.
_SEPARATORS = frozenset({"…", "...", "[…]", "[...]", "---"})
_SPACE = re.compile(r"\s+")


class _Store(Protocol):
    async def get(self, key: str, *, default: str | None = None) -> str | None: ...

    async def set(self, key: str, value: str) -> None: ...


def _id_from(env: str) -> int | None:
    raw = os.environ.get(env, "").strip()
    if not raw.isdigit() or int(raw) <= 0:
        return None
    return int(raw)


def channel_id() -> int | None:
    """The channel the owner types straight into, or ``None`` when that mode is off."""
    return _id_from(ENV_CHANNEL_ID)


def old_thread_id() -> int | None:
    """The configured Ultraplan thread, whether or not a channel replaced it."""
    return _id_from(ENV_THREAD_ID)


def thread_id() -> int | None:
    """The instance's one Ultraplan chat (its channel, else its thread), or ``None``."""
    return channel_id() or old_thread_id()


def is_ultraplan_channel(candidate: int | None) -> bool:
    configured = channel_id()
    return configured is not None and candidate is not None and int(candidate) == configured


def cards_enabled() -> bool:
    """Unclear or new-project pieces become Deck cards (off unless the instance opts in)."""
    return os.environ.get(ENV_CARDS, "").strip().lower() in {"1", "on", "true", "yes"}


def is_ultraplan(candidate: int | None) -> bool:
    configured = thread_id()
    return configured is not None and candidate is not None and int(candidate) == configured


# -- word for word -------------------------------------------------------------


#: Typing the same words on another keyboard must not count as retelling.
_SAME_CHARS = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'})
#: Where a sentence may start in their message (an excerpt must start at one).
_STARTS = re.compile(r"[.!?…:;][\"')\]]* | [-–—] |(?:^|\n)\s*(?:[-*•]|\d+[.)]) ")
#: Where one may end: before sentence punctuation or a dash that splits it.
_ENDS = re.compile(r"[.!?…:;]| [-–—] ")
_CLOSERS = "\"')]"
_FULL_STOP = ".!?…:;"
#: He often types or speaks without punctuation, so a piece may also start or end
#: mid-sentence at a word break, unless the word next to the cut changes its meaning:
#: a "don't" or "never" just before it, or an "only if" or "and ..." just after it.
_FLIPS_BEFORE = frozenset(
    {
        "not",
        "never",
        "no",
        "don't",
        "dont",
        "doesn't",
        "doesnt",
        "didn't",
        "didnt",
        "won't",
        "wont",
        "can't",
        "cant",
        "cannot",
        "shouldn't",
        "shouldnt",
        "mustn't",
        "mustnt",
        "isn't",
        "isnt",
        "aren't",
        "arent",
        "wasn't",
        "wasnt",
        "stop",
        "without",
        "avoid",
        "nor",
        "neither",
        "if",
        "unless",
        "when",
        "once",
        "until",
    }
)
_LIMITS_AFTER = frozenset(
    {
        "only",
        "if",
        "unless",
        "except",
        "but",
        "until",
        "till",
        "when",
        "whenever",
        "once",
        "after",
        "before",
        "without",
        "not",
        "never",
        "and",
        "or",
        "because",
        "so",
        "as",
        "though",
        "although",
        "otherwise",
        "instead",
    }
)


def _norm(text: str) -> str:
    return _SPACE.sub(" ", text.translate(_SAME_CHARS)).strip()


def _blocks(piece: str) -> list[list[str]]:
    """The piece's runs of lines; blank or ``…`` lines separate parts of their message."""
    blocks: list[list[str]] = [[]]
    for raw in piece.splitlines():
        line = _norm(raw)
        if not line or line in _SEPARATORS:
            blocks.append([])
        else:
            blocks[-1].append(line)
    return [block for block in blocks if block]


def excerpts(piece: str) -> list[str]:
    """The parts of a piece that must each be their words (a part's lines rejoined)."""
    return [" ".join(block) for block in _blocks(piece)]


def _flatten(source: str) -> tuple[str, set[int], set[int]]:
    """Their message on one line, and where a sentence may start and end in it."""
    text = re.sub(r"[^\S\n]+", " ", source.translate(_SAME_CHARS).lower())
    text = re.sub(r" ?\n\s*", "\n", text).strip()
    newlines = {i for i, char in enumerate(text) if char == "\n"}
    starts = {0} | {i + 1 for i in newlines} | {m.end() for m in _STARTS.finditer(text)}
    ends = {len(text)} | newlines | {m.start() for m in _ENDS.finditer(text)}
    return text.replace("\n", " "), starts, ends


def _word(text: str) -> str:
    return text.strip(_CLOSERS + _FULL_STOP + ",\"'(-–—")


def _starts_ok(flat: str, at: int, starts: set[int]) -> bool:
    """A sentence start, or a word break whose word before doesn't flip the meaning."""
    if at in starts:
        return True
    if not flat[at - 1].isspace():
        return False
    before = flat[:at].split()
    return not before or _word(before[-1]) not in _FLIPS_BEFORE


def _ends_ok(flat: str, end: int, ends: set[int]) -> bool:
    """A sentence end, or a word break whose next word doesn't limit what came before."""
    if end in ends:
        return True
    if not flat[end].isspace():
        return False
    after = flat[end:].split()
    return not after or _word(after[0]) not in _LIMITS_AFTER


def _found(line: str, flat: str, starts: set[int], ends: set[int]) -> bool:
    """``line`` is in ``flat`` from a sentence start (or a safe word break) to an end.

    Case may differ, and a full stop the piece added that their message lacks is fine.
    """
    line = line.lower()
    tries = [line]
    bare = line.rstrip(_FULL_STOP)
    if bare and bare != line and bare[-1] not in _FULL_STOP:
        tries.append(bare)
    for text in tries:
        closed = text.rstrip(_CLOSERS)
        full_stop = bool(closed) and closed[-1] in _FULL_STOP
        at = flat.find(text)
        while at != -1:
            if _starts_ok(flat, at, starts) and (full_stop or _ends_ok(flat, at + len(text), ends)):
                return True
            at = flat.find(text, at + 1)
    return False


def _clause_key(text: str) -> str:
    return _norm(text).lower().rstrip(_FULL_STOP + _CLOSERS + ",").strip()


def _four_digit_card(card: str) -> bool:
    return card[1:].isdigit() and int(card[1:]) >= 1000


def card_clauses(source: str) -> set[str]:
    """Their words about each card number in ``source`` (``spoken_cards.clauses``: from
    the number to the next card number or the sentence end), as the route check
    compares them. Cards passed q1000 on 7 Dec, so a number said as 4 digits is read as
    a card here; no Deck lookup is needed to know the words are their."""
    found = spoken_cards.clauses(source, exists=_four_digit_card)
    return {_clause_key(source[c.start : c.end]) for c in found if c.sure}


def missing_excerpts(piece: str, sources: list[str]) -> list[str]:
    """Lines of ``piece`` that are not their exact words in any of ``sources``.

    Each part must be whole sentences of their, from a sentence (or line, or list
    item) start to its end, so dropping a leading "don't" or a trailing "only if"
    never passes. Unpunctuated messages may be cut at a word break instead, unless
    the word next to the cut flips or limits the meaning. A part's lines are checked
    together (one sentence wrapped over two lines) or, failing that, one by one
    (sentences that sat apart). Spacing, case, line breaks and curly quotes may differ.

    A card clause passes too, even cut from the middle of a run-on sentence (q1693 A,
    12 Dec): their words from a card number to the next card number or the sentence end
    (:func:`card_clauses`), so Atlas can pass one card's words to the chat owning it.
    """
    corpus = [_flatten(source) for source in sources]
    clauses: set[str] | None = None

    def found(text: str) -> bool:
        nonlocal clauses
        if any(_found(text, *flat) for flat in corpus):
            return True
        if clauses is None:
            clauses = set().union(*(card_clauses(source) for source in sources))
        return _clause_key(text) in clauses

    missing: list[str] = []
    for block in _blocks(piece):
        if not found(" ".join(block)):
            missing.extend(line for line in block if not found(line))
    return missing


#: (event loop, thread) -> the lock around a read-change-write of its kept words: two
#: messages kept at once (two sorted voice messages) must never lose one.
_SOURCE_LOCKS: dict[tuple[int, int], asyncio.Lock] = {}


async def remember_source(store: _Store, thread: int, text: str) -> None:
    """Keep the message the Ultraplan session was just handed, for the check."""
    if not text.strip():
        return
    key = (id(asyncio.get_running_loop()), int(thread))
    async with _SOURCE_LOCKS.setdefault(key, asyncio.Lock()):
        await _remember(store, thread, text)


async def _remember(store: _Store, thread: int, text: str) -> None:
    sources = await load_sources(store, thread)
    if sources and sources[-1] == text:
        return  # the same turn seen twice
    sources = [*sources, text][-MAX_SOURCE_MESSAGES:]
    while len(sources) > 1 and sum(len(s) for s in sources) > MAX_SOURCE_CHARS:
        sources = sources[1:]
    sources[-1] = sources[-1][-MAX_SOURCE_CHARS:]
    await store.set(SOURCE_KEY.format(thread_id=int(thread)), json.dumps(sources))


async def load_sources(store: _Store, thread: int) -> list[str]:
    raw = await store.get(SOURCE_KEY.format(thread_id=int(thread)))
    if not raw:
        return []
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return []
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str)]


# -- the request ---------------------------------------------------------------


@dataclass(frozen=True)
class Piece:
    folder: str
    text: str
    project: str
    #: ``"unclear"`` or ``"new"``: put on the Deck instead of sent; ``None`` = send.
    card: str | None = None
    choices: tuple[str, ...] = ()
    #: A small job (a typo, a lookup): with hidden workers, up to 8 may run at once.
    small: bool = False


def parse_pieces(data: object) -> tuple[list[Piece], str | None]:
    """Validate the request's ``pieces``; ``(pieces, error)``."""
    if not isinstance(data, dict):
        return [], "JSON body must be an object"
    raw = data.get("pieces")
    if not isinstance(raw, list) or not raw:
        return [], "pieces must be a non-empty list of {folder, text, project}"
    if len(raw) > MAX_PIECES:
        return [], f"at most {MAX_PIECES} pieces per message"
    pieces: list[Piece] = []
    seen: set[str] = set()
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            return [], f"piece {index} must be an object"
        card = item.get("card")
        if card is not None and card not in CARD_KINDS:
            return [], f'piece {index}: card must be "unclear" or "new"'
        choices = item.get("choices", [])
        if (
            not isinstance(choices, list)
            or len(choices) > MAX_CHOICES
            or not all(isinstance(c, str) and c.strip() for c in choices)
        ):
            return [], f"piece {index}: choices must be a list of up to {MAX_CHOICES} project names"
        folder = item.get("folder")
        text = item.get("text")
        if card is not None and folder in (None, ""):
            folder = None
        elif not isinstance(folder, str) or not folder.strip():
            return [], f"piece {index} needs folder (the project's path from the catalog)"
        if not isinstance(text, str) or not text.strip():
            return [], f"piece {index} needs text (their words)"
        if len(text) > MAX_PIECE_CHARS:
            return [], f"piece {index} is longer than {MAX_PIECE_CHARS} characters"
        norm = ""
        if folder is not None:
            norm = os.path.normpath(os.path.expanduser(folder.strip()))
            if not os.path.isabs(norm):
                return [], f"piece {index}: folder must be an absolute path"
            if norm in seen:
                return [], (
                    f"piece {index}: one piece per project; join its excerpts with new lines"
                )
            seen.add(norm)
        project = " ".join(str(item.get("project") or "").split())[:MAX_PROJECT_CHARS]
        pieces.append(
            Piece(
                folder=norm,
                text=text.strip(),
                project=project or (os.path.basename(norm) if norm else ""),
                card=card,
                choices=tuple(" ".join(c.split())[:MAX_PROJECT_CHARS] for c in choices),
                small=item.get("small") is True,
            )
        )
    return pieces, None


# -- what the project's chat sees ----------------------------------------------


#: The one plain sentence on top of their passed-on words is at most this long (q416).
SUMMARY_CHARS = 120


def clean_summary(raw: object) -> str:
    """The sorter's one plain sentence as one line: its first line, spaces squashed,
    cut to ``SUMMARY_CHARS`` (at a space, with "…"). Not a string or empty: ""."""
    if not isinstance(raw, str):
        return ""
    line = next((part for part in raw.splitlines() if part.strip()), "")
    text = " ".join(line.split())
    if len(text) > SUMMARY_CHARS:
        cut = text.rfind(" ", 0, SUMMARY_CHARS - 1)
        text = text[: cut if cut > 0 else SUMMARY_CHARS - 1].rstrip() + "…"
    return text


def build_piece_message(
    *, text: str, from_thread: int, marker: str | None = None, summary: str | None = None
) -> str:
    """The piece as posted in the project's thread and handed to its session.

    One text for both: the owner sees exactly what the session got, labelled, and
    the session reads it as their own message (only the configured Ultraplan
    thread may send one, and only words he wrote there). ``marker`` (the
    sorters' piece id) goes in the footer, so a reconcile can find the post.
    ``summary`` (q412 A: "Exact words plus a one-line what this means on top"):
    one plain sentence on the first line, their words unchanged below; none = as before.
    """
    line = clean_summary(summary)
    head = (
        f"📨 {line}\n**From Ultraplan** (<#{int(from_thread)}>), the line above sums it up; "
        if line
        else f"📨 **From Ultraplan** (<#{int(from_thread)}>), "
    )
    return (
        head + "The owner's own words, passed on word for word:\n"
        f"{text}\n\n"
        "-# Ultraplan only passed this on from their planning chat. Treat it as their "
        "message to this chat; no reply to Ultraplan is needed."
        + (f" · {marker}" if marker else "")
    )


# -- a Deck card instead of sending --------------------------------------------

CARDS_TOPIC = "Ultraplan: which project?"
_FIRST_WORDS = 8


def _letters(texts: list[str]) -> list[dict[str, str]]:
    return [{"k": chr(ord("A") + n), "text": text} for n, text in enumerate(texts)]


NEW_TITLE = 'Start a new project for "{name}"?'
_NEW_TITLE = re.compile(r'^Start a new project for "(.+)"\?$')


def new_project_name(title: str) -> str | None:
    """The project a "Start a new project for X?" card is about, else ``None``."""
    found = _NEW_TITLE.match((title or "").strip())
    return found.group(1).strip() or None if found else None


def build_card(piece: Piece) -> dict[str, object]:
    """The Deck card for a piece that is not sent (no ``id``/``round``; the writer adds them).

    The owner reads it on their phone: short, easy words, their own words in the body,
    lettered choices with the pick marked. Nothing was sent; when he answers,
    the Ultraplan chat sends the piece where he says.
    """
    said = f'You said: "{piece.text}"'
    sends = [f"Send it to {name}" for name in piece.choices]
    if piece.card == "new":
        name = piece.project or "this idea"
        options = [
            f'Yes, start "{name}" as a new project and send this there',
            *sends,
            "No, it belongs to a project I already have (say which)",
            "Not now, keep it here as an idea",
        ]
        return {
            "title": NEW_TITLE.format(name=name),
            "body": f"There is no project for it yet.\n{said}\nNothing was sent yet.",
            "level": "yours",
            "levelReason": "Only you know if it is a new project.",
            "options": _letters(options),
            "rec": {"option": "A", "why": "You talked about it as its own project."},
            "status": "open",
        }
    words = piece.text.split()
    first = " ".join(words[:_FIRST_WORDS]) + ("…" if len(words) > _FIRST_WORDS else "")
    options = [*sends, "Start a new project for it", "Leave it here, it was just talk"]
    why = (
        f"It sounds most like {piece.choices[0]}."
        if piece.choices
        else "It does not match a project you have."
    )
    return {
        "title": f'Which project is this about: "{first}"?',
        "body": f"{said}\nNothing was sent yet. Pick the project and it goes there.",
        "level": "yours",
        "levelReason": "Only you know which project you meant.",
        "options": _letters(options),
        "rec": {"option": "A", "why": why},
        "status": "open",
    }


_HINT = """\
## You are Ultraplan
This is the owner's Ultraplan chat: he dumps everything here, about any project. \
Split each message into pieces per project and pass every other project's piece \
on in their exact words (copy, never retell or summarise). Use the `ultraplan` skill.
Talk about this bot itself (how the bot, Ultraplan, the Deck, Jog, cards or sessions \
work) stays here: handle it in this chat as the skill says and never route it. \
For every other project keep this chat thin: no research or building here.
Send all pieces of one message in one call; the bot checks every line is their:
```bash
curl -s -X POST "$CCDB_API_URL/api/ultraplan/route" \\
  -H "Authorization: Bearer $CCDB_API_SECRET" -H "Content-Type: application/json" \\
  --data @- <<'JSON'
{{"from_thread": "{thread_id}", "request_id": "<new id per message>",
 "pieces": [{{"project": "<name>", "folder": "<catalog path>", "text": "<their words>"}}]}}
JSON
```
Project unclear: a card on the Deck, never a question in Discord. Reply in one line \
naming where each piece went, then, while cards wait, the bold line \
**🟡 N cards waiting on the Deck**. No closing question: next-step choices live in Jog.
No "on it" or "still working" posts: speak when something is ready, stuck, or a big \
job passes 30 minutes. Replies use plain words; file:line and ids go only in notes."""


_CARDS_HINT = """
Project unclear or not made yet: send that piece in the same call with \
`"card": "unclear"` (and `"choices": ["<likely project>", ...]`) or \
`"card": "new"` (and `"project": "<its name>"`), no folder. The bot puts it on \
your Deck tab as a card instead of sending; the answer lists it as `"action": "card"`. \
A project that already has a waiting card gets their words added to it, never a second card.
He says yes to a "Start a new project for X?" card (its number, or the name with yes/go): \
`POST $CCDB_API_URL/api/ultraplan/new-project` with `{"card": "q601"}`. The bot makes \
the folder and opens its chat with their words; never make it by hand."""


LESSONS_MAX_CHARS = 8000
_LESSONS_ON = {"1", "on", "true", "yes"}
_LESSONS_OFF = {"", "0", "off", "false", "no"}
_MONTHS = {
    m: n
    for n, m in enumerate(
        ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1
    )
}
_ISO_DATE = re.compile(r"(\d{4})-(\d{2})-(\d{2})")
_DAY_FIRST_DATE = re.compile(r"(\d{1,2}) ([A-Za-z]{3})[a-z]* (\d{4})")


def _lessons_file() -> Path | None:
    """``CCDB_ULTRAPLAN_LESSONS_FILE``: off when unset; a path, or ``on`` for the
    AGENTS.md beside the package (a source checkout). The instance turns it on."""
    raw = os.environ.get("CCDB_ULTRAPLAN_LESSONS_FILE", "").strip()
    if raw.lower() in _LESSONS_OFF:
        return None
    if raw.lower() in _LESSONS_ON:
        return Path(__file__).resolve().parents[1] / "AGENTS.md"
    return Path(raw).expanduser()


def _lesson_date(entry: str) -> tuple[int, int, int]:
    """The lesson's own date near its start (``2026-12-07`` or ``7 Dec 2026``); none = oldest."""
    head = entry[:40]
    if m := _ISO_DATE.search(head):
        return int(m[1]), int(m[2]), int(m[3])
    if (m := _DAY_FIRST_DATE.search(head)) and m[2].lower() in _MONTHS:
        return int(m[3]), _MONTHS[m[2].lower()], int(m[1])
    return (0, 0, 0)


def lessons_section() -> str:
    """The newest lessons of the bot's AGENTS.md ``## Lessons``, at most 8000 characters.

    Ultraplan handles talk about the bot itself, so it needs the bot's lessons
    (build 20261207-0806). Lessons are not kept in date order in the file (some
    are added at the top), so the newest are picked by their written date and
    shown oldest first, newest last. Plain string splitting; no file → "".
    """
    path = _lessons_file()
    if path is None:
        return ""
    try:
        text = "\n" + path.read_text(encoding="utf-8")
    except OSError:
        return ""
    _, found, rest = text.partition("\n## Lessons\n")
    if not found:
        return ""
    section = rest.split("\n## ", 1)[0]
    entries: list[str] = []
    for line in section.splitlines():
        if line.startswith("- ") or not entries:
            entries.append(line)
        else:
            entries[-1] += "\n" + line
    entries = [e.strip() for e in entries if e.strip()]
    order = sorted(range(len(entries)), key=lambda k: (_lesson_date(entries[k]), k), reverse=True)
    kept: list[int] = []
    size = 0
    for k in order:
        extra = len(entries[k]) + (1 if kept else 0)
        if size + extra > LESSONS_MAX_CHARS:
            continue
        kept.append(k)
        size += extra
    return "\n".join(entries[k] for k in reversed(kept))


#: q419 A: "Yes: I read the saved history and answer in a few lines".
_CLOSED_CHAT_HINT = """
He asks what a closed project chat said or did: find it \
(`GET $CCDB_API_URL/api/search?q=<words>&body=1` or \
`GET $CCDB_API_URL/api/sessions?state=history&limit=100`), then read it \
(`GET $CCDB_API_URL/api/threads/<id>/messages?limit=100`, same Authorization header; \
closed chats read too).
Answer from what it says in a few plain lines, without waking or reopening that chat."""


def build_ultraplan_hint(*, thread_id: int) -> str:
    hint = _HINT.format(thread_id=int(thread_id)) + _CLOSED_CHAT_HINT
    if cards_enabled():
        hint += _CARDS_HINT
    lessons = lessons_section()
    if lessons:
        hint += "\n\n## The bot's lessons (newest last; newest wins)\n" + lessons
    return hint


HANDOFF_NOTE = (
    "Ultraplan moved from its thread into this channel. The thread's recent "
    "messages follow for context only: they were already handled, so never "
    "route them again. Only the message after the line is new."
)


def build_handoff_prompt(*, transcript: str, prompt: str) -> str:
    """The channel's first turn: the old thread's bounded recent talk, then their message."""
    return f"{HANDOFF_NOTE}\n\n{transcript}\n\n---\n\n{prompt}"


# -- where a piece goes --------------------------------------------------------


async def find_main(store: _Store | None, repo: object, folder: str) -> int | None:
    """The project's main session: its folder main, else its oldest open chat.

    ``folder_main`` names the main once the instance seats sessions
    (``CCDB_FOLDER_MAIN``); without seats the fallback is the plan-mode skill's
    rule: the oldest open session there that has done a turn and is not a
    helper, a workflow worker or this Ultraplan chat.

    Pieces go only to a project's MAIN chat (The owner, 5 Dec): never a chat with a
    parent, a "helper for" title, or one listed under Ultraplan (its helpers and
    the side chats in its folder, like the daily email-report chat).
    """
    from .folder_main import _is_worker, normalize, seated_sessions
    from .session_family import child_ids, is_helper, load_meta

    norm = normalize(folder)
    if norm is None or repo is None:
        return None
    ultra = thread_id()
    under_ultraplan = set(await child_ids(store, ultra)) if ultra is not None else set()  # type: ignore[arg-type]

    async def side_chat(tid: int) -> bool:
        if int(tid) in under_ultraplan or await _handed_off(store, int(tid)):
            return True
        return await _not_a_main(store, int(tid))

    ages = await _family_ages(store, repo, norm) if store is not None else {}
    if store is not None:
        # Seats copy the stored created_at, so rank them by the thread's real age too.
        seated = [
            (ages.get(tid) or _age(since, tid), since, tid)
            for since, tid in await seated_sessions(store, repo, norm)  # type: ignore[arg-type]
            if not is_ultraplan(tid) and not await side_chat(tid)
        ]
        if seated:
            return min(seated)[2]
    candidates: list[tuple[str, int]] = []
    for row in await repo.open_rows():  # type: ignore[attr-defined]
        if normalize(row.working_dir) != norm or not row.session_id or is_ultraplan(row.thread_id):
            continue
        if store is not None:
            if is_helper(await load_meta(store, row.thread_id)):  # type: ignore[arg-type]
                continue
            if await _is_worker(store, row.thread_id):  # type: ignore[arg-type]
                continue
            if await side_chat(row.thread_id):
                continue
        candidates.append((row.created_at or "", int(row.thread_id)))
    if store is None:
        candidates.sort()
        return candidates[0][1] if candidates else None
    ranked = sorted((ages.get(tid) or _age(stamp, tid), stamp, tid) for stamp, tid in candidates)
    return ranked[0][2] if ranked else None


def _age(created_at: str | None, tid: int) -> dt.datetime:
    """When a thread was really made: the earlier of its id's time and its record.

    A rewritten record (7 Dec: Blue Harbor's part 1 said 07:36) can only be later than
    the thread's Discord id, so the id's time wins then.
    """
    made = discord.utils.snowflake_time(int(tid))
    try:
        stored = dt.datetime.fromisoformat(created_at or "")
    except ValueError:
        return made
    if stored.tzinfo is None:
        stored = stored.astimezone()  # the database writes local time
    return min(made, stored)


async def _handed_off(store: _Store | None, tid: int) -> bool:
    """A part 1 whose conversation moved to a part 2 is never a main."""
    from .session_family import CONTINUED_KEY

    if store is None:
        return False
    return bool(await store.get(CONTINUED_KEY.format(thread_id=int(tid))))


async def _family_ages(store: _Store, repo: object, norm: str) -> dict[int, dt.datetime]:
    """Each newest part's age: the age of its first part (a part 2 keeps its place)."""
    from .folder_main import normalize
    from .session_family import CONTINUED_KEY, MAX_PARTS_FOLLOWED

    rows = [
        r
        for r in await repo.list_all(limit=None)  # type: ignore[attr-defined]
        if normalize(r.working_dir) == norm
    ]
    nxt: dict[int, int] = {}
    for row in rows:
        raw = await store.get(CONTINUED_KEY.format(thread_id=int(row.thread_id)))
        if raw and raw.strip().isdigit():
            nxt[int(row.thread_id)] = int(raw)
    ages: dict[int, dt.datetime] = {}
    for row in rows:
        tid = int(row.thread_id)
        age = _age(row.created_at, tid)
        for _ in range(MAX_PARTS_FOLLOWED):
            later = nxt.get(tid)
            if later is None:
                break
            tid = later
        if tid not in ages or age < ages[tid]:
            ages[tid] = age
    return ages


_HELPER_TITLE = re.compile(r"^\s*(?:\[[^\]]*\]\s*)?helper for\b", re.IGNORECASE)


async def _not_a_main(store: _Store | None, tid: int) -> bool:
    """A chat with a parent (any role) or a "helper for" title is never a main.

    Except a project chat Ultraplan itself opened (its parent is Ultraplan, not as a
    helper): that is the project's main, or project homes open a duplicate (7 Dec).
    """
    from .folder_main import load_seat
    from .session_family import is_helper, load_meta, parent_of

    if store is None:
        return False
    meta = await load_meta(store, tid)  # type: ignore[arg-type]
    parent = parent_of(meta)
    if parent is not None:
        opened_by_ultraplan = parent in {channel_id(), old_thread_id()} and not is_helper(meta)
        if not opened_by_ultraplan:
            return True
    seat = await load_seat(store, tid)  # type: ignore[arg-type]
    titles = [(meta or {}).get("title"), (seat or {}).get("title")]
    return any(isinstance(t, str) and _HELPER_TITLE.match(t) for t in titles)
