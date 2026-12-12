"""Short spoken tags for threads, because a folder name is not a handle.

Matching a spoken thread name against a Discord title works until the title is
"📂 ebi-agent-chat-relay". Said out loud that is five words, two of which
("chat") are also the word the grammar uses to end a name, and speech
recognition inserts the spaces wherever it likes. The first live command found
exactly that: the sentence was heard perfectly and still split in the wrong
place.

So every thread gets a one-word tag instead, and the tag is drawn from the NATO
phonetic alphabet — a list whose entire design purpose is to survive a bad
channel. "Bravo" cannot be misheard as "delta"; "ebi agent chat relay" can be
misheard as almost anything.

Two properties matter more than elegance:

*Stability* — a tag is stored, never recomputed from position, so the thread
called `bravo` this morning is still `bravo` tonight. A tag that shifted when a
new thread appeared would be worse than no tag, because the speaker would not
know it had shifted.

*Recycling* — the pool is short and a busy machine has hundreds of archived
threads, so a tag is released when its session closes and handed to the next
one that needs it. Open means visible in Discord: a thread archived there (by
hand, by EBI, or by Discord's 7-day auto-archive) or deleted is a closed session
and gives its word back; typing in it again reopens it and it gets a tag again.
Without that, tags would run out in a week.
"""

from __future__ import annotations

import os
import re
from collections.abc import Collection, Mapping

#: The tag pool: thirty-one star and constellation names.
#:
#: The rules: no word that turns up in ordinary speech (a tag that appears in a
#: normal sentence addresses a thread by accident), and no two words sharing
#: their first two letters, because a tag decides which repository a spoken
#: instruction lands in. The second rule is enforced by a test.
#:
#: Past the size of the pool the rest of the live threads go untagged and cannot
#: be reached by voice; closed sessions give their word back, so in practice
#: the pool rarely runs out. Edit this tuple to use your own words.
SPOKEN_LABELS: tuple[str, ...] = (
    "vega",
    "rigel",
    "sirius",
    "castor",
    "deneb",
    "orion",
    "lyra",
    "spica",
    "hydra",
    "pavo",
    "kochab",
    "polaris",
    "gemma",
    "nunki",
    "hamal",
    "electra",
    "kaus",
    "pherkad",
    "regulus",
    "thuban",
    "bootes",
    "wezen",
    "mirfak",
    "antares",
    "izar",
    "adhara",
    "sadr",
    "zaurak",
    "algol",
    "menkar",
    # Back in the pool when Ultraplan became Atlas (The owner, 5 Dec 2026: "Bellatrix
    # is now free"); the Bellatrix project's alone with ``OWNED_ENV`` on (7 Dec).
    "bellatrix",
)

#: What the recogniser writes instead, mapped back to the tag it meant.
#:
#: A project name the speech model does not know comes through as a word it
#: does know, and always will. A star name is outside that vocabulary the same way, and the
#: fix cannot be a fuzzy match: the consonant skeleton of a four-letter name is
#: two characters long, so fuzzy matching on tags would route "rigel" and
#: "kochab" to each other. These are matched exactly, and the list grows from
#: what the transcript log actually shows rather than from guesses about
#: phonetics.
LABEL_ALIASES: dict[str, str] = {
    "atlus": "atlas",
    "attlas": "atlas",
    "atlis": "atlas",
    "atless": "atlas",
    "vegah": "vega",
    "veega": "vega",
    "rigil": "rigel",
    "rygel": "rigel",
    "sirious": "sirius",
    "syrius": "sirius",
    "denebb": "deneb",
    "orien": "orion",
    "oryon": "orion",
    "orian": "orion",
    "leera": "lyra",
    "hidra": "hydra",
    "menker": "menkar",
    "highdra": "hydra",
    "hydrah": "hydra",
    "hydruh": "hydra",
}


#: Membership test for the pool, used on every utterance.
_POOL = frozenset(SPOKEN_LABELS)

#: Ultraplan's own tag and title. Ultraplan is the chat that talks about the bot itself.
#: Ultraplan is one chat, so its word is fixed and kept out of the pool: no other
#: chat ever gets it and rebalancing never moves it (``voice_tags``). Its
#: mishearings stay in ``LABEL_ALIASES``.
ULTRAPLAN_LABEL = "atlas"
ULTRAPLAN_TITLE = "Ultraplan"


#: Bellatrix belongs only to the Bellatrix project (The owner, 7 Dec 2026: "you said
#: it belongs only to Bellatrix"). With this on, the word stays a tag the voice
#: layer hears, but it is never handed out as a free word: it is the bellatrix
#: folder's word by default (``folder_labels.seeded``), so only that project's main
#: chat gets it. Off: Bellatrix is a shared pool word as before.
OWNED_ENV = "CCDB_BELLATRIX_OWNED"
_OWNED_BY_FOLDER = {"bellatrix": "bellatrix"}


def owned_labels() -> dict[str, str]:
    """Folder name -> the word only that folder's chat may hold; empty when off."""
    on = os.environ.get(OWNED_ENV, "").strip().lower() in {"1", "true", "on", "yes"}
    return dict(_OWNED_BY_FOLDER) if on else {}


def heard_as(spoken: str) -> str | None:
    """The tag ``spoken`` means, or None when it is not one.

    Punctuation and case are the recogniser's business, not the speaker's, so
    they are stripped before comparing. Everything else is exact.
    """
    word = "".join(ch for ch in str(spoken or "").lower() if ch.isalpha())
    if not word:
        return None
    if word in _POOL or word == ULTRAPLAN_LABEL:
        return word
    return LABEL_ALIASES.get(word)


def aliases_for(label: str | None) -> tuple[str, ...]:
    """The mishearings that resolve to ``label``, sorted for a stable payload.

    Sent alongside the tag in the session view so the voice layer can treat
    them as wake words without keeping its own copy of the table.
    """
    if not label:
        return ()
    return tuple(sorted(a for a, tag in LABEL_ALIASES.items() if tag == label))


def assign_labels(
    thread_ids: list[int],
    existing: dict[int, str],
    *,
    released_ids: set[int] | None = None,
    reserved: Collection[str] = (),
    pinned: Mapping[int, str] | None = None,
) -> tuple[dict[int, str], dict[int, str], set[int]]:
    """Give every thread in ``thread_ids`` a tag, keeping the ones it has.

    A tag is a word the speaker has learned, so it is held for as long as its
    session is open: a thread keeps its tag after it scrolls off a listing page,
    because absence from a page and age do not prove closure. Closure does, and a
    thread archived or deleted in Discord is closed — the caller closes it first
    and then names it in ``released_ids``. Only holders explicitly released by the
    caller give up a word; unused words precede just-released ones to avoid
    immediately changing what a recently spoken name means.

    Args:
        thread_ids: The visible threads, in the order tags should be handed out
            (most relevant first — those are the ones most likely to be spoken;
            the owner's own threads before workflow helper threads, so helpers
            get only leftover words).
        existing: Stored thread_id → tag, including threads no longer visible.
        released_ids: Holders whose release has already succeeded in storage.
            Never infer these from a page boundary; a Discord archive releases a
            word only through the session close it causes.
        reserved: Folder words (``folder_labels``): never handed out as free
            words, and held only by the thread pinned to them.
        pinned: Thread -> the folder word it must show (a folder's main chat).

    Returns:
        ``(labels, new, released)`` — the mapping for the visible threads, the
        assignments still to persist, and the previously stored holders whose
        explicit release was honored. Unlisted holders are never reclaimed.
    """
    released = set(existing) & (released_ids or set())
    visible = set(thread_ids) - released
    # A tag that is no longer in the pool is not held. Without this, changing
    # the pool would leave every already-tagged thread on the old naming scheme
    # for as long as it lives, and the two schemes would coexist indefinitely.
    existing = {tid: label for tid, label in existing.items() if label in _POOL}
    pins = {tid: word for tid, word in (pinned or {}).items() if tid in visible}
    kept = set(reserved) | set(pins.values()) | set(owned_labels().values())
    labels = {
        tid: label
        for tid, label in existing.items()
        if tid in visible and (label not in kept or pins.get(tid) == label)
    }
    taken = {tid: label for tid, label in existing.items() if tid not in released}
    labels.update(pins)
    taken.update(pins)
    previous_words, held_words = set(existing.values()), set(taken.values())
    free = [w for w in SPOKEN_LABELS if w not in previous_words and w not in kept]
    free += [w for w in SPOKEN_LABELS if w in previous_words - held_words and w not in kept]

    for thread_id in thread_ids:
        if thread_id in labels or thread_id in released:
            continue
        if not free:
            # All words are still promised, including off-page holders.
            break
        label = free.pop(0)
        labels[thread_id] = label
        taken[thread_id] = label
    new = {tid: label for tid, label in labels.items() if existing.get(tid) != label}
    return labels, new, released


#: Session modes shown in a thread title ("[plan] eBay bot"; ``thread_mode``).
#: They share the bracket look with spoken tags, so they are never read as one.
MODE_WORDS = ("plan", "build")

#: A tag shown at the front of a Discord thread title, e.g. "[bravo] 📂 repo".
#: Matched loosely on read so a hand-edited title still round-trips.
_TITLE_TAG_RE = re.compile(r"^\s*\[(?!(?:" + "|".join(MODE_WORDS) + r")\])([a-z]{3,10})\]\s*")

#: Discord's thread-name ceiling.
MAX_THREAD_NAME = 100


def strip_title_tag(title: str) -> str:
    """Return ``title`` without a leading ``[tag] `` prefix."""
    return _TITLE_TAG_RE.sub("", str(title or "")).strip()


def title_tag(title: str) -> str | None:
    """Return the tag already shown in ``title``, if any."""
    # Coerced rather than typed strictly: the argument is a Discord thread
    # name, and a title is never worth raising over.
    match = _TITLE_TAG_RE.match(str(title or ""))
    return match.group(1) if match else None


def tagged_title(title: str, label: str | None) -> str:
    """Put ``label`` at the front of ``title``, replacing any tag already there.

    The tag has to be readable straight off the Discord sidebar — a roster in
    another channel answers "which tag is that thread?" but not the question
    actually being asked, which is "what do I say to *this* one?". The prefix is
    idempotent so re-applying it never stacks, and the *name* is truncated
    rather than the tag, because a title missing its last word is still usable
    and a tag missing a letter is not.
    """
    base = strip_title_tag(title)
    if not label:
        return base[:MAX_THREAD_NAME]
    prefix = f"[{label}] "
    return (prefix + base[: MAX_THREAD_NAME - len(prefix)]).strip()


#: Settings key prefix a thread's tag is stored under.
#:
#: The tag outlives the thread that earned it — a continuation thread inherits
#: it (``cogs/context_nudge.py``) so the word the speaker learned still reaches
#: the live conversation. That means more than one module reads and writes this
#: key, so it is spelled once, here, next to the tags themselves.
VOICE_LABEL_PREFIX = "voice_label:"


def label_key(thread_id: int) -> str:
    """The settings key holding ``thread_id``'s tag."""
    return f"{VOICE_LABEL_PREFIX}{thread_id}"


def thread_id_from_key(key: str) -> int | None:
    """The thread a tag key belongs to, or None when ``key`` is not one.

    The settings table holds unrelated keys, and a hand-edited row is not worth
    raising over, so anything that is not ``voice_label:<digits>`` is simply not
    a tag.
    """
    text = str(key or "")
    if not text.startswith(VOICE_LABEL_PREFIX):
        return None
    try:
        return int(text[len(VOICE_LABEL_PREFIX) :])
    except ValueError:
        return None
