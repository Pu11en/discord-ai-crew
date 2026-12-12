"""The owner's classified decisions (q886 A): every yes tracked decided -> building -> built
-> checked.

Classification (build / preference / info / deferred) is always explicit input: the
reviewed seed manifest or a policy given by the caller. Nothing is guessed from card
text; answered cards without a classification are kept on a separate list for
reconciliation. Only ``build`` records form the build backlog. No build is started here.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .database.decision_repo import DecisionRepository

KINDS = ("build", "preference", "info", "deferred")
STATES = ("decided", "building", "built", "checked")
#: The one allowed forward step from each state.
NEXT_STATE = {"decided": "building", "building": "built", "built": "checked"}

_SHA_RE = re.compile(r"[0-9a-f]{7,64}")
_CARD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}")
_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEED = _PACKAGE_ROOT / "design" / "bot-review-20261207" / "decisions" / "seed.json"


class DecisionError(ValueError):
    """Bad input for the decision store (answered as HTTP 400)."""


def project_root() -> str:
    """The repo whose commits prove ``built``: ``CCDB_DECISIONS_REPO``, else this bot's repo."""
    return os.getenv("CCDB_DECISIONS_REPO", "").strip() or str(_PACKAGE_ROOT)


def seed_path() -> Path:
    """The frozen manifest loaded when the store opens (``CCDB_DECISIONS_SEED``)."""
    raw = os.getenv("CCDB_DECISIONS_SEED", "").strip()
    return Path(raw) if raw else DEFAULT_SEED


def check_card_id(card_id: object) -> str:
    if not isinstance(card_id, str) or not _CARD_RE.fullmatch(card_id):
        raise DecisionError("card_id must be a card id like q886")
    return card_id


def check_kind(kind: object) -> str:
    if kind not in KINDS:
        raise DecisionError(f"kind must be one of {', '.join(KINDS)}")
    return str(kind)


def check_state(state: object) -> str:
    if state not in STATES:
        raise DecisionError(f"state must be one of {', '.join(STATES)}")
    return str(state)


def check_title(title: object) -> str:
    if not isinstance(title, str) or not title.strip():
        raise DecisionError("title must be a nonempty string")
    return title.strip()


def resolve_commit(sha: object, root: str) -> str:
    """The full SHA of commit *sha* in the git repo at *root*, or :class:`DecisionError`.

    Only lowercase hex is accepted (no refs, no options); the named object itself must
    exist and be a commit (an annotated tag SHA is refused, not peeled).
    Runs ``git -C <root>`` so the bot's own working directory never matters.
    """
    if not isinstance(sha, str) or not _SHA_RE.fullmatch(sha):
        raise DecisionError("commit must be a hex commit SHA (7-64 lowercase hex characters)")
    full = _git(root, "rev-parse", "--verify", "--quiet", f"{sha}^{{object}}")
    if full is None or not _SHA_RE.fullmatch(full):
        raise DecisionError(f"commit {sha} is not an object in the project repo")
    # The supplied object itself must be a commit: an annotated tag is never peeled.
    if _git(root, "cat-file", "-t", full) != "commit":
        raise DecisionError(f"{sha} is not a commit in the project repo")
    return full


def _git(root: str, *args: str) -> str | None:
    """stdout of ``git -C <root> <args>`` (argv, no shell), or None when it fails."""
    try:
        done = subprocess.run(
            ["git", "-C", root, *args],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise DecisionError(f"could not check the commit: {exc}") from exc
    return done.stdout.strip() if done.returncode == 0 else None


def load_seed(path: Path) -> list[dict[str, Any]]:
    """The reviewed manifest's card rows (id, title, kind, state, evidence), validated.

    Non-card rows (no card id) are not decisions with an id and are left out.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    cards = data.get("cards") if isinstance(data, dict) else None
    if not isinstance(cards, list):
        raise DecisionError("seed has no cards list")
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for card in cards:
        if not isinstance(card, dict):
            raise DecisionError("seed card is not an object")
        cid = check_card_id(card.get("id"))
        if cid in seen:
            raise DecisionError(f"seed names {cid} twice")
        seen.add(cid)
        evidence = card.get("evidence") or card.get("reason")
        rows.append(
            {
                "card_id": cid,
                "title": check_title(card.get("title")),
                "kind": check_kind(card.get("kind")),
                "state": check_state(card.get("state")),
                "evidence": str(evidence) if evidence else None,
            }
        )
    return rows


async def ingest_answers(
    repo: DecisionRepository,
    cards: Iterable[Mapping[str, Any]],
    classification: Mapping[str, str],
) -> dict[str, list[str]]:
    """Store each answered card once with the kind *classification* gives it.

    *cards* are Deck card records (``DeckWriter.tab_cards`` shape: ``id``, ``title``,
    ``status``). A card already stored keeps its state (a replayed answer never resets
    built/checked). Answered cards missing from *classification* are reported and kept
    on the unclassified list until a later call classifies them.
    """
    for kind in classification.values():
        check_kind(kind)
    stored: list[str] = []
    unchanged: list[str] = []
    unclassified: list[str] = []
    for card in cards:
        if card.get("status") != "answered":
            continue
        cid = check_card_id(card.get("id"))
        title = str(card.get("title") or "").strip() or cid
        kind = classification.get(cid)
        if kind is None and await repo.get(cid) is not None:
            unchanged.append(cid)  # already classified: not for reconciliation
            continue
        if kind is None:
            await repo.note_unclassified(cid, title)
            unclassified.append(cid)
            continue
        if await repo.add_if_absent(cid, title, kind, "decided", None):
            stored.append(cid)
        else:
            unchanged.append(cid)
    return {"stored": stored, "unchanged": unchanged, "unclassified": unclassified}
