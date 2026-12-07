"""How many Deck cards are waiting on the person for one project folder.

The Deck is an optional, separate question page. It keeps each project's
sessions under ``<home>/sessions/<key>/<session id>/state.json``; a card is
waiting while its status is ``open`` or ``reopened``, and a session marked
``finished`` no longer counts. The key is the project's git common root (every
worktree shares it), or the folder itself outside git, with slashes and colons
turned into dashes.

Everything here is read-only and never runs git: the root is found from the
``.git`` entries on disk, the same answer ``git rev-parse --git-common-dir``
gives. Any doubt (missing home, unreadable or oversized state) returns ``None``
so the caller hides the number rather than showing a wrong one.
"""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path

logger = logging.getLogger(__name__)

#: A Deck state file holds a few hundred cards at most; anything far larger is
#: not one, and reading it after every reply would be wasteful.
MAX_STATE_BYTES = 5 * 1024 * 1024

_OPEN = frozenset({"open", "reopened"})
_SEPARATORS = re.compile(r"[\\/:]+")
#: The one choice an info card offers: it tells them something, it asks nothing.
_INFO_CHOICE = "got it"


def is_info_card(card: dict[str, object]) -> bool:
    """A card whose only choice is "Got it": a note to read, not a question."""
    options = card.get("options")
    if not isinstance(options, list) or len(options) != 1 or not isinstance(options[0], dict):
        return False
    text = options[0].get("text")
    return isinstance(text, str) and text.strip().strip(".!").strip().lower() == _INFO_CHOICE


def waits_on_answer(card: object) -> bool:
    """An open card that asks them something; "Got it" info cards never count (7 Dec)."""
    return isinstance(card, dict) and card.get("status") in _OPEN and not is_info_card(card)


def _is_git_dir(path: Path, common: Path) -> bool:
    """Git's own test: a HEAD here, and objects/ and refs/ in the common directory."""
    return (
        (path / "HEAD").is_file() and (common / "objects").is_dir() and (common / "refs").is_dir()
    )


def _common_dir(dot_git: Path) -> Path | None:
    """The git common directory behind one ``.git`` entry, or None if git wouldn't use it.

    None for a ``.git`` folder that isn't a repository (git keeps looking upward);
    a broken ``.git`` file or ``commondir`` is reported by :func:`project_root`.
    """
    if dot_git.is_dir():
        gitdir = dot_git
    elif dot_git.is_file():
        try:
            first = dot_git.read_text(encoding="utf-8", errors="replace").splitlines()[:1]
        except OSError:
            raise _NotARepoError from None
        if not first or not first[0].startswith("gitdir: "):
            raise _NotARepoError
        gitdir = Path(first[0][len("gitdir: ") :].strip())
        if not gitdir.is_absolute():
            gitdir = dot_git.parent / gitdir
        if not gitdir.is_dir():
            raise _NotARepoError
    else:
        return None
    common = gitdir
    commondir = gitdir / "commondir"
    if commondir.is_file():
        try:
            rel = commondir.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            raise _NotARepoError from None
        if rel:
            common = Path(rel) if Path(rel).is_absolute() else gitdir / rel
    if not _is_git_dir(gitdir, common):
        if dot_git.is_dir():
            return None
        raise _NotARepoError
    return common


class _NotARepoError(Exception):
    """A ``.git`` file git refuses: the Deck then files the session under the folder."""


def project_root(folder: str | os.PathLike[str]) -> Path:
    """The folder the Deck files a session under: git common root, else the folder."""
    start = Path(os.path.realpath(folder))
    for candidate in (start, *start.parents):
        dot_git = candidate / ".git"
        if not os.path.lexists(dot_git):
            continue
        try:
            common = _common_dir(dot_git)
        except _NotARepoError:
            break
        if common is None:
            continue
        return Path(os.path.realpath(common)).parent
    return start


#: The older session-worktree layout: ``<base>/wt-<Discord thread id>``.
_SESSION_COPY = re.compile(r"wt-\d{6,}")


def _checkout_tops(start: Path) -> list[Path]:
    """Every folder at or above *start* holding a ``.git`` git would use, nearest first."""
    tops: list[Path] = []
    for candidate in (start, *start.parents):
        dot_git = candidate / ".git"
        if not os.path.lexists(dot_git):
            continue
        try:
            if _common_dir(dot_git) is not None:
                tops.append(candidate)
        except _NotARepoError:
            continue
    return tops


def _is_throwaway(top: Path, enclosing: Path | None) -> bool:
    """A session copy: ``wt-<id>``, or kept in a hidden folder (``.worktrees``, ``~/.local``)."""
    if _SESSION_COPY.fullmatch(top.name):
        return True
    if enclosing is not None:
        return any(part.startswith(".") for part in top.relative_to(enclosing).parts)
    # Not inside another checkout: a main checkout is never a copy, even in a hidden folder.
    return any(part.startswith(".") for part in top.parts) and project_root(top) != top


def project_name(folder: str | os.PathLike[str]) -> str:
    """The folder name to show for *folder*: the checkout the person is working in.

    That is the top of *folder*'s own checkout, so a worktree used as a project of
    its own (or a submodule, or a repo with its git data elsewhere) shows its own
    name. A throwaway session copy (see :func:`_is_throwaway`) shows the checkout it
    was made in, or else its main checkout, never a name full of ids.
    """
    start = Path(os.path.realpath(folder))
    tops = _checkout_tops(start)
    for index, top in enumerate(tops):
        enclosing = tops[index + 1] if index + 1 < len(tops) else None
        if not _is_throwaway(top, enclosing):
            return top.name or str(top)
    root = project_root(start)
    if tops and ".git" in root.parts:  # a copy of a submodule outside any checkout
        return tops[0].name or str(tops[0])
    return root.name or str(root)


def deck_key(root: Path) -> str:
    """The Deck's folder name for a project root (``/a/b`` → ``a-b``)."""
    return _SEPARATORS.sub("-", str(root).lstrip("\\/"))


def _js_truthy(value: object) -> bool:
    """The Deck is JavaScript: ``{}`` and ``[]`` are true there, unlike in Python."""
    if isinstance(value, dict | list):
        return True
    if isinstance(value, float) and value != value:  # NaN
        return False
    return bool(value)


def _open_in(state_file: Path) -> int:
    """Open cards in one session; raises ValueError/OSError when it can't be trusted."""
    if state_file.stat().st_size > MAX_STATE_BYTES:
        raise ValueError(f"{state_file} is too large to be a Deck state file")
    data = json.loads(state_file.read_text(encoding="utf-8"))
    if not isinstance(data, dict):  # the Deck finds no questions in it either
        return 0
    if _js_truthy(data.get("finished")):
        return 0
    questions = data.get("questions")
    if not isinstance(questions, list):
        return 0
    return sum(1 for q in questions if waits_on_answer(q))


def count_open_cards(home: str | os.PathLike[str], folder: str | os.PathLike[str]) -> int | None:
    """Cards waiting on the person for *folder*'s project, or None when unknown."""
    home_path = Path(home)
    if not (home_path / "sessions").is_dir():
        return None
    project_dir = home_path / "sessions" / deck_key(project_root(folder))
    if not project_dir.is_dir():
        return 0
    total = 0
    try:
        for session in sorted(project_dir.iterdir()):
            state_file = session / "state.json"
            if not state_file.is_file():
                continue
            try:
                total += _open_in(state_file)
            except (json.JSONDecodeError, UnicodeDecodeError):
                # The Deck itself skips a session it can't parse; so do we.
                logger.warning("Deck state %s is not valid JSON; skipped", state_file)
    except (OSError, ValueError, UnicodeDecodeError):
        logger.warning("Deck state unreadable under %s", project_dir, exc_info=True)
        return None
    return total
