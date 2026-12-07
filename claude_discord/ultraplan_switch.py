"""Ultraplan switch-over: which projects go through one chat, and how to go back.

The owner (4-5 Dec 2026, Ultraplan cards q315, q316, q327, q335 and the undo card):

- **Trial first.** ``CCDB_ULTRAPLAN_SWITCHED`` lists the project folders whose work
  goes to Ultraplan's hidden workers (``acme-email-system,Acme-gaming``); the
  others keep their own project chats. Unset or ``all`` = every project (the
  workers' old behaviour). Names match the folder name the way project channels
  do (``Acme-gaming`` = ``acme-gaming``); a full path works too.
- **Go back.** ``CCDB_ULTRAPLAN_GO_BACK=on``: no project uses a hidden worker any
  more; pieces reach each project's own chat again (a closed one is opened anew in
  its project channel). The worker's notes stay where they are
  (``<project>/.planning/ultraplan/``) and every chat in that folder is told to
  read them (:func:`notes_hint`), so nothing it learned is lost.
- **Quiet record.** ``CCDB_ULTRAPLAN_CHANNEL_RECORD=on``: a worker's finished
  result (short version and picture) is also posted silently in the project's
  own channel (:func:`record_text`).
- **Fallback.** A message typed in a project's channel always reaches that
  project, also with Ultraplan off: a chat starts there in the project's folder
  (:func:`channel_project`).

``CCDB_ULTRAPLAN_KEEP_CHANNELS`` names the project channels the switch-over keeps
(used by ``scripts/switch_over.py``, which only lists unless ``--apply``).
Everything here is off by default and makes no model call.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from .project_channels import _bare, folder_slug, match_folders

__all__ = [
    "channel_project",
    "go_back",
    "keep_channels",
    "notes_hint",
    "project_folders",
    "record_enabled",
    "record_text",
    "switched",
    "uses_worker",
]

SWITCHED_ENV = "CCDB_ULTRAPLAN_SWITCHED"
GO_BACK_ENV = "CCDB_ULTRAPLAN_GO_BACK"
RECORD_ENV = "CCDB_ULTRAPLAN_CHANNEL_RECORD"
KEEP_ENV = "CCDB_ULTRAPLAN_KEEP_CHANNELS"
ROOTS_ENV = "CCDB_PROJECT_ROOTS"
WORKERS_ENV = "CCDB_ULTRAPLAN_WORKERS"
#: Where a hidden worker keeps a project's notes (same as ultraplan_workers.NOTES_DIR).
NOTES_DIR = ".planning/ultraplan"
REPORTS_DIR = f"{NOTES_DIR}/reports"

_ON = frozenset({"1", "on", "true", "yes"})
_ALL = frozenset({"", "all", "*", "everything"})


def _env(env: Mapping[str, str] | None) -> Mapping[str, str]:
    return os.environ if env is None else env


def _names(raw: str) -> list[str]:
    return [p.strip() for p in raw.replace("\n", ",").split(",") if p.strip()]


def go_back(env: Mapping[str, str] | None = None) -> bool:
    """The owner said 'go back': every project uses its own chat again."""
    return _env(env).get(GO_BACK_ENV, "").strip().lower() in _ON


def record_enabled(env: Mapping[str, str] | None = None) -> bool:
    return _env(env).get(RECORD_ENV, "").strip().lower() in _ON


def switched(env: Mapping[str, str] | None = None) -> list[str] | None:
    """The switched project names, or ``None`` for every project."""
    raw = _env(env).get(SWITCHED_ENV, "").strip()
    if raw.lower() in _ALL:
        return None
    return _names(raw)


def keep_channels(env: Mapping[str, str] | None = None) -> list[str]:
    return _names(_env(env).get(KEEP_ENV, ""))


def _matches(folder: str, name: str) -> bool:
    if "/" in name:
        return os.path.normpath(os.path.expanduser(name)) == os.path.normpath(folder)
    return folder_slug(folder) == folder_slug(name)


def uses_worker(folder: str, env: Mapping[str, str] | None = None) -> bool:
    """Whether *folder*'s work goes to a hidden worker (workers being on is the caller's)."""
    if go_back(env):
        return False
    names = switched(env)
    return names is None or any(_matches(folder, n) for n in names)


def notes_hint(working_dir: str | None, env: Mapping[str, str] | None = None) -> str | None:
    """Tell a project chat about the hidden worker's notes, once it is back in charge.

    Only for a folder that has worker notes and no longer uses a worker (go back,
    not in the trial, or workers off); the notes themselves are never moved or changed.
    """
    if not working_dir:
        return None
    folder = Path(working_dir)
    notes = folder / NOTES_DIR
    if not notes.is_dir() or not any(p.is_file() for p in notes.rglob("*")):
        return None
    workers_on = _env(env).get(WORKERS_ENV, "").strip().lower() in _ON
    if workers_on and uses_worker(str(folder), env):
        return None
    reports = sorted((folder / REPORTS_DIR).glob("*.md")) if (folder / REPORTS_DIR).is_dir() else []
    newest = f" Newest full report: {reports[-1]}." if reports else ""
    return (
        "## Notes from Ultraplan's worker\n"
        "For a while this project's work was done by Ultraplan's hidden worker. Its notes "
        f"and full reports are in {notes}.{newest} Read them before you carry on, and keep "
        "them as they are; this chat is the project's own chat again."
    )


def record_text(project: str, short: str) -> str:
    """The quiet record a project channel gets for one finished result (no pings)."""
    return f"✅ **{project}** finished:\n{short.strip()}"


def _roots(env: Mapping[str, str] | None) -> list[Path]:
    raw = _env(env).get(ROOTS_ENV, "")
    return [Path(p).expanduser() for p in _names(raw)]


def channel_project(
    channel_name: str,
    *,
    env: Mapping[str, str] | None = None,
    extra: Iterable[str] = (),
) -> str | None:
    """The project folder a project channel belongs to (``🎬-blue-harbor`` → ``.../blue-harbor``).

    Looked up in the project roots (``CCDB_PROJECT_ROOTS``) and *extra* folders;
    ``None`` when no folder, or more than one, has that name.
    """
    bare = _bare(channel_name)
    if not bare:
        return None
    candidates: list[str] = list(extra)
    for root in _roots(env):
        try:
            candidates += [str(p) for p in root.iterdir() if p.is_dir()]
        except OSError:
            continue
    folders = [
        f
        for f in dict.fromkeys(os.path.normpath(c) for c in candidates)
        if not Path(f).name.startswith(".")
    ]
    found = match_folders(channel_name, folders)
    return found[0] if len(found) == 1 else None


def project_folders(names: Sequence[str], env: Mapping[str, str] | None = None) -> list[str]:
    """Each name as a folder under the project roots, when exactly one fits."""
    out = []
    for name in names:
        if "/" in name:
            out.append(os.path.normpath(os.path.expanduser(name)))
            continue
        hit = channel_project(folder_slug(name), env=env)
        if hit is not None:
            out.append(hit)
    return out
