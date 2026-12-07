"""How a build is going, in plain words: the Deck's Builds note and ``GET /api/builds``.

:func:`progress_note` turns a build into a few short lines (each part, its state,
how many minutes it has run). :func:`write_builds_note` puts those lines at the
end of the project's Deck note, under :data:`BUILDS_HEADING`, replacing the last
such section and leaving everything else in the Deck state untouched.

The Deck files sessions per project root (see :mod:`claude_discord.deck_status`);
the note shown on a tab is its lead session's: the newest unfinished one, else the
newest. A project with no Deck session gets nothing (no tab is made up).
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .deck_status import MAX_STATE_BYTES, deck_key, project_root

if TYPE_CHECKING:
    from .ultrabuild import Build, Part

logger = logging.getLogger(__name__)

BUILDS_HEADING = "**🏗️ Builds**"

#: A part's state as the owner would say it.
STATE_WORDS = {
    "waiting": "waiting to start",
    "building": "building",
    "built": "being checked",
    "checking": "being checked",
    "check_failed": "fixing what the check found",
    "passed": "being joined in",
    "merging": "being joined in",
    "merged": "done",
    "stopped": "stopped, needs your answer",
}

_BUILD_WORDS = {
    "running": "building now",
    "paused": "paused at its usage limit",
    "finished": "finished",
    "stuck": "stuck, waiting on your answers",
}


#: How a build's ``final_note`` starts when it was closed before it was done.
CLOSED_UNFINISHED = "closed unfinished"


def closed_unfinished(final_note: object) -> bool:
    """The build was closed before it was done (its note says so): never "done"."""
    return isinstance(final_note, str) and CLOSED_UNFINISHED in final_note.strip().lower()


def build_words(build: Build) -> str:
    """The whole build's state as the owner would say it."""
    if build.state == "finished" and closed_unfinished(getattr(build, "final_note", "")):
        return CLOSED_UNFINISHED
    return _BUILD_WORDS.get(build.state, build.state)


def part_minutes(part: Part, now: dt.datetime) -> int | None:
    """Minutes the part has run (until it was done or stopped); None before it starts."""
    if not part.started_at:
        return None
    try:
        start = dt.datetime.fromisoformat(part.started_at)
        end = dt.datetime.fromisoformat(part.ended_at) if part.ended_at else now
    except ValueError:
        return None
    return max(0, int((end - start).total_seconds() // 60))


def part_rows(build: Build, now: dt.datetime) -> list[dict[str, Any]]:
    return [
        {
            "name": p.name,
            "state": p.state,
            "words": STATE_WORDS.get(p.state, p.state),
            "minutes": part_minutes(p, now),
        }
        for p in build.parts
    ]


def progress_note(build: Build, now: dt.datetime) -> str:
    """The Builds section: bold heading, the build, one short line per part."""
    done = sum(1 for p in build.parts if p.state == "merged")
    lines = [
        BUILDS_HEADING,
        f"**{build.title}**: {build_words(build)}, {done} of {len(build.parts)} parts done.",
    ]
    for row in part_rows(build, now):
        minutes = row["minutes"]
        tail = f", {minutes} min" if minutes is not None else ""
        lines.append(f"• {row['name']}: {row['words']}{tail}")
    lines.append(f"Updated {now:%H:%M}.")
    return "\n".join(lines)


def _sessions(folder: Path) -> list[tuple[Path, dict[str, Any]]]:
    out: list[tuple[Path, dict[str, Any]]] = []
    for session in folder.iterdir():
        state = session / "state.json"
        try:
            if not state.is_file() or state.stat().st_size > MAX_STATE_BYTES:
                continue
            data = json.loads(state.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict):
            out.append((state, data))
    created = lambda item: str(item[1].get("created") or "")  # noqa: E731
    out.sort(key=lambda item: (created(item), item[0].parent.name))
    return out


def write_builds_note(deck_home: str, project_dir: str, block: str) -> bool:
    """Put *block* as the Builds section of the project's Deck note; False if no tab."""
    folder = Path(deck_home) / "sessions" / deck_key(project_root(project_dir))
    if not folder.is_dir():
        return False
    try:
        sessions = _sessions(folder)
    except OSError:
        logger.warning("ultrabuild: Deck folder unreadable: %s", folder, exc_info=True)
        return False
    if not sessions:
        return False
    newest_first = list(reversed(sessions))
    path, data = next(((p, d) for p, d in newest_first if not d.get("finished")), newest_first[0])
    raw = data.get("note")
    note = raw if isinstance(raw, str) else ""
    cut = note.rfind(BUILDS_HEADING)
    keep = (note[:cut] if cut >= 0 else note).rstrip()
    new = f"{keep}\n\n{block}" if keep else block
    if new == note:
        return True
    data["note"] = new
    tmp = path.with_name(f"state.json.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        tmp.unlink(missing_ok=True)
        logger.warning("ultrabuild: could not write the Deck note %s", path, exc_info=True)
        return False
    return True
