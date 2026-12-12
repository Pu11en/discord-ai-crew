"""Ultrabuild lessons: short lessons the builder learns from its own builds.

After a build finishes, the planning session writes 1-3 short lessons with
``add``. Builders read the active (and kept) lessons in their briefs. Every few
days ``score`` compares the builds before a lesson with the builds after it
(finished without the owner's help, fix rounds, minutes) and keeps the lesson or
moves it to "Removed". Everything stays in one Markdown file, dated, and every
change is undoable (``remove`` / ``restore`` or by moving a line by hand).

Standard library only, so the scheduled run can use plain ``python3``:
``python3 scripts/ultrabuild_lessons.py score``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_FILE = Path.home() / ".agents" / "skills" / "ultrabuild" / "LESSONS.md"
MAX_LESSON_CHARS = 160
MAX_PER_BUILD = 3
#: Builds after a lesson needed before it is judged (two practice builds).
MIN_AFTER = 2
#: Builds before a lesson it is compared with (the most recent ones).
MAX_BEFORE = 5
#: Minutes count as better or worse only past this share.
MINUTES_TOLERANCE = 0.10
PREFIX = "**Builder lessons:**"

_BUILD_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_LINE_RE = re.compile(
    r"^- (?P<added>\d{4}-\d{2}-\d{2} \d{2}:\d{2}) \[(?P<id>L[0-9a-f]{6}), build "
    r"(?P<build>[A-Za-z0-9_-]+)(?:, (?P<verdict>kept|removed) (?P<day>\d{4}-\d{2}-\d{2}): "
    r"(?P<reason>[^\]]*))?\] (?P<text>.+)$"
)
_SECTIONS = ("Active", "Kept", "Removed")
_HEADER = """# Ultrabuild lessons

Short lessons the builder learned from its own builds. Builders read Active and Kept.
Every 3 days a check compares builds before and after each Active lesson
(finished without help, fix rounds, minutes) and keeps it or moves it to Removed.
Undo: move a line between sections, or `scripts/ultrabuild_lessons.py restore <id>`.
"""
_DONE_STATES = frozenset({"finished", "stuck", "paused"})


@dataclass
class Lesson:
    id: str
    added: str
    build: str
    text: str
    verdict: str = ""
    day: str = ""
    reason: str = ""

    def line(self) -> str:
        judged = f", {self.verdict} {self.day}: {self.reason}" if self.verdict else ""
        return f"- {self.added} [{self.id}, build {self.build}{judged}] {self.text}"


@dataclass
class LessonFile:
    header: str = _HEADER
    #: Each section keeps lessons and any other (hand-written) lines in order.
    sections: dict[str, list[Lesson | str]] = field(
        default_factory=lambda: {name: [] for name in _SECTIONS}
    )

    def lessons(self, section: str) -> list[Lesson]:
        return [x for x in self.sections[section] if isinstance(x, Lesson)]

    @property
    def active(self) -> list[Lesson]:
        return self.lessons("Active")

    @property
    def kept(self) -> list[Lesson]:
        return self.lessons("Kept")

    @property
    def removed(self) -> list[Lesson]:
        return self.lessons("Removed")

    def all(self) -> list[Lesson]:
        return [x for name in _SECTIONS for x in self.lessons(name)]

    def find(self, lesson_id: str) -> tuple[str, Lesson] | None:
        for name in _SECTIONS:
            for lesson in self.lessons(name):
                if lesson.id == lesson_id:
                    return name, lesson
        return None

    def move(self, lesson: Lesson, src: str, dst: str) -> None:
        self.sections[src].remove(lesson)
        self.sections[dst].append(lesson)

    def render(self) -> str:
        out = [self.header.rstrip("\n"), ""]
        for name in _SECTIONS:
            out.append(f"## {name}")
            out.extend(x.line() if isinstance(x, Lesson) else x for x in self.sections[name])
            out.append("")
        return "\n".join(out)


# -- the file -----------------------------------------------------------------------


def read_lessons(path: Path) -> LessonFile:
    if not path.exists():
        return LessonFile()
    doc = LessonFile(header="")
    header: list[str] = []
    current: str | None = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        heading = raw.strip()[3:].strip() if raw.startswith("## ") else None
        if heading in _SECTIONS:
            current = heading
            continue
        if current is None:
            header.append(raw)
            continue
        match = _LINE_RE.match(raw.strip())
        if match:
            doc.sections[current].append(
                Lesson(
                    id=match["id"],
                    added=match["added"],
                    build=match["build"],
                    text=match["text"],
                    verdict=match["verdict"] or "",
                    day=match["day"] or "",
                    reason=match["reason"] or "",
                )
            )
        elif raw.strip():
            doc.sections[current].append(raw)
    doc.header = "\n".join(header).strip("\n") + "\n" if any(header) else _HEADER
    return doc


def write_lessons(path: Path, doc: LessonFile) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(doc.render(), encoding="utf-8")
    tmp.replace(path)


def active_lessons(path: Path) -> list[str]:
    """The lessons builders should read: Active and Kept, oldest first."""
    doc = read_lessons(path)
    return [x.text for x in doc.active + doc.kept]


def _now() -> str:
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M")


def _today() -> str:
    return dt.date.today().isoformat()


def _clean(text: str) -> str:
    text = " ".join(text.split()).replace("[", "(").replace("]", ")")
    if len(text) > MAX_LESSON_CHARS:
        text = text[: MAX_LESSON_CHARS - 1].rstrip() + "…"
    return text


def add_lesson(path: Path, build_id: str, text: str, *, now: str | None = None) -> str | None:
    """Add one lesson; returns a plain error, or None when it was written."""
    if not _BUILD_ID_RE.match(build_id):
        return "That build id doesn't look right."
    text = _clean(text)
    if not text:
        return "A lesson needs some words."
    doc = read_lessons(path)
    checklist = text.casefold().startswith("checklist:")  # one per checker miss, no cap
    mine = [
        x
        for x in doc.all()
        if x.build == build_id and not x.text.casefold().startswith("checklist:")
    ]
    if not checklist and len(mine) >= MAX_PER_BUILD:
        return f"Build {build_id} already has {MAX_PER_BUILD} lessons."
    if any(x.text.casefold() == text.casefold() for x in doc.active + doc.kept):
        return "That lesson is already there."
    added = now or _now()
    digest = hashlib.sha1(f"{added}|{build_id}|{text}".encode()).hexdigest()[:6]  # noqa: S324
    doc.sections["Active"].append(Lesson(id=f"L{digest}", added=added, build=build_id, text=text))
    write_lessons(path, doc)
    return None


def remove_lesson(path: Path, lesson_id: str, *, today: str | None = None) -> str | None:
    doc = read_lessons(path)
    found = doc.find(lesson_id)
    if found is None:
        return f"No lesson {lesson_id}."
    section, lesson = found
    if section != "Removed":
        lesson.verdict, lesson.day, lesson.reason = "removed", today or _today(), "undone by hand"
        doc.move(lesson, section, "Removed")
        write_lessons(path, doc)
    return None


def restore_lesson(path: Path, lesson_id: str) -> str | None:
    doc = read_lessons(path)
    found = doc.find(lesson_id)
    if found is None:
        return f"No lesson {lesson_id}."
    section, lesson = found
    if section != "Active":
        lesson.verdict = lesson.day = lesson.reason = ""
        doc.move(lesson, section, "Active")
        write_lessons(path, doc)
    return None


# -- scoring --------------------------------------------------------------------------


@dataclass(frozen=True)
class Metrics:
    helped: bool
    fix_rounds: int
    minutes: float | None


def _parse_time(raw: object) -> dt.datetime | None:
    if not isinstance(raw, str) or not raw:
        return None
    try:
        return dt.datetime.fromisoformat(raw.replace("T", " ")[:19])
    except ValueError:
        return None


def _events(build: dict[str, Any]) -> list[str]:
    return [e for e in build.get("events") or [] if isinstance(e, str)]


def _minutes(build: dict[str, Any], created: dt.datetime | None) -> float | None:
    if build.get("state") != "finished" or created is None:
        return None
    finished = _parse_time(build.get("finished_at"))
    if finished is None:  # older record: the "HH:MM finished" event, same or next day
        stamp = next((e[:5] for e in reversed(_events(build)) if e.endswith(" finished")), "")
        try:
            clock = dt.time.fromisoformat(stamp)
        except ValueError:
            return None
        finished = dt.datetime.combine(created.date(), clock)
        if finished < created:
            finished += dt.timedelta(days=1)
    return max(0.0, (finished - created).total_seconds() / 60)


def metrics(build: dict[str, Any]) -> Metrics:
    """How a build went: needed the owner's help, fix rounds, minutes (finished only)."""
    events = _events(build)
    helped = (
        build.get("state") != "finished"
        or bool(set(build.get("alerted") or []) & {"stuck", "paused"})
        or any(" stopped: " in e or e[6:].startswith(("resumed", "paused")) for e in events)
        or any(p.get("answer") for p in build.get("parts") or [] if isinstance(p, dict))
    )
    rounds = build.get("fix_rounds")
    if not isinstance(rounds, int):
        rounds = sum(1 for e in events if " failed check " in e)
    created = _parse_time(build.get("created_at"))
    return Metrics(helped=helped, fix_rounds=rounds, minutes=_minutes(build, created))


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def compare(before: list[Metrics], after: list[Metrics]) -> tuple[str, str]:
    """("kept" | "removed", plain reason) from the three measures."""
    wins: list[str] = []
    losses: list[str] = []

    def side(b: float | None, a: float | None, better: str, worse: str, tol: float = 0) -> None:
        if a is None or b is None:
            return
        if a < b - tol:
            wins.append(better)
        elif a > b + tol:
            losses.append(worse)

    side(
        _mean([float(m.helped) for m in before]),
        _mean([float(m.helped) for m in after]),
        "needed the owner less",
        "builds needed the owner more",
    )
    side(
        _mean([float(m.fix_rounds) for m in before]),
        _mean([float(m.fix_rounds) for m in after]),
        "fewer fix rounds",
        "more fix rounds",
    )
    mb = _mean([m.minutes for m in before if m.minutes is not None])
    ma = _mean([m.minutes for m in after if m.minutes is not None])
    side(mb, ma, "faster builds", "builds took longer", (mb or 0) * MINUTES_TOLERANCE)
    if len(losses) > len(wins):
        return "removed", losses[0]
    return "kept", wins[0] if wins else "no worse"


def score(
    path: Path,
    builds: list[dict[str, Any]],
    *,
    today: str | None = None,
    dry_run: bool = False,
    min_after: int = MIN_AFTER,
) -> str:
    """Judge every Active lesson with enough builds after it; return one plain line."""
    doc = read_lessons(path)
    if not doc.active:
        return f"{PREFIX} none yet." if not doc.all() else f"{PREFIX} nothing new to judge."
    done = []
    for b in builds:
        created = _parse_time(b.get("created_at"))
        if created is not None and b.get("state") in _DONE_STATES:
            done.append((created, b))
    done.sort(key=lambda x: x[0])
    kept = removed = waiting = 0
    for lesson in doc.active:
        added = dt.datetime.fromisoformat(lesson.added)
        before = [metrics(b) for c, b in done if c < added][-MAX_BEFORE:]
        after = [metrics(b) for c, b in done if c >= added]
        if not before or len(after) < min_after:
            waiting += 1
            continue
        verdict, reason = compare(before, after)
        lesson.verdict, lesson.day, lesson.reason = verdict, today or _today(), reason
        doc.move(lesson, "Active", "Kept" if verdict == "kept" else "Removed")
        if verdict == "kept":
            kept += 1
        else:
            removed += 1
    if kept or removed:
        if not dry_run:
            write_lessons(path, doc)
        line = f"{PREFIX} kept {kept}, removed {removed}."
        return line[:-1] + f", {waiting} waiting for more builds." if waiting else line
    return f"{PREFIX} nothing to judge yet, {waiting} waiting for more builds."


# -- reading builds --------------------------------------------------------------------


def _get(url: str, secret: str) -> Any:
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {secret}"})  # noqa: S310
    with urllib.request.urlopen(req, timeout=20) as resp:  # noqa: S310
        return json.loads(resp.read().decode())


def fetch_builds(api_url: str, secret: str) -> list[dict[str, Any]]:
    """Every recent build in full, from the bot's REST API."""
    if not api_url.startswith(("http://", "https://")):
        raise ValueError("CCDB_API_URL is not set")
    base = api_url.rstrip("/")
    listing = _get(f"{base}/api/builds", secret).get("builds") or []
    out = []
    for item in listing:
        bid = str(item.get("id", ""))
        if _BUILD_ID_RE.match(bid):
            out.append(_get(f"{base}/api/builds/{bid}", secret)["build"])
    return out


def load_builds_file(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("builds", []) if isinstance(data, dict) else data
    return [r.get("build", r) for r in rows if isinstance(r, dict)]


# -- command line ----------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ultrabuild_lessons", description=__doc__)
    parser.add_argument(
        "--lessons",
        type=Path,
        default=Path(os.getenv("CCDB_ULTRABUILD_LESSONS_FILE", "") or DEFAULT_FILE).expanduser(),
        help="the lessons file (default ~/.agents/skills/ultrabuild/LESSONS.md)",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    add = sub.add_parser("add", help="write one lesson from a finished build")
    add.add_argument("--build", required=True)
    add.add_argument("text", nargs="+")
    sub.add_parser("list", help="show the lessons builders read")
    rm = sub.add_parser("remove", help="undo a lesson (moves it to Removed)")
    rm.add_argument("id")
    back = sub.add_parser("restore", help="bring a removed or kept lesson back to Active")
    back.add_argument("id")
    sc = sub.add_parser("score", help="keep or remove lessons; prints one line")
    sc.add_argument("--builds", type=Path, help="a JSON file of builds instead of the bot API")
    sc.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if args.cmd == "add":
        err = add_lesson(args.lessons, args.build, " ".join(args.text))
        print(err or "Lesson saved.")
        return 1 if err else 0
    if args.cmd == "list":
        for text in active_lessons(args.lessons):
            print(f"- {text}")
        return 0
    if args.cmd in ("remove", "restore"):
        fn = remove_lesson if args.cmd == "remove" else restore_lesson
        err = fn(args.lessons, args.id)
        print(err or ("Lesson removed." if args.cmd == "remove" else "Lesson back."))
        return 1 if err else 0
    try:
        if args.builds:
            builds = load_builds_file(args.builds)
        else:
            builds = fetch_builds(os.getenv("CCDB_API_URL", ""), os.getenv("CCDB_API_SECRET", ""))
    except (OSError, ValueError, KeyError, urllib.error.URLError):
        print(f"{PREFIX} couldn't read the builds, nothing changed.")
        return 1
    print(score(args.lessons, builds, dry_run=args.dry_run))
    return 0


if __name__ == "__main__":
    sys.exit(main())
