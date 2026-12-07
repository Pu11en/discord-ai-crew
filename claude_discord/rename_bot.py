"""Move the bot to its new folder and fix every place on this machine that names it.

Standard library only, so ``scripts/rename_bot.py`` runs with plain python3.

    python3 scripts/rename_bot.py --dry-run     # list every change, touch nothing
    python3 scripts/rename_bot.py               # do it; old path stays as a symlink
    python3 scripts/rename_bot.py --undo <backup folder>

A real run backs up every file and database it changes first. The old folder
name is left as a symlink to the new one, so a running bot, open sessions and
anything not listed keep working until the next restart.

``--home`` pointing anywhere other than your real home is a scratch copy: no
systemd, no system crontab and no Discord calls (``--real-home`` overrides that,
for tests with fakes).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sqlite3
import subprocess
import time
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

OLD_NAME = "ebi-agent-chat-relay"
NEW_NAME = "discord-ai-crew"
DISPLAY_NAME = "My Discord Bot"
DISCORD_API = "https://discord.com/api/v10"
MAX_TEXT_BYTES = 2_000_000
_PATH_CHAR = r"A-Za-z0-9_.\-"
# The name must end here: "relay-old" or "relay.service" are other names, but a
# sentence-ending "relay." is still the folder.
_END = r"(?![A-Za-z0-9_\-]|\.[A-Za-z0-9_\-])"

# Live rows that point at the folder. History (summaries, lounge, logs) is left
# as it was; the symlink keeps those old paths readable.
DB_TARGETS: tuple[tuple[str, str, str], ...] = (
    ("sessions.db", "sessions", "working_dir"),
    ("sessions.db", "settings", "value"),
    ("sessions.db", "project_catalog_metadata", "project_key"),
    ("tasks.db", "scheduled_tasks", "working_dir"),
    ("tasks.db", "scheduled_tasks", "prompt"),
)

Runner = Callable[..., "subprocess.CompletedProcess[str]"]
Opener = Callable[..., Any]


@dataclass
class Layout:
    home: Path
    old: Path
    new: Path
    real: bool
    crontab_file: Path | None
    display_name: str = DISPLAY_NAME
    skip_discord: bool = False

    @property
    def deck_sessions(self) -> Path:
        return self.home / ".local" / "state" / "ccdb" / "deck-home" / "sessions"

    @property
    def units(self) -> Path:
        return self.home / ".config" / "systemd" / "user"

    def show(self, path: Path | str) -> str:
        text = str(path)
        home = str(self.home)
        return "~" + text[len(home) :] if text == home or text.startswith(home + "/") else text


def slug(path: Path) -> str:
    return str(path).strip("/").replace("/", "-")


@dataclass
class Change:
    kind: str  # move, symlink, file, link, db, deck, worktree, crontab, systemd, discord
    path: Path  # where it is before the move
    note: str
    extra: dict[str, Any] = field(default_factory=dict)


class Rewriter:
    """Replace the old folder path (and its ~ form) only where it is the whole name."""

    def __init__(self, layout: Layout, *, with_slug: bool = False) -> None:
        pairs = [(str(layout.old), str(layout.new))]
        try:
            rel_old = layout.old.relative_to(layout.home)
            rel_new = layout.new.relative_to(layout.home)
            pairs.append((f"~/{rel_old}", f"~/{rel_new}"))
        except ValueError:
            pass
        if with_slug:
            pairs.append((slug(layout.old), slug(layout.new)))
        self.pairs = pairs
        self.patterns = [
            (re.compile(rf"(?<![{_PATH_CHAR}/~]){re.escape(a)}{_END}"), b) for a, b in pairs
        ]

    def sub(self, text: str) -> str:
        for pattern, repl in self.patterns:
            text = pattern.sub(lambda _m, r=repl: r, text)
        return text

    def hits(self, text: str) -> bool:
        return self.sub(text) != text


# ---------- scanning ----------


def _read_text(path: Path) -> str | None:
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_TEXT_BYTES:
            return None
        raw = path.read_bytes()
    except OSError:
        return None
    if b"\0" in raw:
        return None
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _files_under(
    root: Path, *, skip_dot_dirs: bool = False, follow_links: bool = False
) -> Iterable[Path]:
    """Files under root. Symlinked dirs are listed (so links can be re-pointed) and,
    with follow_links, also walked (skills are often linked in from other projects)."""
    if not root.is_dir():
        return []
    found: list[Path] = []
    visited: set[Path] = set()
    for dirpath, dirnames, filenames in os.walk(root, followlinks=follow_links):
        real = Path(dirpath).resolve()
        if real in visited:  # a link loop or the same folder linked twice
            dirnames[:] = []
            continue
        visited.add(real)
        if skip_dot_dirs:
            dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        dirnames[:] = [d for d in dirnames if d != ".git"]
        found.extend(Path(dirpath) / name for name in filenames)
        found.extend(Path(dirpath) / d for d in dirnames if (Path(dirpath) / d).is_symlink())
    return sorted(found)


def _moves(layout: Layout) -> list[tuple[str, str]]:
    """Every folder a real run moves: the bot folder and its Deck tab."""
    deck_old = layout.deck_sessions / slug(layout.old)
    deck_new = layout.deck_sessions / slug(layout.new)
    return [(str(layout.old), str(layout.new)), (str(deck_old), str(deck_new))]


def _moved(path: str, moves: list[tuple[str, str]]) -> str:
    for src, dst in moves:
        if path == src or path.startswith(src + "/"):
            return dst + path[len(src) :]
    return path


def _new_link_target(layout: Layout, link: Path, target: str) -> str | None:
    """The target a link needs after the run, or None if it still works as is.

    Both moves count (the bot folder and its Deck tab). Absolute targets inside a
    moved folder get the new absolute path; relative ones are recomputed from
    where the link itself ends up, so links that move with their target stay put.
    """
    moves = _moves(layout)
    landed = os.path.normpath(
        target if os.path.isabs(target) else os.path.join(link.parent, target)
    )
    new_landed = _moved(landed, moves)
    if os.path.isabs(target):
        return new_landed if new_landed != landed else None
    new_target = os.path.relpath(new_landed, _moved(str(link.parent), moves))
    return None if os.path.normpath(new_target) == os.path.normpath(target) else new_target


def _scan_paths(
    layout: Layout,
    paths: Iterable[Path],
    label: str,
    seen: set[Path],
    rw: Rewriter,
    *,
    deck: bool = False,
) -> list[Change]:
    changes: list[Change] = []
    for path in paths:
        if path.is_symlink():
            new_target = _new_link_target(layout, path, os.readlink(path))
            if new_target is not None:
                changes.append(
                    Change(
                        "link",
                        path,
                        f"{label}: re-point {layout.show(path)}",
                        {"target": new_target},
                    )
                )
            # A linked file is used through the link, so its contents count too:
            # fix the real file it points to (once, however many links share it).
            path = path.resolve()
        real = path.resolve()
        if real in seen:
            continue
        text = _read_text(path)
        if text is not None and rw.hits(text):
            seen.add(real)
            extra = {"deck": True} if deck else {}
            note = f"{label}: {layout.show(path)}"
            if real != path.absolute():  # reached through a linked folder
                note += f" (really {layout.show(real)})"
            changes.append(Change("file", path, note, extra))
    return changes


def _db_counts(layout: Layout, rw: Rewriter) -> list[Change]:
    changes: list[Change] = []
    for db_name, table, column in DB_TARGETS:
        db = layout.old / "data" / db_name
        if not db.is_file():
            continue
        try:
            with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as conn:
                cols = [r[1] for r in conn.execute(f'PRAGMA table_info("{table}")')]
                if column not in cols:  # this install has no such table: nothing to fix
                    continue
                values = conn.execute(f'SELECT "{column}" FROM "{table}"').fetchall()  # noqa: S608
        except sqlite3.Error as exc:
            note = f"⚠️ database: {db_name} could not be read ({exc})"
            if not any(c.note == note for c in changes):
                changes.append(Change("unreadable", db, note))
            continue
        count = sum(1 for (v,) in values if isinstance(v, str) and rw.hits(v))
        if count:
            changes.append(
                Change(
                    "db",
                    db,
                    f"database: {db_name} {table}.{column} ({count} rows)",
                    {"table": table, "column": column},
                )
            )
    return changes


def _worktrees(layout: Layout, run: Runner) -> list[Change]:
    if not (layout.old / ".git").exists():
        return []
    out = run(
        ["git", "-C", str(layout.old), "worktree", "list", "--porcelain"],
        capture_output=True,
        text=True,
        check=False,
    )
    changes: list[Change] = []
    for line in out.stdout.splitlines():
        if not line.startswith("worktree "):
            continue
        wt = Path(line[len("worktree ") :])
        if wt == layout.old:
            continue
        gitfile = wt / ".git"
        text = _read_text(gitfile)
        if text is not None and str(layout.old) in text:
            changes.append(Change("worktree", gitfile, f"git worktree: {layout.show(wt)}"))
    # The main repo's back-links for worktrees that live inside the folder itself.
    for back in sorted((layout.old / ".git" / "worktrees").glob("*/gitdir")):
        text = _read_text(back)
        if text is not None and str(layout.old) in text:
            changes.append(Change("worktree", back, f"git worktree link: {back.parent.name}"))
    return changes


def _read_crontab(layout: Layout, run: Runner) -> str | None:
    if layout.crontab_file is not None:
        return layout.crontab_file.read_text() if layout.crontab_file.is_file() else None
    if not layout.real:
        return None
    out = run(["crontab", "-l"], capture_output=True, text=True, check=False)
    return out.stdout if out.returncode == 0 else None


def plan(layout: Layout, run: Runner = subprocess.run) -> list[Change]:
    rw = Rewriter(layout)
    deck_rw = Rewriter(layout, with_slug=True)
    old = layout.old
    changes = [
        Change("move", old, f"move folder: {layout.show(old)} → {layout.show(layout.new)}"),
        Change("symlink", old, f"symlink: {layout.show(old)} keeps working, points to new"),
    ]
    seen: set[Path] = set()
    changes += _scan_paths(layout, [old / ".env"], "settings file", seen, rw)
    venv_files = list(_files_under(old / ".venv" / "bin"))
    venv_files += sorted((old / ".venv" / "lib").glob("*/site-packages/*.pth"))
    changes += _scan_paths(layout, venv_files, "python setup", seen, rw)
    changes += _db_counts(layout, rw)
    roots = [layout.units, layout.home / ".local" / "bin", layout.deck_sessions.parent]
    roots += [layout.deck_sessions, layout.deck_sessions / slug(old)]
    changes += _scan_paths(layout, [r for r in roots if r.is_symlink()], "folder", seen, rw)
    # Drop-in folders and unit files are often links to elsewhere: follow them.
    unit_changes = _scan_paths(
        layout, _files_under(layout.units, follow_links=True), "systemd", seen, rw
    )
    changes += unit_changes

    deck_old = layout.deck_sessions / slug(old)
    if deck_old.is_dir():
        deck_new = layout.deck_sessions / slug(layout.new)
        changes.append(Change("deck", deck_old, f"deck tab: {deck_old.name} → {deck_new.name}"))
        deck_files = [p for p in _files_under(deck_old, follow_links=True) if p.suffix != ".log"]
        changes += _scan_paths(layout, deck_files, "deck tab", seen, deck_rw, deck=True)

    changes += _worktrees(layout, run)
    local_bin = layout.home / ".local" / "bin"
    bin_entries = list(_files_under(local_bin, follow_links=True))
    changes += _scan_paths(layout, bin_entries, "~/.local/bin", seen, rw)

    crontab = _read_crontab(layout, run)
    if crontab is not None and rw.hits(crontab):
        lines = sum(1 for line in crontab.splitlines() if rw.hits(line))
        changes.append(Change("crontab", layout.home, f"crontab: {lines} line(s)"))

    home = layout.home
    docs = [
        home / "AGENTS.md",
        home / "CLAUDE.md",
        home / ".claude" / "CLAUDE.md",
        home / ".codex" / "AGENTS.md",
    ]
    # A linked doc (~/.codex/AGENTS.md -> ~/AGENTS.md) gets its link re-pointed if it
    # names the old folder, and its real file fixed once (deduped by real path).
    changes += _scan_paths(layout, docs, "rules", seen, rw)
    skill_roots = (
        home / ".agents" / "skills",
        home / ".claude" / "skills",
        home / ".codex" / "skills",
    )
    # Folders this script reads may themselves be links into the bot folder.
    changes += _scan_paths(layout, [p for p in skill_roots if p.is_symlink()], "skill", seen, rw)
    for skills in skill_roots:
        root = skills.resolve() if skills.is_symlink() else skills
        changes += _scan_paths(
            layout, _files_under(root, skip_dot_dirs=True, follow_links=True), "skill", seen, rw
        )

    if layout.real:
        if unit_changes:  # anything systemd reads changed, wherever the real file lives
            changes.append(Change("systemd", layout.units, "systemd: reload so it sees the edits"))
        if layout.skip_discord:
            changes.append(Change("discord", home, "Discord name: skipped (--skip-discord)"))
        else:
            changes.append(Change("discord", home, f"Discord name: set to {layout.display_name!r}"))
    else:
        changes.append(Change("discord", home, "Discord name: skipped (scratch copy)"))
    return changes


def _under(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


# ---------- applying ----------


class Backup:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.manifest: dict[str, Any] = {"files": [], "links": [], "moves": [], "crontab": None}
        root.mkdir(parents=True)

    def _copy_name(self) -> Path:
        return self.root / f"{len(self.manifest['files']):04d}"

    def file(self, original: Path, current: Path) -> None:
        dest = self._copy_name()
        shutil.copy2(current, dest)
        self.manifest["files"].append({"path": str(original), "copy": str(dest)})
        self.save()

    def database(self, original: Path, current: Path) -> None:
        if any(f["path"] == str(original) for f in self.manifest["files"]):
            return
        dest = self._copy_name()
        with sqlite3.connect(current, timeout=30) as src, sqlite3.connect(dest) as out:
            src.backup(out)
        self.manifest["files"].append({"path": str(original), "copy": str(dest), "db": True})
        self.save()

    def link(self, path: Path) -> None:
        self.manifest["links"].append({"path": str(path), "target": os.readlink(path)})
        self.save()

    def move(self, src: Path, dst: Path) -> None:
        self.manifest["moves"].append([str(src), str(dst)])
        self.save()

    def save(self) -> None:
        (self.root / "manifest.json").write_text(json.dumps(self.manifest, indent=1))


def _write_text(path: Path, text: str) -> None:
    mode = path.stat().st_mode
    tmp = path.with_name(f".{path.name}.rename-tmp")
    tmp.write_text(text)
    os.chmod(tmp, mode)
    os.replace(tmp, path)


def _db_rewrite(db: Path, table: str, column: str, rw: Rewriter) -> None:
    with sqlite3.connect(db, timeout=30) as conn:
        rows = conn.execute(f'SELECT rowid, "{column}" FROM "{table}"').fetchall()  # noqa: S608
        for rowid, value in rows:
            if isinstance(value, str) and rw.hits(value):
                conn.execute(
                    f'UPDATE "{table}" SET "{column}" = ? WHERE rowid = ?',  # noqa: S608
                    (rw.sub(value), rowid),
                )


def _set_discord_name(layout: Layout, opener: Opener) -> str:
    """Set the bot's nickname in every server it is in. Returns a plain result line.

    Discord does not allow the word "Discord" in a username, so the server
    nickname (what people see next to its messages) carries the new name.
    """
    token = ""
    env = layout.new / ".env"
    for line in env.read_text().splitlines() if env.is_file() else []:
        key, _, value = line.partition("=")
        if key.strip() == "DISCORD_BOT_TOKEN":
            token = value.strip().strip("'\"")
    if not token:
        raise RuntimeError("no DISCORD_BOT_TOKEN in the bot's .env")
    headers = {
        "Authorization": f"Bot {token}",
        "Content-Type": "application/json",
        "User-Agent": f"DiscordBot ({NEW_NAME}, 1.0)",
    }
    req = urllib.request.Request(f"{DISCORD_API}/users/@me/guilds", headers=headers)
    with opener(req, timeout=20) as resp:
        guilds = json.loads(resp.read())
    body = json.dumps({"nick": layout.display_name}).encode()
    for guild in guilds:
        patch = urllib.request.Request(
            f"{DISCORD_API}/guilds/{int(guild['id'])}/members/@me",
            data=body,
            headers=headers,
            method="PATCH",
        )
        with opener(patch, timeout=20):
            pass
    return f"Discord name set in {len(guilds)} server(s)"


def apply(
    layout: Layout,
    changes: list[Change],
    backup: Backup,
    run: Runner = subprocess.run,
    opener: Opener = urllib.request.urlopen,
) -> list[str]:
    """Do every change. Returns problems (plain lines); empty means all done."""
    rw = Rewriter(layout)
    deck_rw = Rewriter(layout, with_slug=True)
    old, new = layout.old, layout.new
    deck_old = layout.deck_sessions / slug(old)
    deck_new = layout.deck_sessions / slug(new)
    moves: list[tuple[Path, Path]] = []

    def now(path: Path) -> Path:
        for src, dst in moves:
            if _under(path, src):
                return dst / path.relative_to(src)
        return path

    # Back up everything outside the bot folder before anything moves.
    for c in changes:
        if c.kind == "file" or c.kind == "worktree":
            backup.file(c.path, c.path)
        elif c.kind == "link":
            backup.link(c.path)
        elif c.kind == "db":
            backup.database(c.path, c.path)

    os.rename(old, new)
    backup.move(old, new)
    moves.append((old, new))
    os.symlink(new, old, target_is_directory=True)

    problems: list[str] = []
    for c in changes:
        if c.kind == "deck":
            os.rename(deck_old, deck_new)
            backup.move(deck_old, deck_new)
            moves.append((deck_old, deck_new))

    for c in changes:
        here = now(c.path)
        if c.kind in {"file", "worktree"}:
            text = here.read_text()
            # Deck files keep their Deck context even when linked from elsewhere,
            # so the tab key and projectDir change together.
            use_deck = c.extra.get("deck") or _under(c.path, deck_old)
            _write_text(here, (deck_rw if use_deck else rw).sub(text))
        elif c.kind == "link":
            here.unlink()
            os.symlink(c.extra["target"], here)
        elif c.kind == "db":
            _db_rewrite(here, c.extra["table"], c.extra["column"], rw)
        elif c.kind == "crontab":
            text = _read_crontab(layout, run) or ""
            backup.manifest["crontab"] = text
            backup.save()
            if layout.crontab_file is not None:
                _write_text(layout.crontab_file, rw.sub(text))
            else:
                run(["crontab", "-"], input=rw.sub(text), text=True, check=True)

    if any(c.kind == "worktree" for c in changes):
        out = run(
            ["git", "-C", str(new), "worktree", "repair"],
            capture_output=True,
            text=True,
            check=False,
        )
        if out.returncode != 0:
            problems.append(f"git worktree repair: {out.stderr.strip()}")
    for c in changes:
        if c.kind == "systemd":
            out = run(
                ["systemctl", "--user", "daemon-reload"],
                capture_output=True,
                text=True,
                check=False,
            )
            if out.returncode != 0:
                problems.append(f"systemd reload failed: {(out.stderr or '').strip()}")
        elif c.kind == "discord" and layout.real and not layout.skip_discord:
            try:
                _set_discord_name(layout, opener)
            except Exception as exc:  # noqa: BLE001 - reported to the person, not hidden
                problems.append(f"Discord name not set: {exc}")
    return problems


def undo(layout: Layout, backup_dir: Path, run: Runner = subprocess.run) -> list[str]:
    manifest = json.loads((backup_dir / "manifest.json").read_text())
    for src, dst in reversed(manifest["moves"]):
        src_p, dst_p = Path(src), Path(dst)
        if src_p.is_symlink():
            src_p.unlink()
        if dst_p.exists() and not src_p.exists():
            os.rename(dst_p, src_p)
    for item in manifest["links"]:
        path = Path(item["path"])
        if path.is_symlink():
            path.unlink()
        os.symlink(item["target"], path)
    for item in manifest["files"]:
        path = Path(item["path"])
        if item.get("db"):
            with sqlite3.connect(item["copy"]) as src, sqlite3.connect(path, timeout=30) as out:
                src.backup(out)
        else:
            shutil.copy2(item["copy"], path)
    if manifest.get("crontab") is not None:
        if layout.crontab_file is not None:
            layout.crontab_file.write_text(manifest["crontab"])
        elif layout.real:
            run(["crontab", "-"], input=manifest["crontab"], text=True, check=True)
    problems: list[str] = []
    if layout.real:
        out = run(
            ["systemctl", "--user", "daemon-reload"], capture_output=True, text=True, check=False
        )
        if out.returncode != 0:
            problems.append(f"systemd reload failed: {(out.stderr or '').strip()}")
    return problems


# ---------- final check ----------

LEFTOVER_MAX_BYTES = 50_000_000


def _known_files(layout: Layout, bot: Path, deck_tab: Path, run: Runner) -> list[Path]:
    """Every file and link the final check looks at, for a bot folder and Deck tab."""
    new, home = bot, layout.home
    places: list[Path] = [
        layout.units,
        home / ".local" / "bin",
        layout.deck_sessions,
        layout.deck_sessions.parent,
        deck_tab,
        home / "AGENTS.md",
        home / "CLAUDE.md",
        home / ".claude" / "CLAUDE.md",
        home / ".codex" / "AGENTS.md",
        new / ".env",
    ]
    skill_roots = [
        home / ".agents" / "skills",
        home / ".claude" / "skills",
        home / ".codex" / "skills",
    ]
    places += skill_roots
    files: list[Path] = [p for p in places if p.is_symlink() or p.is_file()]
    files += _files_under(layout.units, follow_links=True)
    files += _files_under(home / ".local" / "bin", follow_links=True)
    files += [p for p in _files_under(deck_tab, follow_links=True) if p.suffix != ".log"]
    for root in skill_roots:
        files += _files_under(root, skip_dot_dirs=True, follow_links=True)
    files += _files_under(new / ".venv" / "bin")
    files += sorted((new / ".venv" / "lib").glob("*/site-packages/*.pth"))
    files += sorted((new / ".git" / "worktrees").glob("*/gitdir"))
    if (new / ".git").exists():
        out = run(
            ["git", "-C", str(new), "worktree", "list", "--porcelain"],
            capture_output=True,
            text=True,
            check=False,
        )
        for line in out.stdout.splitlines():
            if line.startswith("worktree ") and Path(line[9:]) != new:
                files.append(Path(line[9:]) / ".git")

    return files


def alive_links(layout: Layout, run: Runner = subprocess.run) -> set[str]:
    """Before a run: the working links in known places, named as they will be after it."""
    moves = _moves(layout)
    deck_old = layout.deck_sessions / slug(layout.old)
    files = _known_files(layout, layout.old, deck_old, run)
    return {_moved(str(p), moves) for p in files if p.is_symlink() and p.exists()}


def _crude_patterns(layout: Layout) -> list[re.Pattern[bytes]]:
    old, home = layout.old, layout.home
    needles = [str(old).encode()]
    if _under(old, home):
        needles.append(f"~/{old.relative_to(home)}".encode())
    end = _END.encode()
    return [re.compile(rb"(?<![A-Za-z0-9_.\-/~])" + re.escape(n) + end) for n in needles]


def _names_old(path: Path, patterns: list[re.Pattern[bytes]]) -> bool:
    try:
        if not path.is_file() or path.stat().st_size > LEFTOVER_MAX_BYTES:
            return False
        raw = path.read_bytes()
    except OSError:
        return False
    return any(pat.search(raw) for pat in patterns)


def uncovered(layout: Layout, changes: list[Change], run: Runner = subprocess.run) -> list[str]:
    """Before a run: what the final check would find that the plan does not fix.

    Same crude search as the after-run check, over the same places, so the dry
    run warns about anything the real run would leave behind, and the real run
    can stop before moving anything.
    """
    patterns = _crude_patterns(layout)
    fixed_files = {c.path.resolve() for c in changes if c.kind in {"file", "worktree"}}
    fixed_links = {str(c.path) for c in changes if c.kind == "link"}
    files = _known_files(layout, layout.old, layout.deck_sessions / slug(layout.old), run)
    found: list[str] = []
    checked: set[Path] = set()
    for path in files:
        if (
            path.is_symlink()
            and str(path) not in fixed_links
            and _new_link_target(layout, path, os.readlink(path)) is not None
        ):
            found.append(f"link {layout.show(path)} → {os.readlink(path)}")
        real = path.resolve()
        if real in checked:
            continue
        checked.add(real)
        if real not in fixed_files and _names_old(real, patterns):
            found.append(layout.show(real))
    return found


def leftovers(
    layout: Layout, run: Runner = subprocess.run, alive_before: set[str] | None = None
) -> list[str]:
    """After a real run: plainly search every place this script knows for the old path.

    Deliberately cruder than the scanner (raw bytes, any encoding, any size up to
    50 MB), so a setup the careful rewriter skipped shows up here instead of being
    reported as done.
    """
    old, new = layout.old, layout.new
    patterns = _crude_patterns(layout)

    files = _known_files(layout, new, layout.deck_sessions / slug(new), run)

    found: list[str] = []
    checked: set[Path] = set()
    for path in files:
        if path.is_symlink() and _new_link_target(layout, path, os.readlink(path)) is not None:
            found.append(f"link {layout.show(path)} → {os.readlink(path)}")
        elif path.is_symlink() and not path.exists() and str(path) in (alive_before or set()):
            found.append(f"broken link {layout.show(path)} → {os.readlink(path)}")
        try:
            real = path.resolve()
            if real in checked or not real.is_file():
                continue
            checked.add(real)
            if real.stat().st_size > LEFTOVER_MAX_BYTES:
                continue
            raw = real.read_bytes()
        except OSError:
            continue
        if any(pat.search(raw) for pat in patterns):
            found.append(layout.show(real))

    if (layout.deck_sessions / slug(old)).exists():
        found.append(f"old deck tab {slug(old)}")
    rw = Rewriter(layout)
    for db_name, table, column in DB_TARGETS:
        db = new / "data" / db_name
        if not db.is_file():
            continue
        try:
            with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as conn:
                if column not in [r[1] for r in conn.execute(f'PRAGMA table_info("{table}")')]:
                    continue
                values = conn.execute(f'SELECT "{column}" FROM "{table}"').fetchall()  # noqa: S608
        except sqlite3.Error as exc:
            found.append(f"{db_name} could not be read ({exc})")
            continue
        count = sum(1 for (v,) in values if isinstance(v, str) and rw.hits(v))
        if count:
            found.append(f"{db_name} {table}.{column} ({count} rows)")
    crontab = _read_crontab(layout, run)
    if crontab is not None and rw.hits(crontab):
        found.append("crontab")
    return found


# ---------- command line ----------


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Move the bot to its new folder name, safely.")
    p.add_argument("--home", type=Path, default=Path.home())
    p.add_argument("--old", type=Path, help=f"default: <home>/projects/{OLD_NAME}")
    p.add_argument("--new", type=Path, help=f"default: <home>/projects/{NEW_NAME}")
    p.add_argument("--dry-run", action="store_true", help="list every change, touch nothing")
    p.add_argument("--crontab-file", type=Path, help="edit this file instead of the crontab")
    p.add_argument("--real-home", action="store_true", help="treat --home as the real one")
    p.add_argument("--skip-discord", action="store_true", help="leave the Discord name alone")
    p.add_argument("--name", default=DISPLAY_NAME, help="the bot's new Discord name")
    p.add_argument("--undo", type=Path, metavar="BACKUP", help="put a run back from its backup")
    return p


def main(
    argv: list[str] | None = None,
    *,
    run: Runner = subprocess.run,
    opener: Opener = urllib.request.urlopen,
) -> int:
    a = _parser().parse_args(argv)
    home = a.home.expanduser().absolute()
    layout = Layout(
        home=home,
        old=(a.old or home / "projects" / OLD_NAME).expanduser().absolute(),
        new=(a.new or home / "projects" / NEW_NAME).expanduser().absolute(),
        real=a.real_home or home == Path.home().absolute(),
        crontab_file=a.crontab_file,
        display_name=a.name,
        skip_discord=a.skip_discord,
    )

    if a.undo is not None:
        undo_problems = undo(layout, a.undo, run)
        print(f"**Undone: the bot is back in {layout.old.name}**")
        print("Restart the bot and the Deck so they use the old folder again.")
        for line in undo_problems:
            print(f"⚠️ {line}")
        return 2 if undo_problems else 0

    if layout.old.is_symlink():
        print("**Nothing to do: the bot was already moved**")
        print(f"{layout.show(layout.old)} already points to {os.readlink(layout.old)}")
        return 1
    if not layout.old.is_dir():
        print(f"**Stopped: {layout.show(layout.old)} is not there**")
        return 1
    if layout.new.exists() or layout.new.is_symlink():
        print(f"**Stopped: {layout.show(layout.new)} already exists**")
        print("Nothing was changed.")
        return 1

    deck_new = layout.deck_sessions / slug(layout.new)
    if deck_new.exists() or deck_new.is_symlink():
        print(f"**Stopped: the new deck tab {deck_new.name} already exists**")
        print("Nothing was changed. Move or merge that deck tab first.")
        return 1

    changes = plan(layout, run)
    changes += [
        Change("cannot_fix", layout.home, f"⚠️ can't fix automatically: {where}")
        for where in uncovered(layout, changes, run)
    ]
    unreadable = [c for c in changes if c.kind in {"unreadable", "cannot_fix"}]
    if unreadable and not a.dry_run:
        print("**Stopped: some places can't be fixed automatically**")
        for c in unreadable:
            print(c.note)
        print("Nothing was changed. Fix those by hand first, then run this again.")
        return 1
    if a.dry_run:
        print("**Dry run: nothing changed yet**")
        print(f"Moving the bot to {layout.new.name}.")
        print(f"**{len(changes)} changes:**")
        groups: dict[str, int] = {}
        for c in changes:
            label = c.note.split(":", 1)[0]
            groups[label] = groups.get(label, 0) + 1
        for label, count in groups.items():
            print(f"{count:>3}  {label}")
        print()
        print("**Every change:**")
        for c in changes:
            print(f"• {c.note}")
        if unreadable:
            print()
            print("**A real run would stop: some places can't be fixed automatically.**")
            return 2
        return 0

    stamp = time.strftime("%Y%m%d-%H%M%S")
    backup = Backup(layout.home / ".local" / "state" / "ccdb" / f"rename-backup-{stamp}")
    alive = alive_links(layout, run)
    problems = apply(layout, changes, backup, run, opener)
    left = leftovers(layout, run, alive)
    if left:
        print(f"**Moved to {layout.new.name}, but some places still name the old folder**")
        print("The old name still works for now: it points to the new folder.")
        print("**Still left:**")
        for line in left:
            print(f"• {line}")
    else:
        print(f"**Bot moved to {layout.new.name}**")
        print(f"{len(changes)} changes done.")
        print("Nothing names the old folder any more.")
        print("The old name still works: it points to the new folder.")
    print(f"Backup: {backup.root}")
    print(f"Undo: python3 scripts/rename_bot.py --undo {backup.root}")
    if not left:
        print("Next: restart the bot and the Deck so they use the new folder.")
    for line in problems:
        print(f"⚠️ {line}")
    if left:
        return 3
    return 2 if problems else 0
