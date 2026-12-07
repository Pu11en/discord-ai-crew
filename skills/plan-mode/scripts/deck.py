#!/usr/bin/env python3
"""Deck helper for plan mode. Wraps the Deck's own command line (grill-with-ui's server.mjs)
with a clean environment, and reads the Deck's state files to find sessions and cards.

  deck.py find    <project>                 the project's Deck session folder (newest unfinished), or nothing
  deck.py new     <project> --topic T [--intent I]   make the project's Deck session (only if find gives nothing)
  deck.py next-id <project> [N]             reserve N (default 1) card ids across EVERY tab; prints the first
  deck.py round   <project>                 round number for the next batch of cards (highest round + 1)
  deck.py open    <project>                 one line per open card: id, title (to link points to cards)
  deck.py card    <project> <id>            the session folder holding card <id> (for spoken answers like "102 A")
  deck.py waiting                           open cards on EVERY project tab: one line per tab, then "total N"
  deck.py patch   <session> <patch.json>    apply a patch (server.mjs patch, clean env); prints the server's summary
  deck.py url     [project]                 the Deck's web address, opened on that project's tab if given

Settings (environment variables; the CCDB_DECK_* names used by the bot work too):
  DECK_HOME    the Deck's home folder (GRILL_HOME). Default: ~/.local/state/deck-home
  DECK_SERVER  path to the Deck's server.mjs.      Default: deck/server.mjs in this repo
  DECK_NODE    the node binary.                    Default: node on PATH
  DECK_URL     the Deck's web address.             Default: http://localhost:8793/

Exit codes: 0 ok, 1 not found / patch rejected, 2 bad usage.
Tests MUST set DECK_HOME to a scratch copy, never the live Deck home.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


def _env(name: str, default: str) -> str:
    return os.environ.get(name) or os.environ.get(f"CCDB_{name}") or default


USER_HOME = str(Path.home())
HOME = os.path.expanduser(_env("DECK_HOME", "~/.local/state/deck-home"))
_REPO_DECK = os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..", "..", "deck", "server.mjs")
SERVER = os.path.expanduser(_env("DECK_SERVER", os.path.normpath(_REPO_DECK)))
NODE = os.path.expanduser(_env("DECK_NODE", shutil.which("node") or "node"))
URL = _env("DECK_URL", "http://localhost:8793/")


def clean_env() -> dict[str, str]:
    # Only HOME, PATH and GRILL_HOME reach node: no bot or model-provider credentials.
    node_dir = os.path.dirname(NODE)
    path = ":".join(p for p in (node_dir, "/usr/local/bin", "/usr/bin", "/bin") if p)
    return {"HOME": USER_HOME, "PATH": path, "GRILL_HOME": HOME}


def project_root(project: str) -> Path:
    """The project's git root (a worktree maps to its main checkout), else the folder itself."""
    p = Path(project).resolve()
    try:
        common = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                cwd=p, capture_output=True, text=True, check=True).stdout.strip()
        return Path(common).parent.resolve()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return p


def tab_key(project: str) -> str:
    root = str(project_root(project))
    return re.sub(r"[\\/:]+", "-", root.lstrip("/\\"))


def sessions(project: str) -> list[tuple[Path, dict]]:
    out = []
    for d in sorted((Path(HOME) / "sessions" / tab_key(project)).glob("*"), reverse=True):  # newest first
        try:
            out.append((d, json.loads((d / "state.json").read_text())))
        except (OSError, ValueError):
            continue
    return out


def num(qid: str) -> int:
    m = re.fullmatch(r"q(\d+)", qid)
    return int(m.group(1)) if m else 0


def is_info(q: dict) -> bool:
    """An info card (its only choice is "Got it") never counts as waiting."""
    opts = q.get("options")
    return (isinstance(opts, list) and len(opts) == 1 and isinstance(opts[0], dict)
            and str(opts[0].get("text", "")).strip().rstrip(".!").strip().lower() == "got it")


def run_server(args: list[str], cwd: Path | None = None) -> int:
    r = subprocess.run([NODE, SERVER, *args], cwd=cwd, env=clean_env(), capture_output=True, text=True)
    sys.stdout.write(r.stdout)
    sys.stderr.write(r.stderr)
    return r.returncode


def main(argv: list[str]) -> int:
    if not argv or (len(argv) < 2 and argv[0] not in ("waiting", "url")):
        print(__doc__.strip(), file=sys.stderr)
        return 2
    cmd, args = argv[0], argv[1:]
    if cmd == "find":
        live = [d for d, s in sessions(args[0]) if "finished" not in s]
        if live:
            print(live[0])
        return 0
    if cmd == "new":
        topic = args[args.index("--topic") + 1] if "--topic" in args else ""
        extra = ["--intent", args[args.index("--intent") + 1]] if "--intent" in args else []
        return run_server(["new", "--topic", topic, *extra], cwd=project_root(args[0]))
    if cmd == "next-id":
        # Card numbers never repeat across tabs. Reserved under a file lock + counter in the
        # Deck home, so two writers (the bot and a planning session) never get the same number.
        import fcntl
        count = int(args[1]) if len(args) > 1 and args[1].isdigit() and int(args[1]) > 0 else 1
        home = Path(HOME)
        home.mkdir(parents=True, exist_ok=True)
        with open(home / ".card-ids.lock", "a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            top = 0
            for st_file in (home / "sessions").glob("*/*/state.json"):
                try:
                    st = json.loads(st_file.read_text())
                except (OSError, ValueError):
                    continue
                qs = st.get("questions", []) if isinstance(st, dict) else []
                top = max([top, *(num(str(q.get("id", ""))) for q in qs if isinstance(q, dict))])
            try:
                kept = json.loads((home / ".card-ids.json").read_text()).get("top", 0)
            except (OSError, ValueError, AttributeError):
                kept = 0
            first = max(top, kept if isinstance(kept, int) else 0) + 1
            tmp = home / f".card-ids.json.{os.getpid()}.tmp"
            tmp.write_text(json.dumps({"top": first + count - 1}))
            os.replace(tmp, home / ".card-ids.json")
        print(f"q{first}")
        return 0
    if cmd == "round":
        top = max((int(q.get("round", 0)) for _, s in sessions(args[0]) for q in s.get("questions", [])),
                  default=0)
        print(top + 1)
        return 0
    if cmd == "open":
        for _, s in sessions(args[0]):
            for q in s.get("questions", []):
                if q.get("status") in ("open", "reopened"):
                    print(f"{q['id']}\t{q['title']}")
        return 0
    if cmd == "waiting":
        total = 0
        for tab in sorted((Path(HOME) / "sessions").glob("*")):
            n = 0
            for d in tab.glob("*"):
                try:
                    st = json.loads((d / "state.json").read_text())
                except (OSError, ValueError):
                    continue
                if not isinstance(st, dict) or not isinstance(st.get("questions", []), list):
                    continue
                n += sum(1 for q in st.get("questions", [])
                         if isinstance(q, dict) and q.get("status") in ("open", "reopened") and not is_info(q))
            if n:
                print(f"{n}\t{tab.name}")
            total += n
        print(f"total {total}")
        return 0
    if cmd == "card":
        want = args[1] if args[1].startswith("q") else f"q{args[1]}"
        for d, s in sessions(args[0]):
            if any(q.get("id") == want for q in s.get("questions", [])):
                print(d)
                return 0
        print(f"no card {want} on this project's Deck tab", file=sys.stderr)
        return 1
    if cmd == "patch":
        return run_server(["patch", "--session", args[0], "--file", args[1]])
    if cmd == "url":
        if not args:
            print(URL)
        else:
            print(f"{URL.rstrip('/')}/#p={tab_key(args[0])}")
        return 0
    print(f"unknown command {cmd}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
