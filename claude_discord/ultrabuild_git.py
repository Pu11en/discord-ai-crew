"""Git steps for Ultrabuild: the build branch, one worktree per part, merges.

Argv-only subprocesses (never a shell). Branch and path values come from
:func:`claude_discord.ultrabuild.parse_build_request`, which only builds them
from validated names; refs that start with ``-`` are refused here as well.
A merge that stops on conflicts is aborted, so the merge worktree is always
left clean for the next part; the engine hands the conflict to a session.
"""

from __future__ import annotations

import os
import subprocess

from claude_code_core.win_subprocess import NO_WINDOW

from .ultrabuild import MergeResult

_TIMEOUT = 120


def _git(args: list[str], cwd: str) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CCDB_", "DISCORD_"))}
    env["GIT_TERMINAL_PROMPT"] = "0"
    return subprocess.run(  # noqa: S603 - argv list, no shell
        ["git", *args],  # noqa: S607
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=_TIMEOUT,
        env=env,
        **NO_WINDOW,
        check=False,
    )


def _ref(value: str) -> str:
    if not value or value.startswith("-"):
        raise ValueError(f"refused git ref {value!r}")
    return value


class GitOps:
    """The real :class:`claude_discord.ultrabuild.BuildGit`."""

    def resolve_base(self, project_dir: str, base: str) -> str:
        proc = _git(
            ["rev-parse", "--verify", "--end-of-options", _ref(base) + "^{commit}"], project_dir
        )
        if proc.returncode != 0:
            raise ValueError(proc.stderr.strip() or f"unknown base {base}")
        return proc.stdout.strip()

    def add_worktree(self, project_dir: str, branch: str, path: str, start: str) -> None:
        if os.path.exists(path):
            raise ValueError(f"worktree path already exists: {path}")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        proc = _git(
            ["worktree", "add", "-b", _ref(branch), "--", path, _ref(start)],
            project_dir,
        )
        if proc.returncode != 0:
            raise ValueError(proc.stderr.strip() or "git worktree add failed")

    def merge(self, worktree: str, branch: str, ref: str) -> MergeResult:
        """Merge *ref* (the checked commit of *branch*); conflicts are aborted."""
        if _git(["rev-parse", "-q", "--verify", "MERGE_HEAD"], worktree).returncode == 0:
            _git(["merge", "--abort"], worktree)  # a stopped merge session's leftovers
        proc = _git(
            ["merge", "--no-ff", "--no-edit", "-m", f"Ultrabuild: merge {branch}", _ref(ref)],
            worktree,
        )
        if proc.returncode == 0:
            return MergeResult(ok=True, detail=proc.stdout.strip()[-500:])
        detail = (proc.stdout + proc.stderr).strip()[-1500:]
        _git(["merge", "--abort"], worktree)
        return MergeResult(ok=False, detail=detail)

    def is_merged(self, worktree: str, ref: str) -> bool:
        proc = _git(["merge-base", "--is-ancestor", _ref(ref), "HEAD"], worktree)
        return proc.returncode == 0
