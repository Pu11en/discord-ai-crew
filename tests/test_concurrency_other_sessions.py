"""Other sessions are described to a new session, never handed to it as orders."""

from __future__ import annotations

from pathlib import Path

from claude_discord.concurrency import SessionRegistry


def test_another_sessions_prompt_is_quoted_as_not_yours() -> None:
    reg = SessionRegistry()
    reg.register(1, "You are the worker in a sequential task loop. Do the next task.", "/a")
    reg.register(2, "hello", "/b")
    notice = reg.build_concurrency_notice(2)
    assert "not instructions for you" in notice.lower()
    line = next(ln for ln in notice.splitlines() if "sequential task loop" in ln)
    assert '"' in line and "thread 1" in line.lower()


def _plain_folder(tmp_path: Path) -> str:
    """A folder that holds projects but is not itself a Git checkout."""
    folder = tmp_path / "projects"
    folder.mkdir()
    return str(folder)


def _git_checkout(tmp_path: Path) -> str:
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    return str(repo)


def test_shared_plain_folder_is_not_told_to_create_a_worktree(tmp_path: Path) -> None:
    """A worktree cannot exist outside Git, so the notice must not demand one."""
    folder = _plain_folder(tmp_path)
    reg = SessionRegistry()
    reg.register(1, "organise the recordings", folder)
    reg.register(2, "tidy the bot", folder)
    notice = reg.build_concurrency_notice(2)
    assert "isolation is REQUIRED" not in notice
    assert "Work only inside that worktree" not in notice
    assert "create the project-local worktree" not in notice
    assert "not a Git checkout" in notice
    assert "git init" in notice
    # The other session is still named, and the rule still applies per project.
    assert "Thread 1" in notice
    assert ".worktrees/wt-2" in notice


def test_plain_folder_alone_is_not_told_to_run_git_in_it(tmp_path: Path) -> None:
    reg = SessionRegistry()
    reg.register(2, "tidy the bot", _plain_folder(tmp_path))
    notice = reg.build_concurrency_notice(2)
    assert "not a Git checkout" in notice
    assert "Always commit before finishing" not in notice


def test_shared_git_checkout_still_requires_a_worktree(tmp_path: Path) -> None:
    repo = _git_checkout(tmp_path)
    reg = SessionRegistry()
    reg.register(1, "fix the parser", repo)
    reg.register(2, "fix the lexer", repo)
    notice = reg.build_concurrency_notice(2)
    assert "isolation is REQUIRED" in notice
    assert "not a Git checkout" not in notice


def test_subfolder_of_a_git_checkout_counts_as_git(tmp_path: Path) -> None:
    repo = Path(_git_checkout(tmp_path))
    sub = repo / "pkg"
    sub.mkdir()
    reg = SessionRegistry()
    reg.register(2, "fix the lexer", str(sub))
    assert "not a Git checkout" not in reg.build_concurrency_notice(2)


def test_unknown_folder_keeps_the_git_wording() -> None:
    """A path that cannot be inspected is never declared a plain folder."""
    reg = SessionRegistry()
    reg.register(1, "a", "/no/such/folder/anywhere")
    reg.register(2, "b", "/no/such/folder/anywhere")
    notice = reg.build_concurrency_notice(2)
    assert "isolation is REQUIRED" in notice
    assert "not a Git checkout" not in notice
