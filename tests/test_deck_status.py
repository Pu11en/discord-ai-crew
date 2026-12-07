"""The Deck's open-card count for a session's project folder, read-only.

The Deck (a separate question-page app) keeps one folder per project under
``<home>/sessions/<key>/<session id>/state.json``. The key is the project's git
common root (so every worktree shares it), or the folder itself outside git,
with slashes turned into dashes. These tests pin that rule against real git.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from claude_discord.deck_status import count_open_cards, deck_key, project_root


def _git(*args: str, cwd: Path) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(
        GIT_AUTHOR_NAME="t",
        GIT_AUTHOR_EMAIL="t@example.invalid",
        GIT_COMMITTER_NAME="t",
        GIT_COMMITTER_EMAIL="t@example.invalid",
        GIT_CONFIG_GLOBAL="/dev/null",
    )
    out = subprocess.run(
        ["git", *args], cwd=cwd, env=env, check=True, capture_output=True, text=True
    )
    return out.stdout.strip()


def _git_root_like_deck(cwd: Path) -> str:
    common = _git("rev-parse", "--path-format=absolute", "--git-common-dir", cwd=cwd)
    return os.path.realpath(os.path.dirname(common))


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "proj"
    root.mkdir()
    _git("init", "-q", cwd=root)
    (root / "a.txt").write_text("a")
    _git("add", "a.txt", cwd=root)
    _git("commit", "-q", "-m", "first", cwd=root)
    return root


def _session(home: Path, key: str, sid: str, statuses: list[str], **extra: object) -> Path:
    folder = home / "sessions" / key / sid
    folder.mkdir(parents=True)
    state = {
        "topic": "t",
        "project": "/x",
        "questions": [{"id": f"q{i}", "status": s} for i, s in enumerate(statuses)],
        **extra,
    }
    (folder / "state.json").write_text(json.dumps(state))
    return folder


# -- project root, matching the Deck's own rule ------------------------------


def test_root_of_repo_top_is_itself(repo: Path) -> None:
    assert project_root(repo) == Path(_git_root_like_deck(repo))


def test_root_of_subfolder_is_repo_top(repo: Path) -> None:
    sub = repo / "deep" / "er"
    sub.mkdir(parents=True)
    assert project_root(sub) == Path(_git_root_like_deck(sub)) == repo.resolve()


def test_root_of_worktree_is_main_checkout(repo: Path, tmp_path: Path) -> None:
    wt = tmp_path / "elsewhere" / "wt"
    _git("worktree", "add", "-q", "-b", "side", str(wt), cwd=repo)
    assert project_root(wt) == Path(_git_root_like_deck(wt)) == repo.resolve()
    sub = wt / "inner"
    sub.mkdir()
    assert project_root(sub) == repo.resolve()


def test_root_outside_git_is_the_folder(tmp_path: Path) -> None:
    plain = tmp_path / "plain" / "folder"
    plain.mkdir(parents=True)
    assert project_root(plain) == plain.resolve()


def test_root_follows_symlinks(repo: Path, tmp_path: Path) -> None:
    link = tmp_path / "link"
    link.symlink_to(repo)
    assert project_root(link) == repo.resolve()


def test_broken_git_file_falls_back_to_folder(tmp_path: Path) -> None:
    odd = tmp_path / "odd"
    odd.mkdir()
    (odd / ".git").write_text("not a gitdir line\n")
    assert project_root(odd) == odd.resolve()


def test_key_matches_deck_rule() -> None:
    assert (
        deck_key(Path("/home/user/projects/ebi-agent-chat-relay"))
        == "home-user-projects-ebi-agent-chat-relay"
    )


# -- counting open cards -------------------------------------------------------


def test_counts_open_and_reopened_across_unfinished_sessions(tmp_path: Path) -> None:
    home = tmp_path / "deck"
    proj = tmp_path / "work" / "proj"
    proj.mkdir(parents=True)
    key = deck_key(proj.resolve())
    _session(home, key, "20261203-010101", ["open", "answered", "reopened", "deferred"])
    _session(home, key, "20261203-020202", ["open", "open"])
    _session(home, key, "20261203-030303", ["open"], finished="2026-12-03T10:00:00Z")
    _session(home, "some-other-project", "20261203-040404", ["open", "open", "open"])
    assert count_open_cards(home, proj) == 4


def test_info_cards_with_only_got_it_do_not_count(tmp_path: Path) -> None:
    """7 Dec: 'Got it' info cards (copied asks, notes) inflated the waiting number."""
    home = tmp_path / "deck"
    proj = tmp_path / "work" / "proj"
    proj.mkdir(parents=True)
    folder = _session(home, deck_key(proj.resolve()), "20261207-010101", [])
    state = json.loads((folder / "state.json").read_text())
    state["questions"] = [
        {"id": "q1", "status": "open", "options": [{"k": "A", "text": "Got it"}]},
        {"id": "q2", "status": "open", "options": [{"k": "A", "text": " got it. "}]},
        {"id": "q3", "status": "open", "options": [{"k": "A", "text": "Yes"}, {"k": "B"}]},
        {"id": "q4", "status": "reopened"},
    ]
    (folder / "state.json").write_text(json.dumps(state))
    assert count_open_cards(home, proj) == 2


def test_no_deck_folder_for_project_is_zero(tmp_path: Path) -> None:
    home = tmp_path / "deck"
    (home / "sessions").mkdir(parents=True)
    proj = tmp_path / "p"
    proj.mkdir()
    assert count_open_cards(home, proj) == 0


def test_missing_deck_home_is_unknown(tmp_path: Path) -> None:
    proj = tmp_path / "p"
    proj.mkdir()
    assert count_open_cards(tmp_path / "nope", proj) is None


def test_unparseable_state_is_skipped_like_the_deck_does(tmp_path: Path) -> None:
    """The Deck's readState returns null for bad JSON and leaves that session out."""
    home = tmp_path / "deck"
    proj = tmp_path / "p"
    proj.mkdir()
    key = deck_key(proj.resolve())
    _session(home, key, "a", ["open"])
    bad = home / "sessions" / key / "b"
    bad.mkdir()
    (bad / "state.json").write_text("{half")
    assert count_open_cards(home, proj) == 1


def test_odd_state_files_are_skipped_like_the_deck_does(tmp_path: Path) -> None:
    home = tmp_path / "deck"
    proj = tmp_path / "p"
    proj.mkdir()
    key = deck_key(proj.resolve())
    _session(home, key, "a", ["open"])
    for name, raw in (("b", b"\xff\xfe not utf-8"), ("c", b"[]"), ("d", b'"text"')):
        (home / "sessions" / key / name).mkdir()
        (home / "sessions" / key / name / "state.json").write_bytes(raw)
    assert count_open_cards(home, proj) == 1


def test_session_folder_without_state_is_skipped(tmp_path: Path) -> None:
    """The Deck itself skips folders with no state.json (e.g. one being created)."""
    home = tmp_path / "deck"
    proj = tmp_path / "p"
    proj.mkdir()
    key = deck_key(proj.resolve())
    _session(home, key, "a", ["open", "open"])
    (home / "sessions" / key / "empty").mkdir()
    assert count_open_cards(home, proj) == 2


def test_odd_question_shapes_are_ignored(tmp_path: Path) -> None:
    home = tmp_path / "deck"
    proj = tmp_path / "p"
    proj.mkdir()
    key = deck_key(proj.resolve())
    folder = home / "sessions" / key / "a"
    folder.mkdir(parents=True)
    state = {"questions": [{"status": "open"}, "junk", {"no": "status"}, None]}
    (folder / "state.json").write_text(json.dumps(state))
    other = home / "sessions" / key / "b"
    other.mkdir()
    (other / "state.json").write_text(json.dumps({"questions": "not a list"}))
    assert count_open_cards(home, proj) == 1


def test_oversized_state_makes_count_unknown(tmp_path: Path, monkeypatch) -> None:
    import claude_discord.deck_status as deck_status

    monkeypatch.setattr(deck_status, "MAX_STATE_BYTES", 10)
    home = tmp_path / "deck"
    proj = tmp_path / "p"
    proj.mkdir()
    _session(home, deck_key(proj.resolve()), "a", ["open"])
    assert count_open_cards(home, proj) is None


def test_worktree_sees_main_checkouts_cards(repo: Path, tmp_path: Path) -> None:
    home = tmp_path / "deck"
    _session(home, deck_key(repo.resolve()), "a", ["open", "open", "open"])
    wt = tmp_path / "wt"
    _git("worktree", "add", "-q", "-b", "side", str(wt), cwd=repo)
    assert count_open_cards(home, wt) == 3


# -- review fixes: git's own rules for odd .git entries ---------------------------


def test_empty_dot_git_folder_is_skipped_like_git_does(repo: Path) -> None:
    inner = repo / "sub" / "emptygit"
    (inner / ".git").mkdir(parents=True)
    assert project_root(inner) == Path(_git_root_like_deck(inner)) == repo.resolve()


def test_gitdir_line_needs_the_space_git_requires(repo: Path, tmp_path: Path) -> None:
    odd = tmp_path / "odd"
    odd.mkdir()
    (odd / ".git").write_text(f"gitdir:{repo / '.git'}\n")
    assert project_root(odd) == odd.resolve()


def test_commondir_pointing_nowhere_falls_back_to_folder(repo: Path, tmp_path: Path) -> None:
    wt = tmp_path / "wt"
    _git("worktree", "add", "-q", "-b", "side", str(wt), cwd=repo)
    gitdir = Path((wt / ".git").read_text().split("gitdir: ", 1)[1].strip())
    (gitdir / "commondir").write_text("../../missing\n")
    assert project_root(wt) == wt.resolve()


def test_submodule_is_named_by_its_own_folder(repo: Path, tmp_path: Path) -> None:
    from claude_discord.deck_status import project_name

    lib = tmp_path / "lib-src"
    lib.mkdir()
    _git("init", "-q", cwd=lib)
    (lib / "x").write_text("x")
    _git("add", "x", cwd=lib)
    _git("commit", "-q", "-m", "x", cwd=lib)
    _git(
        "-c",
        "protocol.file.allow=always",
        "submodule",
        "add",
        "-q",
        str(lib),
        "vendor/lib",
        cwd=repo,
    )
    sub = repo / "vendor" / "lib"
    assert project_root(sub) == Path(_git_root_like_deck(sub))
    assert project_name(sub) == "lib"
    assert project_name(repo) == "proj"


def test_finished_as_empty_object_counts_as_finished_like_javascript(tmp_path: Path) -> None:
    home = tmp_path / "deck"
    proj = tmp_path / "p"
    proj.mkdir()
    key = deck_key(proj.resolve())
    _session(home, key, "a", ["open"], finished={})
    _session(home, key, "b", ["open"], finished="")
    assert count_open_cards(home, proj) == 1


# -- the name on top: the checkout the person is in -------------------------------


def test_worktree_used_as_its_own_project_shows_its_own_name(repo: Path, tmp_path: Path) -> None:
    from claude_discord.deck_status import project_name

    voice = tmp_path / "projects" / "voice-runtime"
    _git("worktree", "add", "-q", "-b", "voice", str(voice), cwd=repo)
    assert project_name(voice) == "voice-runtime"
    assert project_name(voice / ".") == "voice-runtime"


def test_throwaway_session_copies_show_the_main_name(repo: Path, tmp_path: Path) -> None:
    from claude_discord.deck_status import project_name

    inside = repo / ".worktrees" / "wt-110000000000000203"
    _git("worktree", "add", "-q", "-b", "s1", str(inside), cwd=repo)
    state = tmp_path / ".local" / "state" / "ccdb" / "session-wt" / "jog-20261203"
    _git("worktree", "add", "-q", "-b", "s2", str(state), cwd=repo)
    (state / "sub").mkdir()
    assert project_name(inside) == "proj"
    assert project_name(state / "sub") == "proj"


def test_plain_and_main_checkout_names(repo: Path, tmp_path: Path) -> None:
    from claude_discord.deck_status import project_name

    (repo / "deep").mkdir()
    assert project_name(repo / "deep") == "proj"
    plain = tmp_path / "plain-folder"
    plain.mkdir()
    assert project_name(plain) == "plain-folder"


def test_separate_git_dir_shows_the_work_folder(tmp_path: Path) -> None:
    from claude_discord.deck_status import project_name

    work = tmp_path / "acme"
    work.mkdir()
    (tmp_path / "store").mkdir()
    _git("init", "-q", f"--separate-git-dir={tmp_path / 'store' / 'acme.git'}", ".", cwd=work)
    assert project_name(work) == "acme"


def test_copy_made_inside_a_worktree_project_shows_that_project(repo: Path, tmp_path: Path) -> None:
    from claude_discord.deck_status import project_name

    voice = tmp_path / "voice-proj"
    _git("worktree", "add", "-q", "-b", "voice", str(voice), cwd=repo)
    copy = voice / ".worktrees" / "wt-110000000000000203"
    _git("worktree", "add", "-q", "-b", "c1", str(copy), cwd=repo)
    assert project_name(copy) == "voice-proj"


def test_old_session_copy_layout_shows_main_name(repo: Path, tmp_path: Path) -> None:
    from claude_discord.deck_status import project_name

    old = tmp_path / "x" / "wt-110000000000000196"
    _git("worktree", "add", "-q", "-b", "c2", str(old), cwd=repo)
    assert project_name(old) == "proj"


def test_main_checkout_in_hidden_folder_keeps_its_name(tmp_path: Path) -> None:
    from claude_discord.deck_status import project_name

    r = tmp_path / ".hid" / "r"
    r.mkdir(parents=True)
    _git("init", "-q", cwd=r)
    (r / "f").write_text("x")
    _git("add", "f", cwd=r)
    _git("commit", "-q", "-m", "x", cwd=r)
    copy = r / ".worktrees" / "wt-110000000000000252"
    _git("worktree", "add", "-q", "-b", "c3", str(copy), cwd=r)
    assert project_name(r) == "r"
    assert project_name(copy) == "r"


def test_empty_dot_git_in_subfolder_keeps_repo_name(repo: Path) -> None:
    from claude_discord.deck_status import project_name

    inner = repo / "sub"
    (inner / ".git").mkdir(parents=True)
    assert project_name(inner) == "proj"
