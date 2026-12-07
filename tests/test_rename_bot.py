"""rename_bot: move the bot folder to its new name and fix every place that names it."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from claude_discord import rename_bot as rb

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "rename_bot.py"
OLD_NAME = "ebi-agent-chat-relay"
NEW_NAME = "discord-ai-crew"


def _git(*args: str, cwd: Path) -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.invalid",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.invalid",
    }
    env.pop("GIT_DIR", None)
    env.pop("GIT_WORK_TREE", None)
    out = subprocess.run(
        ["git", *args], cwd=cwd, env=env, check=True, capture_output=True, text=True
    )
    return out.stdout


def make_home(tmp_path: Path) -> dict[str, Path]:
    """A scratch copy of everything on this machine that names the bot folder."""
    home = tmp_path / "home"
    old = home / "projects" / OLD_NAME
    data = old / "data"
    data.mkdir(parents=True)
    (old / ".env").write_text(f"CCDB_LOG_FILE={old}/logs/bot.log\nEBIBOT_WORKING_DIR={old}\n")
    venv_bin = old / ".venv" / "bin"
    venv_bin.mkdir(parents=True)
    (venv_bin / "ccdb").write_text(f"#!{old}/.venv/bin/python3\nprint('hi')\n")
    site = old / ".venv" / "lib" / "python3.12" / "site-packages"
    site.mkdir(parents=True)
    (site / "_ccdb.pth").write_text(f"{old}\n")

    with sqlite3.connect(data / "sessions.db") as db:
        db.execute("CREATE TABLE sessions (thread_id INTEGER, working_dir TEXT, summary TEXT)")
        db.execute("INSERT INTO sessions VALUES (1, ?, ?)", (str(old), f"talked about {old}"))
        db.execute("INSERT INTO sessions VALUES (2, ?, 'x')", (f"{old}/sub",))
        db.execute("INSERT INTO sessions VALUES (3, ?, 'x')", (str(home / "other"),))
        db.execute("INSERT INTO sessions VALUES (4, ?, 'x')", (f"{old}-old",))
        db.execute("CREATE TABLE settings (key TEXT, value TEXT)")
        db.execute("INSERT INTO settings VALUES ('recents', ?)", (json.dumps([str(old), "/x"]),))
    with sqlite3.connect(data / "tasks.db") as db:
        db.execute("CREATE TABLE scheduled_tasks (id INTEGER, prompt TEXT, working_dir TEXT)")
        db.execute("INSERT INTO scheduled_tasks VALUES (1, ?, ?)", (f"run {old}/x.sh", str(old)))

    _git("init", "-q", "-b", "main", cwd=old)
    (old / ".gitignore").write_text(".env\n.venv/\ndata/\n.worktrees/\n")
    _git("add", ".gitignore", cwd=old)
    _git("commit", "-q", "-m", "init", cwd=old)
    worktree = home / ".local" / "state" / "ccdb" / "wt1"
    worktree.parent.mkdir(parents=True)
    _git("worktree", "add", "-q", "-b", "wt1", str(worktree), cwd=old)
    _git("worktree", "add", "-q", "-b", "inner", str(old / ".worktrees" / "inner"), cwd=old)

    units = home / ".config" / "systemd" / "user"
    (units / "bot.service.d").mkdir(parents=True)
    (units / "bot.service").write_text(
        f"[Service]\nWorkingDirectory={old}\nExecStart={old}/.venv/bin/ccdb\n"
    )
    (units / "bot.service.d" / "x.conf").write_text(f"[Service]\nExecStartPre={old}/pre.sh\n")
    (units / "bot-health.service").write_text(f"After={OLD_NAME}.service\n")  # name, not path
    wants = units / "default.target.wants"
    wants.mkdir()
    (wants / "bot.service").symlink_to(units / "bot.service")

    slug = str(old).strip("/").replace("/", "-")
    deck = home / ".local" / "state" / "ccdb" / "deck-home" / "sessions" / slug / "s1"
    deck.mkdir(parents=True)
    (deck / "state.json").write_text(json.dumps({"projectDir": str(old), "key": slug}))

    local_bin = home / ".local" / "bin"
    local_bin.mkdir(parents=True)
    (local_bin / "botctl").write_text(f"#!/bin/sh\ncd {old} && exec .venv/bin/ccdb\n")
    (local_bin / "ccdb").symlink_to(venv_bin / "ccdb")

    (home / "AGENTS.md").write_text(
        f"Inbox: {old}/.planning/inbox.md\nAlso ~/projects/{OLD_NAME}\n"
    )
    skill = home / ".agents" / "skills" / "ultraplan"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(f"Bot lives in {old}.\n")
    archived = home / ".agents" / "skills" / ".versions" / "ultraplan-1.0.0"
    archived.mkdir(parents=True)
    (archived / "SKILL.md").write_text(f"Bot lives in {old}.\n")
    (home / ".claude").mkdir()
    (home / ".claude" / "skills").symlink_to(home / ".agents" / "skills")
    unrelated = home / "notes.md"
    unrelated.write_text(f"{old}\n")  # not a place we manage

    crontab = tmp_path / "crontab.txt"
    crontab.write_text(f"0 3 * * * {old}/scripts/nightly.sh\n15 * * * * echo keep\n")
    return {
        "home": home,
        "old": old,
        "new": home / "projects" / NEW_NAME,
        "worktree": worktree,
        "crontab": crontab,
        "deck_sessions": deck.parent.parent,
        "slug": Path(slug),
    }


def args_for(p: dict[str, Path], *extra: str) -> list[str]:
    return [
        "--home",
        str(p["home"]),
        "--old",
        str(p["old"]),
        "--new",
        str(p["new"]),
        "--crontab-file",
        str(p["crontab"]),
        *extra,
    ]


def snapshot(root: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for path in sorted(root.rglob("*")):
        if ".git" in path.parts:
            continue
        if path.is_symlink():
            out[str(path)] = ("link", os.readlink(path))
        elif path.is_file():
            out[str(path)] = path.read_bytes()
    return out


def rows(db: Path, sql: str) -> list[tuple[Any, ...]]:
    with sqlite3.connect(db) as conn:
        return conn.execute(sql).fetchall()


def test_dry_run_lists_every_place_and_changes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = make_home(tmp_path)
    before = snapshot(tmp_path)

    assert rb.main(args_for(p, "--dry-run")) == 0

    out = capsys.readouterr().out
    assert snapshot(tmp_path) == before
    assert not p["new"].exists()
    assert "**Dry run" in out
    for needle in [
        "move folder",
        "symlink",
        "bot.service",
        "x.conf",
        ".env",
        "tasks.db",
        "sessions.db",
        "deck tab",
        "wt1",
        "inner",
        "botctl",
        ".local/bin/ccdb",
        "crontab",
        "AGENTS.md",
        "ultraplan/SKILL.md",
        ".venv/bin/ccdb",
        "_ccdb.pth",
        "Discord name",
    ]:
        assert needle in out, needle
    assert "bot-health.service" not in out
    assert ".versions" not in out
    assert "notes.md" not in out


def test_real_run_moves_rewrites_and_leaves_symlink(tmp_path: Path) -> None:
    p = make_home(tmp_path)
    old, new, home = p["old"], p["new"], p["home"]
    unrelated_before = (home / "notes.md").read_text()

    assert rb.main(args_for(p)) == 0

    assert old.is_symlink() and old.resolve() == new.resolve()
    assert (new / ".env").read_text().count(str(new)) == 2
    assert str(old) not in (new / ".env").read_text()
    assert (new / ".venv" / "bin" / "ccdb").read_text().startswith(f"#!{new}/.venv/bin/python3")
    pth = new / ".venv" / "lib" / "python3.12" / "site-packages" / "_ccdb.pth"
    assert pth.read_text() == f"{new}\n"

    sessions = dict(
        rows(new / "data" / "sessions.db", "SELECT thread_id, working_dir FROM sessions")
    )
    assert sessions == {1: str(new), 2: f"{new}/sub", 3: str(home / "other"), 4: f"{old}-old"}
    summary = rows(new / "data" / "sessions.db", "SELECT summary FROM sessions WHERE thread_id=1")
    assert summary == [(f"talked about {old}",)]  # history stays as it was
    assert json.loads(rows(new / "data" / "sessions.db", "SELECT value FROM settings")[0][0]) == [
        str(new),
        "/x",
    ]
    assert rows(new / "data" / "tasks.db", "SELECT prompt, working_dir FROM scheduled_tasks") == [
        (f"run {new}/x.sh", str(new))
    ]

    units = home / ".config" / "systemd" / "user"
    assert f"WorkingDirectory={new}\n" in (units / "bot.service").read_text()
    assert str(old) not in (units / "bot.service").read_text()
    assert f"{new}/pre.sh" in (units / "bot.service.d" / "x.conf").read_text()
    assert (units / "bot-health.service").read_text() == f"After={OLD_NAME}.service\n"
    assert (units / "default.target.wants" / "bot.service").is_symlink()

    new_slug = str(new).strip("/").replace("/", "-")
    deck_old = p["deck_sessions"] / p["slug"].name
    deck_new = p["deck_sessions"] / new_slug
    assert not deck_old.exists() and deck_new.is_dir()
    state = json.loads((deck_new / "s1" / "state.json").read_text())
    assert state == {"projectDir": str(new), "key": new_slug}

    wt_git = (p["worktree"] / ".git").read_text()
    assert str(new) in wt_git and str(old) not in wt_git
    assert _git("status", "--short", cwd=p["worktree"]) == ""
    inner = new / ".worktrees" / "inner"
    assert str(old) not in (inner / ".git").read_text()
    assert str(old) not in (new / ".git" / "worktrees" / "inner" / "gitdir").read_text()
    old.unlink()  # without the safety symlink, both worktrees still work
    assert _git("status", "--short", cwd=inner) == ""
    assert _git("status", "--short", cwd=p["worktree"]) == ""
    listed = _git("worktree", "list", "--porcelain", cwd=new)
    assert str(old) not in listed
    old.symlink_to(new)

    assert str(new) in (home / ".local" / "bin" / "botctl").read_text()
    assert os.readlink(home / ".local" / "bin" / "ccdb") == str(new / ".venv" / "bin" / "ccdb")
    agents = (home / "AGENTS.md").read_text()
    assert f"{new}/.planning/inbox.md" in agents and f"~/projects/{NEW_NAME}" in agents
    assert str(new) in (home / ".agents" / "skills" / "ultraplan" / "SKILL.md").read_text()
    archived = home / ".agents" / "skills" / ".versions" / "ultraplan-1.0.0" / "SKILL.md"
    assert str(old) in archived.read_text()
    assert (home / "notes.md").read_text() == unrelated_before
    assert p["crontab"].read_text() == f"0 3 * * * {new}/scripts/nightly.sh\n15 * * * * echo keep\n"

    # The old path still works for anything not yet updated.
    assert (old / ".env").read_text() == (new / ".env").read_text()


def test_backup_and_undo_put_everything_back(tmp_path: Path) -> None:
    p = make_home(tmp_path)
    before = snapshot(tmp_path)
    assert rb.main(args_for(p)) == 0
    backups = sorted((p["home"] / ".local" / "state" / "ccdb").glob("rename-backup-*"))
    assert len(backups) == 1

    assert rb.main([*args_for(p), "--undo", str(backups[0])]) == 0

    assert not p["new"].exists()
    assert p["old"].is_dir() and not p["old"].is_symlink()
    after = {k: v for k, v in snapshot(tmp_path).items() if "rename-backup-" not in k}
    db_keys = {k for k in before if k.endswith(".db")}
    assert {k: v for k, v in after.items() if k not in db_keys} == {
        k: v for k, v in before.items() if k not in db_keys
    }
    assert rows(p["old"] / "data" / "tasks.db", "SELECT working_dir FROM scheduled_tasks") == [
        (str(p["old"]),)
    ]
    assert _git("status", "--short", cwd=p["worktree"]) == ""


def test_refuses_when_new_folder_exists_or_old_missing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = make_home(tmp_path)
    p["new"].mkdir()
    before = snapshot(tmp_path)
    assert rb.main(args_for(p)) == 1
    assert snapshot(tmp_path) == before
    assert "already exists" in capsys.readouterr().out

    p["new"].rmdir()
    assert rb.main(args_for(p)) == 0
    assert rb.main(args_for(p)) == 1  # second run: old is now a symlink
    assert "already moved" in capsys.readouterr().out


def test_scratch_home_never_calls_discord_or_systemctl(tmp_path: Path) -> None:
    p = make_home(tmp_path)
    calls: list[Any] = []

    def run(argv: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        calls.append(argv)
        return subprocess.run(argv, **_kw)  # noqa: S603 - test passthrough for git

    def opener(*a: Any, **k: Any) -> Any:
        raise AssertionError("must not call Discord")

    assert rb.main(args_for(p), run=run, opener=opener) == 0
    assert all(c[0] == "git" for c in calls), calls


def test_real_home_sets_discord_name_and_reloads_systemd(tmp_path: Path) -> None:
    p = make_home(tmp_path)
    (p["old"] / ".env").write_text("DISCORD_BOT_TOKEN=abc123\n")
    calls: list[list[str]] = []
    requests: list[Any] = []

    def run(argv: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        calls.append(argv)
        if argv[0] == "git":
            return subprocess.run(argv, **kw)  # noqa: S603
        return subprocess.CompletedProcess(argv, 0, "", "")

    class Resp:
        status = 200

        def __init__(self, body: bytes) -> None:
            self.body = body

        def __enter__(self) -> Resp:
            return self

        def __exit__(self, *a: Any) -> None:
            return None

        def read(self) -> bytes:
            return self.body

    def opener(req: Any, timeout: float = 0) -> Resp:
        requests.append(req)
        if req.get_method() == "GET":
            return Resp(json.dumps([{"id": "111", "name": "Casey"}]).encode())
        return Resp(b"{}")

    code = rb.main(args_for(p, "--real-home"), run=run, opener=opener)

    assert code == 0
    assert ["systemctl", "--user", "daemon-reload"] in calls
    # Usernames may not contain the word "Discord", so the name is set as the
    # bot's nickname in each server it is in, which is what people see.
    assert [r.get_method() for r in requests] == ["GET", "PATCH"]
    assert requests[0].full_url.endswith("/users/@me/guilds")
    req = requests[1]
    assert req.full_url.endswith("/guilds/111/members/@me")
    assert json.loads(req.data) == {"nick": "My Discord Bot"}
    assert req.get_header("Authorization") == "Bot abc123"


def test_discord_failure_is_reported_not_hidden(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = make_home(tmp_path)
    (p["old"] / ".env").write_text("DISCORD_BOT_TOKEN=abc123\n")

    def run(argv: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        if argv[0] == "git":
            return subprocess.run(argv, **kw)  # noqa: S603
        return subprocess.CompletedProcess(argv, 0, "", "")

    def opener(req: Any, timeout: float = 0) -> Any:
        raise OSError("rate limited")

    assert rb.main(args_for(p, "--real-home"), run=run, opener=opener) == 2
    out = capsys.readouterr().out
    assert "rate limited" in out
    assert "abc123" not in out
    assert p["old"].is_symlink()  # the move itself still finished


def test_script_runs_with_plain_python(tmp_path: Path) -> None:
    p = make_home(tmp_path)
    out = subprocess.run(
        [sys.executable, str(SCRIPT), *args_for(p, "--dry-run")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "move folder" in out.stdout


def test_linked_skill_folders_are_listed_and_rewritten(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = make_home(tmp_path)
    elsewhere = tmp_path / "other-project" / "skills" / "linked-skill"
    elsewhere.mkdir(parents=True)
    (elsewhere / "SKILL.md").write_text(f"See {p['old']}/docs.\n")
    (p["home"] / ".agents" / "skills" / "linked-skill").symlink_to(elsewhere)

    assert rb.main(args_for(p, "--dry-run")) == 0
    assert "linked-skill/SKILL.md" in capsys.readouterr().out

    assert rb.main(args_for(p)) == 0
    assert (elsewhere / "SKILL.md").read_text() == f"See {p['new']}/docs.\n"


def test_existing_new_deck_tab_stops_before_anything_moves(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = make_home(tmp_path)
    taken = p["deck_sessions"] / str(p["new"]).strip("/").replace("/", "-") / "s9"
    taken.mkdir(parents=True)
    (taken / "state.json").write_text("{}")
    before = snapshot(tmp_path)

    assert rb.main(args_for(p, "--dry-run")) == 1
    assert rb.main(args_for(p)) == 1

    assert snapshot(tmp_path) == before
    assert p["old"].is_dir() and not p["old"].is_symlink()
    out = capsys.readouterr().out
    assert "deck tab" in out.lower() and "already exists" in out


def test_failed_systemd_reload_is_reported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = make_home(tmp_path)

    def run(argv: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        if argv[0] == "git":
            return subprocess.run(argv, **kw)  # noqa: S603
        return subprocess.CompletedProcess(argv, 1, "", "Failed to connect to bus")

    assert rb.main(args_for(p, "--real-home", "--skip-discord"), run=run) == 2
    out = capsys.readouterr().out
    assert "systemd reload failed" in out and "Failed to connect to bus" in out

    backup = next((p["home"] / ".local" / "state" / "ccdb").glob("rename-backup-*"))
    undo_args = [*args_for(p, "--real-home", "--skip-discord"), "--undo", str(backup)]
    assert rb.main(undo_args, run=run) == 2
    assert "systemd reload failed" in capsys.readouterr().out
    assert p["old"].is_dir() and not p["old"].is_symlink()


def test_linked_env_and_unit_files_get_their_contents_rewritten(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = make_home(tmp_path)
    old, new, home = p["old"], p["new"], p["home"]
    shared_env = home / "bot.env"
    shared_env.write_text(f"EBIBOT_WORKING_DIR={old}\n")
    (old / ".env").unlink()
    (old / ".env").symlink_to(shared_env)
    services = old / "services"
    services.mkdir()
    (services / "linked.service").write_text(
        f"[Service]\nWorkingDirectory={old}\nExecStart={old}/run.sh\n"
    )
    units = home / ".config" / "systemd" / "user"
    (units / "linked.service").symlink_to(services / "linked.service")

    assert rb.main(args_for(p, "--dry-run")) == 0
    out = capsys.readouterr().out
    assert "bot.env" in out
    assert "services/linked.service" in out

    assert rb.main(args_for(p)) == 0
    assert shared_env.read_text() == f"EBIBOT_WORKING_DIR={new}\n"
    assert os.readlink(units / "linked.service") == str(services / "linked.service").replace(
        str(old), str(new)
    )
    unit_text = (units / "linked.service").read_text()
    assert f"WorkingDirectory={new}\n" in unit_text and f"ExecStart={new}/run.sh" in unit_text
    assert str(old) not in unit_text


def test_unreadable_database_is_reported_and_stops_the_move(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = make_home(tmp_path)
    (p["old"] / "data" / "tasks.db").write_bytes(b"this is not a database" * 100)
    before = snapshot(tmp_path)

    assert rb.main(args_for(p, "--dry-run")) == 2
    out = capsys.readouterr().out
    assert "tasks.db" in out and "could not be read" in out

    assert rb.main(args_for(p)) == 1
    out = capsys.readouterr().out
    assert "tasks.db" in out and "Nothing was changed" in out
    assert snapshot(tmp_path) == before
    assert p["old"].is_dir() and not p["old"].is_symlink()


def test_missing_tables_are_fine(tmp_path: Path) -> None:
    p = make_home(tmp_path)  # no project_catalog_metadata table in the fake sessions.db
    assert rb.main(args_for(p, "--dry-run")) == 0


def _passthrough_git(calls: list[list[str]]) -> Any:
    def run(argv: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        calls.append(argv)
        if argv[0] == "git":
            return subprocess.run(argv, **kw)  # noqa: S603
        return subprocess.CompletedProcess(argv, 0, "", "")

    return run


def test_linked_dropin_folder_is_listed_and_rewritten(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = make_home(tmp_path)
    shared = p["home"] / "shared-dropins"
    shared.mkdir()
    (shared / "override.conf").write_text(f"[Service]\nWorkingDirectory={p['old']}\n")
    units = p["home"] / ".config" / "systemd" / "user"
    (units / "extra.service.d").symlink_to(shared)

    assert rb.main(args_for(p, "--dry-run")) == 0
    assert "override.conf" in capsys.readouterr().out

    calls: list[list[str]] = []
    assert rb.main(args_for(p, "--real-home", "--skip-discord"), run=_passthrough_git(calls)) == 0
    assert (shared / "override.conf").read_text() == f"[Service]\nWorkingDirectory={p['new']}\n"
    assert ["systemctl", "--user", "daemon-reload"] in calls


def test_reload_runs_when_only_a_linked_unit_changed(tmp_path: Path) -> None:
    p = make_home(tmp_path)
    units = p["home"] / ".config" / "systemd" / "user"
    shutil.rmtree(units)
    units.mkdir(parents=True)
    outside = p["home"] / "unit-files" / "bot.service"
    outside.parent.mkdir()
    outside.write_text(f"[Service]\nWorkingDirectory={p['old']}\n")
    (units / "bot.service").symlink_to(outside)

    calls: list[list[str]] = []
    assert rb.main(args_for(p, "--real-home", "--skip-discord"), run=_passthrough_git(calls)) == 0
    assert outside.read_text() == f"[Service]\nWorkingDirectory={p['new']}\n"
    assert ["systemctl", "--user", "daemon-reload"] in calls


def test_relative_links_into_the_bot_folder_are_re_pointed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = make_home(tmp_path)
    old, new, home = p["old"], p["new"], p["home"]
    local_bin = home / ".local" / "bin"
    rel_bin = local_bin / "relative-bot"
    rel_bin.symlink_to(f"../../projects/{OLD_NAME}/.venv/bin/ccdb")
    services = old / "services"
    services.mkdir()
    (services / "rel.service").write_text(f"[Service]\nWorkingDirectory={old}\n")
    units = home / ".config" / "systemd" / "user"
    rel_unit = units / "rel.service"
    rel_unit.symlink_to(f"../../../projects/{OLD_NAME}/services/rel.service")
    # A relative link inside the bot folder moves with it and is left alone.
    (old / ".venv" / "bin" / "ccdb-alias").symlink_to("ccdb")

    assert rb.main(args_for(p, "--dry-run")) == 0
    out = capsys.readouterr().out
    assert "relative-bot" in out and "re-point ~/.config/systemd/user/rel.service" in out
    assert "ccdb-alias" not in out

    assert rb.main(args_for(p)) == 0
    old.unlink()  # prove the links no longer need the safety symlink
    assert os.readlink(rel_bin) == f"../../projects/{NEW_NAME}/.venv/bin/ccdb"
    assert rel_bin.resolve() == (new / ".venv" / "bin" / "ccdb").resolve()
    assert os.readlink(rel_unit) == f"../../../projects/{NEW_NAME}/services/rel.service"
    assert f"WorkingDirectory={new}" in rel_unit.read_text()
    assert os.readlink(new / ".venv" / "bin" / "ccdb-alias") == "ccdb"


@pytest.mark.parametrize("relative", [False, True])
def test_top_level_links_into_the_bot_folder_are_re_pointed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], relative: bool
) -> None:
    p = make_home(tmp_path)
    old, new, home = p["old"], p["new"], p["home"]
    # ~/AGENTS.md, the skills folder and ~/.local/bin all live inside the bot folder.
    (old / "home-rules").mkdir()
    (old / "home-rules" / "AGENTS.md").write_text((home / "AGENTS.md").read_text())
    (home / "AGENTS.md").unlink()
    shutil.move(home / ".agents" / "skills", old / "skills")
    shutil.move(home / ".local" / "bin", old / "bin")
    units = home / ".config" / "systemd" / "user"
    shutil.move(units, old / "units")

    def link(at: Path, target: Path) -> None:
        at.symlink_to(os.path.relpath(target, at.parent) if relative else target)

    link(home / "AGENTS.md", old / "home-rules" / "AGENTS.md")
    link(home / ".agents" / "skills", old / "skills")
    link(home / ".local" / "bin", old / "bin")
    link(units, old / "units")

    assert rb.main(args_for(p, "--dry-run")) == 0
    out = capsys.readouterr().out
    assert "re-point ~/AGENTS.md" in out
    assert "re-point ~/.agents/skills" in out
    assert "re-point ~/.local/bin" in out
    assert "re-point ~/.config/systemd/user" in out
    assert "home-rules/AGENTS.md" in out  # its contents are still fixed too

    assert rb.main(args_for(p)) == 0
    old.unlink()  # prove nothing still needs the safety symlink
    for at in (home / "AGENTS.md", home / ".agents" / "skills", home / ".local" / "bin", units):
        assert at.is_symlink()  # kept as a link
        assert OLD_NAME not in os.readlink(at)
        assert at.exists()
    assert str(new) in (home / "AGENTS.md").read_text()
    assert str(old) not in (home / "AGENTS.md").read_text()
    assert str(new) in (home / ".claude" / "skills" / "ultraplan" / "SKILL.md").read_text()
    assert f"WorkingDirectory={new}" in (units / "bot.service").read_text()


def test_scripts_in_local_bin_subfolders_are_rewritten(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = make_home(tmp_path)
    helper = p["home"] / ".local" / "bin" / "helpers" / "restart-bot"
    helper.parent.mkdir()
    helper.write_text(f"#!/bin/sh\ncd {p['old']} && make restart\n")

    assert rb.main(args_for(p, "--dry-run")) == 0
    assert "helpers/restart-bot" in capsys.readouterr().out

    assert rb.main(args_for(p)) == 0
    assert helper.read_text() == f"#!/bin/sh\ncd {p['new']} && make restart\n"


def test_linked_deck_state_keeps_key_and_folder_together(tmp_path: Path) -> None:
    p = make_home(tmp_path)
    tab_state = p["deck_sessions"] / p["slug"].name / "s1" / "state.json"
    elsewhere = tmp_path / "deck-store" / "state.json"
    elsewhere.parent.mkdir()
    shutil.move(tab_state, elsewhere)
    tab_state.symlink_to(elsewhere)

    assert rb.main(args_for(p)) == 0

    new_slug = str(p["new"]).strip("/").replace("/", "-")
    state = json.loads(elsewhere.read_text())
    assert state == {"projectDir": str(p["new"]), "key": new_slug}
    assert (p["deck_sessions"] / new_slug / "s1" / "state.json").resolve() == elsewhere


def test_safety_net_stops_on_a_leftover_the_scanner_misses(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    p = make_home(tmp_path)
    # Switch off the up-front check so the after-run net is what gets tested.
    monkeypatch.setattr(rb, "uncovered", lambda *a, **k: [])
    units = p["home"] / ".config" / "systemd" / "user"
    # Not valid UTF-8, so the careful rewriter skips it; the final search must not.
    odd = units / "odd.service"
    odd.write_bytes(b"# caf\xe9\n[Service]\nWorkingDirectory=" + str(p["old"]).encode() + b"\n")

    assert rb.main(args_for(p)) == 3

    out = capsys.readouterr().out
    assert "still name the old folder" in out
    assert "odd.service" in out
    assert "Undo:" in out
    assert "changes done" not in out
    assert p["old"].is_symlink()  # moved, and the safety symlink keeps it working


def test_safety_net_is_quiet_after_a_clean_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = make_home(tmp_path)
    assert rb.main(args_for(p)) == 0
    out = capsys.readouterr().out
    assert "still name the old folder" not in out
    assert "Nothing names the old folder any more" in out


def test_linked_deck_session_folder_is_followed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = make_home(tmp_path)
    tab = p["deck_sessions"] / p["slug"].name
    external = tmp_path / "deck-store" / "s1"
    external.parent.mkdir()
    shutil.move(tab / "s1", external)
    (tab / "s1").symlink_to(external)

    assert rb.main(args_for(p, "--dry-run")) == 0
    assert "deck-store/s1/state.json" in capsys.readouterr().out

    assert rb.main(args_for(p)) == 0
    new_slug = str(p["new"]).strip("/").replace("/", "-")
    state = json.loads((external / "state.json").read_text())
    assert state == {"projectDir": str(p["new"]), "key": new_slug}
    assert (p["deck_sessions"] / new_slug / "s1" / "state.json").exists()


@pytest.mark.parametrize("relative", [False, True])
def test_links_inside_the_deck_tab_survive_the_tab_rename(tmp_path: Path, relative: bool) -> None:
    p = make_home(tmp_path)
    s1 = p["deck_sessions"] / p["slug"].name / "s1"
    shutil.move(s1 / "state.json", s1 / "actual.json")
    (s1 / "state.json").symlink_to("actual.json" if relative else s1 / "actual.json")

    assert rb.main(args_for(p)) == 0

    new_slug = str(p["new"]).strip("/").replace("/", "-")
    state_link = p["deck_sessions"] / new_slug / "s1" / "state.json"
    assert state_link.is_symlink() and state_link.exists()
    assert json.loads(state_link.read_text()) == {"projectDir": str(p["new"]), "key": new_slug}


def test_safety_net_flags_a_link_the_run_broke_but_not_old_broken_ones(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    p = make_home(tmp_path)
    local_bin = p["home"] / ".local" / "bin"
    (local_bin / "long-gone").symlink_to(tmp_path / "missing-tool")  # broken before the run
    s1 = p["deck_sessions"] / p["slug"].name / "s1"
    shutil.move(s1 / "state.json", s1 / "actual.json")
    (s1 / "state.json").symlink_to(s1 / "actual.json")
    # Simulate a link-fixing gap so the run itself leaves this link dangling.
    monkeypatch.setattr(rb, "_new_link_target", lambda *a, **k: None)

    assert rb.main(args_for(p)) == 3

    out = capsys.readouterr().out
    assert "still name the old folder" in out or "broken" in out
    assert "state.json" in out
    assert "long-gone" not in out
    assert "Nothing names the old folder any more" not in out


def _odd_service(p: dict[str, Path]) -> Path:
    odd = p["home"] / ".config" / "systemd" / "user" / "odd.service"
    odd.write_bytes(b"# caf\xe9\n[Service]\nWorkingDirectory=" + str(p["old"]).encode() + b"\n")
    return odd


def test_dry_run_warns_about_what_it_cannot_fix_and_real_run_stops_first(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = make_home(tmp_path)
    _odd_service(p)
    before = snapshot(tmp_path)

    assert rb.main(args_for(p, "--dry-run")) == 2
    out = capsys.readouterr().out
    assert "odd.service" in out and "can't fix" in out

    assert rb.main(args_for(p)) == 1
    out = capsys.readouterr().out
    assert "odd.service" in out and "Nothing was changed" in out
    assert snapshot(tmp_path) == before
    assert p["old"].is_dir() and not p["old"].is_symlink()


@pytest.mark.parametrize("relative", [False, True])
def test_linked_deck_tab_folder_is_re_pointed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], relative: bool
) -> None:
    p = make_home(tmp_path)
    old, new = p["old"], p["new"]
    tab = p["deck_sessions"] / p["slug"].name
    store = old / "deck-tab-store"
    shutil.move(tab, store)
    tab.symlink_to(os.path.relpath(store, tab.parent) if relative else store)

    assert rb.main(args_for(p, "--dry-run")) == 0
    out = capsys.readouterr().out
    assert f"re-point ~/.local/state/ccdb/deck-home/sessions/{tab.name}" in out

    assert rb.main(args_for(p)) == 0
    new_slug = str(new).strip("/").replace("/", "-")
    new_tab = p["deck_sessions"] / new_slug
    assert new_tab.is_symlink() and OLD_NAME not in os.readlink(new_tab)
    old.unlink()  # works without the safety symlink
    state = json.loads((new_tab / "s1" / "state.json").read_text())
    assert state == {"projectDir": str(new), "key": new_slug}
