"""Ultrabuild: parallel parts, a separate check per part, merges, budget, alerts."""

from __future__ import annotations

import os
import subprocess
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiohttp.test_utils import TestClient, TestServer

from claude_discord.ext.ultrabuild_api import DiscordBuildBridge
from claude_discord.ultrabuild import (
    Build,
    MergeResult,
    PartState,
    UltrabuildConfig,
    UltrabuildEngine,
    parse_build_request,
)
from claude_discord.ultrabuild_git import GitOps

PLANNING = 900


class MemStore:
    def __init__(self) -> None:
        self.data: dict[str, str] = {}

    async def get(self, key: str, *, default: str | None = None) -> str | None:
        return self.data.get(key, default)

    async def set(self, key: str, value: str) -> None:
        self.data[key] = value


class FakeBridge:
    def __init__(self) -> None:
        self.next_id = 1000
        self.sessions: list[dict[str, Any]] = []
        self.messages: list[tuple[int, str]] = []
        self.closed: list[int] = []
        self.notices: list[tuple[int, str]] = []
        self.alerts: list[tuple[str, int | None]] = []
        self.jog: list[tuple[int, str]] = []
        self.alerts_channel = True

    async def start_session(
        self, *, build: Build, title: str, prompt: str, working_dir: str, backend: str, model: str
    ) -> int:
        self.next_id += 1
        self.sessions.append(
            dict(
                id=self.next_id,
                title=title,
                prompt=prompt,
                working_dir=working_dir,
                backend=backend,
                model=model,
            )
        )
        return self.next_id

    async def message_session(self, thread_id: int, prompt: str) -> None:
        self.messages.append((thread_id, prompt))

    async def close_session(self, thread_id: int, wrap_up: str) -> None:
        self.closed.append(thread_id)

    async def notice(self, thread_id: int, text: str) -> None:
        self.notices.append((thread_id, text))

    async def alert(self, text: str, *, user_id: int | None) -> bool:
        if not self.alerts_channel:
            return False
        self.alerts.append((text, user_id))
        return True

    async def set_jog(self, thread_id: int, now: str) -> None:
        self.jog.append((thread_id, now))

    def by_title(self, prefix: str) -> list[dict[str, Any]]:
        return [s for s in self.sessions if s["title"].startswith(prefix)]


class FakeGit:
    def __init__(self) -> None:
        self.worktrees: list[tuple[str, str]] = []
        self.merged: list[str] = []
        self.conflicts: set[str] = set()
        self.not_landed = False

    def resolve_base(self, project_dir: str, base: str) -> str:
        return "a" * 40

    def add_worktree(self, project_dir: str, branch: str, path: str, start: str) -> None:
        self.worktrees.append((branch, path))

    def merge(self, worktree: str, branch: str, ref: str) -> MergeResult:
        if branch in self.conflicts:
            return MergeResult(ok=False, detail="CONFLICT (content): Merge conflict in app.py")
        self.merged.append(branch)
        return MergeResult(ok=True)

    def is_merged(self, worktree: str, ref: str) -> bool:
        return not self.not_landed


def config(tmp_path: Path, **kw: Any) -> UltrabuildConfig:
    base = dict(
        enabled=True,
        worktree_root=str(tmp_path / "wt"),
        checker_backend="codex",
        checker_model="gpt-5",
    )
    base.update(kw)
    return UltrabuildConfig(**base)


def plan(tmp_path: Path, **kw: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "title": "Booking page",
        "project_dir": str(tmp_path),
        "planning_thread_id": str(PLANNING),
        "user_id": "488",
        "parts": [
            {
                "name": "form",
                "goal": "Booking form",
                "cards": ["q1 A: one page"],
                "works_when": ["the form saves a booking"],
            },
            {"name": "texts", "goal": "Text the owner", "works_when": ["a booking sends a text"]},
            {"name": "admin", "goal": "Admin list", "works_when": ["The owner sees bookings"]},
        ],
    }
    body.update(kw)
    return body


@pytest.fixture
def parts() -> tuple[FakeBridge, FakeGit, MemStore]:
    return FakeBridge(), FakeGit(), MemStore()


def engine_for(
    tmp_path: Path, parts: tuple[FakeBridge, FakeGit, MemStore], **kw: Any
) -> UltrabuildEngine:
    bridge, git, store = parts
    return UltrabuildEngine(store, bridge, git, config(tmp_path, **kw))


def tid(build: dict[str, Any], name: str, field: str = "thread_id") -> str:
    part = next(p for p in build["parts"] if p["name"] == name)
    return str(part[field])


async def tok(engine: UltrabuildEngine, build_id: str, name: str, field: str = "token") -> str:
    build = await engine.load(build_id)
    assert build is not None
    part = build.part(name)
    assert part is not None
    return str(getattr(part, field))


async def built(engine: UltrabuildEngine, build_id: str, name: str, thread: str) -> Any:
    return await engine.report(
        build_id,
        {
            "part": name,
            "kind": "built",
            "thread_id": thread,
            "token": await tok(engine, build_id, name),
            "proof": "abc1234 make test -> 12 passed",
        },
    )


async def check(
    engine: UltrabuildEngine, build_id: str, name: str, thread: str, verdict: str = "pass"
) -> Any:
    return await engine.report(
        build_id,
        {
            "part": name,
            "kind": "check",
            "thread_id": thread,
            "token": await tok(engine, build_id, name, "check_token"),
            "verdict": verdict,
            "findings": "" if verdict == "pass" else "the text is never sent",
            "proof": "make test -> 12 passed; tried an empty form",
        },
    )


# -- the works-when: a small 3-part plan ------------------------------------


@pytest.mark.asyncio
async def test_three_part_plan_builds_in_parallel_checked_and_alerts(
    tmp_path: Path, parts: tuple[FakeBridge, FakeGit, MemStore]
) -> None:
    bridge, git, _ = parts
    engine = engine_for(tmp_path, parts)
    status, out = await engine.start(plan(tmp_path))
    assert status == 201
    build = out["build"]

    # A clear "build started" notice in the planning session.
    assert bridge.notices[0][0] == PLANNING
    assert "Build started: Booking page" in bridge.notices[0][1]
    # All three parts run at once, each in its own worktree, on the set AI.
    builders = bridge.by_title("build ")
    assert [s["title"].split()[1] for s in builders] == ["form", "texts", "admin"]
    assert len({s["working_dir"] for s in builders}) == 3
    assert {(s["backend"], s["model"]) for s in builders} == {("claude", "opus")}
    assert "the form saves a booking" in builders[0]["prompt"]
    assert "q1 A: one page" in builders[0]["prompt"]
    assert "Never ask the owner" in builders[0]["prompt"]

    for name in ("form", "texts", "admin"):
        status, out = await built(engine, build["id"], name, tid(build, name))
        assert status == 200
        build = out["build"]
    # Each part is checked by a separate session on a different AI.
    checkers = bridge.by_title("check ")
    assert len(checkers) == 3
    assert {(s["backend"], s["model"]) for s in checkers} == {("codex", "gpt-5")}
    assert "You did not build it" in checkers[0]["prompt"]
    assert not bridge.alerts  # nothing counts before its check

    for name in ("form", "texts", "admin"):
        status, out = await check(engine, build["id"], name, tid(build, name, "check_thread_id"))
        assert status == 200
        build = out["build"]

    assert build["state"] == "finished"
    assert git.merged == [p["branch"] for p in build["parts"]]
    # Finished: one Alerts ping (mentioning Casey) and the Jog line.
    assert len(bridge.alerts) == 1
    assert "finished" in bridge.alerts[0][0] and bridge.alerts[0][1] == 488
    assert bridge.jog[-1] == (
        PLANNING,
        "Build Booking page finished: all 3 parts built and checked.",
    )
    # The planning session is woken to finish up; client work is never put live.
    assert bridge.messages[-1][0] == PLANNING
    assert "needs the owner's own yes" in bridge.messages[-1][1]
    # Builder and checker sessions are closed by the build.
    assert len(bridge.closed) == 6


# -- checks -------------------------------------------------------------------


@pytest.mark.asyncio
async def test_builder_cannot_report_its_own_check(
    tmp_path: Path, parts: tuple[FakeBridge, FakeGit, MemStore]
) -> None:
    engine = engine_for(tmp_path, parts)
    _, out = await engine.start(plan(tmp_path))
    build = out["build"]
    _, out = await built(engine, build["id"], "form", tid(build, "form"))
    status, err = await check(engine, build["id"], "form", tid(build, "form"))
    assert status == 403
    assert "checker" in err["error"]
    # Even naming the checker's thread (shown by GET) needs the checker's own token.
    spoof = {
        "part": "form",
        "kind": "check",
        "verdict": "pass",
        "proof": "trust me",
        "thread_id": tid(out["build"], "form", "check_thread_id"),
        "token": await tok(engine, build["id"], "form"),
    }
    status, _ = await engine.report(build["id"], spoof)
    assert status == 403


@pytest.mark.asyncio
async def test_failed_check_goes_back_then_stops_after_max_rounds(
    tmp_path: Path, parts: tuple[FakeBridge, FakeGit, MemStore]
) -> None:
    bridge, _, _ = parts
    engine = engine_for(tmp_path, parts, max_check_rounds=2)
    _, out = await engine.start(plan(tmp_path))
    build = out["build"]
    form = tid(build, "form")
    _, out = await built(engine, build["id"], "form", form)
    _, out = await check(
        engine, build["id"], "form", tid(out["build"], "form", "check_thread_id"), "fail"
    )
    part = next(p for p in out["build"]["parts"] if p["name"] == "form")
    assert part["state"] == PartState.BUILDING
    assert bridge.messages[-1][0] == int(form)
    assert "the text is never sent" in bridge.messages[-1][1]
    # Round two: a fresh checker, fails again -> only this part stops.
    _, out = await built(engine, build["id"], "form", form)
    assert len(bridge.by_title("check form")) == 2
    _, out = await check(
        engine, build["id"], "form", tid(out["build"], "form", "check_thread_id"), "fail"
    )
    states = {p["name"]: p["state"] for p in out["build"]["parts"]}
    assert states == {"form": "stopped", "texts": "building", "admin": "building"}
    assert out["build"]["state"] == "running"
    # No question for Casey: no Alerts ping; the planning chat fixes and resumes it.
    assert not bridge.alerts
    assert "Nothing waits on the owner" in bridge.messages[-1][1]


@pytest.mark.asyncio
async def test_pass_needs_proof(
    tmp_path: Path, parts: tuple[FakeBridge, FakeGit, MemStore]
) -> None:
    engine = engine_for(tmp_path, parts)
    _, out = await engine.start(plan(tmp_path))
    build = out["build"]
    _, out = await built(engine, build["id"], "form", tid(build, "form"))
    status, _ = await engine.report(
        build["id"],
        {
            "part": "form",
            "kind": "check",
            "verdict": "pass",
            "thread_id": tid(out["build"], "form", "check_thread_id"),
            "token": await tok(engine, build["id"], "form", "check_token"),
        },
    )
    assert status == 400


# -- surprises, budget, order, limits ----------------------------------------


@pytest.mark.asyncio
async def test_surprise_stops_only_that_part_and_is_asked_in_chat(
    tmp_path: Path, parts: tuple[FakeBridge, FakeGit, MemStore]
) -> None:
    bridge, _, _ = parts
    engine = engine_for(tmp_path, parts)
    _, out = await engine.start(plan(tmp_path))
    build = out["build"]
    status, out = await engine.report(
        build["id"],
        {
            "part": "texts",
            "kind": "surprise",
            "thread_id": tid(build, "texts"),
            "token": await tok(engine, build["id"], "texts"),
            "summary": "the text service costs money",
            "cards": ["Texts cost 1 cent each: A pay, B email instead, C skip texts"],
        },
    )
    assert status == 200
    states = {p["name"]: p["state"] for p in out["build"]["parts"]}
    assert states["texts"] == "stopped" and states["form"] == "building"
    wake = bridge.messages[-1]
    assert wake[0] == PLANNING and "Texts cost 1 cent each" in wake[1]
    assert "urgent" in wake[1] and "deck.py" not in wake[1]  # builds ask in chat (5 Dec)
    assert "texts needs your answer" in bridge.alerts[-1][0]

    # The others finish; the build waits (stuck) on their answer, and says so once.
    for name in ("form", "admin"):
        _, out = await built(engine, build["id"], name, tid(build, name))
        _, out = await check(engine, build["id"], name, tid(out["build"], name, "check_thread_id"))
    assert out["build"]["state"] == "stuck"
    assert sum("stuck" in a[0] for a in bridge.alerts) == 1

    # He answers: the part goes on in its own session.
    status, out = await engine.resume(build["id"], {"part": "texts", "note": "B email instead"})
    assert status == 200 and out["build"]["state"] == "running"
    assert bridge.messages[-1] == (int(tid(build, "texts")), bridge.messages[-1][1])
    assert "B email instead" in bridge.messages[-1][1]


@pytest.mark.asyncio
async def test_budget_pauses_with_a_card_then_resumes(
    tmp_path: Path, parts: tuple[FakeBridge, FakeGit, MemStore]
) -> None:
    bridge, _, _ = parts
    engine = engine_for(tmp_path, parts)
    _, out = await engine.start(plan(tmp_path, budget_runs=4))
    build = out["build"]
    assert len(bridge.by_title("build ")) == 3
    _, out = await built(engine, build["id"], "form", tid(build, "form"))  # run 4: checker
    _, out = await built(engine, build["id"], "texts", tid(build, "texts"))  # no run left
    assert out["build"]["state"] == "paused"
    assert "usage limit" in bridge.alerts[-1][0]
    assert "reached its usage limit" in bridge.messages[-1][1]
    status, out = await engine.resume(build["id"], {"budget_runs": None})
    assert status == 200 and out["build"]["state"] == "running"
    assert len(bridge.by_title("check ")) == 2


@pytest.mark.asyncio
async def test_at_most_max_parallel_and_build_order(
    tmp_path: Path, parts: tuple[FakeBridge, FakeGit, MemStore]
) -> None:
    bridge, _, _ = parts
    engine = engine_for(tmp_path, parts, max_parallel=2)
    body = plan(tmp_path)
    body["parts"].append(
        {
            "name": "launch",
            "goal": "Launch page",
            "after": ["form", "admin"],
            "works_when": ["the page links the form"],
        }
    )
    _, out = await engine.start(body)
    build = out["build"]
    assert [s["title"].split()[1] for s in bridge.by_title("build ")] == ["form", "texts"]
    _, out = await built(engine, build["id"], "form", tid(build, "form"))
    _, out = await check(engine, build["id"], "form", tid(out["build"], "form", "check_thread_id"))
    build = out["build"]
    # A seat freed: admin starts; launch still waits for admin.
    assert [s["title"].split()[1] for s in bridge.by_title("build ")] == ["form", "texts", "admin"]
    _, out = await built(engine, build["id"], "admin", tid(build, "admin"))
    _, out = await check(
        engine, build["id"], "admin", tid(out["build"], "admin", "check_thread_id")
    )
    assert bridge.by_title("build ")[-1]["title"].startswith("build launch")


@pytest.mark.asyncio
async def test_merge_conflict_goes_to_a_merge_session(
    tmp_path: Path, parts: tuple[FakeBridge, FakeGit, MemStore]
) -> None:
    bridge, git, _ = parts
    engine = engine_for(tmp_path, parts)
    _, out = await engine.start(plan(tmp_path))
    build = out["build"]
    git.conflicts.add(tid(build, "form", "branch"))
    _, out = await built(engine, build["id"], "form", tid(build, "form"))
    _, out = await check(engine, build["id"], "form", tid(out["build"], "form", "check_thread_id"))
    merge = bridge.by_title("merge form")
    assert merge and merge[0]["working_dir"].endswith("_merge")
    assert "CONFLICT" in merge[0]["prompt"]
    status, out = await engine.report(
        build["id"],
        {
            "part": "form",
            "kind": "merged",
            "thread_id": str(merge[0]["id"]),
            "token": await tok(engine, build["id"], "form", "merge_token"),
            "ok": True,
            "proof": "def5678 make test -> 20 passed",
        },
    )
    assert status == 200
    assert next(p for p in out["build"]["parts"] if p["name"] == "form")["state"] == "merged"


@pytest.mark.asyncio
async def test_same_key_does_not_start_twice(
    tmp_path: Path, parts: tuple[FakeBridge, FakeGit, MemStore]
) -> None:
    bridge, _, _ = parts
    engine = engine_for(tmp_path, parts)
    s1, out1 = await engine.start(plan(tmp_path, key="booking-q142"))
    s2, out2 = await engine.start(plan(tmp_path, key="booking-q142"))
    assert (s1, s2) == (201, 200)
    assert out1["build"]["id"] == out2["build"]["id"]
    assert len(bridge.by_title("build ")) == 3


@pytest.mark.asyncio
async def test_no_alerts_channel_falls_back_to_the_planning_thread(
    tmp_path: Path, parts: tuple[FakeBridge, FakeGit, MemStore]
) -> None:
    bridge, _, _ = parts
    bridge.alerts_channel = False
    engine = engine_for(tmp_path, parts)
    _, out = await engine.start(plan(tmp_path, parts=plan(tmp_path)["parts"][:1]))
    build = out["build"]
    _, out = await built(engine, build["id"], "form", tid(build, "form"))
    await check(engine, build["id"], "form", tid(out["build"], "form", "check_thread_id"))
    assert any("finished" in text for _, text in bridge.notices)


@pytest.mark.parametrize(
    ("change", "fragment"),
    [
        ({"title": ""}, "title"),
        ({"project_dir": "relative"}, "absolute"),
        ({"planning_thread_id": None}, "planning_thread_id"),
        ({"parts": []}, "parts"),
        ({"parts": [{"name": "Bad Name", "goal": "g", "works_when": ["w"]}]}, "lowercase"),
        ({"parts": [{"name": "a", "goal": "g"}]}, "works_when"),
        (
            {
                "parts": [
                    {"name": "a", "goal": "g", "works_when": ["w"], "after": ["b"]},
                    {"name": "b", "goal": "g", "works_when": ["w"], "after": ["a"]},
                ]
            },
            "loop",
        ),
        ({"go_live": "now"}, "go_live"),
        ({"base": "--upload-pack=x"}, "base"),
    ],
)
def test_bad_plans_are_refused(tmp_path: Path, change: dict[str, Any], fragment: str) -> None:
    build, error = parse_build_request(plan(tmp_path, **change), config(tmp_path))
    assert build is None
    assert error is not None and fragment in error


# -- HTTP ----------------------------------------------------------------------


@pytest.fixture
async def http(
    tmp_path: Path, parts: tuple[FakeBridge, FakeGit, MemStore]
) -> AsyncIterator[tuple[TestClient, Any]]:
    from claude_discord.database.notification_repo import NotificationRepository
    from claude_discord.ext.api_server import ApiServer

    repo = NotificationRepository(str(tmp_path / "n.db"))
    await repo.init_db()
    api = ApiServer(repo=repo, bot=MagicMock(), default_channel_id=1)
    client = TestClient(TestServer(api.app))
    await client.start_server()
    yield client, api
    await client.close()


@pytest.mark.asyncio
async def test_http_off_by_default(http: tuple[TestClient, Any], tmp_path: Path) -> None:
    client, _ = http
    resp = await client.post("/api/builds", json=plan(tmp_path))
    assert resp.status == 503


@pytest.mark.asyncio
async def test_http_start_report_and_read(
    http: tuple[TestClient, Any], tmp_path: Path, parts: tuple[FakeBridge, FakeGit, MemStore]
) -> None:
    client, api = http
    engine = api.ultrabuild.engine = engine_for(tmp_path, parts)
    resp = await client.post("/api/builds", json=plan(tmp_path))
    assert resp.status == 201
    build = (await resp.json())["build"]
    assert "token" not in build["parts"][0]  # report tokens are never shown
    resp = await client.post(
        f"/api/builds/{build['id']}/report",
        json={
            "part": "form",
            "kind": "built",
            "thread_id": tid(build, "form"),
            "token": await tok(engine, build["id"], "form"),
            "proof": "x",
        },
    )
    assert resp.status == 200
    resp = await client.get(f"/api/builds/{build['id']}")
    data = await resp.json()
    assert "1 being checked" in data["jog"]
    resp = await client.get("/api/builds")
    assert [b["id"] for b in (await resp.json())["builds"]] == [build["id"]]
    assert (await client.get("/api/builds/nope")).status == 404


# -- the Discord bridge ----------------------------------------------------------


@pytest.mark.asyncio
async def test_bridge_alert_pings_only_the_user(tmp_path: Path) -> None:
    channel = MagicMock()
    channel.send = AsyncMock()
    server = MagicMock()
    server.bot.get_channel.return_value = channel
    bridge = DiscordBuildBridge(server, config(tmp_path, alerts_channel_id=77))
    assert await bridge.alert("done", user_id=488) is True
    server.bot.get_channel.assert_called_with(77)
    args, kwargs = channel.send.call_args
    assert args[0] == "<@488> done"
    mentions = kwargs["allowed_mentions"]
    assert mentions.everyone is False and mentions.roles is False
    assert [u.id for u in mentions.users] == [488]  # an agent's "<@999>" in the text pings no one
    off = DiscordBuildBridge(server, config(tmp_path))
    assert await off.alert("done", user_id=488) is False


@pytest.mark.asyncio
async def test_bridge_closes_as_a_close_on_done_workflow(tmp_path: Path) -> None:
    server = MagicMock()
    server.settings_repo = MemStore()
    server.lifecycle.close = AsyncMock()
    bridge = DiscordBuildBridge(server, config(tmp_path))
    await bridge.close_session(5, "checked: pass")
    thread_id, auth = server.lifecycle.close.call_args.args
    assert thread_id == 5 and auth.workflow_id == "ultrabuild"


# -- real git ----------------------------------------------------------------------


def _git(cwd: Path, *args: str) -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@t",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@t",
    }
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True, env=env
    ).stdout.strip()


def test_git_ops_worktrees_merge_and_conflict(tmp_path: Path, monkeypatch: Any) -> None:
    for k, v in {
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@t",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@t",
    }.items():
        monkeypatch.setenv(k, v)
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    (repo / "a.txt").write_text("one\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "base")
    ops = GitOps()
    base = ops.resolve_base(str(repo), "HEAD")
    merge_wt = tmp_path / "wt" / "_merge"
    ops.add_worktree(str(repo), "ub/main", str(merge_wt), base)
    for name, text in (("p1", "p1\n"), ("p2", "p2\n")):
        wt = tmp_path / "wt" / name
        ops.add_worktree(str(repo), f"ub/{name}", str(wt), base)
        (wt / "a.txt").write_text(text)
        (wt / f"{name}.txt").write_text("x\n")
        _git(wt, "commit", "-qam", name)
        _git(wt, "add", ".")
        _git(wt, "commit", "-qm", f"{name} file")
    assert ops.merge(str(merge_wt), "ub/p1", "ub/p1").ok
    assert ops.is_merged(str(merge_wt), "ub/p1")
    assert not ops.is_merged(str(merge_wt), "ub/p2")
    result = ops.merge(str(merge_wt), "ub/p2", "ub/p2")
    assert not result.ok and "CONFLICT" in result.detail
    assert _git(merge_wt, "status", "--porcelain") == ""  # aborted, clean
    with pytest.raises(ValueError):
        ops.resolve_base(str(repo), "--output=x")
    with pytest.raises(ValueError):
        ops.add_worktree(str(repo), "ub/p3", str(merge_wt), base)  # path taken


@pytest.mark.asyncio
async def test_three_parts_on_real_git_end_with_all_work_on_the_build_branch(
    tmp_path: Path, monkeypatch: Any
) -> None:
    for k, v in {
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@t",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@t",
    }.items():
        monkeypatch.setenv(k, v)
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    (repo / "README").write_text("app\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "base")
    bridge = FakeBridge()
    engine = UltrabuildEngine(MemStore(), bridge, GitOps(), config(tmp_path))
    status, out = await engine.start(plan(tmp_path, project_dir=str(repo)))
    assert status == 201
    build = out["build"]
    # Each builder works in its own worktree at the same time.
    for part in build["parts"]:
        wt = Path(part["worktree"])
        (wt / f"{part['name']}.py").write_text("ok\n")
        _git(wt, "add", ".")
        _git(wt, "commit", "-qm", part["name"])
        _, out = await built(engine, build["id"], part["name"], str(part["thread_id"]))
    build = out["build"]
    for part in build["parts"]:
        _, out = await check(engine, build["id"], part["name"], str(part["check_thread_id"]))
    build = out["build"]
    assert build["state"] == "finished"
    merged = Path(build["merge_worktree"])
    assert sorted(p.name for p in merged.glob("*.py")) == ["admin.py", "form.py", "texts.py"]
    assert _git(repo, "rev-parse", "--abbrev-ref", "HEAD") == "main"  # project untouched
    assert len(bridge.alerts) == 1


def test_config_from_env_is_off_by_default_and_reads_settings(monkeypatch: Any) -> None:
    for name in ("CCDB_ULTRABUILD", "CCDB_ALERTS_CHANNEL_ID", "CCDB_ULTRABUILD_WORKTREE_ROOT"):
        monkeypatch.delenv(name, raising=False)
    assert UltrabuildConfig.from_env().enabled is False
    monkeypatch.setenv("CCDB_ULTRABUILD", "on")
    monkeypatch.setenv("CCDB_ALERTS_CHANNEL_ID", "123")
    monkeypatch.setenv("CCDB_ULTRABUILD_WORKTREE_ROOT", "~/ub")
    monkeypatch.setenv("CCDB_ULTRABUILD_MAX_PARALLEL", "99")
    cfg = UltrabuildConfig.from_env()
    assert (cfg.enabled, cfg.alerts_channel_id, cfg.max_parallel) == (True, 123, 50)
    assert not cfg.worktree_root.startswith("~")
    assert (cfg.builder_backend, cfg.builder_model) == ("claude", "opus")


# -- what the fresh reviewer found ------------------------------------------------


class FlakyBridge(FakeBridge):
    def __init__(self, fail_titles: set[str]) -> None:
        super().__init__()
        self.fail_titles = fail_titles

    async def start_session(self, **kw: Any) -> int:
        if any(kw["title"].startswith(t) for t in self.fail_titles):
            raise RuntimeError("Discord said no")
        return await super().start_session(**kw)


@pytest.mark.asyncio
async def test_a_failed_session_start_stops_only_that_part_and_keeps_the_build(
    tmp_path: Path,
) -> None:
    bridge = FlakyBridge({"build admin"})
    engine = UltrabuildEngine(MemStore(), bridge, FakeGit(), config(tmp_path))
    status, out = await engine.start(plan(tmp_path))
    assert status == 201
    saved = await engine.load(out["build"]["id"])
    assert saved is not None
    states = {p.name: p.state for p in saved.parts}
    assert states == {"form": "building", "texts": "building", "admin": "stopped"}
    assert all(saved.part(n).thread_id for n in ("form", "texts"))  # type: ignore[union-attr]
    assert saved.runs_used == 2
    assert not bridge.alerts  # nothing for Casey to answer: the planning chat retries it
    assert "Nothing waits on the owner" in bridge.messages[-1][1]
    bridge.fail_titles.clear()
    status, out = await engine.resume(saved.id, {"part": "admin", "note": "try again"})
    assert status == 200
    assert bridge.by_title("build admin")


@pytest.mark.asyncio
async def test_a_silent_session_is_reminded_once_then_its_part_stops(
    tmp_path: Path, parts: tuple[FakeBridge, FakeGit, MemStore]
) -> None:
    import datetime as dt

    bridge, _, _ = parts
    engine = engine_for(tmp_path, parts, part_timeout_minutes=30)
    _, out = await engine.start(plan(tmp_path, parts=plan(tmp_path)["parts"][:1]))
    build = out["build"]
    assert build["id"] in engine._timers  # a timer waits for the silent check
    start = dt.datetime.now()
    engine.now = lambda: start + dt.timedelta(minutes=10)
    await engine.check_timeouts(build["id"])
    assert not bridge.messages  # not yet
    engine.now = lambda: start + dt.timedelta(minutes=31)
    await engine.check_timeouts(build["id"])
    assert bridge.messages[-1][0] == int(tid(build, "form"))
    assert "no report yet" in bridge.messages[-1][1]
    engine.now = lambda: start + dt.timedelta(minutes=62)
    await engine.check_timeouts(build["id"])
    saved = await engine.load(build["id"])
    assert saved is not None and saved.parts[0].state == "stopped"
    assert saved.state == "stuck"
    assert not bridge.alerts  # never "waiting on your answers" when nothing asks them
    assert build["id"] not in engine._timers  # nothing left to wait for
    engine.close()


@pytest.mark.asyncio
async def test_a_merge_reported_ok_must_really_be_on_the_build_branch(
    tmp_path: Path, parts: tuple[FakeBridge, FakeGit, MemStore]
) -> None:
    bridge, git, _ = parts
    engine = engine_for(tmp_path, parts)
    _, out = await engine.start(plan(tmp_path))
    build = out["build"]
    git.conflicts.add(tid(build, "form", "branch"))
    _, out = await built(engine, build["id"], "form", tid(build, "form"))
    _, out = await check(engine, build["id"], "form", tid(out["build"], "form", "check_thread_id"))
    merge = bridge.by_title("merge form")[0]
    report = {
        "part": "form",
        "kind": "merged",
        "thread_id": str(merge["id"]),
        "token": await tok(engine, build["id"], "form", "merge_token"),
        "ok": True,
        "proof": "def5678",
    }
    git.not_landed = True
    status, err = await engine.report(build["id"], report)
    assert status == 409 and "not on" in err["error"]
    # A surprise in the merge, then their answer: the next merge brief carries it.
    status, _ = await engine.report(
        build["id"],
        {**report, "kind": "surprise", "summary": "both change the price", "cards": ["A or B"]},
    )
    assert status == 200
    assert merge["id"] in bridge.closed  # the stopped merge session frees the worktree
    status, _ = await engine.resume(build["id"], {"part": "form", "note": "keep the new price"})
    assert status == 200
    again = bridge.by_title("merge form")
    assert len(again) == 2 and "keep the new price" in again[1]["prompt"]


@pytest.mark.asyncio
async def test_his_own_project_goes_live_as_the_plan_says(
    tmp_path: Path, parts: tuple[FakeBridge, FakeGit, MemStore]
) -> None:
    bridge, _, _ = parts
    engine = engine_for(tmp_path, parts)
    _, out = await engine.start(plan(tmp_path, go_live="plan", parts=plan(tmp_path)["parts"][:1]))
    build = out["build"]
    _, out = await built(engine, build["id"], "form", tid(build, "form"))
    await check(engine, build["id"], "form", tid(out["build"], "form", "check_thread_id"))
    assert "put it live only as the approved plan says" in bridge.messages[-1][1]
