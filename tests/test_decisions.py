"""Decision store (q886 A): classified Discord Bot decisions, decided -> building -> built
-> checked, through the repository and the registered /api/decisions routes."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from aiohttp.test_utils import TestClient, TestServer

from claude_discord import decisions
from claude_discord.database.decision_repo import DecisionRepository
from claude_discord.database.notification_repo import NotificationRepository
from claude_discord.ext.api_server import ApiServer

SEED = (
    Path(__file__).resolve().parents[1]
    / "design"
    / "bot-review-20261207"
    / "decisions"
    / "seed.json"
)
SECRET = "decision-secret"
AUTH = {"Authorization": f"Bearer {SECRET}"}


def _git(repo: Path, *args: str) -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.invalid",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.invalid",
    }
    done = subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True, env=env
    )
    return done.stdout.strip()


def _tag(repo: Path) -> str:
    """An annotated tag's own object SHA (a tag object pointing at a commit)."""
    _git(repo, "tag", "-a", "v1", "-m", "release")
    sha = _git(repo, "rev-parse", "refs/tags/v1")
    assert _git(repo, "cat-file", "-t", sha) == "tag"
    return sha


@pytest.fixture
def project(tmp_path: Path) -> dict[str, str]:
    """A tiny project repo: one commit SHA and one tree SHA (an object that is no commit)."""
    repo = tmp_path / "project"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "a.txt").write_text("a", encoding="utf-8")
    _git(repo, "add", "a.txt")
    _git(repo, "commit", "-q", "-m", "one")
    return {
        "root": str(repo),
        "commit": _git(repo, "rev-parse", "HEAD"),
        "tree": _git(repo, "rev-parse", "HEAD^{tree}"),
        "tag": _tag(repo),
    }


@pytest.fixture
async def repo(tmp_path: Path) -> DecisionRepository:
    r = DecisionRepository(str(tmp_path / "decisions.db"))
    await r.init_db()
    return r


@pytest.fixture
async def client(tmp_path: Path, project: dict[str, str], monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CCDB_DECISIONS_REPO", project["root"])
    monkeypatch.setenv("CCDB_DECISIONS_SEED", str(tmp_path / "no-seed.json"))
    notif = NotificationRepository(str(tmp_path / "n.db"))
    await notif.init_db()
    bot = MagicMock()
    api = ApiServer(repo=notif, bot=bot, host="127.0.0.1", port=0, api_secret=SECRET)
    c = TestClient(TestServer(api.app))
    await c.start_server()
    c.api = api  # type: ignore[attr-defined]
    yield c
    await c.close()


def _expected_build_states() -> dict[str, str]:
    """Read straight from the frozen manifest, without the importer."""
    data = json.loads(SEED.read_text(encoding="utf-8"))
    return {c["id"]: c["state"] for c in data["cards"] if c["kind"] == "build"}


# ---------------------------------------------------------------- seed import


def test_load_seed_rejects_bad_rows(tmp_path: Path) -> None:
    bad = tmp_path / "s.json"
    for cards in (
        [{"id": "q1", "title": "t", "kind": "wish", "state": "decided"}],
        [{"id": "q1", "title": "t", "kind": "build", "state": "done"}],
        [
            {"id": "q1", "title": "t", "kind": "build", "state": "decided"},
            {"id": "q1", "title": "t", "kind": "info", "state": "decided"},
        ],
    ):
        bad.write_text(json.dumps({"cards": cards}), encoding="utf-8")
        with pytest.raises(ValueError):
            decisions.load_seed(bad)


# ---------------------------------------------------------------- commit check


def test_commit_check(project: dict[str, str], tmp_path: Path) -> None:
    root = project["root"]
    assert decisions.resolve_commit(project["commit"], root) == project["commit"]
    assert decisions.resolve_commit(project["commit"][:12], root) == project["commit"]
    for bad in (
        project["tree"],
        project["tag"],
        project["tag"][:12],
        "0" * 40,
        "HEAD",
        "main",
        "abc",
        "-n",
        project["commit"] + "x",
    ):
        with pytest.raises(decisions.DecisionError):
            decisions.resolve_commit(bad, root)
    # Checked against the configured root, not the process working directory.
    other = tmp_path / "other"
    other.mkdir()
    _git(other, "init", "-q")
    with pytest.raises(decisions.DecisionError):
        decisions.resolve_commit(project["commit"], str(other))


# ---------------------------------------------------------------- ingest


async def test_ingest_stores_classified_once_and_reports_unclassified(
    repo: DecisionRepository, project: dict[str, str]
) -> None:
    cards = [
        {"id": "q901", "title": "Track every yes", "status": "answered"},
        {"id": "q902", "title": "Short replies", "status": "answered"},
        {"id": "q903", "title": "Mystery card", "status": "answered"},
        {"id": "q904", "title": "Still open", "status": "open"},
    ]
    policy = {"q901": "build", "q902": "preference"}
    out = await decisions.ingest_answers(repo, cards, policy)
    assert out["stored"] == ["q901", "q902"]
    assert out["unclassified"] == ["q903"]
    assert (await repo.get("q901"))["kind"] == "build"  # type: ignore[index]
    assert (await repo.get("q902"))["kind"] == "preference"  # type: ignore[index]
    assert await repo.get("q903") is None and await repo.get("q904") is None
    assert [u["card_id"] for u in await repo.unclassified()] == ["q903"]

    for state in ("building", "built", "checked"):
        await repo.set_state(
            "q901",
            state,
            commit=project["commit"],
            evidence="checker passed" if state == "checked" else None,
            project_root=project["root"],
        )
    again = await decisions.ingest_answers(repo, cards, policy)
    assert again["stored"] == [] and sorted(again["unchanged"]) == ["q901", "q902"]
    assert (await repo.get("q901"))["state"] == "checked"  # type: ignore[index]
    assert len(await repo.list(kind="all")) == 2

    # A stored card missing from a later policy is not sent back to reconciliation.
    later = await decisions.ingest_answers(repo, cards, {})
    assert "q901" not in later["unclassified"] and "q901" in later["unchanged"]
    assert [u["card_id"] for u in await repo.unclassified()] == ["q903"]

    # Once classified, the card leaves the reconciliation list.
    await decisions.ingest_answers(repo, cards, {**policy, "q903": "info"})
    assert await repo.unclassified() == []


async def test_ingest_rejects_an_unknown_kind_in_the_policy(repo: DecisionRepository) -> None:
    with pytest.raises(decisions.DecisionError):
        await decisions.ingest_answers(
            repo, [{"id": "q1", "title": "t", "status": "answered"}], {"q1": "guess"}
        )


# ---------------------------------------------------------------- HTTP routes


async def _patch(client: TestClient, body: dict[str, object]):
    return await client.patch("/api/decisions", json=body, headers=AUTH)


async def test_routes_need_the_token(client: TestClient) -> None:
    assert (await client.get("/api/decisions")).status == 401
    assert (await client.patch("/api/decisions", json={})).status == 401


async def test_get_decided_lists_only_decided_build_records(client: TestClient) -> None:
    for cid, kind in (("q1", "build"), ("q2", "preference"), ("q3", "build")):
        r = await _patch(client, {"card_id": cid, "title": f"title {cid}", "kind": kind})
        assert r.status == 200, await r.text()
    r = await _patch(client, {"card_id": "q3", "state": "building"})
    assert r.status == 200
    resp = await client.get("/api/decisions?state=decided", headers=AUTH)
    assert resp.status == 200
    rows = (await resp.json())["decisions"]
    assert [(d["card_id"], d["title"], d["kind"], d["state"]) for d in rows] == [
        ("q1", "title q1", "build", "decided")
    ]
    assert (await client.get("/api/decisions?state=nope", headers=AUTH)).status == 400


async def test_patch_walks_decided_to_checked(client: TestClient, project: dict[str, str]) -> None:
    assert (await _patch(client, {"card_id": "q9", "title": "T", "kind": "build"})).status == 200
    assert (await _patch(client, {"card_id": "q9", "state": "building"})).status == 200
    r = await _patch(client, {"card_id": "q9", "state": "built", "commit": project["commit"]})
    assert r.status == 200
    assert (await r.json())["decision"]["commit"] == project["commit"]
    r = await _patch(client, {"card_id": "q9", "state": "checked", "evidence": "make verify ok"})
    body = (await r.json())["decision"]
    assert r.status == 200
    assert (body["state"], body["check_evidence"]) == ("checked", "make verify ok")


async def test_patch_bad_input_is_400_and_changes_nothing(
    client: TestClient, project: dict[str, str]
) -> None:
    assert (await _patch(client, {"card_id": "q9", "title": "T", "kind": "build"})).status == 200
    assert (await _patch(client, {"card_id": "q9", "state": "building"})).status == 200
    api = client.api  # type: ignore[attr-defined]

    async def snapshot() -> list[dict[str, object]]:
        return await (await api.decision_store()).list(kind="all")

    before = await snapshot()
    bad_bodies: list[dict[str, object]] = [
        {"card_id": "q10", "title": "T", "kind": "wish"},
        {"card_id": "q10", "title": "T"},
        {"card_id": "q10", "state": "decided"},
        {"card_id": "q9", "state": "finished"},
        {"card_id": "q9", "kind": "maybe"},
        {"card_id": "q9", "state": "built"},
        {"card_id": "q9", "state": "built", "commit": project["tree"]},
        {"card_id": "q9", "state": "built", "commit": "f" * 40},
        {"card_id": "q9", "state": "built", "commit": "HEAD"},
        {"card_id": "q9", "state": "checked", "commit": project["commit"]},
        {"card_id": "q9", "state": "decided"},
        {"card_id": "", "title": "T", "kind": "build"},
        {"card_id": "q9", "state": "built", "commit": project["tag"]},
        {"card_id": "q9", "kind": None, "title": "Changed"},
        {"card_id": "q9", "state": None, "title": "Changed"},
        {"card_id": "q9", "title": None},
        {"card_id": "q11", "title": "T", "kind": None},
    ]
    for body in bad_bodies:
        r = await _patch(client, body)
        assert r.status == 400, (body, await r.text())
    assert await snapshot() == before

    assert (
        await _patch(client, {"card_id": "q9", "state": "built", "commit": project["commit"]})
    ).status == 200
    mid = await snapshot()
    for evidence in (None, "", "   "):
        body = {"card_id": "q9", "state": "checked"}
        if evidence is not None:
            body["evidence"] = evidence
        assert (await _patch(client, body)).status == 400
    assert await snapshot() == mid
    r = await client.patch("/api/decisions", data="not json", headers=AUTH)
    assert r.status == 400
