"""Ultraplan route with hidden workers on: no threads, short result posted, full kept."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

import tests.test_ultraplan as base
from claude_discord.ext.ultraplan_workers_api import chunks
from claude_discord.ultraplan import remember_source
from claude_discord.ultraplan_workers import NOTES_DIR, WorkerPool
from tests.test_ultraplan import ACME_PIECE, EBAY_PIECE, RANT, ULTRA, _Fx
from tests.test_ultraplan_workers import FakeDeck, FakeSessions

# The Ultraplan route's own fixtures (a test bot, settings store and folders).
on = base.on
db_path = base.db_path
folders = base.folders
fx = base.fx


@pytest.fixture
def workers(fx: _Fx, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CCDB_ULTRAPLAN_WORKERS", "on")
    sessions = FakeSessions()
    ultra = fx.threads.get(ULTRA) or fx.api.bot.get_channel(ULTRA)
    ultra.send = AsyncMock(return_value=MagicMock(id=4242))
    routes = fx.api.ultraplan_workers
    pool = WorkerPool(
        sessions,
        root=str(tmp_path / "workers"),
        post=routes._post,
        deck=FakeDeck(),
        owner_id=488,
    )
    sessions.on_idle = pool.on_idle
    routes._pool = pool
    return pool, sessions, ultra


async def test_off_means_the_routes_are_not_there(fx: _Fx) -> None:
    resp = await fx.client.get("/api/ultraplan/workers")
    assert resp.status == 404


async def test_a_routed_piece_starts_a_hidden_worker_and_no_thread(
    fx: _Fx, folders: dict[str, str], workers
) -> None:
    pool, sessions, _ = workers
    await remember_source(fx.store, ULTRA, RANT)
    resp = await fx.client.post(
        "/api/ultraplan/route",
        json={
            "from_thread": str(ULTRA),
            "pieces": [
                {"project": "eBay", "folder": folders["ebay-bot"], "text": EBAY_PIECE},
                {"project": "Acme email", "folder": folders["acme-email"], "text": ACME_PIECE},
            ],
        },
    )
    assert resp.status == 202, await resp.text()
    body = await resp.json()
    assert [(p["action"], p["worker"]) for p in body["pieces"]] == [("worker", "started")] * 2
    fx.cog.spawn_session.assert_not_awaited()
    fx.cog.deliver_relayed_message.assert_not_called()
    assert [s["working_dir"] for s in sessions.started] == [
        folders["ebay-bot"],
        folders["acme-email"],
    ]
    assert EBAY_PIECE in sessions.started[0]["prompt"], "their words, unchanged"

    # More words for the busy project feed the same worker.
    resp = await fx.client.post(
        "/api/ultraplan/route",
        json={
            "from_thread": str(ULTRA),
            "pieces": [{"project": "eBay", "folder": folders["ebay-bot"], "text": EBAY_PIECE}],
        },
    )
    assert (await resp.json())["pieces"][0]["worker"] == "fed"
    assert len(sessions.started) == 2


async def test_two_projects_report_and_tell_me_more(
    fx: _Fx, folders: dict[str, str], workers
) -> None:
    pool, sessions, ultra = workers
    await pool.feed(folders["ebay-bot"], "eBay", "brighten")
    await pool.feed(folders["acme-email"], "Acme email", "drafts")
    ebay_sid, acme_sid = (s["sid"] for s in sessions.started)
    draft = Path(folders["acme-email"]) / NOTES_DIR / "report-draft.md"
    draft.parent.mkdir(parents=True)
    draft.write_text("# Acme email\nThree drafts.\n" + "line\n" * 600)

    resp = await fx.client.post(
        "/api/ultraplan/report",
        json={"worker": str(ebay_sid), "short": "eBay: photos brighter.", "full": "All of it."},
    )
    assert resp.status == 201, await resp.text()
    resp = await fx.client.post(
        "/api/ultraplan/report",
        json={
            "worker": str(acme_sid),
            "short": "Acme email: 3 drafts ready.",
            "full_file": str(draft),
        },
    )
    assert resp.status == 201, await resp.text()
    shorts = [call.args[0] for call in ultra.send.call_args_list]
    assert shorts == ["eBay: photos brighter.\n<@488>", "Acme email: 3 drafts ready.\n<@488>"]

    resp = await fx.client.get("/api/ultraplan/report", params={"project": "ebay"})
    got = await resp.json()
    assert got["full"] == "All of it."
    assert Path(got["path"]).is_relative_to(Path(folders["ebay-bot"]) / NOTES_DIR)

    ultra.send.reset_mock()
    resp = await fx.client.post("/api/ultraplan/tell-more", json={})
    assert resp.status == 200
    posted = "\n".join(call.args[0] for call in ultra.send.call_args_list)
    assert ultra.send.call_count > 1, "a long report is split, not cut"
    assert all(len(call.args[0]) <= 2000 for call in ultra.send.call_args_list)
    assert "Acme email" in posted and posted.count("line") == 600

    resp = await fx.client.post(
        "/api/ultraplan/report", json={"worker": "123", "short": "x", "full": "y"}
    )
    assert resp.status == 404


async def test_yes_cards_over_http(fx: _Fx, folders: dict[str, str], workers) -> None:
    pool, sessions, ultra = workers
    await pool.feed(folders["acme-email"], "Acme email", "answer Bob")
    await pool.feed(folders["ebay-bot"], "eBay", "post it")
    acme_sid, ebay_sid = (s["sid"] for s in sessions.started)
    for sid, title, what in (
        (acme_sid, "Send this email to Bob?", "Hi Bob, $400."),
        (ebay_sid, "Publish the listing?", "Listing v3"),
    ):
        resp = await fx.client.post(
            "/api/ultraplan/ask",
            json={"worker": str(sid), "kind": "yes", "title": title, "what": what},
        )
        assert resp.status == 201
    resp = await fx.client.post("/api/ultraplan/yes", json={"text": "yes, send it"})
    body = await resp.json()
    assert body["status"] == "ask"
    assert (
        "Send this email to Bob?" in body["readback"] and "Publish the listing?" in body["readback"]
    )

    resp = await fx.client.post("/api/ultraplan/yes", json={"text": "the acme email one"})
    body = await resp.json()
    assert [a["project"] for a in body["approved"]] == ["Acme email"]
    assert sessions.messages[-1] == (acme_sid, sessions.messages[-1][1])
    assert "Hi Bob, $400." in sessions.messages[-1][1]

    resp = await fx.client.get("/api/ultraplan/workers")
    status = await resp.json()
    assert status["workers"]["eBay"]["state"] == "needs your yes"
    assert [y["project"] for y in status["yeses"]] == ["eBay"]


def test_chunks_keep_every_line() -> None:
    text = "\n".join(f"line {n}" for n in range(1000))
    parts = chunks(text)
    assert all(len(p) <= 1900 for p in parts)
    assert "\n".join(parts) == text


async def test_verify_over_http_only_passes_the_approved_draft(
    fx: _Fx, folders: dict[str, str], workers
) -> None:
    pool, sessions, _ = workers
    await pool.feed(folders["acme-email"], "Acme email", "answer")
    sid = sessions.started[0]["sid"]
    drafts = []
    for to, subject in (("Bob", "Order 17"), ("Alice", "Order 18")):
        resp = await fx.client.post(
            "/api/ultraplan/ask",
            json={
                "worker": str(sid),
                "kind": "yes",
                "title": "Send this email?",
                "what": "Thanks for your order.",
                "to": to,
                "subject": subject,
            },
        )
        drafts.append((await resp.json())["draft_id"])
    await fx.client.post("/api/ultraplan/yes", json={"text": "yes the one to Bob"})

    async def verify(draft: str, to: str, subject: str) -> bool:
        resp = await fx.client.post(
            "/api/ultraplan/verify",
            json={
                "worker": str(sid),
                "draft_id": draft,
                "to": to,
                "subject": subject,
                "what": "Thanks for your order.",
            },
        )
        assert resp.status == 200
        return (await resp.json())["ok"]

    assert await verify(drafts[0], "Bob", "Order 17")
    assert not await verify(drafts[0], "Alice", "Order 17")
    assert not await verify(drafts[1], "Alice", "Order 18")
    resp = await fx.client.post("/api/ultraplan/verify", json={"worker": str(sid)})
    assert resp.status == 400


# -- switch-over (CCDB_ULTRAPLAN_SWITCHED / GO_BACK / CHANNEL_RECORD) ----------------


async def test_trial_only_switched_projects_go_to_workers(
    fx: _Fx, folders: dict[str, str], workers, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CCDB_ULTRAPLAN_SWITCHED", "acme-email")
    _, sessions, _ = workers
    await remember_source(fx.store, ULTRA, RANT)
    resp = await fx.route(
        [
            {"project": "eBay", "folder": folders["ebay-bot"], "text": EBAY_PIECE},
            {"project": "Acme email", "folder": folders["acme-email"], "text": ACME_PIECE},
        ]
    )
    assert resp.status == 202, await resp.text()
    body = await resp.json()
    assert [p["action"] for p in body["pieces"]] == ["delivered", "worker"]
    assert [s["working_dir"] for s in sessions.started] == [folders["acme-email"]]
    await asyncio.sleep(0)
    assert set(fx.delivered()) == {base.EBAY_MAIN}, "eBay keeps its own chat"


async def test_go_back_restores_project_chats_with_notes_intact(
    fx: _Fx, folders: dict[str, str], workers, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool, sessions, _ = workers
    await pool.feed(folders["acme-email"], "Acme email", "drafts")
    await pool.report(sessions.started[0]["sid"], short="Acme email: drafts.", full="# all\n")
    notes = Path(folders["acme-email"]) / NOTES_DIR
    before = {p: p.read_text() for p in notes.rglob("*") if p.is_file()}

    monkeypatch.setenv("CCDB_ULTRAPLAN_GO_BACK", "on")
    await remember_source(fx.store, ULTRA, RANT)
    resp = await fx.route(
        [{"project": "Acme email", "folder": folders["acme-email"], "text": ACME_PIECE}]
    )
    body = await resp.json()
    assert [p["action"] for p in body["pieces"]] == ["delivered"], "its own chat again"
    assert len(sessions.started) == 1, "no new worker job"
    await asyncio.sleep(0)
    assert set(fx.delivered()) == {base.ACME_MAIN}
    assert {p: p.read_text() for p in notes.rglob("*") if p.is_file()} == before

    from claude_discord.ultraplan_switch import notes_hint

    hint = notes_hint(folders["acme-email"])
    assert hint is not None and str(notes) in hint, "the chat is told where the notes are"


async def test_finished_result_is_also_a_quiet_record_in_the_project_channel(
    fx: _Fx, folders: dict[str, str], workers, monkeypatch: pytest.MonkeyPatch
) -> None:
    import discord

    monkeypatch.setenv("CCDB_ULTRAPLAN_CHANNEL_RECORD", "on")
    pool, sessions, ultra = workers
    routes = fx.api.ultraplan_workers
    pool.record = routes._record
    channel = MagicMock(spec=discord.TextChannel)
    channel.send = AsyncMock()
    fx.cog.project_channels.channel_for = AsyncMock(return_value=channel)
    picture = Path(folders["acme-email"]) / "shot.png"
    picture.write_bytes(b"\x89PNG")
    await pool.feed(folders["acme-email"], "Acme email", "drafts")
    resp = await fx.client.post(
        "/api/ultraplan/report",
        json={
            "worker": str(sessions.started[0]["sid"]),
            "short": "Acme email: 3 drafts ready.",
            "full": "All.",
            "picture": str(picture),
        },
    )
    assert resp.status == 201, await resp.text()
    assert ultra.send.call_args.args[0] == "Acme email: 3 drafts ready.\n<@488>"
    fx.cog.project_channels.channel_for.assert_awaited_once_with(None, folders["acme-email"])
    sent = channel.send.call_args
    assert "Acme email: 3 drafts ready." in sent.args[0] and "<@" not in sent.args[0]
    assert sent.kwargs["silent"] is True, "quiet: no notification"
    assert len(sent.kwargs["files"]) == 1, "the picture too"
    assert sent.kwargs["allowed_mentions"].users is False


async def test_quiet_record_off_by_default(fx: _Fx, folders: dict[str, str], workers) -> None:
    pool, sessions, _ = workers
    pool.record = fx.api.ultraplan_workers._record
    fx.cog.project_channels.channel_for = AsyncMock()
    await pool.feed(folders["acme-email"], "Acme email", "drafts")
    await pool.report(sessions.started[0]["sid"], short="done", full="All.")
    fx.cog.project_channels.channel_for.assert_not_awaited()


def test_the_live_pool_gets_the_quiet_record(fx: _Fx, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CCDB_ULTRAPLAN_WORKERS", "on")
    routes = fx.api.ultraplan_workers
    routes._pool = None
    assert routes.pool().record == routes._record
