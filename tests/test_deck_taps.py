"""'I answered it' can be checked (Casey, q1187 A problem 5).

The Deck writes every tap to each tab session's ``events.jsonl``. With
``CCDB_DECK_TAP_ANSWERS`` on, ``GET /api/deck/answers?card=q900`` returns when and
what he tapped for that card across every tab; an unknown card is an empty list.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from claude_discord import deck_taps
from claude_discord.ext.deck_answers_api import DeckAnswersRoutes

AT = "2026-12-07T19:42:11.123Z"


def _tab(home: Path, key: str, sid: str, project: str, sends: list[object]) -> Path:
    session = home / "sessions" / key / sid
    session.mkdir(parents=True)
    (session / "state.json").write_text(json.dumps({"project": project, "questions": []}))
    lines = [s if isinstance(s, str) else json.dumps(s) for s in sends]
    (session / "events.jsonl").write_text("".join(f"{line}\n" for line in lines))
    return session


def _send(seq: int, at: str, *actions: dict[str, object]) -> dict[str, object]:
    return {"type": "send", "seq": seq, "at": at, "session": "/x", "actions": list(actions)}


@pytest.fixture
def home(tmp_path: Path) -> Path:
    home = tmp_path / "deck-home"
    _tab(
        home,
        "home-casey-projects-acme-email-system",
        "20261207-180000",
        "/home/casey/projects/acme-email-system",
        [
            _send(1, "2026-12-07T19:00:00.000Z", {"q": "q901", "type": "defer"}),
            _send(2, AT, {"q": "q900", "type": "answer", "kind": "option", "option": "B"}),
            "{not json",
            _send(3, "2026-12-07T19:50:00.000Z", {"type": "visualize", "subagent": True}),
        ],
    )
    _tab(
        home,
        "home-casey-projects-blue-harbor",
        "20261206-090000",
        "/home/casey/projects/blue-harbor",
        [
            _send(
                1,
                "2026-12-06T10:00:00.000Z",
                {"q": "q55", "type": "answer", "kind": "text", "text": "the blue one"},
                {"q": "q56", "type": "answer", "kind": "option", "options": ["A", "C"]},
            ),
        ],
    )
    return home


class TestReader:
    def test_the_tap_for_a_card_has_its_option_and_time(self, home: Path) -> None:
        (tap,) = deck_taps.answers(home, "q900")
        assert tap["at"] == AT
        assert tap["option"] == "B"
        assert tap["text"] == ""
        assert tap["project"] == "acme-email-system"

    def test_text_and_several_letters(self, home: Path) -> None:
        (text,) = deck_taps.answers(home, "q55")
        assert text["text"] == "the blue one" and text["option"] == ""
        (both,) = deck_taps.answers(home, "q56")
        assert both["option"] == "A, C"

    def test_a_defer_is_not_an_answer_and_unknown_is_empty(self, home: Path) -> None:
        assert deck_taps.answers(home, "q901") == []
        assert deck_taps.answers(home, "q12345") == []

    def test_every_tap_oldest_first(self, home: Path) -> None:
        session = next((home / "sessions" / "home-casey-projects-blue-harbor").iterdir())
        later = _send(2, "2026-12-07T08:00:00.000Z", {"q": "q55", "type": "answer", "option": "A"})
        with (session / "events.jsonl").open("a") as handle:
            handle.write(json.dumps(later) + "\n")
        taps = deck_taps.answers(home, "q55")
        assert [t["at"] for t in taps] == ["2026-12-06T10:00:00.000Z", "2026-12-07T08:00:00.000Z"]

    def test_no_deck_home_is_empty(self, tmp_path: Path) -> None:
        assert deck_taps.answers(tmp_path / "missing", "q900") == []


@pytest.fixture
async def client(home: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[TestClient]:
    monkeypatch.setenv("CCDB_DECK_HOME", str(home))
    app = web.Application()
    DeckAnswersRoutes().register(app)
    client = TestClient(TestServer(app))
    await client.start_server()
    yield client
    await client.close()


class TestRoute:
    async def test_on_returns_the_option_and_time(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CCDB_DECK_TAP_ANSWERS", "on")
        resp = await client.get("/api/deck/answers", params={"card": "q900"})
        assert resp.status == 200
        body = await resp.json()
        assert body["card"] == "q900"
        assert [(a["option"], a["at"]) for a in body["answers"]] == [("B", AT)]

    async def test_an_unknown_card_is_an_empty_list(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CCDB_DECK_TAP_ANSWERS", "on")
        resp = await client.get("/api/deck/answers", params={"card": "q4242"})
        assert resp.status == 200
        assert (await resp.json())["answers"] == []

    async def test_off_is_404(self, client: TestClient) -> None:
        resp = await client.get("/api/deck/answers", params={"card": "q900"})
        assert resp.status == 404

    @pytest.mark.parametrize("card", ["", "900", "q9x", "../q1"])
    async def test_a_bad_card_number_is_400(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch, card: str
    ) -> None:
        monkeypatch.setenv("CCDB_DECK_TAP_ANSWERS", "on")
        resp = await client.get("/api/deck/answers", params={"card": card})
        assert resp.status == 400

    async def test_on_with_no_deck_set_up_says_so(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CCDB_DECK_TAP_ANSWERS", "on")
        monkeypatch.delenv("CCDB_DECK_HOME")
        resp = await client.get("/api/deck/answers", params={"card": "q900"})
        assert resp.status == 503


async def test_the_api_server_has_the_route(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Registered on the bot's control plane (behind its bearer token)."""
    from unittest.mock import AsyncMock, MagicMock

    from claude_discord.database.models import init_db
    from claude_discord.database.notification_repo import NotificationRepository
    from claude_discord.ext.api_server import ApiServer

    db = str(tmp_path / "n.db")
    await init_db(db)
    repo = NotificationRepository(db)
    await repo.init_db()
    bot = MagicMock()
    bot.cogs = {}
    bot.fetch_channel = AsyncMock()
    api = ApiServer(repo=repo, bot=bot, default_channel_id=1, host="127.0.0.1", port=0)
    monkeypatch.setenv("CCDB_DECK_HOME", str(home))
    client = TestClient(TestServer(api.app))
    await client.start_server()
    try:
        off = await client.get("/api/deck/answers", params={"card": "q900"})
        assert off.status == 404
        monkeypatch.setenv("CCDB_DECK_TAP_ANSWERS", "on")
        on = await client.get("/api/deck/answers", params={"card": "q900"})
        assert on.status == 200
        assert (await on.json())["answers"][0]["option"] == "B"
    finally:
        await client.close()


class TestHint:
    def test_hint_names_the_route(self) -> None:
        assert "/api/deck/answers?card=" in deck_taps.HINT

    def test_off_by_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        assert not deck_taps.enabled()
        monkeypatch.setenv("CCDB_DECK_TAP_ANSWERS", "on")
        assert deck_taps.enabled()


class TestChatHint:
    """The one hint line reaches a chat's turn only while the flag is on."""

    async def test_a_chat_gets_the_line_only_when_on(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from unittest.mock import AsyncMock, patch

        from claude_discord.cogs import _run_helper
        from claude_discord.goal_card import GoalCard
        from tests.test_deck_net import _config

        folder = tmp_path / "demo-project"
        folder.mkdir()
        loaded = GoalCard("purpose", "scope", "done")
        with patch.object(_run_helper, "load_goal_card", AsyncMock(return_value=loaded)):
            assert "deck_taps" not in await _run_helper._dynamic_hints(_config(str(folder)))
            monkeypatch.setenv("CCDB_DECK_TAP_ANSWERS", "on")
            hints = await _run_helper._dynamic_hints(_config(str(folder)))
        assert hints["deck_taps"] == deck_taps.HINT
