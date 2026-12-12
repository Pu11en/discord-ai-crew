"""Ultraplan passing words on (build 20261209-1226, part ultraplan-passing-on).

Casey's cards (9 Dec 2026):
- q412 A "Exact words plus a one-line what this means on top"; q416 A "A plain
  sentence: Wants the menu prices bigger and hours at the top." The sorter that
  already reads every piece adds one plain sentence; it sits on top of their exact
  words. No summary: today's message, unchanged. ``CCDB_ULTRAPLAN_SUMMARY=on``.
- q436 C "Plain job name plus the crew name of the project it helps": a helper's
  title is its job plus the project's crew word, "check prices (Vega)".
- q419 A "Yes: I read the saved history and answer in a few lines": Ultraplan's
  standing note says how to find and read a closed project chat.
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import discord
import pytest
from aiohttp.test_utils import TestClient, TestServer

from claude_discord import hidden_helpers, ultraplan
from claude_discord import ultraplan_sorters as us
from claude_discord.ext import ultraplan_sorters_api as api
from claude_discord.ultraplan import build_piece_message
from claude_discord.ultraplan_sorters import (
    SEND,
    Intake,
    Piece,
    Project,
    SorterLane,
    SorterStore,
)

ULTRA = 777001
SUMMARY = "Wants the menu prices bigger."
WORDS = "make the prices on the menu bigger.\n…\nand put the hours at the top"

#: Today's passed-on message, written out: a piece with no summary must stay this.
TODAY = (
    f"📨 **From Ultraplan** (<#{ULTRA}>), The owner's own words, passed on word for word:\n"
    f"{WORDS}\n\n"
    "-# Ultraplan only passed this on from their planning chat. Treat it as their "
    "message to this chat; no reply to Ultraplan is needed."
)


# -- the one plain sentence on top of their words --------------------------------------


def test_a_piece_with_a_summary_has_it_on_the_first_line_then_his_exact_words() -> None:
    piece = Piece(5, 0, SEND, "Menu", "/m", WORDS, {"small": False, "summary": SUMMARY})
    full, shown = api.post_texts(piece, ULTRA)
    for message in (full, shown):
        first, rest = message.split("\n", 1)
        assert first == f"📨 {SUMMARY}"
        label, words = rest.split("\n", 1)
        assert "From Ultraplan" in label and "word for word" in label
        assert words.startswith(WORDS + "\n\n-# ")  # their words, byte for byte
    assert shown.endswith(us.marker("5-0"))
    assert full == build_piece_message(text=WORDS, from_thread=ULTRA, summary=SUMMARY)


def test_a_piece_without_a_summary_is_delivered_exactly_as_today() -> None:
    piece = Piece(5, 0, SEND, "Menu", "/m", WORDS, {"small": False})
    full, shown = api.post_texts(piece, ULTRA)
    assert full == TODAY
    assert shown == f"{TODAY} · {us.marker('5-0')}"
    assert build_piece_message(text=WORDS, from_thread=ULTRA) == TODAY
    assert build_piece_message(text=WORDS, from_thread=ULTRA, summary="  ") == TODAY


def test_a_long_piece_keeps_its_summary_on_top_when_shortened() -> None:
    words = "make the menu bigger. " * 200
    piece = Piece(6, 0, SEND, "Menu", "/m", words.strip(), {"summary": SUMMARY})
    full, shown = api.post_texts(piece, ULTRA)
    assert full.split("\n", 1)[0] == shown.split("\n", 1)[0] == f"📨 {SUMMARY}"
    assert words.strip() in full
    assert len(shown) <= 2000 and "shortened here" in shown


def test_a_summary_with_a_newline_or_too_long_is_one_line_on_top() -> None:
    message = build_piece_message(
        text=WORDS, from_thread=ULTRA, summary="Wants the menu bigger.\nAnd hours on top."
    )
    assert message.split("\n", 1)[0] == "📨 Wants the menu bigger."
    assert message.split("\n", 2)[2].startswith(WORDS)


def test_the_summary_is_cut_to_one_line_of_at_most_120_characters() -> None:
    assert us.SUMMARY_CHARS == 120
    long = "Wants " + "the menu prices much bigger and " * 10 + "the hours at the top."
    cut = us.clean_summary(long)
    assert len(cut) <= 120 and "\n" not in cut and cut.startswith("Wants the menu")
    assert cut.endswith("…")
    no_spaces = us.clean_summary("x" * 300)
    assert len(no_spaces) == 120 and no_spaces.endswith("…")
    assert us.clean_summary("Wants the menu bigger.\nAnd the hours on top.") == (
        "Wants the menu bigger."
    )
    assert us.clean_summary("\n\n  Wants   the hours\ton top.  \n") == "Wants the hours on top."
    assert us.clean_summary(SUMMARY) == SUMMARY
    assert us.clean_summary("x" * 120) == "x" * 120
    for empty in (None, "", "   \n ", 5, ["a"]):
        assert us.clean_summary(empty) == ""


def test_the_sorter_prompt_asks_for_the_summary() -> None:
    prompt = us.build_prompt(
        Intake(9, "Make the menu prices bigger.", 1.0), [], [Project("menu", "/m")], here="/bot"
    )
    assert '"summary"' in prompt
    assert "120 characters" in prompt
    assert "Wants the menu prices bigger and hours at the top." in prompt  # their own example
    shape = prompt.split("Answer shape:", 1)[1]
    assert '"summary": "<one plain sentence' in shape


def _reply(summary: Any) -> str:
    return json.dumps(
        {
            "pieces": [
                {
                    "project": "menu",
                    "folder": "/m",
                    "text": "Make the menu prices bigger.",
                    "summary": summary,
                }
            ]
        }
    )


def test_parse_reply_keeps_the_summary_cut_to_one_line_never_checked_as_his_words() -> None:
    intake = Intake(9, "Make the menu prices bigger.", 1.0)
    got = us.parse_reply(_reply(SUMMARY), intake=intake, sources=[], known={})
    assert got.pieces[0]["summary"] == SUMMARY  # not their words, still kept
    long = us.parse_reply(
        _reply("Wants the menu bigger.\n" + "y" * 300), intake=intake, sources=[], known={}
    )
    assert long.pieces[0]["summary"] == "Wants the menu bigger."
    too_long = us.parse_reply(_reply("z" * 300), intake=intake, sources=[], known={})
    assert len(too_long.pieces[0]["summary"]) == 120
    none = us.parse_reply(_reply(None), intake=intake, sources=[], known={})
    assert none.pieces[0]["summary"] == ""


def test_two_parts_of_one_long_message_keep_both_summaries_when_they_fit() -> None:
    a = us.Sorted([{"folder": "/m", "text": "one", "small": False, "summary": "Wants A."}])
    b = us.Sorted([{"folder": "/m", "text": "two", "small": False, "summary": "Wants B."}])
    assert us._join(a, b).pieces[0]["summary"] == "Wants A. Wants B."
    c = us.Sorted([{"folder": "/m", "text": "two", "small": False, "summary": "w" * 115}])
    assert us._join(a, c).pieces[0]["summary"] == "Wants A."
    d = us.Sorted([{"folder": "/m", "text": "two", "small": False}])
    assert us._join(d, b).pieces[0]["summary"] == "Wants B."


# -- end to end: the sorter's summary reaches the project's chat ----------------------


class _Poster:
    def __init__(self) -> None:
        self.posts: list[Piece] = []

    async def prepare(self, piece: Piece) -> dict[str, Any]:
        return {"kind": "chat", "chat": piece.folder, "since": 0}

    async def find(self, piece: Piece, place: dict[str, Any]) -> str | None:
        return next((f"found:{p.id}" for p in self.posts if p.id == piece.id), None)

    async def post(self, piece: Piece, place: dict[str, Any]) -> str:
        self.posts.append(piece)
        return f"msg:{piece.id}"


async def _sort_one(tmp_path: Path, summary: Any) -> tuple[list[Piece], SorterStore]:
    folder = tmp_path / "menu"
    folder.mkdir()
    text = "Make the menu prices bigger. And put the hours at the top."

    async def sort(_prompt: str) -> str:
        return json.dumps(
            {"pieces": [{"project": "menu", "folder": str(folder), "text": text, **summary}]}
        )

    async def projects() -> list[Project]:
        return [Project("menu", str(folder))]

    async def say(_text: str, _reply_to: int | None) -> None:
        return None

    poster = _Poster()
    store = SorterStore(tmp_path / "sorters.db")
    lane = SorterLane(
        store, sort=sort, poster=poster, say=say, projects=projects, post_backoff=(0.0, 0.0)
    )
    assert lane.take(Intake(41, text, 1.0e9))
    await lane.drain()
    await lane.stop()
    return poster.posts, store


async def test_the_sorters_summary_reaches_the_chat_on_top_of_his_words(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(us.ENV_SUMMARY, "on")
    posts, store = await _sort_one(tmp_path, {"summary": SUMMARY + "\nsecond line"})
    assert [p.extra.get("summary") for p in posts] == [SUMMARY]
    assert store.pieces_of(41)[0].extra["summary"] == SUMMARY  # saved with the piece
    full, _shown = api.post_texts(posts[0], ULTRA)
    assert full.split("\n", 1)[0] == f"📨 {SUMMARY}"
    assert "\nMake the menu prices bigger. And put the hours at the top.\n\n-# " in full


async def test_no_summary_from_the_sorter_means_todays_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(us.ENV_SUMMARY, "on")
    posts, _ = await _sort_one(tmp_path, {})
    assert "summary" not in posts[0].extra
    full, _ = api.post_texts(posts[0], ULTRA)
    assert full == build_piece_message(text=posts[0].text, from_thread=ULTRA)
    assert full.startswith("📨 **From Ultraplan**")


async def test_summary_off_by_default_keeps_todays_message(tmp_path: Path) -> None:
    assert not us.summary_enabled()
    posts, _ = await _sort_one(tmp_path, {"summary": SUMMARY})
    assert "summary" not in posts[0].extra
    full, _ = api.post_texts(posts[0], ULTRA)
    assert full == build_piece_message(text=posts[0].text, from_thread=ULTRA)


# -- helpers: their job plus the crew word of the project they help --------------------


def test_helper_title_adds_the_projects_crew_word() -> None:
    assert hidden_helpers.crew_title("check prices", "vega") == "check prices (Vega)"
    assert hidden_helpers.crew_title("check prices", None) == "check prices"
    assert hidden_helpers.crew_title("check prices", "") == "check prices"
    assert hidden_helpers.crew_title("check prices (Vega)", "vega") == "check prices (Vega)"
    long = hidden_helpers.crew_title("word " * 30, "vega")
    assert long.endswith(" (Vega)") and len(long) <= 60
    assert hidden_helpers.short_title("helper for vega: check prices (Vega)") == (
        "check prices (Vega)"
    )


async def test_crew_word_for_a_folder(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CCDB_FOLDER_LABELS", "blue-harbor=vega")
    assert await hidden_helpers.crew_word_for(None, "/home/x/projects/blue-harbor") == "vega"
    assert await hidden_helpers.crew_word_for(None, "/home/x/projects/other") == ""
    assert await hidden_helpers.crew_word_for(None, None) == ""


PARENT = 110000000000000168
HELPER = {"role": "helper", "goal": "Check the prices", "done_when": "prices file saved"}


@pytest.fixture
async def db_path():
    from claude_discord.database.models import init_db

    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    await init_db(path)
    yield path
    os.unlink(path)


@pytest.fixture
async def spawn(db_path: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The real spawn route with a fake Discord: a visible helper's thread is recorded."""
    from claude_code_core.session_repo import SessionRepository
    from claude_discord.database.notification_repo import NotificationRepository
    from claude_discord.database.settings_repo import SettingsRepository
    from claude_discord.ext.api_server import ApiServer

    monkeypatch.setenv("CCDB_HELPERS_TRANSCRIPT_DIR", str(tmp_path / "transcripts"))
    notif = NotificationRepository(db_path)
    await notif.init_db()
    sessions = SessionRepository(db_path)

    parent = MagicMock(spec=discord.Thread)
    parent.id = PARENT
    parent.name = "[vega] Blue Harbor"
    parent.send = AsyncMock()
    channel = MagicMock(spec=discord.TextChannel)
    channel.send = AsyncMock()
    made: list[str] = []

    async def spawn_session(_raw: Any, _prompt: str, **kw: Any) -> Any:
        made.append(kw["thread_name"])
        thread = MagicMock(spec=discord.Thread)
        thread.id = 4242
        thread.name = kw["thread_name"]
        return thread

    cog = MagicMock()
    cog.spawn_session = spawn_session
    cog.repo = sessions
    cog._active_runners = {}
    cog._active_tasks = {}
    bot = MagicMock()
    bot.get_channel.side_effect = lambda cid: channel if cid == 12345 else parent
    bot.cogs = {"ClaudeChatCog": cog}
    server = ApiServer(repo=notif, bot=bot, default_channel_id=12345, session_repo=sessions)
    server.settings_repo = SettingsRepository(db_path)
    await sessions.save(thread_id=PARENT, session_id="s-parent")
    client = TestClient(TestServer(server.app))
    await client.start_server()
    yield client, made, sessions, server
    await client.close()


async def test_a_helper_for_the_blue_harbor_folder_is_titled_with_its_job_and_vega(
    spawn: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CCDB_FOLDER_LABELS", "blue-harbor=vega")
    client, made, _, _ = spawn
    resp = await client.post(
        "/api/spawn",
        json={
            "prompt": "Look up the prices",
            "thread_name": "check prices",
            "working_dir": "/home/x/projects/blue-harbor",
            "parent_thread_id": str(PARENT),
            **HELPER,
        },
    )
    assert resp.status == 201, await resp.text()
    assert made[0].endswith("check prices (Vega)")
    assert hidden_helpers.short_title(made[0]) == "check prices (Vega)"


async def test_a_helper_with_no_folder_given_uses_its_main_chats_folder(
    spawn: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CCDB_FOLDER_LABELS", "blue-harbor=vega")
    client, made, sessions, _ = spawn
    await sessions.ensure_working_dir(
        thread_id=PARENT, working_dir="/home/x/projects/blue-harbor", origin="discord"
    )
    resp = await client.post(
        "/api/spawn",
        json={
            "prompt": "Look up the prices",
            "thread_name": "check prices",
            "parent_thread_id": str(PARENT),
            **HELPER,
        },
    )
    assert resp.status == 201, await resp.text()
    assert hidden_helpers.short_title(made[0]) == "check prices (Vega)"


async def test_a_helper_for_a_folder_with_no_crew_word_keeps_todays_title(
    spawn: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from claude_discord.session_family import child_title

    monkeypatch.setenv("CCDB_FOLDER_LABELS", "blue-harbor=vega")
    client, made, _, _ = spawn
    resp = await client.post(
        "/api/spawn",
        json={
            "prompt": "Look up the prices",
            "thread_name": "check prices",
            "working_dir": "/home/x/projects/no-word-here",
            "parent_thread_id": str(PARENT),
            **HELPER,
        },
    )
    assert resp.status == 201, await resp.text()
    assert made[0] == child_title("check prices", "vega")  # today's title
    assert hidden_helpers.short_title(made[0]) == "check prices"


async def test_a_hidden_helper_for_blue_harbor_is_titled_with_vega(
    spawn: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from claude_discord.session_family import load_meta

    monkeypatch.setenv("CCDB_FOLDER_LABELS", "blue-harbor=vega")
    monkeypatch.setenv("CCDB_HELPERS_HIDDEN", "on")
    started: list[Any] = []

    async def run(config: Any) -> str | None:
        started.append(config)
        return None

    monkeypatch.setattr(hidden_helpers, "run_claude_with_config", run)
    monkeypatch.setattr(hidden_helpers, "build_headless_runner", AsyncMock())
    client, _made, _, server = spawn
    resp = await client.post(
        "/api/spawn",
        json={
            "prompt": "Look up the prices",
            "thread_name": "check prices",
            "working_dir": "/home/x/projects/blue-harbor",
            "parent_thread_id": str(PARENT),
            **HELPER,
        },
    )
    assert resp.status == 201, await resp.text()
    body = await resp.json()
    meta = await load_meta(server.settings_repo, int(body["thread_id"]))
    assert hidden_helpers.short_title(str(meta["title"])) == "check prices (Vega)"
    for _ in range(200):
        if started:
            break
        await asyncio.sleep(0.01)


# -- Ultraplan reads a closed project chat's old history ---------------------------------


def test_ultraplans_standing_note_says_how_to_read_a_closed_chat() -> None:
    hint = ultraplan.build_ultraplan_hint(thread_id=ULTRA)
    assert "/api/threads/<id>/messages" in hint
    assert "/api/search" in hint and "/api/sessions" in hint
    assert "closed" in hint and "few" in hint


def _message(n: int, content: str, *, is_bot: bool = False) -> MagicMock:
    msg = MagicMock()
    msg.id = n
    msg.content = content
    msg.author.display_name = "Casey" if not is_bot else "Bot"
    msg.author.bot = is_bot
    msg.created_at = datetime(2026, 12, 1, 9, n, 0, tzinfo=UTC)
    msg.jump_url = f"https://discord.com/channels/1/2/{n}"
    return msg


async def test_the_messages_route_reads_an_archived_closed_thread(db_path: str) -> None:
    from claude_discord.database.notification_repo import NotificationRepository
    from claude_discord.ext.api_server import ApiServer

    said = [_message(1, "make the menu prices bigger"), _message(2, "Done.", is_bot=True)]
    closed = MagicMock(spec=discord.Thread)
    closed.name = "[vega] Blue Harbor menu"
    closed.archived = True
    closed.locked = True

    def history(limit: int = 100):
        async def gen():
            for msg in list(reversed(said))[:limit]:
                yield msg

        return gen()

    closed.history = history
    bot = MagicMock()
    bot.get_channel.return_value = None  # an archived thread is not in the cache
    bot.fetch_channel = AsyncMock(return_value=closed)
    notif = NotificationRepository(db_path)
    await notif.init_db()
    server = ApiServer(repo=notif, bot=bot, default_channel_id=12345, host="127.0.0.1", port=0)
    client = TestClient(TestServer(server.app))
    await client.start_server()
    try:
        resp = await client.get("/api/threads/555/messages?limit=100")
        assert resp.status == 200
        body = await resp.json()
    finally:
        await client.close()
    bot.fetch_channel.assert_awaited_once_with(555)
    assert body["thread_name"] == "[vega] Blue Harbor menu"
    assert [m["content"] for m in body["messages"]] == ["make the menu prices bigger", "Done."]
