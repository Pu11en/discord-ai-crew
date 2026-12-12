"""Ultraplan: one chat splits Casey's rants and posts each piece, word for word, per project."""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import os
import shutil
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import discord
import pytest
from aiohttp.test_utils import TestClient, TestServer

from claude_code_core.session_repo import CloseAuthority, SessionRepository
from claude_discord.database.models import init_db
from claude_discord.database.notification_repo import NotificationRepository
from claude_discord.database.settings_repo import SettingsRepository
from claude_discord.deck_status import count_open_cards
from claude_discord.ext.api_server import ApiServer
from claude_discord.folder_main import SEAT_KEY, folder_hints, folder_main, take_seat
from claude_discord.session_family import (
    CONTINUED_KEY,
    META_KEY,
    add_child,
    record_continuation,
)
from claude_discord.ultraplan import (
    MAX_SOURCE_MESSAGES,
    build_piece_message,
    build_ultraplan_hint,
    excerpts,
    find_main,
    is_ultraplan,
    load_sources,
    missing_excerpts,
    parse_pieces,
    remember_source,
    thread_id,
)

ULTRA = 9000
CHANNEL = 12345
BOT_MAIN, EBAY_MAIN, ACME_MAIN = 101, 202, 303

RANT = (
    "Okay so a bunch of stuff. For the Discord bot, the Jog card is too long on my phone, "
    "cut it to four lines.\n"
    "On eBay, the listing photos come out dark, can we brighten them before posting?\n"
    "And for the Acme email thing, don't send anything to clients until I've seen "
    "the draft. Also the bot should show the Deck links in Jog every time."
)
BOT_PIECE = (
    "For the Discord bot, the Jog card is too long on my phone, cut it to four lines.\n"
    "…\n"
    "Also the bot should show the Deck links in Jog every time."
)
EBAY_PIECE = "On eBay, the listing photos come out dark, can we brighten them before posting?"
ACME_PIECE = (
    "And for the Acme email thing, don't send anything to clients until I've seen the draft."
)


@pytest.fixture
def on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CCDB_ULTRAPLAN_THREAD_ID", str(ULTRA))


@pytest.fixture
async def db_path():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    await init_db(path)
    yield path
    os.unlink(path)


@pytest.fixture
def folders(tmp_path: Path) -> dict[str, str]:
    out = {}
    for name in ("discord-bot", "ebay-bot", "acme-email", "new-shop"):
        (tmp_path / name).mkdir()
        out[name] = str(tmp_path / name)
    return out


class _Fx:
    def __init__(self, client, api, cog, threads, store, repo) -> None:
        self.client: TestClient = client
        self.api: ApiServer = api
        self.cog: MagicMock = cog
        self.threads: dict[int, MagicMock] = threads
        self.store: SettingsRepository = store
        self.repo: SessionRepository = repo

    async def route(self, pieces: list[dict], **extra):
        body = {"from_thread": str(ULTRA), "pieces": pieces, **extra}
        return await self.client.post("/api/ultraplan/route", json=body)

    def delivered(self) -> dict[int, tuple[str, str]]:
        """thread id -> (what the session got, what the thread showed)."""
        out = {}
        for call in self.cog.deliver_relayed_message.call_args_list:
            out[call.args[0].id] = (call.args[1], call.kwargs["display_text"])
        return out


@pytest.fixture
async def fx(db_path: str, folders: dict[str, str], on: None):
    notif = NotificationRepository(db_path)
    await notif.init_db()
    store = SettingsRepository(db_path)
    repo = SessionRepository(db_path)
    threads: dict[int, MagicMock] = {}

    def _thread(tid: int) -> MagicMock:
        if tid not in threads:
            t = MagicMock(spec=discord.Thread)
            t.id = tid
            t.name = f"thread {tid}"
            t.parent_id = CHANNEL
            threads[tid] = t
        return threads[tid]

    opened = MagicMock(spec=discord.Thread)
    opened.id = 777
    opened.name = "new"

    async def spawn_session(channel, prompt, *, thread_name=None, **kwargs):
        opened.name = thread_name
        threads[777] = opened
        return opened

    cog = MagicMock()
    cog.deliver_relayed_message = AsyncMock()
    cog.spawn_session = AsyncMock(side_effect=spawn_session)
    text_channel = MagicMock(spec=discord.TextChannel)
    bot = MagicMock()
    bot.owner_id = 488
    bot.cogs = {"ClaudeChatCog": cog}
    bot.get_channel.side_effect = lambda cid: text_channel if cid == CHANNEL else _thread(cid)
    bot.fetch_channel = AsyncMock(side_effect=RuntimeError("Unknown Channel"))

    api = ApiServer(repo=notif, bot=bot, default_channel_id=CHANNEL, session_repo=repo)
    api.settings_repo = store
    for tid, name in (
        (BOT_MAIN, "discord-bot"),
        (EBAY_MAIN, "ebay-bot"),
        (ACME_MAIN, "acme-email"),
    ):
        await repo.save(thread_id=tid, session_id=f"s-{tid}", working_dir=folders[name])
    await repo.save(thread_id=ULTRA, session_id="s-ultra", working_dir=folders["discord-bot"])
    client = TestClient(TestServer(api.app))
    await client.start_server()
    yield _Fx(client, api, cog, threads, store, repo)
    await client.close()


# -- switch --------------------------------------------------------------------


class TestSwitch:
    def test_off_by_default(self) -> None:
        assert thread_id() is None
        assert is_ultraplan(ULTRA) is False

    def test_on_names_one_thread(self, on: None) -> None:
        assert thread_id() == ULTRA
        assert is_ultraplan(ULTRA) and not is_ultraplan(BOT_MAIN)

    def test_garbage_is_off(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CCDB_ULTRAPLAN_THREAD_ID", "not-a-thread")
        assert thread_id() is None


# -- word for word -------------------------------------------------------------


class TestWordForWord:
    def test_excerpts_skip_separators_and_blank_lines(self) -> None:
        assert excerpts("one\n\n…\n  two  \n...\n") == ["one", "two"]

    def test_his_sentences_pass_even_rewrapped(self) -> None:
        assert missing_excerpts(BOT_PIECE, [RANT]) == []
        assert (
            missing_excerpts(
                "On eBay,  the listing   photos come out dark,\n"
                " can we brighten them before posting?",
                [RANT],
            )
            == []
        )

    def test_a_sentence_his_message_broke_across_lines_passes(self) -> None:
        assert (
            missing_excerpts(
                "Jog is long, cut it to four lines.", ["Jog is long, cut it\nto four lines."]
            )
            == []
        )

    def test_dropping_his_first_words_is_caught(self) -> None:
        source = "Please don't ship it yet. The rest is fine."
        assert missing_excerpts("ship it yet.", [source]) == ["ship it yet."]
        assert missing_excerpts("Please don't ship it yet.", [source]) == []
        assert missing_excerpts("The rest is fine.", [source]) == []

    def test_cutting_off_his_condition_is_caught(self) -> None:
        source = "Delete the old listings only if they are sold. Thanks"
        assert missing_excerpts("Delete the old listings", [source]) == ["Delete the old listings"]
        assert missing_excerpts("Delete the old listings only if they are sold", [source]) == []
        assert missing_excerpts("Thanks", [source]) == []

    def test_one_sentence_wrapped_over_two_lines_passes(self) -> None:
        source = "Send the draft first and tell Acme. Then wait."
        assert missing_excerpts("Send the draft first\nand tell Acme.", [source]) == []
        assert missing_excerpts("Send the draft first\nThen wait.", [source]) == [
            "Send the draft first"
        ]

    def test_cutting_a_word_in_half_is_caught(self) -> None:
        assert missing_excerpts("The rest is fi", ["The rest is fine."]) == ["The rest is fi"]

    def test_curly_quotes_count_as_his_words(self) -> None:
        assert (
            missing_excerpts('Don\'t ship "v2" yet.', ["Don\u2019t ship \u201cv2\u201d yet."]) == []
        )

    def test_list_items_may_start_a_piece(self) -> None:
        assert (
            missing_excerpts("brighten the photos", ["eBay:\n- brighten the photos\n- relist"])
            == []
        )

    def test_a_piece_of_an_unpunctuated_message_passes(self) -> None:
        # 5 Dec UTC: typed without punctuation, so the piece starts mid-sentence;
        # it is their exact words and was refused twice, then the message was dropped.
        source = (
            "why is there nothing why is there no cards no respondse nothing atlas tried "
            "to do vega stuff"
        )
        assert missing_excerpts("atlas tried to do vega stuff", [source]) == []
        assert missing_excerpts("Atlas tried to do Vega stuff.", [source]) == []
        assert missing_excerpts("why is there no cards", [source]) == []
        assert missing_excerpts("atlas tried to do vega", [source]) == []

    def test_mid_sentence_cuts_that_flip_his_meaning_are_still_caught(self) -> None:
        assert missing_excerpts("ship it yet", ["please don't ship it yet"]) == ["ship it yet"]
        assert missing_excerpts("send the drafts", ["never send the drafts"]) == ["send the drafts"]
        assert missing_excerpts("delete the old listings", ["delete the old listings unless sold"])
        assert missing_excerpts("uffy tried", ["atlas tried"]) == ["uffy tried"]

    def test_a_retold_line_is_caught(self) -> None:
        retold = "Casey wants the Jog card shorter on their phone."
        assert missing_excerpts(retold, [RANT]) == [retold]

    async def test_remembers_the_last_few_messages(self, db_path: str, on: None) -> None:
        store = SettingsRepository(db_path)
        for n in range(MAX_SOURCE_MESSAGES + 2):
            await remember_source(store, ULTRA, f"message {n}")
        await remember_source(store, ULTRA, f"message {MAX_SOURCE_MESSAGES + 1}")  # same turn
        sources = await load_sources(store, ULTRA)
        assert len(sources) == MAX_SOURCE_MESSAGES
        assert sources[-1] == f"message {MAX_SOURCE_MESSAGES + 1}"


class TestParse:
    def test_one_piece_per_project(self) -> None:
        pieces, error = parse_pieces(
            {"pieces": [{"folder": "/a", "text": "x"}, {"folder": "/a/", "text": "y"}]}
        )
        assert error is not None and "one piece per project" in error

    def test_relative_folder_is_refused(self) -> None:
        _, error = parse_pieces({"pieces": [{"folder": "ebay", "text": "x"}]})
        assert error is not None and "absolute" in error

    def test_project_name_defaults_to_the_folder(self) -> None:
        pieces, error = parse_pieces({"pieces": [{"folder": "/home/x/ebay-bot", "text": " x "}]})
        assert error is None and pieces[0].project == "ebay-bot" and pieces[0].text == "x"


def test_piece_message_is_labelled_and_keeps_his_words() -> None:
    message = build_piece_message(text=EBAY_PIECE, from_thread=ULTRA)
    assert message.startswith("📨 **From Ultraplan**") and f"<#{ULTRA}>" in message
    assert f"\n{EBAY_PIECE}\n" in message


def test_hint_names_the_route_and_the_thread() -> None:
    hint = build_ultraplan_hint(thread_id=ULTRA)
    assert "/api/ultraplan/route" in hint and str(ULTRA) in hint and "Deck" in hint
    assert "Authorization: Bearer $CCDB_API_SECRET" in hint


def test_hint_keeps_talk_about_the_bot_itself_in_ultraplan() -> None:
    # Casey, 5 Dec ("why you put it in that session?"): talk about how the bot works is
    # handled in Ultraplan, not routed; the hint must not forbid all work here.
    hint = build_ultraplan_hint(thread_id=ULTRA)
    assert "only job" not in hint and "no project work" not in hint
    assert "bot itself" in hint and "never route" in hint
    assert "other project" in hint


# -- the works-when test: one rant, three projects -----------------------------


class TestRoute:
    async def test_rant_about_three_projects_reaches_each_main_word_for_word(
        self, fx: _Fx, folders: dict[str, str]
    ) -> None:
        await remember_source(fx.store, ULTRA, RANT)
        resp = await fx.route(
            [
                {"project": "Discord Bot", "folder": folders["discord-bot"], "text": BOT_PIECE},
                {"project": "eBay", "folder": folders["ebay-bot"], "text": EBAY_PIECE},
                {"project": "Acme email", "folder": folders["acme-email"], "text": ACME_PIECE},
            ]
        )
        assert resp.status == 202, await resp.text()
        body = await resp.json()
        assert [p["action"] for p in body["pieces"]] == ["delivered"] * 3
        await asyncio.sleep(0)

        delivered = fx.delivered()
        assert set(delivered) == {BOT_MAIN, EBAY_MAIN, ACME_MAIN}
        for tid, piece in (
            (BOT_MAIN, BOT_PIECE),
            (EBAY_MAIN, EBAY_PIECE),
            (ACME_MAIN, ACME_PIECE),
        ):
            got, shown = delivered[tid]
            assert got == shown == build_piece_message(text=piece, from_thread=ULTRA)
            assert f"\n{piece}\n" in got, "their words, unchanged"
            assert "From Ultraplan" in shown
        for call in fx.cog.deliver_relayed_message.call_args_list:
            # Queued behind a first turn, it still continues that chat's session.
            assert call.kwargs["resume_latest"] is True and call.kwargs["interrupt"] is False
        fx.cog.spawn_session.assert_not_awaited()

    async def test_a_parked_project_channel_comes_back_before_the_words(
        self, fx: _Fx, folders: dict[str, str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """9 Dec: Ultraplan routing to a project in the 💤 PARKED group moves its channel
        back under PROJECTS first (project_channels.unpark), then the words go."""
        from claude_discord import project_channels

        log: list[str] = []

        async def unpark(cog: object, folder: str) -> bool:
            log.append(f"unpark {Path(folder).name}")
            return True

        async def deliver(target: object, *_: object, **__: object) -> None:
            log.append("delivered")

        monkeypatch.setattr(project_channels, "unpark", unpark)
        fx.cog.deliver_relayed_message = AsyncMock(side_effect=deliver)
        await remember_source(fx.store, ULTRA, RANT)
        resp = await fx.route(
            [{"project": "eBay", "folder": folders["ebay-bot"], "text": EBAY_PIECE}]
        )
        assert resp.status == 202, await resp.text()
        await asyncio.sleep(0)
        assert log == ["unpark ebay-bot", "delivered"]

    async def test_a_retold_piece_sends_nothing(self, fx: _Fx, folders: dict[str, str]) -> None:
        await remember_source(fx.store, ULTRA, RANT)
        resp = await fx.route(
            [
                {"folder": folders["ebay-bot"], "text": EBAY_PIECE},
                {"folder": folders["discord-bot"], "text": "He wants a shorter Jog card."},
            ]
        )
        assert resp.status == 422
        assert (await resp.json())["pieces"][0]["missing"] == ["He wants a shorter Jog card."]
        await asyncio.sleep(0)
        fx.cog.deliver_relayed_message.assert_not_called()

    async def test_a_project_with_no_chat_gets_a_new_plan_mode_one(
        self, fx: _Fx, folders: dict[str, str]
    ) -> None:
        await remember_source(fx.store, ULTRA, "New shop idea: sell the old lenses too.")
        piece = {
            "project": "New shop",
            "folder": folders["new-shop"],
            "text": "sell the old lenses too.",
        }
        resp = await fx.route([piece])
        assert resp.status == 202
        assert (await resp.json())["pieces"][0] == {
            "project": "New shop",
            "folder": folders["new-shop"],
            "thread_id": "777",
            "action": "opened",
        }
        args, kwargs = fx.cog.spawn_session.call_args
        assert args[1] == build_piece_message(text="sell the old lenses too.", from_thread=ULTRA)
        assert kwargs["working_dir"] == folders["new-shop"]
        assert kwargs["thread_name"] == "[plan] New shop"
        assert kwargs["project_channel"] is True
        assert kwargs["invite_user_id"] == 488

        # A second rant before that chat's first turn goes to the same chat.
        await remember_source(fx.store, ULTRA, "The lenses need photos too.")
        piece["text"] = "The lenses need photos too."
        resp = await fx.route([piece])
        assert (await resp.json())["pieces"][0]["action"] == "delivered"
        assert fx.cog.spawn_session.await_count == 1
        await asyncio.sleep(0)
        assert set(fx.delivered()) == {777}

    async def test_a_chat_that_fails_to_open_is_reported_and_not_doubled(
        self, fx: _Fx, folders: dict[str, str]
    ) -> None:
        await remember_source(fx.store, ULTRA, RANT)
        fx.cog.spawn_session.side_effect = RuntimeError("Discord said no")
        pieces = [
            {"folder": folders["ebay-bot"], "text": EBAY_PIECE},
            {"folder": folders["new-shop"], "text": ACME_PIECE},
        ]
        resp = await fx.route(pieces, request_id="rant-9")
        assert resp.status == 502
        body = await resp.json()
        assert [p["action"] for p in body["pieces"]] == ["delivered", "failed"]
        assert "new request_id" in body["error"]
        again = await fx.route(pieces, request_id="rant-9")
        assert again.status == 200
        await asyncio.sleep(0)
        assert fx.cog.deliver_relayed_message.call_count == 1

    async def test_a_crash_midway_does_not_block_the_retry(
        self, fx: _Fx, folders: dict[str, str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        await remember_source(fx.store, ULTRA, RANT)
        pieces = [{"folder": folders["ebay-bot"], "text": EBAY_PIECE}]
        monkeypatch.setattr(
            "claude_discord.ext.api_server.find_main", AsyncMock(side_effect=RuntimeError("db"))
        )
        assert (await fx.route(pieces, request_id="rant-5")).status == 500
        monkeypatch.setattr("claude_discord.ext.api_server.find_main", find_main)
        assert (await fx.route(pieces, request_id="rant-5")).status == 202

    async def test_unknown_folder_is_refused_with_a_deck_pointer(self, fx: _Fx) -> None:
        await remember_source(fx.store, ULTRA, RANT)
        resp = await fx.route([{"folder": "/nowhere/at/all", "text": EBAY_PIECE}])
        assert resp.status == 400 and "Deck" in (await resp.json())["error"]

    async def test_only_the_ultraplan_thread_may_route(self, fx: _Fx, folders) -> None:
        resp = await fx.client.post(
            "/api/ultraplan/route",
            json={
                "from_thread": BOT_MAIN,
                "pieces": [{"folder": folders["ebay-bot"], "text": "x"}],
            },
        )
        assert resp.status == 403

    async def test_off_means_not_found(
        self, fx: _Fx, folders, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("CCDB_ULTRAPLAN_THREAD_ID")
        resp = await fx.route([{"folder": folders["ebay-bot"], "text": "x"}])
        assert resp.status == 404

    async def test_a_retry_with_the_same_id_posts_once(self, fx: _Fx, folders) -> None:
        await remember_source(fx.store, ULTRA, RANT)
        pieces = [{"folder": folders["ebay-bot"], "text": EBAY_PIECE}]
        first = await fx.route(pieces, request_id="rant-1")
        again = await fx.route(pieces, request_id="rant-1")
        assert first.status == 202 and again.status == 200
        assert await first.json() == await again.json()
        await asyncio.sleep(0)
        assert fx.cog.deliver_relayed_message.call_count == 1

    async def test_answers_for_another_projects_cards_go_the_same_way(
        self, fx: _Fx, folders
    ) -> None:
        await remember_source(fx.store, ULTRA, "eBay cards: the photo one, B. Rest later.")
        resp = await fx.route([{"folder": folders["ebay-bot"], "text": "the photo one, B."}])
        assert resp.status == 202
        await asyncio.sleep(0)
        assert "the photo one, B." in fx.delivered()[EBAY_MAIN][0]


# -- which chat is a project's main --------------------------------------------


class TestFindMain:
    async def test_oldest_open_chat_without_seats(self, fx: _Fx, folders) -> None:
        await fx.repo.save(thread_id=404, session_id="s-404", working_dir=folders["ebay-bot"])
        assert await find_main(fx.store, fx.repo, folders["ebay-bot"]) == EBAY_MAIN

    async def test_helpers_closed_and_ultraplan_never_lead(self, fx: _Fx, folders) -> None:
        await fx.store.set(
            META_KEY.format(thread_id=EBAY_MAIN),
            json.dumps({"role": "helper", "parent_thread_id": "1"}),
        )
        await fx.repo.request_close(ACME_MAIN, CloseAuthority.USER_INSTRUCTION)
        assert await find_main(fx.store, fx.repo, folders["ebay-bot"]) is None
        assert await find_main(fx.store, fx.repo, folders["acme-email"]) is None
        # Ultraplan's own folder still leads to the project's real chat.
        assert await find_main(fx.store, fx.repo, folders["discord-bot"]) == BOT_MAIN

    async def test_a_seated_side_chat_listed_under_ultraplan_is_not_a_main(
        self, fx: _Fx, folders
    ) -> None:
        """5 Dec UTC: a piece went to the daily email-report chat, the only seated
        chat in Ultraplan's folder, which is listed under Ultraplan as its side chat."""
        await fx.repo.save(thread_id=606, session_id="s-606", working_dir=folders["new-shop"])
        await take_seat(fx.store, 606, folders["new-shop"], since="2026-12-03 09:00:00")
        await add_child(fx.store, ULTRA, 606)
        assert await find_main(fx.store, fx.repo, folders["new-shop"]) is None

    async def test_any_chat_with_a_parent_or_a_helper_title_is_not_a_main(
        self, fx: _Fx, folders
    ) -> None:
        # A parent but no helper role (older spawns): still not a project's main.
        await fx.store.set(
            META_KEY.format(thread_id=EBAY_MAIN), json.dumps({"parent_thread_id": "1"})
        )
        assert await find_main(fx.store, fx.repo, folders["ebay-bot"]) is None
        await take_seat(
            fx.store,
            ACME_MAIN,
            folders["acme-email"],
            title="[plan] helper for acme: daily report",
        )
        assert await find_main(fx.store, fx.repo, folders["acme-email"]) is None

    async def test_a_project_chat_ultraplan_opened_is_that_projects_main(
        self, fx: _Fx, folders
    ) -> None:
        """6-7 Dec: 6 of 7 project homes duplicated a chat Ultraplan had opened, because
        a chat whose parent is Ultraplan was never seen as a main."""
        await fx.store.set(
            META_KEY.format(thread_id=EBAY_MAIN), json.dumps({"parent_thread_id": str(ULTRA)})
        )
        assert await find_main(fx.store, fx.repo, folders["ebay-bot"]) == EBAY_MAIN
        # The oldest open one leads when there are already two.
        await fx.repo.save(thread_id=707, session_id="s-707", working_dir=folders["ebay-bot"])
        await fx.store.set(
            META_KEY.format(thread_id=707), json.dumps({"parent_thread_id": str(ULTRA)})
        )
        # Synthetic IDs share one Discord timestamp; make record age deterministic.
        import aiosqlite

        async with aiosqlite.connect(fx.repo.db_path) as db:
            await db.executemany(
                "UPDATE sessions SET created_at = ? WHERE thread_id = ?",
                [("2026-12-01 09:00:00", EBAY_MAIN), ("2026-12-02 09:00:00", 707)],
            )
            await db.commit()
        assert await find_main(fx.store, fx.repo, folders["ebay-bot"]) == EBAY_MAIN

    async def test_ultraplans_helpers_are_still_not_mains(self, fx: _Fx, folders) -> None:
        await fx.store.set(
            META_KEY.format(thread_id=EBAY_MAIN),
            json.dumps({"parent_thread_id": str(ULTRA), "role": "helper"}),
        )
        assert await find_main(fx.store, fx.repo, folders["ebay-bot"]) is None
        await fx.store.set(
            META_KEY.format(thread_id=ACME_MAIN),
            json.dumps({"parent_thread_id": str(ULTRA), "title": "helper for acme: tidy"}),
        )
        assert await find_main(fx.store, fx.repo, folders["acme-email"]) is None

    async def test_a_seated_main_wins(self, fx: _Fx, folders) -> None:
        await take_seat(fx.store, EBAY_MAIN, folders["ebay-bot"], since="2026-12-03 10:00:00")
        await fx.repo.save(thread_id=505, session_id="s-505", working_dir=folders["ebay-bot"])
        await take_seat(fx.store, 505, folders["ebay-bot"], since="2026-12-03 09:00:00")
        assert await find_main(fx.store, fx.repo, folders["ebay-bot"]) == 505

    async def _chat(self, fx: _Fx, folder: str, when: str, created_at: str) -> int:
        """An open chat whose thread was made at ``when`` (UTC) and whose stored
        record says ``created_at`` (local time, as the database writes it)."""
        import aiosqlite

        made = dt.datetime.fromisoformat(when).replace(tzinfo=dt.UTC)
        tid = discord.utils.time_snowflake(made)
        await fx.repo.save(thread_id=tid, session_id=f"s-{tid}", working_dir=folder)
        async with aiosqlite.connect(fx.repo.db_path) as db:
            await db.execute(
                "UPDATE sessions SET created_at = ? WHERE thread_id = ?", (created_at, tid)
            )
            await db.commit()
        return tid

    @staticmethod
    def _local(when: str) -> str:
        made = dt.datetime.fromisoformat(when).replace(tzinfo=dt.UTC).astimezone()
        return made.replace(tzinfo=None).isoformat(sep=" ", timespec="seconds")

    async def test_a_part_2_takes_its_part_1s_place(self, fx: _Fx, folders) -> None:
        """7 Dec: Blue Harbor pieces went to a side chat made after part 1 but before part 2."""
        folder = folders["new-shop"]
        part1 = await self._chat(
            fx, folder, "2026-12-01 09:00:00", self._local("2026-12-01 09:00:00")
        )
        side = await self._chat(
            fx, folder, "2026-12-03 09:00:00", self._local("2026-12-03 09:00:00")
        )
        part2 = await self._chat(
            fx, folder, "2026-12-06 09:00:00", self._local("2026-12-06 09:00:00")
        )
        await record_continuation(fx.store, part1, part2)
        await fx.repo.request_close(part1, CloseAuthority.USER_INSTRUCTION)
        assert side < part2
        assert await find_main(fx.store, fx.repo, folder) == part2

    async def test_a_handed_off_part_1_is_never_the_main(self, fx: _Fx, folders) -> None:
        folder = folders["new-shop"]
        part1 = await self._chat(
            fx, folder, "2026-12-01 09:00:00", self._local("2026-12-01 09:00:00")
        )
        part2 = await self._chat(
            fx, folder, "2026-12-06 09:00:00", self._local("2026-12-06 09:00:00")
        )
        await record_continuation(fx.store, part1, part2)
        # Part 1 is still open (finishing its last reply): part 2 is still the main.
        assert await find_main(fx.store, fx.repo, folder) == part2
        # Even when part 2 has gone too, part 1 does not come back as main.
        await fx.repo.request_close(part2, CloseAuthority.USER_INSTRUCTION)
        assert await find_main(fx.store, fx.repo, folder) is None
        # Seated or not.
        await take_seat(fx.store, part1, folder, since="2026-12-01 09:00:00")
        assert await find_main(fx.store, fx.repo, folder) is None

    async def test_age_is_the_threads_real_age(self, fx: _Fx, folders) -> None:
        """7 Dec 07:55: Blue Harbor's part 1 record had created_at rewritten to 07:36."""
        folder = folders["new-shop"]
        real_main = await self._chat(
            fx, folder, "2026-12-01 09:00:00", self._local("2026-12-07 07:36:00")
        )
        side = await self._chat(
            fx, folder, "2026-12-03 09:00:00", self._local("2026-12-03 09:00:00")
        )
        assert side
        assert await find_main(fx.store, fx.repo, folder) == real_main

    async def test_saved_seats_use_the_real_age_too(self, fx: _Fx, folders) -> None:
        """Checker, 7 Dec: seats copy the stored created_at, so a rewritten part 1 record
        gave its part 2 a late seat and the side chat's seat won."""
        from claude_discord.folder_main import inherit_seat

        folder = folders["new-shop"]
        rewritten = self._local("2026-12-07 07:36:00")
        side_made = self._local("2026-12-03 09:00:00")
        part1 = await self._chat(fx, folder, "2026-12-01 09:00:00", rewritten)
        side = await self._chat(fx, folder, "2026-12-03 09:00:00", side_made)
        part2 = await self._chat(
            fx, folder, "2026-12-06 09:00:00", self._local("2026-12-06 09:00:00")
        )
        await take_seat(fx.store, part1, folder, since=rewritten)
        await take_seat(fx.store, side, folder, since=side_made)
        await record_continuation(fx.store, part1, part2)
        await inherit_seat(fx.store, part1, part2, folder)
        assert await find_main(fx.store, fx.repo, folder) == part2
        # Without the part 2: the real part 1 is older than the side chat.
        await fx.store.delete(CONTINUED_KEY.format(thread_id=part1))
        await fx.repo.request_close(part2, CloseAuthority.USER_INSTRUCTION)
        await fx.store.delete(SEAT_KEY.format(thread_id=part1))  # drop the moved seat
        await take_seat(fx.store, part1, folder, since=rewritten)
        assert await find_main(fx.store, fx.repo, folder) == part1

    async def test_ultraplan_takes_no_seat(self, fx: _Fx, folders) -> None:
        hints = await folder_hints(
            store=fx.store,
            repo=fx.repo,
            thread_id=ULTRA,
            folder=folders["discord-bot"],
            title="Ultraplan",
            created_at="2000-01-01 00:00:00",
        )
        assert hints == []
        assert await folder_main(fx.store, fx.repo, folders["discord-bot"]) is None


# -- the Ultraplan chat's own turns ------------------------------------------------


class TestUltraplanTurn:
    @pytest.mark.real_system_context
    async def test_its_turns_get_the_hint(
        self, db_path: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from claude_code_core.memory_surface import MemorySurface
        from claude_discord.cogs._run_helper import _build_system_context
        from claude_discord.cogs.run_config import RunConfig

        surface = MemorySurface()
        backend_settings = MagicMock()
        backend_settings.repo = SettingsRepository(db_path)
        runner = MagicMock()
        runner.working_dir = "/tmp/example"
        runner.api_port = 8080
        config = RunConfig(
            surface=surface,
            runner=runner,
            prompt=RANT,
            repo=SessionRepository(db_path),
            backend_settings=backend_settings,
            notify_user_id=488,
        )
        context = await _build_system_context(config)
        assert context is not None and "You are Ultraplan" not in context

        monkeypatch.setenv("CCDB_ULTRAPLAN_THREAD_ID", str(int(surface.thread_key)))
        context = await _build_system_context(config)
        assert context is not None and "You are Ultraplan" in context

    async def test_only_his_own_messages_there_are_remembered(self, db_path: str, on: None) -> None:
        from claude_discord.cogs.claude_chat import ClaudeChatCog

        store = SettingsRepository(db_path)
        repo = MagicMock()
        repo.get = AsyncMock(return_value=None)
        chat = ClaudeChatCog(bot=MagicMock(), repo=repo, runner=MagicMock(), settings_repo=store)

        def message(channel_id: int, text: str, *, bot: bool = False) -> MagicMock:
            msg = MagicMock(spec=discord.Message)
            msg.id = 1
            msg.content = text
            msg.attachments = []
            msg.channel = MagicMock(id=channel_id)
            msg.author = MagicMock(bot=bot)
            return msg

        prompt, _ = await chat._build_prompt_and_images(message(ULTRA, RANT))
        assert prompt == RANT
        await chat._build_prompt_and_images(message(ULTRA, "a bot line", bot=True))
        await chat._build_prompt_and_images(message(BOT_MAIN, "another chat"))
        assert await load_sources(store, ULTRA) == [RANT]


# -- unclear or new project: a Deck card instead of sending ---------------------

CARDS_RANT = (
    "On eBay, the listing photos come out dark, can we brighten them before posting?\n"
    "The thing with the guy from Tuesday needs a follow-up email by Friday.\n"
    "And I want to start a dog-walking app, people book a walk and pay in the app."
)
UNCLEAR_WORDS = "The thing with the guy from Tuesday needs a follow-up email by Friday."
NEW_WORDS = "And I want to start a dog-walking app, people book a walk and pay in the app."


class _FakeDeck:
    def __init__(self, fail: bool = False) -> None:
        self.calls: list[tuple[str, list[dict], str]] = []
        self.fail = fail

    def add_cards(self, folder: str, cards: list[dict], *, topic: str) -> list[str]:
        from claude_discord.deck_cards import DeckError

        if self.fail:
            raise DeckError("patch rejected")
        start = sum(len(c) for _, c, _ in self.calls)
        self.calls.append((folder, cards, topic))
        return [f"q{start + i + 1}" for i in range(len(cards))]


@pytest.fixture
def deck(monkeypatch: pytest.MonkeyPatch) -> _FakeDeck:
    fake = _FakeDeck()
    monkeypatch.setenv("CCDB_ULTRAPLAN_CARDS", "on")
    monkeypatch.setattr("claude_discord.ext.api_server.deck_writer_from_env", lambda: fake)
    return fake


class TestCards:
    async def test_unclear_and_new_project_become_two_cards_and_send_nothing_there(
        self, fx: _Fx, folders: dict[str, str], deck: _FakeDeck
    ) -> None:
        """Works when: one unclear project + one new idea = two Deck cards, no wrong chat."""
        await remember_source(fx.store, ULTRA, CARDS_RANT)
        resp = await fx.route(
            [
                {"project": "eBay", "folder": folders["ebay-bot"], "text": EBAY_PIECE},
                {"card": "unclear", "choices": ["Acme email", "eBay"], "text": UNCLEAR_WORDS},
                {"card": "new", "project": "Dog-walking app", "text": NEW_WORDS},
            ],
            request_id="rant-cards",
        )
        assert resp.status == 202, await resp.text()
        body = await resp.json()
        assert [p["action"] for p in body["pieces"]] == ["delivered", "card", "card"]
        assert body["pieces"][1] == {
            "project": "",
            "action": "card",
            "card": "unclear",
            "card_id": "q1",
        }
        assert body["pieces"][2]["card"] == "new" and body["pieces"][2]["card_id"] == "q2"
        assert body["cards"] == ["q1", "q2"]
        await asyncio.sleep(0)

        # Only eBay got a message; the card pieces went nowhere in Discord.
        assert set(fx.delivered()) == {EBAY_MAIN}
        fx.cog.spawn_session.assert_not_awaited()

        # Both cards are on Ultraplan's own tab (its chat's folder), with their words.
        [(folder, cards, _topic)] = deck.calls
        assert folder == folders["discord-bot"]
        unclear, new = cards
        assert unclear["title"].startswith("Which project is this about")
        assert UNCLEAR_WORDS in unclear["body"] and "Nothing was sent" in unclear["body"]
        assert [o["text"] for o in unclear["options"]][:2] == [
            "Send it to Acme email",
            "Send it to eBay",
        ]
        assert unclear["rec"]["option"] == "A"
        assert [o["k"] for o in unclear["options"]] == ["A", "B", "C", "D"]
        assert new["title"] == 'Start a new project for "Dog-walking app"?'
        assert NEW_WORDS in new["body"]
        for card in cards:
            assert card["status"] == "open" and card["level"] == "yours"

        # A retry of the same message neither sends again nor doubles a card.
        again = await fx.route([{"card": "new", "text": NEW_WORDS}], request_id="rant-cards")
        assert again.status == 200 and len(deck.calls) == 1

    async def test_a_folder_that_does_not_exist_becomes_a_new_project_card(
        self, fx: _Fx, deck: _FakeDeck
    ) -> None:
        await remember_source(fx.store, ULTRA, CARDS_RANT)
        resp = await fx.route(
            [{"project": "Dog walks", "folder": "/nowhere/dog-walks", "text": NEW_WORDS}]
        )
        assert resp.status == 202, await resp.text()
        piece = (await resp.json())["pieces"][0]
        assert piece["action"] == "card" and piece["card"] == "new"
        assert deck.calls[0][1][0]["title"] == 'Start a new project for "Dog walks"?'
        await asyncio.sleep(0)
        fx.cog.deliver_relayed_message.assert_not_called()

    async def test_a_card_piece_must_still_be_his_words(self, fx: _Fx, deck: _FakeDeck) -> None:
        await remember_source(fx.store, ULTRA, CARDS_RANT)
        resp = await fx.route([{"card": "unclear", "text": "He wants to email someone."}])
        assert resp.status == 422 and deck.calls == []

    async def test_cards_off_refuses_card_pieces_and_sends_nothing(
        self, fx: _Fx, folders: dict[str, str]
    ) -> None:
        await remember_source(fx.store, ULTRA, CARDS_RANT)
        resp = await fx.route(
            [
                {"folder": folders["ebay-bot"], "text": EBAY_PIECE},
                {"card": "unclear", "text": UNCLEAR_WORDS},
            ]
        )
        assert resp.status == 400 and "cards are off" in (await resp.json())["error"]
        await asyncio.sleep(0)
        fx.cog.deliver_relayed_message.assert_not_called()

    async def test_a_deck_that_fails_reports_the_card_pieces_failed(
        self, fx: _Fx, folders: dict[str, str], deck: _FakeDeck
    ) -> None:
        deck.fail = True
        await remember_source(fx.store, ULTRA, CARDS_RANT)
        resp = await fx.route(
            [
                {"folder": folders["ebay-bot"], "text": EBAY_PIECE},
                {"card": "unclear", "text": UNCLEAR_WORDS},
            ]
        )
        assert resp.status == 502
        assert [p["action"] for p in (await resp.json())["pieces"]] == ["delivered", "failed"]

    async def test_no_deck_configured_means_cards_are_off(
        self, fx: _Fx, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CCDB_ULTRAPLAN_CARDS", "on")
        await remember_source(fx.store, ULTRA, CARDS_RANT)
        resp = await fx.route([{"card": "new", "project": "Dogs", "text": NEW_WORDS}])
        assert resp.status == 400 and "cards are off" in (await resp.json())["error"]


_REAL_DECK = Path("/home/user/projects/grill-with-ui/server.mjs")
_NODE = shutil.which("node") or "/home/user/.local/bin/node"


@pytest.mark.skipif(
    not (_REAL_DECK.is_file() and Path(_NODE).exists()), reason="the real Deck is not here"
)
async def test_works_when_two_real_deck_cards_and_nothing_sent(
    fx: _Fx, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The works-when line end to end, on a scratch Deck home (never the live one)."""
    home = tmp_path / "deck-home"
    home.mkdir()
    monkeypatch.setenv("CCDB_ULTRAPLAN_CARDS", "on")
    monkeypatch.setenv("CCDB_DECK_HOME", str(home))
    monkeypatch.setenv("CCDB_DECK_SERVER", str(_REAL_DECK))
    monkeypatch.setenv("CCDB_DECK_NODE", _NODE)
    await remember_source(fx.store, ULTRA, CARDS_RANT)
    resp = await fx.route(
        [
            {"card": "unclear", "choices": ["Acme email"], "text": UNCLEAR_WORDS},
            {"card": "new", "project": "Dog-walking app", "text": NEW_WORDS},
        ]
    )
    assert resp.status == 202, await resp.text()
    assert (await resp.json())["cards"] == ["q1", "q2"]
    ultraplan_folder = (await fx.repo.get(ULTRA)).working_dir  # type: ignore[union-attr]
    assert count_open_cards(home, ultraplan_folder) == 2
    await asyncio.sleep(0)
    fx.cog.deliver_relayed_message.assert_not_called()
    fx.cog.spawn_session.assert_not_awaited()


class TestCardParse:
    def test_card_pieces_need_no_folder(self) -> None:
        pieces, error = parse_pieces(
            {
                "pieces": [
                    {"card": "unclear", "text": "a", "choices": ["eBay", " Acme "]},
                    {"card": "new", "project": "Dogs", "text": "b"},
                ]
            }
        )
        assert error is None
        assert pieces[0].card == "unclear" and pieces[0].choices == ("eBay", "Acme")
        assert pieces[0].folder == "" and pieces[1].project == "Dogs"

    def test_unknown_card_kind_is_refused(self) -> None:
        _, error = parse_pieces({"pieces": [{"card": "maybe", "text": "a"}]})
        assert error is not None and "card" in error

    def test_choices_must_be_a_short_list_of_names(self) -> None:
        _, error = parse_pieces({"pieces": [{"card": "unclear", "text": "a", "choices": "eBay"}]})
        assert error is not None and "choices" in error

    def test_hint_mentions_cards_only_when_on(self, monkeypatch: pytest.MonkeyPatch) -> None:
        assert '"card"' not in build_ultraplan_hint(thread_id=ULTRA)
        monkeypatch.setenv("CCDB_ULTRAPLAN_CARDS", "on")
        assert '"card": "unclear"' in build_ultraplan_hint(thread_id=ULTRA)
