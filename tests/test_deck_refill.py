"""Deck refill (Casey, 12 Dec 07:38): "when I answer all the cards it just stops giving me
stuff... I really don't read anything on Discord, I just look at the deck."

After an Ultraplan-routed message finishes in a project's chat, a Deck tab that ran low
wakes that project's main chat (one queued message) to put its next decisions up as cards.
All Deck homes here are made up (scratch folders), never their live Deck.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import discord
import pytest

from claude_discord import deck_refill
from claude_discord.deck_status import deck_key, project_root

ULTRAPLAN_ID = 1_578_711_820_926_189_620
MAIN_CHAT = 4242


def _card(n: int, status: str = "open", options: list[str] | None = None) -> dict[str, Any]:
    texts = options if options is not None else ["Yes", "No"]
    return {
        "id": f"q{n}",
        "title": f"Card {n}",
        "status": status,
        "options": [{"label": chr(65 + i), "text": t} for i, t in enumerate(texts)],
    }


def _deck(home: Path, folder: Path, cards: list[dict[str, Any]], session: str = "s1") -> None:
    """One project tab on a scratch Deck, laid out the way the Deck keeps it."""
    tab = home / "sessions" / deck_key(project_root(folder)) / session
    tab.mkdir(parents=True, exist_ok=True)
    state = {"project": str(folder), "questions": cards}
    (tab / "state.json").write_text(json.dumps(state), encoding="utf-8")


class Clock:
    def __init__(self) -> None:
        self.now = 1_000_000.0

    def __call__(self) -> float:
        return self.now


class Chats:
    """The bot side: which chat is a folder's main, and what was queued to whom."""

    def __init__(self, mains: dict[str, int | None]) -> None:
        self.mains = mains
        self.sent: list[tuple[int, str]] = []
        self.looked: list[str] = []
        self.ok = True

    async def find_main(self, folder: str) -> int | None:
        self.looked.append(folder)
        return self.mains.get(folder)

    async def send(self, chat: int, text: str) -> bool:
        if self.ok:
            self.sent.append((chat, text))
        return self.ok


@pytest.fixture
def scratch(tmp_path: Path) -> tuple[Path, Path, Path]:
    home = tmp_path / "deck-home"
    (home / "sessions").mkdir(parents=True)
    project = tmp_path / "blue-harbor"
    project.mkdir()
    return home, project, tmp_path / "state" / "deck-refill.json"


def _refill(home: Path, chats: Chats, state: Path, clock: Clock | None = None) -> Any:
    return deck_refill.Refill(
        home,
        find_main=chats.find_main,
        send=chats.send,
        state_file=state,
        clock=clock or Clock(),
    )


# -- works-when 1: a tab at 0 with a main chat gets exactly one queued wake -------------


async def test_tab_at_zero_with_a_main_chat_gets_exactly_one_wake(
    scratch: tuple[Path, Path, Path],
) -> None:
    home, project, state = scratch
    # Everything answered; a "Got it" info card is a note, not a question: still 0.
    _deck(home, project, [_card(1, "answered"), _card(2, "answered"), _card(3, "open", ["Got it"])])
    chats = Chats({str(project): MAIN_CHAT})
    refill = _refill(home, chats, state)

    woken = await refill.after_routing([str(project), str(project)])

    assert woken == [MAIN_CHAT]
    assert len(chats.sent) == 1
    chat, text = chats.sent[0]
    assert chat == MAIN_CHAT
    assert "0 open cards" in text and "Deck" in text


async def test_wake_words_ask_for_cards_not_discord_talk(
    scratch: tuple[Path, Path, Path],
) -> None:
    home, project, state = scratch
    _deck(home, project, [_card(1, "answered")])
    chats = Chats({str(project): MAIN_CHAT})
    await _refill(home, chats, state).after_routing([str(project)])
    (_, text) = chats.sent[0]
    assert "only reads the Deck" in text
    assert "question or result" in text and "next decisions" in text


async def test_tab_running_low_also_wakes(scratch: tuple[Path, Path, Path]) -> None:
    """Under 3 open cards counts as running dry (their inbox line: 'under ~5')."""
    home, project, state = scratch
    _deck(home, project, [_card(1), _card(2), _card(3, "answered")])
    chats = Chats({str(project): MAIN_CHAT})
    assert await _refill(home, chats, state).after_routing([str(project)]) == [MAIN_CHAT]
    assert "2 open cards" in chats.sent[0][1]


async def test_open_cards_of_every_session_on_the_tab_count(
    scratch: tuple[Path, Path, Path],
) -> None:
    home, project, state = scratch
    _deck(home, project, [_card(1), _card(2)], session="s1")
    _deck(home, project, [_card(3)], session="s2")
    chats = Chats({str(project): MAIN_CHAT})
    assert await _refill(home, chats, state).after_routing([str(project)]) == []


# -- works-when 2: not again within 30 minutes; 3+ open cards never --------------------


async def test_same_tab_not_woken_again_within_30_minutes(
    scratch: tuple[Path, Path, Path],
) -> None:
    home, project, state = scratch
    _deck(home, project, [])
    chats = Chats({str(project): MAIN_CHAT})
    clock = Clock()
    refill = _refill(home, chats, state, clock)

    assert await refill.after_routing([str(project)]) == [MAIN_CHAT]
    clock.now += 29 * 60
    assert await refill.after_routing([str(project)]) == []
    clock.now += 2 * 60  # 31 minutes after the first wake
    assert await refill.after_routing([str(project)]) == [MAIN_CHAT]
    assert len(chats.sent) == 2


async def test_thirty_minutes_hold_across_a_bot_restart(
    scratch: tuple[Path, Path, Path],
) -> None:
    home, project, state = scratch
    _deck(home, project, [])
    chats = Chats({str(project): MAIN_CHAT})
    clock = Clock()
    assert await _refill(home, chats, state, clock).after_routing([str(project)]) == [MAIN_CHAT]
    clock.now += 10 * 60
    restarted = _refill(home, chats, state, clock)  # a fresh process reads the saved time
    assert await restarted.after_routing([str(project)]) == []
    assert len(chats.sent) == 1


async def test_tab_with_three_or_more_open_cards_is_never_woken(
    scratch: tuple[Path, Path, Path],
) -> None:
    home, project, state = scratch
    chats = Chats({str(project): MAIN_CHAT})
    clock = Clock()
    refill = _refill(home, chats, state, clock)
    for n in (3, 4, 12):
        _deck(home, project, [_card(i) for i in range(n)])
        clock.now += 3600
        assert await refill.after_routing([str(project)]) == []
    assert chats.sent == []
    assert chats.looked == [], "a full tab never even looks up its chat"


# -- works-when 3: no main chat (closed or none) is skipped without error ---------------


async def test_tab_without_a_main_chat_is_skipped_without_error(
    scratch: tuple[Path, Path, Path],
) -> None:
    home, project, state = scratch
    _deck(home, project, [])
    chats = Chats({str(project): None})  # closed or never opened: no main
    refill = _refill(home, chats, state)
    assert await refill.after_routing([str(project)]) == []
    assert chats.sent == []
    # Not counted as woken: once a main chat exists, the next routed message wakes it.
    chats.mains[str(project)] = MAIN_CHAT
    assert await refill.after_routing([str(project)]) == [MAIN_CHAT]


async def test_a_main_chat_lookup_that_fails_is_skipped_and_the_rest_still_wake(
    scratch: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    home, project, state = scratch
    other = tmp_path / "acme"
    other.mkdir()
    _deck(home, project, [])
    _deck(home, other, [])
    chats = Chats({str(other): 99})

    async def find_main(folder: str) -> int | None:
        if folder == str(project):
            raise RuntimeError("session store unreadable")
        return await chats.find_main(folder)

    refill = deck_refill.Refill(
        home, find_main=find_main, send=chats.send, state_file=state, clock=Clock()
    )
    assert await refill.after_routing([str(project), str(other)]) == [99]


async def test_folder_with_no_deck_tab_is_not_woken(scratch: tuple[Path, Path, Path]) -> None:
    """No tab at all is not 'ran out' (same rule as zero-card close)."""
    home, project, state = scratch
    chats = Chats({str(project): MAIN_CHAT})
    assert await _refill(home, chats, state).after_routing([str(project)]) == []
    assert chats.sent == []


async def test_a_refused_wake_is_tried_again_next_time(scratch: tuple[Path, Path, Path]) -> None:
    home, project, state = scratch
    _deck(home, project, [])
    chats = Chats({str(project): MAIN_CHAT})
    chats.ok = False  # e.g. the relay guard's cooldown said no
    refill = _refill(home, chats, state)
    assert await refill.after_routing([str(project)]) == []
    chats.ok = True
    assert await refill.after_routing([str(project)]) == [MAIN_CHAT]


async def test_unreadable_or_missing_deck_home_does_nothing(tmp_path: Path) -> None:
    chats = Chats({"/p": MAIN_CHAT})
    refill = _refill(tmp_path / "nowhere", chats, tmp_path / "s.json")
    assert await refill.after_routing(["/p"]) == []
    assert chats.looked == []


# -- the live path: the thread-message queue (POST /api/threads/<id>/message) ----------


def _server(home: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    monkeypatch.setenv("CCDB_DECK_HOME", str(home))
    monkeypatch.setenv("CCDB_ULTRAPLAN_THREAD_ID", str(ULTRAPLAN_ID))
    monkeypatch.setenv("CCDB_ULTRAPLAN_WORKERS_DIR", str(tmp_path / "workers"))
    server = MagicMock()
    server._relay_to_thread = AsyncMock(return_value=MagicMock(status=202))
    deck_refill.forget()
    return server


async def test_live_wake_goes_through_the_thread_message_queue(
    scratch: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    home, project, _state = scratch
    _deck(home, project, [])
    server = _server(home, monkeypatch, tmp_path)
    with patch("claude_discord.ultraplan.find_main", AsyncMock(return_value=MAIN_CHAT)):
        await deck_refill.after_ultraplan(server, [str(project)])
        await deck_refill.after_ultraplan(server, [str(project)])  # same tab, minutes later
    server._relay_to_thread.assert_awaited_once()
    kwargs = server._relay_to_thread.await_args.kwargs
    assert kwargs["thread_id"] == MAIN_CHAT
    assert kwargs["data"]["mode"] == "queue"
    assert kwargs["data"]["from_thread"] == ULTRAPLAN_ID
    assert "Deck" in kwargs["data"]["text"]
    assert (tmp_path / "workers" / "deck-refill.json").is_file()


async def test_live_wake_is_off_without_a_deck_or_when_switched_off(
    scratch: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    home, project, _state = scratch
    _deck(home, project, [])
    server = _server(home, monkeypatch, tmp_path)
    found = AsyncMock(return_value=MAIN_CHAT)
    with patch("claude_discord.ultraplan.find_main", found):
        monkeypatch.setenv(deck_refill.ENV, "off")
        await deck_refill.after_ultraplan(server, [str(project)])
        monkeypatch.delenv(deck_refill.ENV)
        monkeypatch.delenv("CCDB_DECK_HOME")
        await deck_refill.after_ultraplan(server, [str(project)])
    server._relay_to_thread.assert_not_awaited()


async def test_live_wake_never_raises(
    scratch: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    home, project, _state = scratch
    _deck(home, project, [])
    server = _server(home, monkeypatch, tmp_path)
    server._relay_to_thread = AsyncMock(side_effect=RuntimeError("discord down"))
    with patch("claude_discord.ultraplan.find_main", AsyncMock(return_value=MAIN_CHAT)):
        await deck_refill.after_ultraplan(server, [str(project)])  # logged, not raised


# -- the call sites: where an Ultraplan-routed message finishes in a project chat -------


async def test_sorted_piece_finishing_in_its_chat_wakes_a_dry_tab_once(
    scratch: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The live route (sorters on): their words go to the project chat; when that turn
    ends and the tab is at 0, one wake is queued to that chat."""
    from claude_discord import ultraplan_sorters as us
    from claude_discord.ext import ultraplan_sorters_api as api
    from tests.test_ultraplan_sorters import FakeChat, _deliver_with, _real_cog

    home, project, _state = scratch
    _deck(home, project, [_card(1, "answered")])
    server = _server(home, monkeypatch, tmp_path)
    chat = FakeChat(MAIN_CHAT)
    cog = _real_cog()
    server.bot.cogs.get.return_value = cog
    server.bot.get_channel = lambda cid: {MAIN_CHAT: chat}.get(int(cid))
    server.ultraplan_workers.enabled.return_value = False
    server._ultraplan_opened = {}
    sorters = api.UltraplanSorters(server)
    piece = us.Piece(71, 0, us.SEND, "Blue Harbor", str(project), "Card one A. Go on.")
    with patch("claude_discord.ultraplan.find_main", AsyncMock(return_value=MAIN_CHAT)):
        await _deliver_with(tmp_path, sorters, chat, piece)
        await asyncio.gather(*list(sorters._turns))
    server._relay_to_thread.assert_awaited_once()
    assert server._relay_to_thread.await_args.kwargs["thread_id"] == MAIN_CHAT


async def test_spoken_card_answers_finishing_in_their_chat_wake_a_dry_tab(
    scratch: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The fixed rules' route ("two one nine five A"): the answer is saved, the chat is
    told; when that turn ends and the tab is at 0, one wake is queued."""
    from claude_discord.ext.ultraplan_rules_api import LiveWork

    home, project, _state = scratch
    _deck(home, project, [_card(2195, "answered")])
    server = _server(home, monkeypatch, tmp_path)
    thread = MagicMock(spec=discord.Thread)
    thread.id = MAIN_CHAT
    cog = MagicMock()

    async def turn(thread: Any, text: str, *, posted_sink: Any = None, **kw: Any) -> None:
        await posted_sink(["9"])

    cog.deliver_relayed_message = turn
    server.ultraplan_workers.enabled.return_value = False
    server.bot.cogs.get.return_value = cog
    server.bot.get_channel.return_value = thread
    live = LiveWork(server)
    with (
        patch("claude_discord.ext.ultraplan_rules_api.find_main", AsyncMock(return_value=31)),
        patch("claude_discord.ultraplan.find_main", AsyncMock(return_value=MAIN_CHAT)),
    ):
        assert await live.deliver(str(project), "2195 A", key="k1") is True
        await asyncio.gather(*list(live._tasks))
    server._relay_to_thread.assert_awaited_once()
    assert server._relay_to_thread.await_args.kwargs["thread_id"] == MAIN_CHAT
