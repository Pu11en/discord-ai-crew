"""Morning card: the day's first Ultraplan reply starts with a short catch-up."""

from __future__ import annotations

import datetime as dt
import json
import os
import tempfile
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import discord
import pytest

from claude_discord import morning_card as mc
from claude_discord import ultraplan_status as us
from claude_discord.cogs.claude_chat import ClaudeChatCog
from claude_discord.database.models import init_db
from claude_discord.database.settings_repo import SettingsRepository

ULTRA = 5150
DAY1 = dt.datetime(2026, 12, 7, 7, 30).timestamp()
DAY1_LATER = dt.datetime(2026, 12, 7, 15, 0).timestamp()
DAY2 = dt.datetime(2026, 12, 8, 6, 45).timestamp()
CHOICE = "Which welcome email look do you like?"


def _iso(ts: float) -> str:
    return dt.datetime.fromtimestamp(ts).astimezone().isoformat()


def _snapshot(folder: str) -> us.Snapshot:
    """A real status snapshot: a yes waiting, a finished piece, one open Deck choice."""
    return us.collect(
        now=time.time(),
        yeses=[{"folder": folder, "project": "Acme email system", "title": "send the email"}],
        finished=[{"folder": folder, "at": time.time() - 60, "words": "wrote the welcome email"}],
        deck=[{"folder": folder, "open": 1, "titles": [CHOICE]}],
        crews={Path(folder).name.lower(): "vega"},
    )


def _build(ended: str) -> dict[str, object]:
    return {
        "title": "Discord Bot: quiet builds",
        "events": ["06:10 jog-dots failed check 1", "06:40 jog-dots passed its check"],
        "parts": [
            {
                "name": "jog-dots",
                "goal": "Jog's build line gets a dot. More words here.",
                "state": "merged",
                "rounds": 0,
                "ended_at": ended,
            },
            # Just passed its check: no end time until it is merged.
            {"name": "youtube-links", "state": "passed", "rounds": 0, "ended_at": ""},
            {"name": "brief-texts", "state": "building", "rounds": 0, "ended_at": ""},
        ],
    }


@pytest.fixture
def folder(tmp_path: Path) -> str:
    path = tmp_path / "acme-email-system"
    path.mkdir()
    return str(path)


@pytest.fixture
async def store():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    await init_db(path)
    repo = SettingsRepository(path)
    await repo.set("ultrabuild:index", json.dumps(["b1"]))
    await repo.set("ultrabuild:build:b1", json.dumps(_build(_iso(time.time() - 3600))))
    yield repo
    os.unlink(path)


@pytest.fixture
def live(monkeypatch: pytest.MonkeyPatch, store: SettingsRepository, folder: str):
    """Morning card and status on, the Ultraplan channel set, a live status source."""
    monkeypatch.setenv(mc.ENV, "on")
    monkeypatch.setenv(us.ENV, "on")
    monkeypatch.setenv("CCDB_ULTRAPLAN_CHANNEL_ID", str(ULTRA))
    monkeypatch.delenv("CCDB_DECK_HOME", raising=False)

    async def source() -> us.Snapshot:
        return _snapshot(folder)

    us.register(source)
    mc.use_store(store)
    yield store
    us.register(None)
    mc._given.clear()


def _message(text: str, message_id: int = 77) -> MagicMock:
    msg = MagicMock(spec=discord.Message)
    msg.id = message_id
    msg.author = MagicMock(bot=False, id=42)
    msg.type = discord.MessageType.default
    msg.content = text
    msg.attachments = []
    channel = MagicMock(spec=discord.TextChannel)
    channel.id = ULTRA
    channel.category_id = None
    channel.category = None
    channel.name = "ultraplan"
    channel.send = AsyncMock()
    msg.channel = channel
    return msg


def _cog(store: SettingsRepository) -> ClaudeChatCog:
    bot = MagicMock()
    bot.user = MagicMock()
    runner = MagicMock()
    runner.clone = MagicMock(return_value=MagicMock())
    repo = MagicMock()
    repo.get = AsyncMock(return_value=None)
    repo.ensure_working_dir = AsyncMock()
    cog = ClaudeChatCog(bot=bot, repo=repo, runner=runner, channel_ids={1}, settings_repo=store)
    cog._run_claude = AsyncMock()  # type: ignore[method-assign]
    cog._old_ultraplan_folder = AsyncMock(return_value=None)  # type: ignore[method-assign]
    cog._build_prompt_and_images = AsyncMock(  # type: ignore[method-assign]
        side_effect=lambda m: (m.content, [])
    )
    return cog


def _in_order(text: str, *pieces: str) -> None:
    spots = [text.index(p) for p in pieces]
    assert spots == sorted(spots), text


def _sent(msg: MagicMock) -> list[str]:
    return [c.args[0] for c in msg.channel.send.await_args_list]


async def test_status_question_first_still_gets_the_card(live: SettingsRepository) -> None:
    """Through the real message route: 'what's running?' first gets the card before
    the status answer; the next ordinary message that day gets none."""
    cog = _cog(live)
    first = _message("what's running?", 1)
    await cog.on_message(first)
    sent = _sent(first)
    assert len(sent) == 2 and sent[0].startswith("☀️ **Morning card**")
    assert "Morning card" not in sent[1]  # the status answer comes after it
    cog._run_claude.assert_not_awaited()

    second = _message("fix the logo on blue harbor", 2)
    await cog.on_message(second)
    assert _sent(second) == []
    assert cog._run_claude.await_args.args[2] == "fix the logo on blue harbor"


async def test_card_and_turn_hint_in_order(live: SettingsRepository) -> None:
    cog = _cog(live)
    msg = _message("morning, how is the bot doing?")
    await cog.on_message(msg)
    (card,) = _sent(msg)
    _in_order(
        card,
        "Waits on you",
        "Vega (Acme email system): waits for your yes: send the email",
        f"Vega (Acme email system) asks: {CHOICE}",
        "Finished",
        "wrote the welcome email",
        "youtube-links (passed)",
        "Broke and got fixed",
        "Jog's build line gets a dot. (broke, fixed, now passed)",
        "1 card waiting on the Deck",
    )
    assert "brief-texts" not in card  # still building: not finished
    prompt = cog._run_claude.await_args.args[2]
    _in_order(
        prompt,
        "## Morning card",
        "Waits on you",
        CHOICE,
        "Finished",
        "Broke and got fixed",
        "Cards waiting on the Deck: 1",
        "morning, how is the bot doing?",
    )


async def test_once_a_day_then_again_next_day(live: SettingsRepository) -> None:
    assert await mc.greet(_message("a", 1), now=DAY1)
    assert not await mc.greet(_message("b", 2), now=DAY1_LATER)
    assert await mc.greet(_message("c", 3), now=DAY2)
    assert not await mc.greet(_message("d", 4), now=DAY2 + 60)


async def test_off_by_default(live: SettingsRepository, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(mc.ENV)
    msg = _message("hello")
    assert not await mc.greet(msg, now=DAY1)
    assert _sent(msg) == [] and await live.get(mc.DAY_KEY) is None


async def test_no_status_still_gives_builds(live: SettingsRepository) -> None:
    us.register(None)
    msg = _message("hello")
    assert await mc.greet(msg, now=time.time())
    (card,) = _sent(msg)
    assert "build line gets a dot" in card and "Waits on you" not in card


def test_old_parts_are_left_out() -> None:
    facts = mc.MorningFacts()
    old = time.time() - 2 * 86400
    build = _build(_iso(old))
    build["parts"] = build["parts"][:1]  # type: ignore[index]
    mc.from_builds([build], facts, now=time.time())
    assert facts.finished == [] and facts.fixed == []


async def test_busy_morning_keeps_every_heading_and_the_count(
    live: SettingsRepository, tmp_path: Path
) -> None:
    """Three busy tabs (15 cards) and ten parts done: the card fits one message and
    still ends with the cards-waiting count, every section heading kept."""
    folders = []
    for name in ("made-up-one", "made-up-two", "made-up-three"):
        (tmp_path / name).mkdir()
        folders.append(str(tmp_path / name))
    long = "a fairly long made-up question about the look and wording of the page " * 2

    async def busy() -> us.Snapshot:
        return us.collect(
            now=time.time(),
            yeses=[{"folder": f, "project": "", "title": long} for f in folders],
            finished=[{"folder": f, "at": time.time() - 60, "words": long} for f in folders],
            deck=[{"folder": f, "open": 5, "titles": [long] * 5} for f in folders],
        )

    us.register(busy)
    ended = _iso(time.time() - 600)
    parts = [
        {"name": f"p{i}", "goal": long, "state": "merged", "rounds": i % 2, "ended_at": ended}
        for i in range(10)
    ]
    await live.set("ultrabuild:build:b1", json.dumps({"title": long, "parts": parts}))
    msg = _message("morning")
    await _cog(live).on_message(msg)
    card = _sent(msg)[0]
    assert len(card) <= mc.MAX_MESSAGE
    _in_order(card, "Waits on you", "Finished", "Broke and got fixed")
    assert card.endswith("**🟡 15 cards waiting on the Deck**")
