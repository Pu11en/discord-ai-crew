"""The bot's own "cards waiting" line, carried at the end of the Jog card.

Casey (4 Dec 2026): the bold line is their cue to go answer the Deck; the bot may add
it itself, in Jog or a footer. Redesign after check 3: the reply text is never
touched (tests compare what Discord got with the flag on and off), and the line
goes through the real Jog build path (EventProcessor -> _jog_notice -> Jog card).
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import discord
import pytest

from claude_code_core.memory_surface import MemorySurface
from claude_discord import cards_waiting
from claude_discord.claude.types import MessageType, StreamEvent
from claude_discord.cogs.event_processor import EventProcessor
from claude_discord.cogs.run_config import RunConfig
from claude_discord.database.models import init_db
from claude_discord.database.settings_repo import SettingsRepository
from claude_discord.deck_status import deck_key, project_root

LINE5 = "**🟡 5 cards waiting on the Deck**"


@pytest.fixture
async def store():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    await init_db(path)
    yield SettingsRepository(path)
    os.unlink(path)


def _tab(home: Path, folder: Path, statuses: list[str], *, info: bool = False, name: str = "s1"):
    session = home / "sessions" / deck_key(project_root(folder)) / name
    session.mkdir(parents=True, exist_ok=True)
    opts = [{"text": "Got it"}] if info else [{"text": "A"}, {"text": "B"}]
    cards = [{"status": s, "options": opts} for s in statuses]
    (session / "state.json").write_text(json.dumps({"questions": cards}))


@pytest.fixture
def deck(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    home = tmp_path / "deck"
    shop = tmp_path / "made-up-shop"
    garden = tmp_path / "made-up-garden"
    shop.mkdir()
    garden.mkdir()
    (home / "sessions").mkdir(parents=True)
    monkeypatch.setenv("CCDB_JOG", "on")
    monkeypatch.setenv("CCDB_DECK_HOME", str(home))
    monkeypatch.setenv("CCDB_DECK_URL", "http://localhost:8793/")
    monkeypatch.setenv("CCDB_CARDS_WAITING_LINE", "on")
    return home, shop, garden


def _runner(folder: Path) -> MagicMock:
    runner = MagicMock()
    runner.interrupt = AsyncMock()
    runner.clone = MagicMock(return_value=runner)
    runner.working_dir = str(folder)
    runner.model = "test-model"
    runner.describe_api.return_value = None
    return runner


def _settings(store: SettingsRepository) -> MagicMock:
    settings = MagicMock()
    settings.repo = store
    return settings


async def _finish(processor: EventProcessor, text: str, how: str) -> None:
    if how == "steps":  # 17-character streaming updates, the full block, then the result
        for end in range(17, len(text), 17):
            await processor.process(
                StreamEvent(message_type=MessageType.ASSISTANT, text=text[:end], is_partial=True)
            )
    if how in ("steps", "block"):
        await processor.process(
            StreamEvent(message_type=MessageType.ASSISTANT, text=text, is_partial=False)
        )
        await processor.process(StreamEvent(message_type=MessageType.RESULT, is_complete=True))
    elif how == "stream-only":
        for end in [*range(17, len(text), 17), len(text)]:
            await processor.process(
                StreamEvent(message_type=MessageType.ASSISTANT, text=text[:end], is_partial=True)
            )
        await processor.process(StreamEvent(message_type=MessageType.RESULT, is_complete=True))
    else:  # result-only
        await processor.process(
            StreamEvent(message_type=MessageType.RESULT, is_complete=True, text=text)
        )
    await processor.finalize()


async def _memory_reply(store, folder: Path, text: str = "Fixed the menu page.") -> MemorySurface:
    surface = MemorySurface(working_dir=str(folder))
    processor = EventProcessor(
        RunConfig(
            surface=surface,
            runner=_runner(folder),
            prompt="p",
            backend_settings=_settings(store),
            session_origin="discord",
        )
    )
    await _finish(processor, text, "block")
    return surface


def _jog_body(surface: MemorySurface) -> str:
    jog = surface.notices[-1]
    assert jog.title is not None and jog.title.startswith("📁")
    return jog.body or ""


def _cue_lines(text: str) -> list[str]:
    return [ln for ln in text.splitlines() if "waiting on the Deck" in ln]


# --- (1) and (2): the line in Jog -------------------------------------------------


async def test_five_waiting_cards_put_one_bold_line_at_the_end_of_jog(store, deck) -> None:
    home, shop, _ = deck
    _tab(home, shop, ["open"] * 5 + ["answered"])
    surface = await _memory_reply(store, shop)
    body = _jog_body(surface)
    assert _cue_lines(body) == [LINE5]
    assert body.splitlines()[-1] == LINE5
    assert surface.conformance_sent_text == ["Fixed the menu page."]


async def test_count_is_this_projects_tab_only(store, deck) -> None:
    """Five open in X and none in Y: X's Jog says 5, Y's Jog says nothing (q281 B)."""
    home, shop, garden = deck
    _tab(home, shop, ["open"] * 5)
    _tab(home, garden, ["answered"])
    assert _cue_lines(_jog_body(await _memory_reply(store, shop))) == [LINE5]
    assert _cue_lines(_jog_body(await _memory_reply(store, garden))) == []


async def test_info_cards_never_count(store, deck) -> None:
    home, shop, _ = deck
    _tab(home, shop, ["open"] * 5 + ["answered"])
    _tab(home, shop, ["open"] * 4, info=True, name="s2")  # "Got it" cards never count
    assert _cue_lines(_jog_body(await _memory_reply(store, shop))) == [LINE5]


async def test_zero_waiting_cards_add_no_line(store, deck) -> None:
    home, shop, _ = deck
    _tab(home, shop, ["answered", "answered"])
    _tab(home, shop, ["open"], info=True, name="s2")
    body = _jog_body(await _memory_reply(store, shop))
    assert _cue_lines(body) == []


async def test_missing_deck_adds_nothing_and_never_breaks_the_reply(
    store, tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("CCDB_JOG", "on")
    monkeypatch.setenv("CCDB_CARDS_WAITING_LINE", "on")
    monkeypatch.setenv("CCDB_DECK_HOME", str(tmp_path / "no-deck-here"))
    shop = tmp_path / "made-up-shop"
    shop.mkdir()
    surface = await _memory_reply(store, shop)
    assert surface.conformance_sent_text == ["Fixed the menu page."]
    assert _cue_lines(_jog_body(surface)) == []


async def test_broken_count_leaves_the_line_out(store, deck, monkeypatch) -> None:
    home, shop, _ = deck
    _tab(home, shop, ["open"] * 5)

    def boom(*_args: object) -> str:
        raise RuntimeError("deck broke")

    monkeypatch.setattr(cards_waiting, "jog_line", boom)
    surface = await _memory_reply(store, shop)
    assert surface.conformance_sent_text == ["Fixed the menu page."]
    assert _cue_lines(_jog_body(surface)) == []


async def test_flag_is_off_by_default(store, deck, monkeypatch) -> None:
    home, shop, _ = deck
    monkeypatch.delenv("CCDB_CARDS_WAITING_LINE")
    assert not cards_waiting.enabled()
    _tab(home, shop, ["open"] * 5)
    assert _cue_lines(_jog_body(await _memory_reply(store, shop))) == []


async def test_one_card_reads_naturally(store, deck) -> None:
    home, shop, _ = deck
    _tab(home, shop, ["open"])
    body = _jog_body(await _memory_reply(store, shop))
    assert body.splitlines()[-1] == "**🟡 1 card waiting on the Deck**"


@pytest.mark.parametrize("how", ["steps", "stream-only", "block", "result-only"])
async def test_reply_already_ending_with_cue_is_not_doubled(store, deck, how) -> None:
    """The reply keeps its own line untouched, and Jog then leaves its copy out."""
    home, shop, _ = deck
    _tab(home, shop, ["open"] * 5)
    text = f"Done.\n\n{LINE5}\n"
    thread = await _discord_reply(store, shop, text, how)
    shown = "\n".join(thread.texts() + thread.embeds())
    assert _cue_lines(shown) == [LINE5]
    assert thread.texts()[-1].rstrip().endswith(LINE5)


async def test_line_survives_a_full_jog_card(store, deck) -> None:
    """A very long story is trimmed to fit Discord; the cue is never what goes."""
    from claude_discord.goal_card import GoalCard, save_goal_card
    from claude_discord.jog import MAX_BODY

    home, shop, _ = deck
    _tab(home, shop, ["open"] * 5)
    surface = MemorySurface(working_dir=str(shop))
    long = "x" * 3000
    card = GoalCard(long, "s", "d", done=[long], about=long, now=long, next=long)
    await save_goal_card(store, surface.thread_key, card)
    processor = EventProcessor(
        RunConfig(
            surface=surface,
            runner=_runner(shop),
            prompt="p",
            backend_settings=_settings(store),
            session_origin="discord",
        )
    )
    await _finish(processor, "ok", "block")
    body = _jog_body(surface)
    assert len(body) <= MAX_BODY
    assert body.splitlines()[-1] == LINE5


# --- (3): the reply Discord shows is byte for byte what it was before -------------


class _FakeThread:
    """A Discord thread that keeps each message's final text (sends, edits, deletes)."""

    def __init__(self) -> None:
        self.id = 12345
        self.messages: list[MagicMock] = []
        self.send = AsyncMock(side_effect=self._send)

    async def _send(self, content: object = None, **kwargs: object) -> MagicMock:
        msg = MagicMock(spec=discord.Message)
        msg.id = len(self.messages) + 1
        msg.content = content if isinstance(content, str) else kwargs.get("content")
        msg.embed = kwargs.get("embed")
        msg.view = kwargs.get("view")

        async def edit(**kw: object) -> MagicMock:
            if "content" in kw:
                msg.content = kw["content"]
            if "embed" in kw:
                msg.embed = kw["embed"]
            return msg

        async def delete() -> None:
            self.messages.remove(msg)

        msg.edit = AsyncMock(side_effect=edit)
        msg.delete = AsyncMock(side_effect=delete)
        self.messages.append(msg)
        return msg

    def texts(self) -> list[str]:
        """Reply texts in order; embeds and the Stop button message are not reply text."""
        return [
            m.content
            for m in self.messages
            if isinstance(m.content, str) and not m.embed and not m.view
        ]

    def embeds(self) -> list[str]:
        return [m.embed.description or "" for m in self.messages if m.embed is not None]


async def _discord_reply(store, folder: Path, text: str, how: str) -> _FakeThread:
    thread = _FakeThread()
    processor = EventProcessor(
        RunConfig(
            thread=thread,  # type: ignore[arg-type]
            runner=_runner(folder),
            prompt="p",
            backend_settings=_settings(store),
            session_origin="discord",
        )
    )
    await _finish(processor, text, how)
    return thread


_BODY_1880 = ("word " * 1880)[:1879] + "."
CHECKER_CASES = {
    "trailing-newlines": "Done.\n\n\n",
    "1880-body-plus-cue": f"{_BODY_1880}\n\n{LINE5}",
    "1880-body": _BODY_1880,
    "only-the-cue": LINE5,
    "just-5": "5",
    "3790-body-plus-cue": f"{('word ' * 3790)[:3789]}.\n\n{LINE5}",
}


@pytest.mark.parametrize("how", ["steps", "stream-only", "block", "result-only"])
@pytest.mark.parametrize("case", sorted(CHECKER_CASES))
async def test_reply_text_is_byte_identical_with_the_flag_on(
    store, deck, monkeypatch, case, how
) -> None:
    home, shop, _ = deck
    _tab(home, shop, ["open"] * 5)
    text = CHECKER_CASES[case]

    monkeypatch.delenv("CCDB_CARDS_WAITING_LINE")
    before = await _discord_reply(store, shop, text, how)
    monkeypatch.setenv("CCDB_CARDS_WAITING_LINE", "on")
    after = await _discord_reply(store, shop, text, how)

    assert after.texts() == before.texts()
    assert all("waiting on the Deck" not in e for e in before.embeds())
    if text.rstrip().endswith(LINE5):  # the reply already says it: Jog leaves it out
        assert all("waiting on the Deck" not in e for e in after.embeds())
    else:
        assert after.embeds()[-1].splitlines()[-1] == LINE5


async def test_needs_jog_on(store, deck, monkeypatch) -> None:
    """The line rides in Jog: with Jog off the plain Done card shows and nothing breaks."""
    home, shop, _ = deck
    _tab(home, shop, ["open"] * 5)
    monkeypatch.delenv("CCDB_JOG")
    surface = await _memory_reply(store, shop)
    assert surface.conformance_sent_text == ["Fixed the menu page."]
    done = surface.notices[-1]
    assert done.title == "Done"
    assert "waiting on the Deck" not in (done.body or "")
