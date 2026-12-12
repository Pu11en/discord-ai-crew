"""The pinned card at the top of each project channel (channel_card)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import discord

from claude_discord import channel_card
from claude_discord.goal_card import GoalCard
from claude_discord.jog import JogSettings, gather_jog_facts


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class FakeMessage:
    def __init__(self, channel: FakeChannel, mid: int, content: str) -> None:
        self.channel = channel
        self.id = mid
        self.content = content
        self.pinned = False
        self.edits: list[str] = []

    async def edit(self, *, content: str, allowed_mentions: object = None) -> None:
        if self.id in self.channel.deleted:
            raise discord.NotFound(MagicMock(status=404), "gone")
        self.content = content
        self.edits.append(content)

    async def pin(self, *, reason: str | None = None) -> None:
        self.pinned = True
        self.channel.pins += 1


class FakeChannel:
    def __init__(self, cid: int = 77, *, fail: bool = False) -> None:
        self.id = cid
        self.sent: list[FakeMessage] = []
        self.deleted: set[int] = set()
        self.pins = 0
        self.fail = fail

    async def send(self, content: str, *, allowed_mentions: object = None) -> FakeMessage:
        if self.fail:
            raise discord.HTTPException(MagicMock(status=500), "boom")
        msg = FakeMessage(self, 500 + len(self.sent), content)
        self.sent.append(msg)
        return msg

    async def fetch_message(self, mid: int) -> FakeMessage:
        if self.fail:
            raise discord.HTTPException(MagicMock(status=500), "boom")
        for msg in self.sent:
            if msg.id == mid and mid not in self.deleted:
                return msg
        raise discord.NotFound(MagicMock(status=404), "gone")


class FakeStore:
    def __init__(self) -> None:
        self.data: dict[str, str] = {}

    async def get(self, key: str, *, default: str | None = None) -> str | None:
        return self.data.get(key, default)

    async def set(self, key: str, value: str) -> None:
        self.data[key] = value


def _keeper(clock: FakeClock, store: FakeStore | None = None) -> channel_card.ChannelCardKeeper:
    return channel_card.ChannelCardKeeper(store=store, clock=clock, sleep=clock.sleep)


# --- the flag -------------------------------------------------------------------------------


def test_off_by_default() -> None:
    assert channel_card.enabled({}) is False
    assert channel_card.enabled({"CCDB_CHANNEL_PINNED_CARD": "on"}) is True
    assert channel_card.enabled({"CCDB_CHANNEL_PINNED_CARD": "0"}) is False


# --- post, pin, coalesce --------------------------------------------------------------------


async def test_first_reply_posts_and_pins_once_then_coalesces_one_edit() -> None:
    clock = FakeClock()
    store = FakeStore()
    keeper = _keeper(clock, store)
    channel = FakeChannel()

    await keeper.update(channel, "first")
    assert len(channel.sent) == 1 and channel.pins == 1
    assert channel.sent[0].content == "first"
    assert store.data["channel_card:77"] == str(channel.sent[0].id)

    # Three more replies inside the next minute.
    for second, text in ((5, "second"), (30, "third"), (59, "latest")):
        clock.now = 1000.0 + second
        await keeper.update(channel, text)
    assert channel.sent[0].edits == []  # nothing edited yet

    await keeper.wait_idle()
    msg = channel.sent[0]
    assert msg.edits == ["latest"]  # one edit, the latest facts
    assert clock.now <= 1061.0  # done by second 61
    assert len(channel.sent) == 1 and channel.pins == 1  # no second post or pin


async def test_reply_after_a_quiet_minute_edits_right_away() -> None:
    clock = FakeClock()
    keeper = _keeper(clock)
    channel = FakeChannel()
    await keeper.update(channel, "one")
    clock.now += 120
    await keeper.update(channel, "two")
    assert channel.sent[0].edits == ["two"]
    assert channel.pins == 1


async def test_same_text_is_not_edited_again() -> None:
    clock = FakeClock()
    keeper = _keeper(clock)
    channel = FakeChannel()
    await keeper.update(channel, "one")
    clock.now += 120
    await keeper.update(channel, "one")
    assert channel.sent[0].edits == []


async def test_saved_message_is_reused_after_a_restart() -> None:
    clock = FakeClock()
    store = FakeStore()
    channel = FakeChannel()
    await _keeper(clock, store).update(channel, "one")
    clock.now += 120
    await _keeper(clock, store).update(channel, "two")  # a fresh keeper (bot restarted)
    assert len(channel.sent) == 1 and channel.pins == 1
    assert channel.sent[0].edits == ["two"]


async def test_deleted_pin_gets_a_fresh_one() -> None:
    clock = FakeClock()
    store = FakeStore()
    keeper = _keeper(clock, store)
    channel = FakeChannel()
    await keeper.update(channel, "one")
    channel.deleted.add(channel.sent[0].id)
    clock.now += 120
    await keeper.update(channel, "two")
    assert len(channel.sent) == 2
    assert channel.sent[1].content == "two" and channel.sent[1].pinned
    assert store.data["channel_card:77"] == str(channel.sent[1].id)


async def test_unpinned_card_is_pinned_again() -> None:
    clock = FakeClock()
    keeper = _keeper(clock)
    channel = FakeChannel()
    await keeper.update(channel, "one")
    channel.sent[0].pinned = False
    clock.now += 120
    await keeper.update(channel, "two")
    assert channel.sent[0].pinned and len(channel.sent) == 1


async def test_discord_error_is_swallowed() -> None:
    clock = FakeClock()
    keeper = _keeper(clock)
    channel = FakeChannel(fail=True)
    await keeper.update(channel, "one")  # must not raise
    channel.fail = False
    await keeper.update(channel, "two")
    assert channel.sent[0].content == "two" and channel.pins == 1


# --- the text comes from real data ----------------------------------------------------------


def _deck(home: Path, folder: Path, cards: list[dict]) -> None:
    from claude_discord.deck_status import deck_key, project_root

    session = home / "sessions" / deck_key(project_root(folder)) / "s1"
    session.mkdir(parents=True)
    (session / "state.json").write_text(json.dumps({"questions": cards}))


async def test_card_text_uses_jog_facts_and_deck_count(tmp_path: Path) -> None:
    folder = tmp_path / "blue-harbor"
    folder.mkdir()
    home = tmp_path / "deck"
    _deck(
        home,
        folder,
        [
            {"id": "q1", "status": "open", "question": "Pick a colour?"},
            {"id": "q2", "status": "open", "question": "Pick a name?"},
            {"id": "q3", "status": "answered", "question": "Done?"},
        ],
    )
    settings = JogSettings(
        deck_home=home, deck_url="http://localhost:8793/", deck_phone_url="http://phone/x"
    )
    card = GoalCard(
        purpose="ship it",
        in_scope="",
        done_when="",
        about="A short film about divers",
        now="Cutting the second scene",
        next="Add the music",
    )
    facts = await gather_jog_facts(
        settings, working_dir=str(folder), card=card, asks_question=False, crew="vega"
    )
    assert facts.waiting == 2
    text = channel_card.card_text(facts, dot=channel_card.dot_for(facts, working=False))
    assert text.startswith("🟡 **📁 blue-harbor \\(Vega\\)**")  # shows as "(Vega)"
    assert "A short film about divers" in text
    assert "**Where it stands:** Cutting the second scene" in text
    assert "**Next:** Add the music" in text
    assert "2 questions on the Deck" in text
    assert "[on your computer](http://localhost:8793/)" in text
    assert len(text) <= channel_card.MAX_CHARS


def _facts(**kw: object) -> SimpleNamespace:
    base: dict[str, object] = {"waiting": None}
    base.update(kw)
    return SimpleNamespace(**base)


def test_dots() -> None:
    assert channel_card.dot_for(_facts(waiting=0), working=True) == "🟢"
    assert channel_card.dot_for(_facts(waiting=0), working=False, stuck=True) == "🔴"
    assert channel_card.dot_for(_facts(waiting=3), working=False) == "🟡"
    assert channel_card.dot_for(_facts(waiting=0), working=False) == "⚪"
    assert channel_card.dot_for(_facts(waiting=None), working=False) == "⚪"


async def test_long_story_fits_discord_message() -> None:
    settings = JogSettings(deck_home=None, deck_url=None, deck_phone_url=None)
    card = GoalCard(purpose="", in_scope="", done_when="", about="a" * 3000, now="b" * 3000)
    facts = await gather_jog_facts(settings, working_dir="/tmp/x", card=card, asks_question=False)
    text = channel_card.card_text(facts, dot="⚪")
    assert len(text) <= channel_card.MAX_CHARS


# --- the turn hook --------------------------------------------------------------------------


def _config(tmp_path: Path, thread: object, *, error_registry: object = None) -> SimpleNamespace:
    return SimpleNamespace(
        thread=thread,
        runner=SimpleNamespace(working_dir=str(tmp_path)),
        backend_settings=SimpleNamespace(repo=FakeStore()),
        surface=SimpleNamespace(thread_key=getattr(thread, "id", 1)),
        registry=error_registry,
    )


async def test_hook_does_nothing_when_off(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("CCDB_CHANNEL_PINNED_CARD", raising=False)
    parent = FakeChannel()
    thread = SimpleNamespace(id=5, parent=parent, parent_id=parent.id)
    await channel_card.after_turn(_config(tmp_path, thread), error=None)
    assert parent.sent == []


async def test_hook_posts_in_the_threads_project_channel(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("CCDB_CHANNEL_PINNED_CARD", "on")
    monkeypatch.setattr(channel_card, "_keeper", None)
    parent = FakeChannel()
    thread = SimpleNamespace(id=5, parent=parent, parent_id=parent.id)
    await channel_card.after_turn(_config(tmp_path, thread), error=None)
    await channel_card.keeper().wait_idle()
    assert len(parent.sent) == 1 and parent.pins == 1
    assert parent.sent[0].content.startswith("⚪ **📁 ")


async def test_hook_never_raises_on_discord_error(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("CCDB_CHANNEL_PINNED_CARD", "on")
    monkeypatch.setattr(channel_card, "_keeper", None)
    parent = FakeChannel(fail=True)
    thread = SimpleNamespace(id=5, parent=parent, parent_id=parent.id)
    await channel_card.after_turn(_config(tmp_path, thread), error="boom")


async def test_hook_never_raises_when_facts_break(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("CCDB_CHANNEL_PINNED_CARD", "on")
    monkeypatch.setattr(channel_card, "_keeper", None)

    async def broken(*a: object, **k: object) -> None:
        raise RuntimeError("bad")

    monkeypatch.setattr(channel_card, "gather_jog_facts", broken)
    parent = FakeChannel()
    thread = SimpleNamespace(id=5, parent=parent, parent_id=parent.id)
    await channel_card.after_turn(_config(tmp_path, thread), error=None)
    assert parent.sent == []


async def test_hook_skips_a_chat_without_a_parent_channel(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("CCDB_CHANNEL_PINNED_CARD", "on")
    channel = SimpleNamespace(id=9)  # a plain channel, not a thread
    await channel_card.after_turn(_config(tmp_path, channel), error=None)


async def test_run_helper_finish_calls_the_card(monkeypatch) -> None:
    from claude_discord.cogs import _run_helper

    seen: list[object] = []

    async def fake_after(config: object, *, error: str | None) -> None:
        seen.append(error)

    monkeypatch.setattr(channel_card, "after_turn", fake_after)
    await _run_helper._channel_card(SimpleNamespace(), "err")  # type: ignore[arg-type]
    assert seen == ["err"]
