"""After each message, Atlas sees what Casey said, where it went and whether it is done
(sorter fix G). Their words are from the sorter record, 6-7 Dec 2026."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from claude_discord import ultraplan_ledger as ledger
from claude_discord.ultraplan_sorters import (
    CARD,
    FAILED,
    HERE,
    POSTED,
    REPEAT,
    SEND,
    Intake,
    Piece,
    SorterStore,
)

#: One message, three places.
BLUE_HARBOR = "Blue Harbor wants the new logo by Friday, write the brief he asked for."
VIDEO = "Look at that video channel again, people say it is a really good business."
BOT = "Can we have a Atlas voice channel with transcripts, like other chat apps?"
TEXT_ONE = f"{BLUE_HARBOR} {VIDEO} {BOT}"
#: A later message (its Acme part).
ACME = "For the Acme folder, what did you name that?"
NOW = 1796630000.0


def _store(tmp_path: Path) -> SorterStore:
    store = SorterStore(tmp_path / "sorters.db")
    store.add(Intake(110000000000000231, TEXT_ONE, NOW - 3600))
    store.freeze(
        110000000000000231,
        [
            Piece(0, 0, SEND, "blue-harbor", "/p/blue-harbor", BLUE_HARBOR),
            Piece(0, 0, CARD, "unclear", "deck", VIDEO, {"card": "unclear", "choices": []}),
            Piece(0, 0, HERE, "here", "here", BOT),
        ],
        [],
    )
    store.add(Intake(110000000000000238, ACME, NOW - 600))
    store.freeze(110000000000000238, [Piece(0, 0, SEND, "acmeco", "/p/acmeco", ACME)], [])
    return store


def _settle(store: SorterStore, intake: int, n: int, state: str) -> None:
    (piece,) = [p for p in store.pieces_of(intake) if p.n == n]
    store.claim(piece)
    store.finish(piece, state, "r" if state == POSTED else None)


def test_each_point_shows_where_it_went_and_if_it_is_done(tmp_path: Path) -> None:
    store = _store(tmp_path)
    for n in range(3):
        _settle(store, 110000000000000231, n, POSTED)
    _settle(store, 110000000000000238, 0, FAILED)
    text, newest = ledger.build(store, shown_upto=0, now=NOW)
    assert text is not None and newest == 110000000000000238
    lines = text.splitlines()
    assert lines[0].startswith("## What the owner's latest messages did")
    assert any("“Blue Harbor wants the new logo by Friday, write" in ln for ln in lines)
    assert any(ln.endswith("→ blue-harbor ✅ sent") for ln in lines)
    assert any(ln.endswith("→ which-project card 🟡 the owner answers") for ln in lines)
    assert any(ln.endswith("→ you (bot talk) ✅ handed to you") for ln in lines)
    assert any(
        "Acme folder" in ln and ln.endswith("→ acmeco ❌ didn't get through") for ln in lines
    )


def test_shown_ones_drop_off_but_unfinished_ones_stay(tmp_path: Path) -> None:
    store = _store(tmp_path)
    for n in range(3):
        _settle(store, 110000000000000231, n, POSTED)
    _, newest = ledger.build(store, shown_upto=0, now=NOW)
    again, _ = ledger.build(store, shown_upto=newest, now=NOW)
    assert again is not None
    assert "Blue Harbor" not in again, "a finished message is shown once"
    assert "Acme folder" in again and "⏳ on its way" in again
    _settle(store, 110000000000000238, 0, POSTED)
    assert ledger.build(store, shown_upto=newest, now=NOW)[0] is None


def test_the_hint_marks_what_it_showed(tmp_path: Path) -> None:
    assert ledger.hint(tmp_path, now=NOW) is None, "no sorter record yet"
    _store(tmp_path)
    first = ledger.hint(tmp_path, now=NOW)
    assert first is not None and "Blue Harbor" in first
    mark = json.loads((tmp_path / ledger.MARK_FILE).read_text())
    assert mark == {"shown_upto": 110000000000000238}
    second = ledger.hint(tmp_path, now=NOW)
    assert second is not None and "Blue Harbor" in second, "still on its way: shown again"


async def test_card_answers_written_from_his_words_are_listed(tmp_path: Path) -> None:
    """Fix A's lines ride along: '✅ Card 627 → A (Acmeco)'."""
    from claude_discord.ultraplan_sorters import Project, SorterLane

    store = SorterStore(tmp_path / "sorters.db")

    async def sort(_prompt: str) -> str:
        return json.dumps({"pieces": []})

    async def say(_text: str, _reply_to: int | None) -> None:
        return None

    async def projects() -> list[Project]:
        return []

    async def answers(_intake: Intake) -> tuple[list[str], list[str]]:
        return ["✅ Card 627 → A (Acmeco)"], ["Six twenty seven, yes"]

    class Poster:
        async def prepare(self, piece: Piece) -> dict[str, object]:
            return {"kind": "chat", "chat": 1, "since": 0}

        async def find(self, piece: Piece, place: dict[str, object]) -> str | None:
            return "posted"

        async def post(self, piece: Piece, place: dict[str, object]) -> str:
            return "posted"

    lane = SorterLane(
        store, sort=sort, poster=Poster(), say=say, projects=projects, answers=answers
    )
    lane.take(Intake(110000000000000224, "Six twenty seven, yes.", NOW - 60))
    await lane.drain()
    text, _ = ledger.build(store, shown_upto=0, now=NOW)
    assert text is not None and "card answers: ✅ Card 627 → A (Acmeco)" in text


async def test_atlas_turn_gets_it_only_with_sorters_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import functools

    from claude_discord import ultraplan_ledger
    from claude_discord.cogs import _run_helper

    _store(tmp_path)
    # The ledger shows the last 24 hours around the messages' date (NOW): pin both the clock
    # and hint()'s "now", or the test fails once 7 Dec is more than a day ago.
    monkeypatch.setattr(ledger.time, "time", lambda: NOW)
    monkeypatch.setattr(ultraplan_ledger, "hint", functools.partial(ultraplan_ledger.hint, now=NOW))
    monkeypatch.setenv("CCDB_ULTRAPLAN_WORKERS_DIR", str(tmp_path))
    monkeypatch.delenv("CCDB_ULTRAPLAN_SORTERS", raising=False)
    assert await _run_helper._ultraplan_ledger() is None
    monkeypatch.setenv("CCDB_ULTRAPLAN_SORTERS", "on")
    got = await _run_helper._ultraplan_ledger()
    assert got is not None and "Blue Harbor" in got


def test_a_said_again_piece_is_sent_to_atlas_to_check_not_a_card_for_casey(tmp_path: Path) -> None:
    """Astra's check F7: said-again pieces go to the Ultraplan chat since 7 Dec, but the
    list still told Atlas '→ said-again card 🟡 the owner answers'."""
    store = SorterStore(tmp_path / "sorters.db")
    store.add(Intake(5, "Please check again.", NOW - 60))
    (piece,) = store.freeze(
        5, [Piece(0, 0, REPEAT, "said again", "deck", "Please check again.", {"of": 1})], []
    )
    waiting, _ = ledger.build(store, shown_upto=0, now=NOW)
    assert waiting is not None and "→ said again ⏳ on its way" in waiting
    store.claim(piece)
    store.set_place(piece, {"kind": "chat", "chat": 1, "since": 0})
    store.finish(piece, POSTED, "1234567890")
    text, _ = ledger.build(store, shown_upto=0, now=NOW)
    assert text is not None
    (line,) = [ln for ln in text.splitlines() if "Please check again." in ln]
    assert line.endswith("→ said again ✅ sent to Atlas (you) to check it got done")
    assert "card" not in line and "Casey answers" not in line


def test_an_old_said_again_deck_card_still_reads_as_a_card(tmp_path: Path) -> None:
    store = SorterStore(tmp_path / "sorters.db")
    store.add(Intake(5, "Please check again.", NOW - 60))
    (piece,) = store.freeze(
        5, [Piece(0, 0, REPEAT, "said again", "deck", "Please check again.", {"of": 1})], []
    )
    store.claim(piece)
    store.set_place(piece, {"kind": "deck", "folder": "/p/bot"})
    store.finish(piece, POSTED, "q858")
    text, _ = ledger.build(store, shown_upto=0, now=NOW)
    assert text is not None and "→ said-again card 🟡 the owner answers" in text


@pytest.mark.real_system_context
async def test_a_resumed_ultraplan_turn_gets_the_list_in_front_of_its_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Astra's check F6: the turn read the list twice (system context, then the update
    for a resumed chat). The first read marked finished messages as shown, so the second
    came back empty, and a resumed chat (whose system prompt is frozen) never saw them."""
    import time
    from unittest.mock import AsyncMock, MagicMock

    from claude_code_core.memory_surface import MemorySurface
    from claude_code_core.session_repo import SessionRepository
    from claude_discord import ultraplan_sorters as us
    from claude_discord.cogs._run_helper import run_claude_with_config
    from claude_discord.cogs.run_config import RunConfig
    from claude_discord.database.models import init_db
    from claude_discord.database.settings_repo import SettingsRepository
    from tests.conftest import simple_events

    db = str(tmp_path / "bot.db")
    await init_db(db)
    state = tmp_path / "state"
    state.mkdir()
    surface = MemorySurface()
    monkeypatch.setenv("CCDB_ULTRAPLAN_THREAD_ID", str(int(surface.thread_key)))
    monkeypatch.setenv(us.ENV, "on")
    monkeypatch.setenv("CCDB_ULTRAPLAN_WORKERS_DIR", str(state))
    store = SorterStore(state / "sorters.db")
    store.add(Intake(110000000000000231, BLUE_HARBOR, time.time() - 60))
    store.freeze(
        110000000000000231, [Piece(0, 0, SEND, "blue-harbor", "/p/blue-harbor", BLUE_HARBOR)], []
    )
    _settle(store, 110000000000000231, 0, POSTED)  # finished: listed once, then dropped

    prompts: list[str] = []
    contexts: list[str] = []

    async def run(prompt: str, session_id: str | None = None):
        prompts.append(prompt)
        for event in simple_events("sess-1"):
            yield event

    live = MagicMock()
    live.run = run
    live.interrupt = AsyncMock()
    live.clone = MagicMock(return_value=live)
    live.working_dir = "/tmp/example"
    runner = MagicMock()
    runner.working_dir = "/tmp/example"
    runner.api_port = 8080
    runner.append_system_prompt = None

    def clone(**kwargs: object) -> MagicMock:
        contexts.append(str(kwargs.get("append_system_prompt") or ""))
        return live

    runner.clone = clone
    backend_settings = MagicMock()
    backend_settings.repo = SettingsRepository(db)
    config = RunConfig(
        surface=surface,
        runner=runner,
        prompt="what happened to my last message?",
        repo=SessionRepository(db),
        backend_settings=backend_settings,
        session_id="sess-1",  # a resumed chat: its system prompt is from turn 1
        notify_user_id=488,
    )
    assert await run_claude_with_config(config) == "sess-1"
    assert len(prompts) == 1
    assert "## What the owner's latest messages did" in prompts[0], "in front of their message"
    assert "Blue Harbor wants the new" in prompts[0] and "✅ sent" in prompts[0]
    assert prompts[0].endswith("what happened to my last message?")
    assert "Blue Harbor wants the new" in contexts[0], "the same list as the system context"

    await run_claude_with_config(config)
    assert "What the owner's latest messages did" not in prompts[1], "a finished one shows once"
