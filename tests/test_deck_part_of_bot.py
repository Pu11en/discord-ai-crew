"""The Deck is part of the Discord Bot, not a project of its own (Casey, 5 Dec 2026).

"What is Grill with ui (Menkar)?" — Ultraplan's Jog showed the Deck's program folder
as a project. With ``CCDB_BOT_PART_FOLDERS="grill-with-ui=Deck"`` its cards and builds
show inside the Discord Bot's section, labelled "Deck", and it never gets its own
word, channel or main chat. Also: a build closed unfinished never shows as done.
"""

from __future__ import annotations

import datetime as dt
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from claude_discord import folder_labels
from claude_discord import ultraplan_status as us
from claude_discord.voice_labels import SPOKEN_LABELS, ULTRAPLAN_LABEL
from claude_discord.voice_tags import VoiceTagger
from tests.test_folder_labels import FakeRepo
from tests.test_voice_tags_on_create import FakeSettings, _thread

ROOT = "/home/x/projects"
DECK = f"{ROOT}/grill-with-ui"
BOT = f"{ROOT}/discord-ai-crew"
SEED = "blue-harbor=vega, grill-with-ui=menkar"


@pytest.fixture
def parts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(folder_labels.SEED_ENV, SEED)
    monkeypatch.setenv(folder_labels.BOT_PARTS_ENV, "grill-with-ui=Deck")


# -- folder words ----------------------------------------------------------------------


def test_bot_parts_are_read_from_the_setting(parts: None) -> None:
    assert folder_labels.bot_parts() == {"grill-with-ui": "Deck"}


def test_no_bot_parts_without_the_setting() -> None:
    assert folder_labels.bot_parts() == {}
    assert folder_labels.home_dir(DECK) == DECK


def test_a_bot_part_lives_in_the_bot_folder(parts: None) -> None:
    assert folder_labels.home_dir(DECK) == BOT
    assert folder_labels.home_dir(f"{ROOT}/blue-harbor") == f"{ROOT}/blue-harbor"


def test_a_bot_part_never_keeps_a_seeded_word(parts: None) -> None:
    assert folder_labels.seeded() == {"blue-harbor": "vega"}


async def test_a_bot_parts_stored_word_goes_back_to_the_pool(parts: None) -> None:
    settings = FakeSettings()
    settings.store["folder_label:grill-with-ui"] = "menkar"
    words = await folder_labels.folder_words(settings)
    assert "grill-with-ui" not in words
    assert "folder_label:grill-with-ui" not in settings.store


async def test_a_bot_part_shows_the_bots_word(parts: None) -> None:
    crews = await folder_labels.crew_words(FakeSettings())
    assert crews["grill-with-ui"] == ULTRAPLAN_LABEL


async def test_the_decks_main_chat_takes_no_folder_word(parts: None) -> None:
    bot = MagicMock()
    bot.get_channel.return_value = None
    bot.fetch_channel = AsyncMock(side_effect=RuntimeError("gone"))
    settings = FakeSettings()
    repo = FakeRepo({80: DECK})
    label = await VoiceTagger(bot, settings, session_repo=repo).tag_thread(_thread(80, "deck"))
    assert label in SPOKEN_LABELS and label != "menkar"
    assert not any(k.startswith("folder_label:") for k in settings.store)


# -- Ultraplan status, Jog and board ---------------------------------------------------


def _collect(**kw: Any) -> us.Snapshot:
    return us.collect(now=dt.datetime(2026, 12, 5, 12).timestamp(), **kw)


def test_deck_cards_and_builds_show_inside_the_discord_bot(parts: None) -> None:
    snap = _collect(
        deck=[
            {"folder": DECK, "open": 2, "titles": ["Red cards on top?"]},
            {"folder": BOT, "open": 1, "titles": ["Jog colours?"]},
        ],
        builds=[{"project_dir": DECK, "title": "Urgent cards", "state": "running", "parts": []}],
        crews={"discord-ai-crew": "atlas", "grill-with-ui": "atlas"},
    )
    assert [p.key for p in snap.projects] == [BOT]
    bot = snap.projects[0]
    assert bot.crew == "Atlas"
    assert bot.cards == 3
    assert "Deck: building Urgent cards (0/0 parts done)" in bot.working
    assert "Deck: Red cards on top?" in bot.titles
    assert "3 cards on the Deck" in bot.needs
    assert "Grill" not in us.answer_text(snap)
    assert not any("Grill" in b for b in us.project_blocks(snap))


def test_the_decks_project_is_skipped_with_the_bot_in_ultraplans_jog(parts: None) -> None:
    snap = _collect(deck=[{"folder": DECK, "open": 2, "titles": ["Red cards on top?"]}])
    assert us.project_blocks(snap, skip=["discord-ai-crew"]) == ()
    assert us.project_choices(snap, skip=["discord-ai-crew"]) == ()


def test_without_the_setting_the_deck_folder_is_its_own_project() -> None:
    snap = _collect(deck=[{"folder": DECK, "open": 2, "titles": ["x"]}])
    assert [p.key for p in snap.projects] == [DECK]


# -- closed unfinished builds ----------------------------------------------------------

CLOSED = "Closed unfinished: superseded; unbuilt parts carried into the next bot build plan."


def test_a_build_closed_unfinished_never_shows_as_done() -> None:
    snap = _collect(
        builds=[
            {
                "project_dir": f"{ROOT}/blue-harbor",
                "title": "Red cards",
                "state": "finished",
                "final": "done",
                "final_note": CLOSED,
                "finished_at": "2026-12-05T11:00:00",
                "parts": [],
            }
        ]
    )
    assert not any("build finished" in f for p in snap.projects for f in p.done)
    assert "✅" not in "".join(us.jog_lines(snap)) + "".join(us.project_blocks(snap))


def test_a_really_finished_build_still_shows_as_done() -> None:
    snap = _collect(
        builds=[
            {
                "project_dir": f"{ROOT}/blue-harbor",
                "title": "Red cards",
                "state": "finished",
                "final": "passed",
                "final_note": "",
                "finished_at": "2026-12-05T11:00:00",
                "parts": [],
            }
        ]
    )
    assert snap.projects[0].done == ["build finished: Red cards"]


def test_the_decks_builds_note_says_closed_unfinished() -> None:
    from claude_discord.ultrabuild_progress import progress_note

    build = SimpleNamespace(title="Red cards", state="finished", final_note=CLOSED, parts=[])
    note = progress_note(build, dt.datetime(2026, 12, 5, 12))  # type: ignore[arg-type]
    assert "closed unfinished" in note
    assert "finished" not in note.replace("unfinished", "")


# -- channels, homes, routing ----------------------------------------------------------


def test_the_deck_is_never_a_project_home(parts: None) -> None:
    from claude_discord.project_homes import is_project

    assert not is_project(DECK)


async def test_a_deck_chat_opens_in_the_discord_bots_channel(
    parts: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from claude_discord.project_channels import ProjectChannels

    monkeypatch.setenv("CCDB_PROJECT_CHANNELS", "on")
    monkeypatch.setenv("CCDB_PROJECTS_CATEGORY_ID", "1")
    channels = ProjectChannels(MagicMock())
    found = MagicMock()
    channels._find_or_create = AsyncMock(return_value=found)  # type: ignore[method-assign]
    assert await channels.channel_for(MagicMock(), DECK) is found
    channels._find_or_create.assert_awaited_once_with(BOT)


async def test_deck_talk_stays_in_ultraplan(parts: None, tmp_path: Any) -> None:
    from claude_discord.ext.ultraplan_sorters_api import UltraplanSorters
    from claude_discord.ultraplan_sorters import is_here_folder
    from tests.test_ultraplan_sorters_here_folders import _server

    server: Any = _server(tmp_path)
    server.session_repo.get = AsyncMock(return_value=None)
    here = await UltraplanSorters(server)._here_folders()
    assert is_here_folder(DECK, here)
