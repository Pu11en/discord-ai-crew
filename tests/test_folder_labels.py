"""Each project folder keeps the same star name across chats (Casey, 5 Dec 2026).

The user wanted each folder to keep a name they can remember. Tags
were per session and released when a chat closed, so a reopened project came back
under a different name. Now the main (non-helper) chat in a folder always gets
that folder's word; helpers and other chats take free words as before and can
never take a folder's word.
"""

from __future__ import annotations

import datetime as dt
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from claude_discord.folder_labels import (
    MIN_FREE_WORDS,
    SEED_ENV,
    enabled,
    folder_name,
    seeded,
)
from claude_discord.voice_labels import SPOKEN_LABELS, assign_labels, heard_as
from claude_discord.voice_tags import VoiceTagger
from tests.test_voice_tags_on_create import FakeSettings, _thread

BOT_DIR = "/home/x/projects/home-base"
DEEP = "/home/x/projects/blue-harbor"
NEW_DIR = "/home/x/projects/brand-new"
SEED = "home-base=deneb, blue-harbor=vega, Acme-gaming=lyra, grill-with-ui=menkar"


def _now() -> str:
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class FakeRepo:
    """Session rows: thread id -> working dir (open, used just now)."""

    def __init__(self, rows: dict[int, str], closed: set[int] | None = None) -> None:
        self.rows = rows
        self.closed = closed or set()

    async def get(self, thread_id: int) -> SimpleNamespace | None:
        if thread_id not in self.rows:
            return None
        return SimpleNamespace(
            is_closed=thread_id in self.closed,
            working_dir=self.rows[thread_id],
            last_used_at=_now(),
        )


@pytest.fixture
def bot() -> MagicMock:
    b = MagicMock()
    b.get_channel.return_value = None
    b.fetch_channel = AsyncMock(side_effect=RuntimeError("gone"))
    return b


@pytest.fixture
def seeds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(SEED_ENV, SEED)


def _helper_meta(parent: int) -> str:
    return json.dumps({"parent_thread_id": str(parent), "role": "helper"})


# -- the map itself ---------------------------------------------------------


def test_off_without_the_setting() -> None:
    assert not enabled()
    assert seeded() == {}


def test_seed_is_read_by_lowercase_folder_name(seeds: None) -> None:
    assert enabled()
    assert seeded() == {
        "home-base": "deneb",
        "blue-harbor": "vega",
        "acme-gaming": "lyra",
        "grill-with-ui": "menkar",
    }
    assert folder_name("/home/x/projects/Acme-gaming/") == "acme-gaming"
    assert folder_name(None) is None


def test_a_seed_word_outside_the_pool_or_used_twice_is_ignored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(SEED_ENV, "a=deneb,b=deneb,c=notaname,d=atlas")
    assert seeded() == {"a": "deneb"}


def test_menkar_is_a_spoken_word_now() -> None:
    """Casey picked Menkar for grill-with-ui; the voice layer must hear it."""
    assert "menkar" in SPOKEN_LABELS
    assert heard_as("Menkar") == "menkar"


def test_assign_labels_never_hands_out_a_reserved_word() -> None:
    labels, _new, _ = assign_labels([1, 2], {}, reserved={"deneb"}, pinned={2: "vega"})
    assert labels == {1: "rigel", 2: "vega"}


# -- the main chat in a folder gets the folder's word ---------------------


async def test_the_main_chat_gets_its_folders_word(bot: MagicMock, seeds: None) -> None:
    thread = _thread(10, "📂 home-base")
    settings = FakeSettings()
    tagger = VoiceTagger(bot, settings, session_repo=FakeRepo({10: BOT_DIR}))

    label = await tagger.tag_thread(thread)

    assert label == "deneb"
    thread.edit.assert_not_awaited()  # titles show no tag (5 Dec 2026)


async def test_a_reopened_project_gets_the_same_word_again(bot: MagicMock, seeds: None) -> None:
    settings = FakeSettings()
    repo = FakeRepo({10: DEEP})
    await VoiceTagger(bot, settings, session_repo=repo).tag_thread(_thread(10, "blue harbor"))
    repo.closed.add(10)  # the chat closes; its word is released
    repo.rows[20] = DEEP

    label = await VoiceTagger(bot, settings, session_repo=repo).tag_thread(_thread(20, "again"))

    assert label == "vega"
    assert "voice_label:10" not in settings.store


async def test_other_chats_never_get_a_folders_word(bot: MagicMock, seeds: None) -> None:
    """A chat elsewhere gets the first word no folder owns."""
    settings = FakeSettings()
    repo = FakeRepo({30: "/tmp/scratch"})
    tagger = VoiceTagger(bot, settings, session_repo=repo)
    monkey_words = {"deneb", "vega", "lyra", "menkar"}

    label = await tagger.tag_thread(_thread(30, "scratch"))

    assert label not in monkey_words
    assert label == "rigel"


async def test_a_helper_in_the_folder_never_takes_its_word(bot: MagicMock, seeds: None) -> None:
    settings = FakeSettings({"thread_meta:40": _helper_meta(10)})
    repo = FakeRepo({40: BOT_DIR})

    label = await VoiceTagger(bot, settings, session_repo=repo).tag_thread(
        _thread(40, "helper for deneb: fix it")
    )

    assert label != "deneb"


async def test_a_helper_titled_thread_never_takes_its_word(bot: MagicMock, seeds: None) -> None:
    """No spawn record, but the title says helper: still not the folder's main."""
    thread = _thread(41, "helper for deneb: fix it")
    bot.get_channel.side_effect = lambda tid: thread if tid == 41 else None
    settings = FakeSettings()

    label = await VoiceTagger(bot, settings, session_repo=FakeRepo({41: BOT_DIR})).tag_thread(
        thread
    )

    assert label != "deneb"


async def test_a_helper_already_holding_a_folder_word_gives_it_back(
    bot: MagicMock, seeds: None
) -> None:
    """Words handed out before this change move to the folder's main chat."""
    helper = _thread(40, "[deneb] helper for vega: x")
    main = _thread(10, "📂 home-base")
    bot.get_channel.side_effect = lambda tid: {40: helper, 10: main}.get(tid)
    settings = FakeSettings({"voice_label:40": "deneb", "thread_meta:40": _helper_meta(20)})
    repo = FakeRepo({40: DEEP, 10: BOT_DIR})

    label = await VoiceTagger(bot, settings, session_repo=repo).tag_thread(main)

    assert label == "deneb"
    assert settings.store.get("voice_label:40") != "deneb"
    helper.edit.assert_awaited_once_with(name="helper for vega: x")


async def test_a_second_chat_in_the_folder_does_not_take_the_mains_word(
    bot: MagicMock, seeds: None
) -> None:
    settings = FakeSettings({"voice_label:10": "deneb"})
    repo = FakeRepo({10: BOT_DIR, 11: BOT_DIR})

    label = await VoiceTagger(bot, settings, session_repo=repo).tag_thread(_thread(11, "side"))

    assert label == "rigel"
    assert settings.store["voice_label:10"] == "deneb"


async def test_an_idle_main_keeps_its_folders_word(bot: MagicMock, seeds: None) -> None:
    """Even when every word is held, the folder's main is never the donor."""
    others = [w for w in SPOKEN_LABELS if w not in {"deneb", "vega", "lyra", "menkar"}]
    store = {f"voice_label:{i + 100}": w for i, w in enumerate(others)}
    store["voice_label:10"] = "deneb"
    settings = FakeSettings(store)
    old = (dt.datetime.now() - dt.timedelta(days=30)).strftime("%Y-%m-%d %H:%M:%S")
    repo = FakeRepo({10: BOT_DIR, 999: "/tmp/new"})
    real_get = repo.get

    async def get(tid: int) -> SimpleNamespace | None:
        row = await real_get(tid)
        if row is not None and tid == 10:
            row.last_used_at = old
        return row

    repo.get = get  # type: ignore[method-assign]

    await VoiceTagger(bot, settings, session_repo=repo).tag_thread(_thread(999, "new"))

    assert settings.store["voice_label:10"] == "deneb"


# -- new folders --------------------------------------------------------------


async def test_a_new_folder_keeps_the_word_it_first_got(bot: MagicMock, seeds: None) -> None:
    settings = FakeSettings()
    repo = FakeRepo({50: NEW_DIR})
    first = await VoiceTagger(bot, settings, session_repo=repo).tag_thread(_thread(50, "new"))
    assert settings.store["folder_label:brand-new"] == first
    repo.closed.add(50)
    repo.rows[60] = "/tmp/elsewhere"
    repo.rows[61] = NEW_DIR

    other = await VoiceTagger(bot, settings, session_repo=repo).tag_thread(_thread(60, "x"))
    again = await VoiceTagger(bot, settings, session_repo=repo).tag_thread(_thread(61, "y"))

    assert other != first, "the folder's word stays reserved while it is closed"
    assert again == first


async def test_the_bot_folder_never_reserves_a_pool_word(bot: MagicMock, seeds: None) -> None:
    """The Discord Bot's folder is Atlas's (Ultraplan); its other chats get free words."""
    settings = FakeSettings()
    repo = FakeRepo({70: "/home/x/projects/discord-ai-crew"})
    label = await VoiceTagger(bot, settings, session_repo=repo).tag_thread(_thread(70, "bot"))
    assert label in SPOKEN_LABELS
    assert not any(k.startswith("folder_label:") for k in settings.store)


async def test_new_folders_stop_reserving_before_the_pool_runs_dry(
    bot: MagicMock, seeds: None
) -> None:
    settings = FakeSettings()
    rows = {200 + i: f"/home/x/p{i}" for i in range(len(SPOKEN_LABELS))}
    repo = FakeRepo(rows)
    tagger = VoiceTagger(bot, settings, session_repo=repo)
    for tid in rows:
        await tagger.tag_thread(_thread(tid, "p"))

    reserved = len(seeded()) + sum(1 for k in settings.store if k.startswith("folder_label:"))
    assert len(SPOKEN_LABELS) - reserved == MIN_FREE_WORDS


async def test_ultraplan_stays_atlas(
    bot: MagicMock, seeds: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CCDB_ULTRAPLAN_THREAD_ID", "77")
    thread = _thread(77, "Ultraplan")
    settings = FakeSettings()

    label = await VoiceTagger(bot, settings, session_repo=FakeRepo({77: BOT_DIR})).tag_thread(
        thread
    )

    assert label == "atlas"
