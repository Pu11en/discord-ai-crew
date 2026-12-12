"""Ultraplan shows only as "Ultraplan" and always answers to the tag Atlas.

Casey, 4 Dec 2026: "tag Bellatrix, no [plan] label, no 'talk about any
projects'". 5 Dec 2026: Ultraplan is the Discord Bot chat, so it is Atlas, and
Bellatrix went back to the pool. Ultraplan is one chat, so its spoken word is
fixed rather than drawn from the shared pool: no other chat ever gets it, and
rebalancing never moves it.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from claude_discord.voice_labels import (
    SPOKEN_LABELS,
    ULTRAPLAN_LABEL,
    ULTRAPLAN_TITLE,
    assign_labels,
    heard_as,
)
from claude_discord.voice_tags import VoiceTagger
from tests.test_voice_tags_always import _ago, _full_pool, _repo
from tests.test_voice_tags_on_create import FakeSettings, _thread

ULTRA = 4242


@pytest.fixture(autouse=True)
def _ultraplan_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CCDB_ULTRAPLAN_THREAD_ID", str(ULTRA))


@pytest.fixture
def bot() -> MagicMock:
    b = MagicMock()
    b.fetch_channel = AsyncMock(side_effect=RuntimeError("gone"))
    return b


def test_atlas_is_never_in_the_shared_pool() -> None:
    assert ULTRAPLAN_LABEL == "atlas"
    assert ULTRAPLAN_LABEL not in SPOKEN_LABELS
    assert ULTRAPLAN_TITLE == "Ultraplan"


def test_atlas_is_heard_as_a_tag() -> None:
    assert heard_as("Atlas.") == "atlas"
    assert heard_as("Atlus") == "atlas", "its mishearings still reach it"


def test_the_pool_never_hands_out_atlas() -> None:
    labels, _, _ = assign_labels(list(range(1, 200)), {})
    assert ULTRAPLAN_LABEL not in labels.values()


def test_a_stored_atlas_on_another_thread_is_not_honoured() -> None:
    labels, _, _ = assign_labels([7], {7: ULTRAPLAN_LABEL})
    assert labels[7] != ULTRAPLAN_LABEL


async def test_ultraplan_is_tagged_atlas_and_titled_just_ultraplan(bot: MagicMock) -> None:
    ultra = _thread(ULTRA, "[bellatrix] [plan] Ultraplan — talk about any projects")
    settings = FakeSettings({f"voice_label:{ULTRA}": "bellatrix"})

    label = await VoiceTagger(bot, settings).tag_thread(ultra)

    assert label == ULTRAPLAN_LABEL
    assert settings.store[f"voice_label:{ULTRA}"] == ULTRAPLAN_LABEL
    ultra.edit.assert_awaited_once_with(name="Ultraplan")


async def test_ultraplan_gets_atlas_even_when_the_pool_is_full(bot: MagicMock) -> None:
    ultra = _thread(ULTRA, "Ultraplan")
    settings = _full_pool()

    label = await VoiceTagger(bot, settings).tag_thread(ultra)

    assert label == ULTRAPLAN_LABEL
    ultra.edit.assert_not_awaited()
    for i, word in enumerate(SPOKEN_LABELS):
        assert settings.store[f"voice_label:{i + 1}"] == word, "nobody else loses a word"


async def test_another_thread_holding_atlas_loses_it(bot: MagicMock) -> None:
    other = _thread(7, "[atlas] 📂 repo")
    bot.get_channel.side_effect = lambda tid: {7: other}.get(tid)
    settings = FakeSettings({"voice_label:7": ULTRAPLAN_LABEL})

    label = await VoiceTagger(bot, settings).tag_thread(other)

    assert label == SPOKEN_LABELS[0]
    assert settings.store["voice_label:7"] == SPOKEN_LABELS[0]


async def test_rebalancing_never_changes_ultraplans_tag_or_title(bot: MagicMock) -> None:
    ultra = _thread(ULTRA, "Ultraplan")
    owner = _thread(999, "busy untagged work")
    helper = _thread(10, "↳ helper job")
    threads = {ULTRA: ultra, 999: owner, 10: helper}
    bot.get_channel.side_effect = threads.get
    used = {i + 1: _ago(1) for i in range(len(SPOKEN_LABELS))}
    used[999] = _ago(0.1)
    used[ULTRA] = _ago(24 * 30)  # idle for a month: still keeps its word
    settings = _full_pool()
    settings.store[f"voice_label:{ULTRA}"] = ULTRAPLAN_LABEL
    tagger = VoiceTagger(bot, settings, session_repo=_repo(used))

    for _ in range(3):
        await tagger.rebalance(threads)

    assert settings.store[f"voice_label:{ULTRA}"] == ULTRAPLAN_LABEL
    assert ULTRAPLAN_LABEL not in [
        v for k, v in settings.store.items() if k != f"voice_label:{ULTRA}"
    ]
    ultra.edit.assert_not_awaited()
    assert settings.store["voice_label:999"] == SPOKEN_LABELS[9], "owners still take helpers' words"


async def test_rebalancing_fixes_a_decorated_ultraplan_title(bot: MagicMock) -> None:
    ultra = _thread(ULTRA, "[plan] Ultraplan: talk about any projects")
    settings = FakeSettings()

    await VoiceTagger(bot, settings).rebalance({ULTRA: ultra})

    ultra.edit.assert_awaited_once_with(name="Ultraplan")
    assert settings.store[f"voice_label:{ULTRA}"] == ULTRAPLAN_LABEL


async def test_the_session_view_says_atlas_and_shows_ultraplan(bot: MagicMock) -> None:
    ultra = _thread(ULTRA, "[rigel] Ultraplan")
    bot.get_channel.side_effect = {ULTRA: ultra}.get
    settings = FakeSettings({f"voice_label:{ULTRA}": "rigel"})
    views = [{"thread_id": ULTRA, "thread_name": "[rigel] Ultraplan"}]

    await VoiceTagger(bot, settings).apply(views)

    assert views[0]["voice_label"] == ULTRAPLAN_LABEL
    assert views[0]["thread_name"] == "Ultraplan"
    ultra.edit.assert_awaited_once_with(name="Ultraplan")


async def test_with_ultraplan_off_nobody_gets_atlas(
    bot: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CCDB_ULTRAPLAN_THREAD_ID")
    thread = _thread(ULTRA, "Ultraplan")

    label = await VoiceTagger(bot, FakeSettings()).tag_thread(thread)

    assert label == SPOKEN_LABELS[0]
    thread.edit.assert_not_awaited()  # titles show no tag (5 Dec 2026)


async def test_ultraplan_is_never_renamed_from_its_first_message() -> None:
    from claude_discord.cogs.claude_chat import ClaudeChatCog

    cog = MagicMock()
    ultra = _thread(ULTRA, "Ultraplan")
    suggest = AsyncMock(return_value="Planning everything")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("claude_discord.cogs.claude_chat.suggest_title", suggest)
        await ClaudeChatCog._background_rename_thread(cog, ultra, "hello")

    suggest.assert_not_awaited()
    ultra.edit.assert_not_awaited()


async def test_a_helper_style_ultraplan_title_never_makes_it_a_donor(bot: MagicMock) -> None:
    """A full pool and an untagged owner must not take Atlas from Ultraplan."""
    ultra = _thread(ULTRA, "↳ Ultraplan")
    owner = _thread(999, "busy untagged work")
    threads = {ULTRA: ultra, 999: owner}
    bot.get_channel.side_effect = threads.get
    used = {i + 1: _ago(1) for i in range(len(SPOKEN_LABELS))}
    used[999] = _ago(0.1)
    settings = _full_pool()
    settings.store[f"voice_label:{ULTRA}"] = ULTRAPLAN_LABEL

    await VoiceTagger(bot, settings, session_repo=_repo(used)).rebalance(threads)

    assert settings.store[f"voice_label:{ULTRA}"] == ULTRAPLAN_LABEL
    assert settings.store.get("voice_label:999") != ULTRAPLAN_LABEL
    ultra.edit.assert_awaited_once_with(name="Ultraplan")


async def test_a_handoff_from_ultraplan_never_carries_atlas() -> None:
    from claude_discord.cogs.context_nudge import ContextNudger

    store = {f"voice_label:{ULTRA}": ULTRAPLAN_LABEL}
    chat = MagicMock()
    chat._settings_repo = FakeSettings(store)
    old = _thread(ULTRA, "Ultraplan")
    new = _thread(43, "Ultraplan part 2")

    await ContextNudger(chat)._carry_spoken_tag(old, new)

    assert chat._settings_repo.store == {f"voice_label:{ULTRA}": ULTRAPLAN_LABEL}
    new.edit.assert_not_awaited()
    old.edit.assert_not_awaited()


async def test_a_handoff_from_another_chat_still_carries_its_tag() -> None:
    from claude_discord.cogs.context_nudge import ContextNudger

    chat = MagicMock()
    chat._settings_repo = FakeSettings({"voice_label:42": "rigel"})
    old = _thread(42, "[rigel] work")
    new = _thread(43, "work part 2")

    await ContextNudger(chat)._carry_spoken_tag(old, new)

    assert chat._settings_repo.store == {"voice_label:43": "rigel"}
    new.edit.assert_not_awaited()  # titles show no tag (5 Dec 2026)
    old.edit.assert_awaited_once_with(name="work")


class _FirstWriteFails(FakeSettings):
    def __init__(self, initial: dict[str, str] | None = None) -> None:
        super().__init__(initial)
        self.failed = False

    async def set(self, key: str, value: str) -> None:
        if not self.failed:
            self.failed = True
            raise RuntimeError("database is locked")
        await super().set(key, value)


async def test_a_failed_atlas_write_never_gives_ultraplan_another_word(
    bot: MagicMock,
) -> None:
    ultra = _thread(ULTRA, "Ultraplan")
    helper = _thread(10, "↳ helper job")
    threads = {ULTRA: ultra, 10: helper}
    bot.get_channel.side_effect = threads.get
    used = {i + 1: _ago(1) for i in range(len(SPOKEN_LABELS))}
    used[ULTRA] = _ago(0.1)
    settings = _FirstWriteFails(_full_pool().store)

    await VoiceTagger(bot, settings, session_repo=_repo(used)).rebalance(threads)

    assert settings.failed, "the Atlas write was the one that failed"
    assert settings.store["voice_label:10"] == SPOKEN_LABELS[9], "the helper keeps its word"
    assert f"voice_label:{ULTRA}" not in settings.store or (
        settings.store[f"voice_label:{ULTRA}"] == ULTRAPLAN_LABEL
    )
    ultra.edit.assert_not_awaited()
    helper.edit.assert_not_awaited()

    await VoiceTagger(bot, settings, session_repo=_repo(used)).rebalance(threads)

    assert settings.store[f"voice_label:{ULTRA}"] == ULTRAPLAN_LABEL, "stored on the next pass"
    assert settings.store["voice_label:10"] == SPOKEN_LABELS[9]


class _UnreadableStore(FakeSettings):
    async def get_all(self) -> dict[str, str]:
        raise RuntimeError("database is locked")

    async def get(self, key: str) -> str | None:
        raise RuntimeError("database is locked")


async def test_ultraplans_tag_never_depends_on_reading_storage(bot: MagicMock) -> None:
    ultra = _thread(ULTRA, "[plan] Ultraplan")
    other = _thread(7, "[rigel] work")
    bot.get_channel.side_effect = {ULTRA: ultra, 7: other}.get
    settings = _UnreadableStore()

    assert await VoiceTagger(bot, settings).tag_thread(ultra) == ULTRAPLAN_LABEL
    ultra.edit.assert_awaited_once_with(name="Ultraplan")

    ultra.edit.reset_mock()
    ultra.name = "Ultraplan"
    views = [
        {"thread_id": ULTRA, "thread_name": "Ultraplan"},
        {"thread_id": 7, "thread_name": "[rigel] work"},
    ]
    await VoiceTagger(bot, settings).apply(views)

    assert views[0]["voice_label"] == ULTRAPLAN_LABEL
    assert views[1]["voice_label"] is None, "other chats stay unknown, as today"
    other.edit.assert_not_awaited()
    ultra.edit.assert_not_awaited()


async def test_the_api_spoken_tag_is_atlas_only_for_ultraplan() -> None:
    from claude_discord.ext.api_server import ApiServer

    store = FakeSettings({f"voice_label:{ULTRA}": "rigel", "voice_label:7": ULTRAPLAN_LABEL})
    server = MagicMock(settings_repo=store, bot=MagicMock())
    server.bot.get_channel.side_effect = {
        8: _thread(8, "[atlas] work"),
        9: _thread(9, "[vega] work"),
    }.get

    assert await ApiServer._spoken_tag(server, ULTRA) == ULTRAPLAN_LABEL, "fixed, not stored"
    assert await ApiServer._spoken_tag(server, 7) is None, "a stored Atlas is not honoured"
    assert await ApiServer._spoken_tag(server, 8) is None, "nor one read off a title"
    assert await ApiServer._spoken_tag(server, 9) == "vega", "other chats as today"


async def test_a_worker_marked_ultraplan_still_gets_atlas_and_its_name(
    bot: MagicMock,
) -> None:
    ultra = _thread(ULTRA, "[plan] Ultraplan: talk about projects")
    settings = FakeSettings({f"voice_addressable:{ULTRA}": "false"})

    await VoiceTagger(bot, settings).rebalance({ULTRA: ultra})

    ultra.edit.assert_awaited_once_with(name="Ultraplan")
    assert settings.store[f"voice_label:{ULTRA}"] == ULTRAPLAN_LABEL


async def test_an_ultraplan_view_with_no_name_shows_ultraplan(bot: MagicMock) -> None:
    ultra = _thread(ULTRA, "[plan] Ultraplan")
    bot.get_channel.side_effect = {ULTRA: ultra}.get
    views = [{"thread_id": ULTRA, "thread_name": None}]

    await VoiceTagger(bot, FakeSettings()).apply(views)

    assert views[0]["voice_label"] == ULTRAPLAN_LABEL
    assert views[0]["thread_name"] == "Ultraplan"
    ultra.edit.assert_awaited_once_with(name="Ultraplan")


async def test_a_handoff_never_carries_a_stale_atlas_from_another_chat() -> None:
    from claude_discord.cogs.context_nudge import ContextNudger

    chat = MagicMock()
    chat._settings_repo = FakeSettings({"voice_label:7": ULTRAPLAN_LABEL})
    old = _thread(7, "[atlas] work")
    new = _thread(8, "work part 2")

    await ContextNudger(chat)._carry_spoken_tag(old, new)

    assert "voice_label:8" not in chat._settings_repo.store
    new.edit.assert_not_awaited()


async def test_rebalance_fixes_ultraplans_name_even_when_storage_is_unreadable(
    bot: MagicMock,
) -> None:
    ultra = _thread(ULTRA, "[plan] Ultraplan: talk about projects")
    other = _thread(7, "[rigel] work")

    await VoiceTagger(bot, _UnreadableStore()).rebalance({ULTRA: ultra, 7: other})

    ultra.edit.assert_awaited_once_with(name="Ultraplan")
    other.edit.assert_not_awaited()


async def test_a_locked_decorated_ultraplan_still_shows_just_ultraplan_in_its_view(
    bot: MagicMock,
) -> None:
    ultra = _thread(ULTRA, "[plan] Ultraplan: extra words")
    ultra.locked = True
    bot.get_channel.side_effect = {ULTRA: ultra}.get
    views = [{"thread_id": ULTRA, "thread_name": "[plan] Ultraplan: extra words"}]

    await VoiceTagger(bot, FakeSettings()).apply(views)

    assert views[0]["voice_label"] == ULTRAPLAN_LABEL
    assert views[0]["thread_name"] == "Ultraplan"
    ultra.edit.assert_not_awaited()


async def test_atlas_is_ultraplans_alone_and_bellatrix_is_free(bot: MagicMock) -> None:
    """Casey, 5 Dec 2026: Ultraplan is the Discord Bot chat, so Atlas; Bellatrix is free.

    The live Ultraplan thread still holds Bellatrix from before: the next pass
    rewrites it, and a chat holding Atlas from the old pool gives it up.
    """
    ultra = _thread(ULTRA, "[bellatrix] Ultraplan")
    other = _thread(7, "[atlas] 📂 repo")
    bot.get_channel.side_effect = {ULTRA: ultra, 7: other}.get
    settings = FakeSettings({f"voice_label:{ULTRA}": "bellatrix", "voice_label:7": "atlas"})
    tagger = VoiceTagger(bot, settings)

    assert await tagger.tag_thread(ultra) == "atlas"
    assert settings.store[f"voice_label:{ULTRA}"] == "atlas"
    ultra.edit.assert_awaited_once_with(name="Ultraplan")
    assert await tagger.tag_thread(other) not in (None, "atlas")
    assert settings.store["voice_label:7"] != "atlas"

    handed_out, _, _ = assign_labels(list(range(1, 200)), {})
    assert "atlas" not in handed_out.values()
    assert "bellatrix" in handed_out.values(), "a normal chat can be Bellatrix"
    kept, _, _ = assign_labels([9], {9: "bellatrix"})
    assert kept == {9: "bellatrix"}


# -- Bellatrix belongs to the Bellatrix project (CCDB_BELLATRIX_OWNED) ----
#
# Casey, 7 Dec 2026 (problem 6): "'Bellatrix' voice tag still shared (you said it
# belongs only to Bellatrix)". With the flag on, the word is the bellatrix
# folder's by default: only that project's main chat ever gets it.

BELLATRIX_DIR = "/home/x/projects/bellatrix"
OWNED = "CCDB_BELLATRIX_OWNED"


@pytest.fixture
def _owners_seed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Folder words on, as on Casey's bot; the seed never mentions Bellatrix."""
    monkeypatch.setenv("CCDB_FOLDER_LABELS", "blue-harbor=vega,acme=pherkad")


def test_owned_bellatrix_is_still_heard_and_seeded_for_its_folder(
    monkeypatch: pytest.MonkeyPatch, _owners_seed: None
) -> None:
    from claude_discord.folder_labels import seeded

    monkeypatch.setenv(OWNED, "on")

    assert heard_as("Bellatrix.") == "bellatrix"
    assert seeded()["bellatrix"] == "bellatrix"
    monkeypatch.setenv("CCDB_FOLDER_LABELS", "blue-harbor=bellatrix,bellatrix=rigel")
    assert seeded() == {"bellatrix": "bellatrix"}, "no seed line gives it to another folder"


@pytest.mark.parametrize("seed", [True, False], ids=["with-folder-words", "flag-only"])
async def test_owned_bellatrix_goes_only_to_the_bellatrix_folders_chat(
    bot: MagicMock, monkeypatch: pytest.MonkeyPatch, seed: bool
) -> None:
    from tests.test_folder_labels import FakeRepo

    if seed:
        monkeypatch.setenv("CCDB_FOLDER_LABELS", "blue-harbor=vega,acme=pherkad")
    monkeypatch.setenv(OWNED, "on")
    bot.get_channel.side_effect = None
    bot.get_channel.return_value = None
    others = {100 + i: f"/home/x/projects/other-{i}" for i in range(40)}
    others[99] = "/home/x/projects/blue-harbor"
    repo = FakeRepo({**others, 10: BELLATRIX_DIR})
    settings = FakeSettings({"voice_label:99": "bellatrix"})  # held from before 7 Dec
    tagger = VoiceTagger(bot, settings, session_repo=repo)

    given = [await tagger.tag_thread(_thread(tid, "chat")) for tid in others]
    mine = await tagger.tag_thread(_thread(10, "📂 bellatrix"))

    assert "bellatrix" not in given, "a chat in another folder never gets Bellatrix"
    assert settings.store.get("voice_label:99") != "bellatrix"
    assert mine == "bellatrix"
    assert settings.store["voice_label:10"] == "bellatrix"
    handed_out, _, _ = assign_labels(list(range(1, 200)), {})
    assert "bellatrix" not in handed_out.values(), "never a free pool word"


async def test_bellatrix_is_shared_as_before_when_the_flag_is_off(
    bot: MagicMock, _owners_seed: None
) -> None:
    from claude_discord.folder_labels import seeded
    from tests.test_folder_labels import FakeRepo

    bot.get_channel.side_effect = None
    bot.get_channel.return_value = None
    settings = FakeSettings({"voice_label:99": "bellatrix"})
    repo = FakeRepo({99: "/home/x/projects/other"})

    assert "bellatrix" not in seeded()
    assert await VoiceTagger(bot, settings, session_repo=repo).tag_thread(_thread(99, "x")) == (
        "bellatrix"
    )
    handed_out, _, _ = assign_labels(list(range(1, 200)), {})
    assert "bellatrix" in handed_out.values()
