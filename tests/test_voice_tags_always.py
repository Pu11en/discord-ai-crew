"""A full pool takes the word of the longest-idle thread, so a new thread always gets one.

Ten words, more than ten open threads: on 1 Dec 2026 four words were still held by
threads last used on 2-3 November and every new session came up untagged. Casey:
"Make sure there's always a tag." Closure stays the clean release; idleness is the
fallback, and only a thread untouched for IDLE_RELEASE_HOURS gives its word up.
"""

from __future__ import annotations

import datetime as dt
from unittest.mock import AsyncMock, MagicMock

import discord
import pytest

from claude_discord.voice_labels import SPOKEN_LABELS
from claude_discord.voice_tags import IDLE_RELEASE_HOURS, VoiceTagger
from tests.test_voice_tags_on_create import FakeSettings, _thread


def _full_pool() -> FakeSettings:
    return FakeSettings({f"voice_label:{i + 1}": w for i, w in enumerate(SPOKEN_LABELS)})


def _ago(hours: float) -> str:
    return (dt.datetime.now() - dt.timedelta(hours=hours)).strftime("%Y-%m-%d %H:%M:%S")


def _repo(last_used: dict[int, str]) -> MagicMock:
    async def get(thread_id: int) -> MagicMock | None:
        if thread_id not in last_used:
            return None
        return MagicMock(is_closed=False, last_used_at=last_used[thread_id])

    return MagicMock(get=AsyncMock(side_effect=get))


@pytest.fixture
def bot() -> MagicMock:
    b = MagicMock()
    b.fetch_channel = AsyncMock(side_effect=RuntimeError("gone"))
    return b


async def test_a_full_pool_takes_the_longest_idle_word(bot: MagicMock) -> None:
    new = _thread(999, "📂 repo")
    donor = _thread(3, f"[{SPOKEN_LABELS[2]}] old work")
    bot.get_channel.side_effect = lambda tid: {999: new, 3: donor}.get(tid)
    used = {i + 1: _ago(1) for i in range(len(SPOKEN_LABELS))}
    used[3] = _ago(24 * 28)  # four weeks idle: the oldest
    used[5] = _ago(IDLE_RELEASE_HOURS + 1)  # idle too, but less
    settings = _full_pool()

    label = await VoiceTagger(bot, settings, session_repo=_repo(used)).tag_thread(new)

    assert label == SPOKEN_LABELS[2]
    assert settings.store["voice_label:999"] == SPOKEN_LABELS[2]
    assert "voice_label:3" not in settings.store
    assert settings.store["voice_label:5"] == SPOKEN_LABELS[4], "only as many as needed"
    new.edit.assert_not_awaited()  # titles show no tag (5 Dec 2026)
    donor.edit.assert_awaited_once_with(name="old work"), "the old title stops lying"


async def test_recently_used_threads_keep_their_words(bot: MagicMock) -> None:
    new = _thread(999, "📂 repo")
    bot.get_channel.return_value = new
    used = {i + 1: _ago(IDLE_RELEASE_HOURS - 1) for i in range(len(SPOKEN_LABELS))}
    settings = _full_pool()

    label = await VoiceTagger(bot, settings, session_repo=_repo(used)).tag_thread(new)

    assert label is None
    assert len([k for k in settings.store if k.startswith("voice_label:")]) == len(SPOKEN_LABELS)


async def test_unknown_idleness_never_takes_a_word(bot: MagicMock) -> None:
    """No session row (or no repository) is not evidence of idleness."""
    new = _thread(999, "📂 repo")
    bot.get_channel.return_value = new
    settings = _full_pool()

    label = await VoiceTagger(bot, settings, session_repo=_repo({})).tag_thread(new)

    assert label is None


async def test_a_rename_failure_on_the_donor_still_tags_the_new_thread(bot: MagicMock) -> None:
    new = _thread(999, "📂 repo")
    donor = _thread(1, f"[{SPOKEN_LABELS[0]}] old")
    donor.edit = AsyncMock(side_effect=discord.HTTPException(MagicMock(status=403), "no"))
    bot.get_channel.side_effect = lambda tid: {999: new, 1: donor}.get(tid)
    used = {i + 1: _ago(1) for i in range(len(SPOKEN_LABELS))}
    used[1] = _ago(100)
    settings = _full_pool()

    label = await VoiceTagger(bot, settings, session_repo=_repo(used)).tag_thread(new)

    assert label == SPOKEN_LABELS[0]


async def test_a_main_session_with_open_helpers_keeps_its_word(bot: MagicMock) -> None:
    """Session families: a quiet main session whose helpers still work is not idle."""
    new = _thread(999, "📂 repo")
    donor = _thread(5, f"[{SPOKEN_LABELS[4]}] other work")
    bot.get_channel.side_effect = lambda tid: {999: new, 5: donor}.get(tid)
    used = {i + 1: _ago(1) for i in range(len(SPOKEN_LABELS))}
    used[3] = _ago(24 * 28)  # oldest, but it owns an open helper (thread 700)
    used[5] = _ago(IDLE_RELEASE_HOURS + 1)
    used[700] = _ago(0.1)
    settings = _full_pool()
    settings.store["thread_children:3"] = "[700]"

    label = await VoiceTagger(bot, settings, session_repo=_repo(used)).tag_thread(new)

    assert label == SPOKEN_LABELS[4]
    assert settings.store["voice_label:3"] == SPOKEN_LABELS[2]


async def test_an_archived_donor_is_not_renamed_back_into_the_sidebar(bot: MagicMock) -> None:
    """Renaming an archived thread un-archives it (4 Dec 2026: part 2 came back twice).

    An idle donor is often already archived by Discord. Its stale title is hidden
    there; renaming it would bring the finished thread back into Casey's sidebar,
    where the next pass hands it a fresh tag.
    """
    new = _thread(999, "📂 repo")
    donor = _thread(3, f"[{SPOKEN_LABELS[2]}] part 2")
    donor.archived = True
    bot.get_channel.side_effect = lambda tid: {999: new, 3: donor}.get(tid)
    used = {i + 1: _ago(1) for i in range(len(SPOKEN_LABELS))}
    used[3] = _ago(IDLE_RELEASE_HOURS + 1)
    settings = _full_pool()

    label = await VoiceTagger(bot, settings, session_repo=_repo(used)).tag_thread(new)

    assert label == SPOKEN_LABELS[2]
    donor.edit.assert_not_awaited()


async def test_a_locked_donor_is_not_renamed(bot: MagicMock) -> None:
    new = _thread(999, "📂 repo")
    donor = _thread(3, f"[{SPOKEN_LABELS[2]}] done")
    donor.locked = True
    bot.get_channel.side_effect = lambda tid: {999: new, 3: donor}.get(tid)
    used = {i + 1: _ago(1) for i in range(len(SPOKEN_LABELS))}
    used[3] = _ago(IDLE_RELEASE_HOURS + 1)

    await VoiceTagger(bot, _full_pool(), session_repo=_repo(used)).tag_thread(new)

    donor.edit.assert_not_awaited()
