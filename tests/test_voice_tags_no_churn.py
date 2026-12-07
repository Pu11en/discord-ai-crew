"""Tags must not ping-pong between quiet threads.

1 Dec 2026, live log: every five minutes the follow pass freed a word from one idle
thread, handed it to another idle thread, then a helper's word moved to the first one,
and round again ("sirius" changed hands four times in ten minutes). Casey: "why do
sessions keep getting retagged with different ones?" Taking a word from an idle
thread is only for a thread that is actually in use: new, or used recently.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from claude_discord.voice_labels import SPOKEN_LABELS
from claude_discord.voice_tags import IDLE_RELEASE_HOURS, VoiceTagger
from tests.test_voice_tags_always import _ago, _full_pool, _repo
from tests.test_voice_tags_on_create import _thread


@pytest.fixture
def bot() -> MagicMock:
    b = MagicMock()
    b.fetch_channel = AsyncMock(side_effect=RuntimeError("gone"))
    return b


def _used(idle_holder: int) -> dict[int, str]:
    used = {i + 1: _ago(1) for i in range(len(SPOKEN_LABELS))}
    used[idle_holder] = _ago(24 * 28)
    return used


async def test_an_idle_untagged_thread_does_not_take_an_idle_holders_word(
    bot: MagicMock,
) -> None:
    quiet = _thread(999, "old untagged work")
    holder = _thread(3, "older work")
    bot.get_channel.side_effect = lambda tid: {999: quiet, 3: holder}.get(tid)
    used = _used(3)
    used[999] = _ago(IDLE_RELEASE_HOURS + 3)
    settings = _full_pool()

    await VoiceTagger(bot, settings, session_repo=_repo(used)).rebalance({999: quiet, 3: holder})

    assert settings.store["voice_label:3"] == SPOKEN_LABELS[2], "the word stays put"
    assert "voice_label:999" not in settings.store
    holder.edit.assert_not_awaited()


async def test_a_recently_used_untagged_thread_still_takes_an_idle_word(bot: MagicMock) -> None:
    active = _thread(999, "busy untagged work")
    holder = _thread(3, f"[{SPOKEN_LABELS[2]}] older work")
    bot.get_channel.side_effect = lambda tid: {999: active, 3: holder}.get(tid)
    used = _used(3)
    used[999] = _ago(0.1)
    settings = _full_pool()

    await VoiceTagger(bot, settings, session_repo=_repo(used)).rebalance({999: active, 3: holder})

    assert settings.store["voice_label:999"] == SPOKEN_LABELS[2]


async def test_an_idle_owner_does_not_take_a_helpers_word(bot: MagicMock) -> None:
    quiet_owner = _thread(999, "old untagged work")
    helper = _thread(10, f"[{SPOKEN_LABELS[9]}] ↳ helper job")
    bot.get_channel.side_effect = lambda tid: {999: quiet_owner, 10: helper}.get(tid)
    used = {i + 1: _ago(1) for i in range(len(SPOKEN_LABELS))}
    used[999] = _ago(IDLE_RELEASE_HOURS + 3)
    settings = _full_pool()

    await VoiceTagger(bot, settings, session_repo=_repo(used)).rebalance(
        {999: quiet_owner, 10: helper}
    )

    assert settings.store["voice_label:10"] == SPOKEN_LABELS[9]
    assert "voice_label:999" not in settings.store


async def test_repeated_passes_are_stable(bot: MagicMock) -> None:
    """The live loop: several quiet threads, a full pool, pass after pass."""
    threads = {
        999: _thread(999, "quiet a"),
        998: _thread(998, "quiet b"),
        3: _thread(3, f"[{SPOKEN_LABELS[2]}] older"),
        10: _thread(10, f"[{SPOKEN_LABELS[9]}] ↳ helper"),
    }
    bot.get_channel.side_effect = threads.get
    used = _used(3)
    used[999] = _ago(IDLE_RELEASE_HOURS + 3)
    used[998] = _ago(IDLE_RELEASE_HOURS + 5)
    settings = _full_pool()
    tagger = VoiceTagger(bot, settings, session_repo=_repo(used))

    await tagger.rebalance(threads)
    first = dict(settings.store)
    await tagger.rebalance(threads)
    await tagger.rebalance(threads)

    assert settings.store == first
