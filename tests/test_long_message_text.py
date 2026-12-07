"""Discord turns a very long typed message into a 'message.txt' file.

That file's text is their typed words: in Ultraplan it goes through the door and
the sorters, in a project chat it goes to that chat, exactly like typed text.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock

import discord
import pytest

from claude_discord import long_message as lm
from tests.test_ultraplan_intake import Thread, as_thread, make_cog, msg

RANT = "Sunny Rentals: fix the listing photos.\nBlue Harbor: send the invoice."


def text_file(
    body: str = RANT,
    name: str = "message.txt",
    content_type: str | None = "text/plain; charset=utf-8",
    fail: bool = False,
) -> MagicMock:
    att = MagicMock(spec=discord.Attachment)
    att.filename = name
    att.content_type = content_type
    raw = body.encode()
    att.size = len(raw)
    att.read = AsyncMock(side_effect=RuntimeError("gone") if fail else None, return_value=raw)
    return att


def picture() -> MagicMock:
    att = MagicMock(spec=discord.Attachment)
    att.filename = "photo.png"
    att.content_type = "image/png"
    att.size = 10
    return att


def long_msg(mid: int = 21, text: str = "", channel: Any = None, **kw: Any) -> MagicMock:
    m = msg(mid, text, channel=channel)
    m.attachments = [text_file(**kw)]
    return m


class TestRead:
    async def test_message_txt_becomes_his_words(self) -> None:
        m = long_msg()
        assert await lm.read_long_message(m) == RANT
        assert m.content == RANT
        assert m.attachments == []  # nothing left to read twice
        m.reply.assert_not_awaited()  # silent: he typed it, nothing to show back

    async def test_no_content_type_still_counts(self) -> None:
        m = long_msg(content_type=None)
        assert await lm.read_long_message(m) == RANT

    async def test_typed_words_kept_in_front_and_other_files_stay(self) -> None:
        m = long_msg(text="for Ultraplan:")
        m.attachments.append(picture())
        await lm.read_long_message(m)
        assert m.content == f"for Ultraplan:\n{RANT}"
        assert [a.filename for a in m.attachments] == ["photo.png"]

    async def test_second_call_is_a_no_op(self) -> None:
        m = long_msg()
        await lm.read_long_message(m)
        assert await lm.read_long_message(m) is None
        assert m.content == RANT

    async def test_other_text_files_are_left_alone(self) -> None:
        m = long_msg(name="notes.txt")
        assert await lm.read_long_message(m) is None
        assert m.content == "" and len(m.attachments) == 1
        m2 = long_msg(content_type="application/pdf")
        assert await lm.read_long_message(m2) is None

    async def test_huge_or_unreadable_file_passes_on_untouched(self) -> None:
        big = long_msg(body="x" * (lm.MAX_BYTES + 1))
        assert await lm.read_long_message(big) is None
        assert len(big.attachments) == 1
        broken = long_msg(fail=True)
        assert await lm.read_long_message(broken) is None
        assert broken.content == "" and len(broken.attachments) == 1

    async def test_empty_file_passes_on_untouched(self) -> None:
        m = long_msg(body="   ")
        assert await lm.read_long_message(m) is None
        assert len(m.attachments) == 1


class TestPaths:
    async def test_ultraplan_door_sorts_message_txt_like_typed_text(self, monkeypatch) -> None:
        monkeypatch.setenv("CCDB_ULTRAPLAN_THREAD_ID", "1")
        monkeypatch.setenv("CCDB_ULTRAPLAN_INTAKE", "on")
        sorted_words: list[str] = []

        def take(message: Any) -> bool:
            sorted_words.append(message.content)
            return True

        monkeypatch.setattr("claude_discord.ultraplan_sorters.took_message", take)
        thread = Thread()
        cog, handled = make_cog(thread)
        m = long_msg(31, channel=as_thread(thread))
        await cog.ultraplan_intake.handle(m)
        assert sorted_words == [RANT]
        assert handled == []  # the sorter took it: no raw Ultraplan turn
        await cog.ultraplan_intake.stop()

    async def test_project_chat_gets_message_txt_as_text(self, monkeypatch) -> None:
        cog, _handled = make_cog()
        got: list[str] = []

        async def reply(message: Any) -> None:
            got.append(message.content)

        cog._handle_thread_reply = AsyncMock(side_effect=reply)  # type: ignore[method-assign]
        monkeypatch.setattr(cog, "_is_no_mention_scope", lambda channel: True)
        channel = MagicMock(spec=discord.Thread)
        channel.id = 556
        m = long_msg(32, channel=channel)
        await cog.on_message(m)
        assert got == [RANT]


@pytest.mark.parametrize("name", ["message.txt", "MESSAGE.TXT"])
def test_is_long_message(name: str) -> None:
    assert lm.is_long_message(text_file(name=name))
