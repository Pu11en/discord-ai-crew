"""Discord voice messages become their typed words (CCDB_VOICE_TRANSCRIBE=on).

A voice message is transcribed locally (faster-whisper, faked here) and the
transcript is treated exactly like typed text: in Ultraplan it goes through the
door and the sorters, in a project chat it goes to that chat. He sees once what
was heard ('🎤 <transcript>'); a failure posts one short line and still passes
the file on.
"""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import discord
import pytest

from claude_discord import voice_transcript as vt
from tests.test_ultraplan_intake import Thread, as_thread, make_cog, msg


@pytest.fixture
def voice_on(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setenv("CCDB_VOICE_TRANSCRIBE", "on")
    monkeypatch.setattr(vt, "UPLOAD_ROOT", str(tmp_path))
    vt._heard.clear()


def audio(name: str = "voice-message.ogg", content_type: str | None = "audio/ogg") -> MagicMock:
    att = MagicMock(spec=discord.Attachment)
    att.filename = name
    att.content_type = content_type
    att.size = 1000

    async def save(path: Any) -> int:
        with open(path, "wb") as f:
            f.write(b"OggS")
        return 4

    att.save = AsyncMock(side_effect=save)
    return att


def picture() -> MagicMock:
    att = MagicMock(spec=discord.Attachment)
    att.filename = "photo.png"
    att.content_type = "image/png"
    return att


class Fake:
    """A fake transcriber: records the files it was given, answers fixed words."""

    def __init__(self, words: str = "  Brighten the eBay photos.  ", fail: bool = False) -> None:
        self.words = words
        self.fail = fail
        self.paths: list[str] = []

    def __call__(self, path: str) -> str:
        self.paths.append(path)
        if self.fail:
            raise RuntimeError("model broke")
        return self.words


def voice_msg(mid: int = 7, text: str = "", channel: Any = None) -> MagicMock:
    m = msg(mid, text, channel=channel)
    m.attachments = [audio()]
    return m


class TestHear:
    async def test_transcript_becomes_his_words_and_is_shown_once(self, voice_on) -> None:
        m = voice_msg()
        fake = Fake()
        assert await vt.hear(m, transcriber=fake) == "Brighten the eBay photos."
        assert m.content == "Brighten the eBay photos."
        assert m.attachments == []  # nothing left for the session to transcribe by hand
        assert fake.paths and fake.paths[0].endswith("voice-message.ogg")
        m.reply.assert_awaited_once()
        assert m.reply.await_args.args[0] == "🎤 Brighten the eBay photos."
        assert m.reply.await_args.kwargs["allowed_mentions"].everyone is False
        # The same message again (catch-up, a second path): no second post or run.
        m2 = voice_msg()
        assert await vt.hear(m2, transcriber=fake) == "Brighten the eBay photos."
        assert m2.content == "Brighten the eBay photos." and len(fake.paths) == 1
        m2.reply.assert_not_awaited()

    async def test_typed_words_are_kept_in_front(self, voice_on) -> None:
        m = voice_msg(text="for the eBay project:")
        m.attachments = [audio(), picture()]
        await vt.hear(m, transcriber=Fake())
        assert m.content == "for the eBay project:\nBrighten the eBay photos."
        assert [a.filename for a in m.attachments] == ["photo.png"]

    async def test_failure_posts_one_line_and_passes_the_file_on(self, voice_on) -> None:
        m = voice_msg()
        assert await vt.hear(m, transcriber=Fake(fail=True)) is None
        assert m.content == "" and len(m.attachments) == 1
        m.reply.assert_awaited_once()
        assert "voice" in m.reply.await_args.args[0].lower()
        assert "\n" not in m.reply.await_args.args[0]

    async def test_empty_transcript_counts_as_a_failure(self, voice_on) -> None:
        m = voice_msg()
        assert await vt.hear(m, transcriber=Fake(words="   ")) is None
        assert len(m.attachments) == 1
        m.reply.assert_awaited_once()

    async def test_runs_in_a_thread_so_the_bot_never_blocks(self, voice_on) -> None:
        seen: list[bool] = []

        def slow(path: str) -> str:
            try:
                asyncio.get_running_loop()
                seen.append(True)  # an event loop here means the bot would block
            except RuntimeError:
                seen.append(False)
            return "hi"

        await vt.hear(voice_msg(), transcriber=slow)
        assert seen == [False]

    async def test_audio_detected_by_extension_without_content_type(self, voice_on) -> None:
        m = msg(8, "")
        m.attachments = [audio("clip.m4a", content_type=None)]
        assert await vt.hear(m, transcriber=Fake()) == "Brighten the eBay photos."

    async def test_nothing_happens_without_audio_or_when_off(self, voice_on, monkeypatch) -> None:
        m = msg(9, "typed")
        m.attachments = [picture()]
        fake = Fake()
        assert await vt.hear(m, transcriber=fake) is None
        assert fake.paths == [] and m.content == "typed"
        monkeypatch.delenv("CCDB_VOICE_TRANSCRIBE")
        v = voice_msg(10)
        assert await vt.hear(v, transcriber=fake) is None
        assert fake.paths == [] and len(v.attachments) == 1

    def test_off_by_default(self) -> None:
        assert vt.enabled() is False


class TestPaths:
    async def test_ultraplan_door_sorts_the_transcript_like_typed_text(
        self, voice_on, monkeypatch
    ) -> None:
        monkeypatch.setenv("CCDB_ULTRAPLAN_THREAD_ID", "1")
        monkeypatch.setenv("CCDB_ULTRAPLAN_INTAKE", "on")
        monkeypatch.setattr(vt, "_default_transcriber", lambda: Fake())
        sorted_words: list[str] = []

        def take(message: Any) -> bool:
            sorted_words.append(message.content)
            return True

        monkeypatch.setattr("claude_discord.ultraplan_sorters.took_message", take)
        thread = Thread()
        cog, handled = make_cog(thread)
        m = voice_msg(11, channel=as_thread(thread))
        await cog.ultraplan_intake.handle(m)
        assert sorted_words == ["Brighten the eBay photos."]
        assert handled == []  # the sorter took it: no Ultraplan turn
        await cog.ultraplan_intake.stop()

    async def test_project_chat_gets_the_transcript_as_text(self, voice_on, monkeypatch) -> None:
        monkeypatch.setattr(vt, "_default_transcriber", lambda: Fake())
        cog, handled = make_cog()
        got: list[str] = []

        async def reply(message: Any) -> None:
            got.append(message.content)

        cog._handle_thread_reply = AsyncMock(side_effect=reply)  # type: ignore[method-assign]
        monkeypatch.setattr(cog, "_is_no_mention_scope", lambda channel: True)
        channel = MagicMock(spec=discord.Thread)
        channel.id = 555
        m = voice_msg(12, channel=channel)
        await cog.on_message(m)
        assert got == ["Brighten the eBay photos."]
