"""Discord voice messages become typed words (``CCDB_VOICE_TRANSCRIBE=on``).

A person's voice-message (or other audio) attachment is transcribed locally with
faster-whisper and the transcript is put in the message's text, so every later
path (Ultraplan's door and sorters, a project chat) treats it as typed words.
The audio attachment is dropped once heard, so nobody transcribes it again.

- Shown once: the bot replies ``🎤 <transcript>`` so he sees what was heard.
- The model loads once, on first use, and runs in a worker thread: the bot's
  event loop never waits on it.
- A failure posts one short line and leaves the file on the message.

Off unless ``CCDB_VOICE_TRANSCRIBE=on``. Needs the ``transcribe`` extra
(``faster-whisper``). ``CCDB_VOICE_MODEL`` picks the model (default ``small.en``).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import tempfile
import threading
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

import discord

logger = logging.getLogger(__name__)

Transcriber = Callable[[str], str]

ENV = "CCDB_VOICE_TRANSCRIBE"
MODEL_ENV = "CCDB_VOICE_MODEL"
DEFAULT_MODEL = "small.en"
UPLOAD_ROOT = os.path.join(tempfile.gettempdir(), "ccdb-uploads")
AUDIO_EXTENSIONS = frozenset({".ogg", ".oga", ".opus", ".mp3", ".m4a", ".wav", ".webm", ".flac"})
FAILED_LINE = "🎤 Couldn't turn that voice message into text; passing the file on as it is."
MAX_SHOWN = 1900  # Discord's 2000-character limit, with room for the 🎤
_REMEMBERED = 200
NO_PINGS = discord.AllowedMentions.none()

#: Message id -> transcript (``None`` = failed), so a message seen on two paths
#: (a live arrival, then a catch-up) is transcribed and announced once.
_heard: OrderedDict[int, str | None] = OrderedDict()
_locks: dict[int, asyncio.Lock] = {}


def enabled() -> bool:
    return os.getenv(ENV, "").strip().lower() in {"1", "on", "true", "yes"}


def is_audio(attachment: Any) -> bool:
    content_type = (getattr(attachment, "content_type", None) or "").lower()
    if content_type.startswith("audio/"):
        return True
    name = (getattr(attachment, "filename", "") or "").lower()
    return os.path.splitext(name)[1] in AUDIO_EXTENSIONS


class FasterWhisper:
    """faster-whisper on the CPU (int8); the model loads once, one run at a time."""

    def __init__(self, model: str | None = None) -> None:
        self.model_name = model or os.getenv(MODEL_ENV, "").strip() or DEFAULT_MODEL
        self._model: Any = None
        self._lock = threading.Lock()

    def __call__(self, path: str) -> str:
        with self._lock:
            if self._model is None:
                from faster_whisper import WhisperModel  # type: ignore[import-not-found]

                self._model = WhisperModel(self.model_name, device="cpu", compute_type="int8")
            segments, _info = self._model.transcribe(path)
            return " ".join(s.text.strip() for s in segments).strip()


_shared: FasterWhisper | None = None


def _default_transcriber() -> Transcriber:
    global _shared
    if _shared is None:
        _shared = FasterWhisper()
    return _shared


def _remember(message_id: int, words: str | None) -> None:
    _heard[message_id] = words
    while len(_heard) > _REMEMBERED:
        _heard.popitem(last=False)


def _apply(message: Any, words: str) -> None:
    typed = (getattr(message, "content", "") or "").strip()
    message.content = f"{typed}\n{words}" if typed else words
    message.attachments = [a for a in message.attachments if not is_audio(a)]


async def _say(message: Any, text: str) -> None:
    try:
        await message.reply(text, mention_author=False, allowed_mentions=NO_PINGS)
    except Exception:
        logger.warning("Voice: could not post %r", text[:40], exc_info=True)


async def _transcribe(message: Any, attachment: Any, transcriber: Transcriber) -> str | None:
    folder = os.path.join(UPLOAD_ROOT, str(int(message.id)))
    os.makedirs(folder, exist_ok=True)
    name = os.path.basename(getattr(attachment, "filename", "") or "") or "voice-message.ogg"
    path = os.path.join(folder, name)
    try:
        await attachment.save(path)
        words = (await asyncio.to_thread(transcriber, path)).strip()
    except Exception:
        logger.warning("Voice: transcription failed for message %s", message.id, exc_info=True)
        return None
    return words or None


async def hear(message: Any, *, transcriber: Transcriber | None = None) -> str | None:
    """Turn a voice message into their words in place; returns the transcript or None.

    No audio, or the feature off: nothing happens. Never raises.
    """
    if not enabled():
        return None
    voices = [a for a in (getattr(message, "attachments", None) or []) if is_audio(a)]
    if not voices:
        return None
    message_id = int(message.id)
    lock = _locks.setdefault(message_id, asyncio.Lock())
    try:
        async with lock:
            if message_id in _heard:
                words = _heard[message_id]
                if words is not None:
                    _apply(message, words)
                return words
            run = transcriber or _default_transcriber()
            parts = [await _transcribe(message, a, run) for a in voices]
            words = " ".join(p for p in parts if p) or None
            _remember(message_id, words)
            if words is None:
                await _say(message, FAILED_LINE)
                return None
            _apply(message, words)
            shown = words if len(words) <= MAX_SHOWN else words[:MAX_SHOWN] + "…"
            await _say(message, f"🎤 {shown}")
            return words
    except Exception:
        logger.exception("Voice: message %s passed on untouched", message_id)
        with contextlib.suppress(Exception):
            _remember(message_id, None)
        return None
    finally:
        if not lock.locked():
            _locks.pop(message_id, None)
