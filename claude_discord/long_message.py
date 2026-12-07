"""A very long typed message arrives as Discord's ``message.txt``: read it as typed words.

Discord turns a typed message that is too long into a ``message.txt`` file with
little or no text. Its text is put in the message's content (after anything he
did type) and the file is dropped, so every later path (Ultraplan's door and
sorters, a project chat) treats it exactly like typed text. Other text files,
huge files and unreadable files are left as they are. Never raises.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

FILENAME = "message.txt"
MAX_BYTES = 200_000  # far above Discord's longest message; bigger is a real file


def is_long_message(attachment: Any) -> bool:
    name = (getattr(attachment, "filename", "") or "").lower()
    content_type = (getattr(attachment, "content_type", None) or "").lower()
    return name == FILENAME and (not content_type or content_type.startswith("text/plain"))


async def _read(attachment: Any) -> str | None:
    size = getattr(attachment, "size", 0)
    if isinstance(size, int) and size > MAX_BYTES:
        return None
    try:
        raw = await attachment.read()
    except Exception:
        logger.warning("Long message: could not read %s", FILENAME, exc_info=True)
        return None
    if len(raw) > MAX_BYTES:
        return None
    return raw.decode("utf-8", errors="replace").strip() or None


async def read_long_message(message: Any) -> str | None:
    """Put a ``message.txt`` attachment's text into the message; returns that text or None."""
    try:
        files = [a for a in (getattr(message, "attachments", None) or []) if is_long_message(a)]
        if not files:
            return None
        read: list[Any] = []
        parts: list[str] = []
        for attachment in files:
            text = await _read(attachment)
            if text is not None:
                read.append(attachment)
                parts.append(text)
        if not parts:
            return None
        words = "\n".join(parts)
        typed = (getattr(message, "content", "") or "").strip()
        message.content = f"{typed}\n{words}" if typed else words
        message.attachments = [a for a in message.attachments if not any(a is r for r in read)]
        return words
    except Exception:
        logger.exception(
            "Long message: message %s passed on untouched", getattr(message, "id", "?")
        )
        return None
