"""The session's mode, shown in its thread name: ``[plan] eBay listing bot``.

The owner (3 Dec 2026) wants to see at a glance which mode a session is in. Plan is
the default for new sessions on their instance; build mode comes later. The mode
sits right after the spoken tag, if there is one (``[castor] [plan] …``), and
``voice_labels`` never mistakes it for a tag.

Off unless the instance sets ``CCDB_DEFAULT_MODE`` (``plan`` or ``build``).
"""

from __future__ import annotations

import os
import re

from .voice_labels import MAX_THREAD_NAME, MODE_WORDS, strip_title_tag, title_tag

_MODE_RE = re.compile(r"^\s*\[(" + "|".join(MODE_WORDS) + r")\]\s*")


def default_mode() -> str | None:
    """The instance's mode for new sessions, or ``None`` when not configured."""
    value = os.environ.get("CCDB_DEFAULT_MODE", "").strip().lower()
    return value if value in MODE_WORDS else None


def mode_of(title: str) -> str | None:
    """The mode shown in ``title``, if any."""
    match = _MODE_RE.match(strip_title_tag(title or ""))
    return match.group(1) if match else None


def with_mode(title: str, mode: str | None) -> str:
    """``title`` showing ``mode``, after any spoken tag; unchanged without a known mode."""
    if mode not in MODE_WORDS:
        return title
    tag = title_tag(title or "")
    base = _MODE_RE.sub("", strip_title_tag(title or ""), count=1)
    prefix = (f"[{tag}] " if tag else "") + f"[{mode}] "
    return (prefix + base[: MAX_THREAD_NAME - len(prefix)]).strip()
