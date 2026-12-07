"""One line in Ultraplan when the bot is back after a restart.

The owner (5 Dec, 'ok the restart is not going why?'): restarts took about 20 seconds and
nothing showed that one had happened, so he could not tell whether it ran. The bot
now says it itself, once per start, in the Ultraplan chat, pinging only the owner.

On whenever Ultraplan is configured; ``CCDB_ULTRAPLAN_BACK_LINE=off`` turns it off.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime
from typing import Any

from .ultraplan import thread_id as ultraplan_thread_id

logger = logging.getLogger(__name__)

ENV_BACK_LINE = "CCDB_ULTRAPLAN_BACK_LINE"


def enabled() -> bool:
    off = os.environ.get(ENV_BACK_LINE, "").strip().lower() in {"0", "off", "false", "no"}
    return not off and ultraplan_thread_id() is not None


def back_line(at: datetime, owner_id: int | None) -> str:
    """'<@owner> ✅ Back after a restart (4:45 PM).' in the bot's local time."""
    clock = at.strftime("%I:%M %p").lstrip("0")
    who = f"<@{owner_id}> " if owner_id else ""
    return f"{who}✅ Back after a restart ({clock}). Everything is running again."


async def post_back_line(bot: Any, *, owner_id: int | None, now: datetime) -> bool:
    """Post the line in the Ultraplan chat; ``False`` when off or Discord said no."""
    if not enabled():
        return False
    import discord

    target = ultraplan_thread_id()
    try:
        channel = bot.get_channel(target) or await bot.fetch_channel(target)
        await channel.send(
            back_line(now, owner_id),
            allowed_mentions=discord.AllowedMentions(
                everyone=False,
                roles=False,
                users=[discord.Object(id=owner_id)] if owner_id else False,
            ),
        )
    except Exception:
        logger.warning("Could not post the back-after-restart line in Ultraplan", exc_info=True)
        return False
    return True
