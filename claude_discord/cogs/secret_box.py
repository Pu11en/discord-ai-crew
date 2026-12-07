"""🔒 buttons and a pop-up so a password never travels as a chat message.

A session that needs a password calls ``POST /api/secrets/request``; the bot posts a
🔒 button in the thread. The person taps it, types the value into a Discord pop-up
(only they and the bot see it) and it is saved by :mod:`claude_discord.secret_box`.
``/secret`` opens the same pop-up directly. The button survives restarts: its name
lives in its custom_id.
"""

from __future__ import annotations

import logging
from typing import Any

import discord
from discord import app_commands
from discord.ext import commands

from ..secret_box import MAX_VALUE_CHARS, NAME_RE, normalize_name, save_secret, secret_path

logger = logging.getLogger(__name__)

_ALLOWED: dict[str, set[int] | None] = {"ids": None}


def _authorized(user_id: int) -> bool:
    allowed = _ALLOWED["ids"]
    return allowed is None or user_id in allowed


class SecretModal(discord.ui.Modal):
    """One field: the value. Never echoed, never logged."""

    def __init__(self, name: str) -> None:
        super().__init__(title=f"🔒 {name}"[:45], timeout=600)
        self.secret_name = name
        self.value: discord.ui.TextInput[SecretModal] = discord.ui.TextInput(
            label="Paste it here (saved privately, not in chat)",
            style=discord.TextStyle.short,
            max_length=MAX_VALUE_CHARS,
            required=True,
        )
        self.add_item(self.value)

    async def on_submit(self, interaction: discord.Interaction) -> None:
        if not _authorized(interaction.user.id):
            await interaction.response.send_message("Not authorized.", ephemeral=True)
            return
        try:
            save_secret(self.secret_name, self.value.value)
        except (ValueError, OSError) as exc:
            # Neither the value nor its name goes to the log; the kind of error is enough.
            logger.warning("secret box: a save failed (%s)", type(exc).__name__)
            await interaction.response.send_message(
                f"Couldn't save it: {exc if isinstance(exc, ValueError) else 'disk error'}",
                ephemeral=True,
            )
            return
        logger.info("secret box: one value saved")
        await interaction.response.send_message(
            f"-# 🔒 **{self.secret_name}** saved privately. It isn't in the chat.",
        )


class SecretButton(
    discord.ui.DynamicItem[discord.ui.Button[Any]],
    template=r"ccdb:secret:(?P<name>[A-Z][A-Z0-9_]{1,63})",
):
    """The 🔒 button; tapping it opens :class:`SecretModal` for its name."""

    def __init__(self, name: str) -> None:
        super().__init__(
            discord.ui.Button(
                label=f"Enter {name}"[:80],
                emoji="🔒",
                style=discord.ButtonStyle.primary,
                custom_id=f"ccdb:secret:{name}",
            )
        )
        self.secret_name = name

    @classmethod
    async def from_custom_id(
        cls, interaction: discord.Interaction, item: discord.ui.Button[Any], match: Any, /
    ) -> SecretButton:
        return cls(match["name"])

    async def callback(self, interaction: discord.Interaction) -> None:
        if not _authorized(interaction.user.id):
            await interaction.response.send_message("Not authorized.", ephemeral=True)
            return
        await interaction.response.send_modal(SecretModal(self.secret_name))


class SecretBoxCog(commands.Cog):
    """``/secret`` and the engine behind ``POST /api/secrets/request``."""

    def __init__(self, bot: commands.Bot, *, allowed_user_ids: set[int] | None = None) -> None:
        self.bot = bot
        _ALLOWED["ids"] = allowed_user_ids

    async def cog_load(self) -> None:
        self.bot.add_dynamic_items(SecretButton)

    async def request(self, channel: discord.abc.Messageable, name: str, why: str = "") -> Any:
        """Post a 🔒 button for *name* in *channel*; returns the sent message."""
        if not NAME_RE.fullmatch(name):
            raise ValueError("invalid secret name")
        view = discord.ui.View(timeout=None)
        view.add_item(SecretButton(name))
        reason = f" for {why.strip()[:200]}" if why.strip() else ""
        return await channel.send(
            f"🔒 I need **{name}**{reason}. Tap the button and paste it in the pop-up, "
            "so it never sits in the chat.",
            view=view,
        )

    @app_commands.command(name="secret", description="Save a password or key privately")
    @app_commands.describe(name="A short name, e.g. WP_ADMIN_PASSWORD")
    async def secret(self, interaction: discord.Interaction, name: str) -> None:
        if not _authorized(interaction.user.id):
            await interaction.response.send_message("Not authorized.", ephemeral=True)
            return
        clean = normalize_name(name)
        if clean is None:
            await interaction.response.send_message(
                "Use a short name with letters, digits or _, e.g. WP_ADMIN_PASSWORD.",
                ephemeral=True,
            )
            return
        await interaction.response.send_modal(SecretModal(clean))


__all__ = ["SecretBoxCog", "SecretButton", "SecretModal", "secret_path"]
