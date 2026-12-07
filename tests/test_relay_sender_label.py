"""Messages one session sends another show in the receiving thread, labelled.

Casey (3 Dec 2026): every cross-session message must be visible in Discord and
say who sent it. The receiver's model still gets the full safety wrapper; the
thread shows the sender's name, a link to its thread, and the words.
"""

# ruff: noqa: F811 — fixtures shared from test_thread_relay are named as arguments.
from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import discord
from aiohttp.test_utils import TestClient

from claude_discord.relay import relay_display_text
from tests.test_thread_relay import (  # noqa: F401 — fixtures used by name
    A,
    B,
    _make_cog,
    _make_target_thread,
    api_client,
    bot,
    cog,
    db_path,
    thread,
)


def test_display_names_the_sender_and_links_its_thread() -> None:
    text = relay_display_text(text="I started first", sender_name="eBay bot", from_thread=A)
    assert "eBay bot" in text and f"<#{A}>" in text and text.endswith("I started first")
    assert "NOT from your human" not in text


def test_display_without_a_name_still_says_another_session() -> None:
    text = relay_display_text(text="hi", sender_name=None, from_thread=A)
    assert "another session" in text and f"<#{A}>" in text


async def test_relay_posts_the_sender_label(
    api_client: TestClient, cog: MagicMock, bot: MagicMock, thread: MagicMock
) -> None:
    sender = MagicMock(spec=discord.Thread)
    sender.id = A
    sender.name = "[vega] [plan] eBay *listing* bot"
    bot.get_channel.side_effect = lambda cid: sender if cid == A else thread

    resp = await api_client.post(
        f"/api/threads/{B}/message", json={"text": "I started first", "from_thread": A}
    )
    assert resp.status == 202
    await asyncio.sleep(0)
    args, kwargs = cog.deliver_relayed_message.call_args
    assert "NOT from your human" in args[1], "the model still gets the wrapper"
    shown = kwargs["display_text"]
    assert "eBay \\*listing\\* bot" in shown and f"<#{A}>" in shown
    assert "I started first" in shown and "NOT from your human" not in shown


async def test_delivery_shows_the_label_and_runs_the_wrapper() -> None:
    chat = _make_cog()
    target = _make_target_thread()
    chat._run_claude = AsyncMock()

    await chat.deliver_relayed_message(
        target, "WRAPPED prompt", interrupt=False, display_text="📨 From eBay bot: hi"
    )

    sent = target.send.call_args_list[0]
    assert sent.args[0] == "📨 From eBay bot: hi"
    assert sent.kwargs["allowed_mentions"].everyone is False
    assert chat._run_claude.await_args.args[2] == "WRAPPED prompt"
