"""The "your reply is needed" ping only when the reply actually asks something.

Casey (4 Dec 2026): practice chats that just said "got it" still ended with
"🟡 @Casey The agent has finished — your reply is needed here", which reads as if
he has to answer. A reply that ends with a question still pings.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from claude_discord.cogs.claude_chat import ClaudeChatCog
from claude_discord.discord_ui.thread_dashboard import ThreadState, ThreadStatusDashboard
from tests.test_thread_dashboard import _make_channel, _make_thread

pytestmark = pytest.mark.asyncio


def _cog():
    cog = SimpleNamespace(
        repo=SimpleNamespace(get=AsyncMock(return_value=None)),
        lifecycle=SimpleNamespace(complete_pending_close=AsyncMock()),
        context_nudger=MagicMock(),
    )
    cog._close_requested = lambda thread_id: ClaudeChatCog._close_requested(cog, thread_id)
    cog._complete_pending_close = lambda thread_id: ClaudeChatCog._complete_pending_close(
        cog, thread_id
    )
    return cog


async def _finish(reply: str | None) -> AsyncMock:
    dashboard = AsyncMock()
    await ClaudeChatCog._finish_turn(
        _cog(),
        SimpleNamespace(id=7),
        dashboard=dashboard,
        description="d",
        notify_user_id=42,
        reply=reply,
    )
    return dashboard


async def test_a_reply_without_a_question_still_pings() -> None:
    """Casey (4 Dec): 'Fix that name, then click Continue.' must reach their phone."""
    dashboard = await _finish("Fix that one name, then click Continue.")
    assert dashboard.set_state.await_args.kwargs.get("ping", True) is True


async def test_a_reply_that_asks_still_pings() -> None:
    dashboard = await _finish("Done. Want the fix now, or the test first?")
    assert dashboard.set_state.await_args.kwargs.get("ping", True) is True


async def test_an_unknown_reply_still_pings() -> None:
    dashboard = await _finish(None)
    assert dashboard.set_state.await_args.kwargs.get("ping", True) is True


async def test_dashboard_sends_no_mention_when_told_not_to_ping() -> None:
    dashboard = ThreadStatusDashboard(channel=_make_channel(), owner_id=42)
    thread = _make_thread(10)
    await dashboard.set_state(10, ThreadState.PROCESSING, "work", thread=thread)
    await dashboard.set_state(
        10, ThreadState.WAITING_INPUT, "work", thread=thread, notify_user_id=42, ping=False
    )
    assert dashboard._threads[10].state == ThreadState.WAITING_INPUT
    thread.send.assert_not_called()
