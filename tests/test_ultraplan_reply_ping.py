"""Every Ultraplan reply to Casey's message pings them (5 Dec 2026).

Since the one-chat go-live their message goes through the intake door and the sorters,
and the Ultraplan turn is started by a message the BOT posted (a door message or the
sorters' "Bot talk from your message" line). The end-of-turn ping went to that
message's author: the bot itself, so Casey's phone never buzzed.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import discord
import pytest

from claude_discord import ultraplan_sorters as us
from tests.test_claude_chat import _make_cog, _StubStatus

pytestmark = pytest.mark.asyncio

ULTRAPLAN = 110000000000000217
CASEY = 777
BOT = 1


async def _finish_ping(
    monkeypatch: pytest.MonkeyPatch, *, thread_id: int, author: Any
) -> MagicMock:
    import claude_discord.cogs.claude_chat as chat_mod
    from claude_discord.discord_ui.thread_dashboard import ThreadStatusDashboard

    monkeypatch.setenv("CCDB_ULTRAPLAN_THREAD_ID", str(ULTRAPLAN))
    monkeypatch.setenv("DISCORD_OWNER_ID", str(CASEY))
    cog = _make_cog()
    dashboard = ThreadStatusDashboard(MagicMock(spec=discord.TextChannel), owner_id=CASEY)
    cog._get_dashboard = lambda: dashboard
    cog._prepare_cross_backend_handoff = AsyncMock(return_value=(None, "work"))
    cog._get_current_model = AsyncMock(return_value=None)
    cog._get_allowed_tools = AsyncMock(return_value=None)
    cog._get_current_effort = AsyncMock(return_value=None)
    runner = MagicMock()
    runner.command = "claude"
    cog._build_runner_for_thread = AsyncMock(return_value=runner)
    monkeypatch.setattr(chat_mod, "run_claude_with_config", AsyncMock())
    monkeypatch.setattr(chat_mod, "StatusManager", lambda *a, **k: _StubStatus())
    thread = MagicMock(spec=discord.Thread)
    thread.id = thread_id
    thread.send = AsyncMock()
    message = MagicMock(spec=discord.Message)
    message.author = author
    await cog._run_claude(message, thread, "Bot talk from Casey's latest message", None)
    return thread.send


async def test_reply_to_a_door_handed_message_mentions_casey(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The turn the sorters start (seed posted by the bot) ends with Casey's ping."""
    send = await _finish_ping(
        monkeypatch, thread_id=ULTRAPLAN, author=SimpleNamespace(id=BOT, bot=True)
    )
    pings = [c for c in send.call_args_list if "your reply is needed" in str(c.args[0])]
    assert len(pings) == 1
    assert f"<@{CASEY}>" in pings[0].args[0]
    assert f"<@{BOT}>" not in pings[0].args[0]
    assert pings[0].kwargs["allowed_mentions"].to_dict()["users"] == [CASEY]


async def test_his_typed_ultraplan_message_still_pings_him_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    send = await _finish_ping(
        monkeypatch, thread_id=ULTRAPLAN, author=SimpleNamespace(id=CASEY, bot=False)
    )
    pings = [c for c in send.call_args_list if "your reply is needed" in str(c.args[0])]
    assert len(pings) == 1 and f"<@{CASEY}>" in pings[0].args[0]


async def test_project_chat_turn_from_a_relay_pings_casey_not_the_bot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """blue-harbor chat, 5 Dec: a turn started by '📨 From Ultraplan' (posted by the bot)
    ended with '🟡 <@bot> The agent has finished'. Any bot-posted trigger pings Casey."""
    send = await _finish_ping(monkeypatch, thread_id=5, author=SimpleNamespace(id=BOT, bot=True))
    pings = [c for c in send.call_args_list if "your reply is needed" in str(c.args[0])]
    assert len(pings) == 1
    assert f"<@{CASEY}>" in pings[0].args[0]
    assert f"<@{BOT}>" not in pings[0].args[0]
    assert pings[0].kwargs["allowed_mentions"].to_dict()["users"] == [CASEY]


async def test_project_chat_typed_message_pings_its_author(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    person = 4242
    send = await _finish_ping(
        monkeypatch, thread_id=5, author=SimpleNamespace(id=person, bot=False)
    )
    pings = [c for c in send.call_args_list if "your reply is needed" in str(c.args[0])]
    assert len(pings) == 1 and f"<@{person}>" in pings[0].args[0]


# -- the sorters' routing line ----------------------------------------------------


def _sorters(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, MagicMock]:
    from claude_discord.ext.ultraplan_sorters_api import UltraplanSorters

    monkeypatch.setenv(us.ENV, "on")
    monkeypatch.setenv("CCDB_ULTRAPLAN_THREAD_ID", str(ULTRAPLAN))
    monkeypatch.setenv("CCDB_ULTRAPLAN_WORKERS_DIR", str(tmp_path))
    monkeypatch.setenv("DISCORD_OWNER_ID", str(CASEY))
    chat = MagicMock()
    chat.id = ULTRAPLAN
    chat.send = AsyncMock()
    server = MagicMock()
    server.ultraplan_workers.enabled.return_value = False
    server._ultraplan_opened = {}
    server.bot.get_channel.return_value = chat
    return UltraplanSorters(server), chat


def _freeze(sorters: Any, intake_id: int, kinds: list[str]) -> None:
    store = sorters.lane().store
    store.add(us.Intake(intake_id, "words", 0.0))
    pieces = [
        us.Piece(intake_id, n, kind, "Acme", "/p/acme", "words") for n, kind in enumerate(kinds)
    ]
    store.freeze(intake_id, pieces, [])


async def test_routing_line_pings_him_when_nothing_answers_here(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All of it went to other projects: the line is the only reply he gets."""
    sorters, chat = _sorters(tmp_path, monkeypatch)
    _freeze(sorters, 11, [us.SEND])
    await sorters._say("→ Acme", 11)
    text = chat.send.await_args.args[0]
    assert f"<@{CASEY}>" in text
    assert chat.send.await_args.kwargs["allowed_mentions"].to_dict()["users"] == [CASEY]


async def test_routing_line_stays_quiet_when_ultraplan_answers_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bot talk goes to the Ultraplan turn, whose reply pings: one ping, not two."""
    sorters, chat = _sorters(tmp_path, monkeypatch)
    _freeze(sorters, 12, [us.SEND, us.HERE])
    await sorters._say("→ Acme, the bot (here)", 12)
    assert f"<@{CASEY}>" not in chat.send.await_args.args[0]
