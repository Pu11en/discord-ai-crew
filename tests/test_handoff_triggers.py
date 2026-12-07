"""Tests for natural-language HomePC handoff triggers."""

from __future__ import annotations

import pytest

from claude_discord.handoff_triggers import parse_homepc_lookup_trigger


@pytest.mark.parametrize(
    ("text", "query"),
    [
        (
            "use HomePC to find info on the PhotoBoard skill or process",
            "the PhotoBoard skill or process",
        ),
        (
            "Use home pc to find info on the process that lets a session use PhotoBoard "
            "to find images and display them cheap",
            "the process that lets a session use PhotoBoard to find images and display them cheap",
        ),
        (
            "ask HomePC to search Casey's projects for better PhotoBoard keyword rules",
            "better PhotoBoard keyword rules",
        ),
        (
            "can you ask homepc to look in casey's projects for the rentdesk folder",
            "the rentdesk folder",
        ),
        (
            "use HomePC to find the visual picker skill",
            "the visual picker skill",
        ),
    ],
)
def test_parse_homepc_lookup_trigger_accepts_simple_phrases(text: str, query: str) -> None:
    trigger = parse_homepc_lookup_trigger(text)

    assert trigger is not None
    assert trigger.agent_id == "homepc"
    assert trigger.intent == "project_lookup"
    assert trigger.query == query


@pytest.mark.parametrize(
    "text",
    [
        "",
        "HomePC is the main bot",
        "use the PhotoBoard skill here",
        "ask Dana to find info on PhotoBoard",
        "I might ask HomePC later",
        "use HomePC",
    ],
)
def test_parse_homepc_lookup_trigger_ignores_non_requests(text: str) -> None:
    assert parse_homepc_lookup_trigger(text) is None


def test_parse_homepc_lookup_trigger_limits_query_size() -> None:
    text = "use HomePC to find info on " + ("x" * 900)

    trigger = parse_homepc_lookup_trigger(text)

    assert trigger is not None
    assert len(trigger.query) == 500
