"""A saved build whose ids were stored as text still loads with numeric ids.

Inbox, 4 Dec 2026 (castor part 4): a text planning_thread_id in the stored record
crashed every wake (TypeError in ultrabuild_headless.is_headless_id), so the build fell
back to a plain notice and the planning chat never woke.
"""

from __future__ import annotations

import json

from claude_discord.ultrabuild import Build
from claude_discord.ultrabuild_headless import is_headless_id


def _record(**over: object) -> str:
    part = {"name": "a", "goal": "g", "works_when": ["w"], "thread_id": "110000000000000280"}
    data: dict[str, object] = {
        "id": "b1",
        "title": "t",
        "project_dir": "/tmp/p",
        "planning_thread_id": "110000000000000273",
        "parts": [part],
    }
    data.update(over)
    return json.dumps(data)


def test_text_planning_thread_id_loads_as_int() -> None:
    build = Build.from_json(_record())
    assert build.planning_thread_id == 110000000000000273
    is_headless_id(build.planning_thread_id)  # raised TypeError before the fix


def test_other_text_ids_load_as_int() -> None:
    build = Build.from_json(
        _record(user_id="42", channel_id="43", final_thread_id="44"),
    )
    assert (build.user_id, build.channel_id, build.final_thread_id) == (42, 43, 44)
    assert build.parts[0].thread_id == 110000000000000280


def test_numeric_and_missing_ids_unchanged() -> None:
    build = Build.from_json(_record(planning_thread_id=7, user_id=None))
    assert build.planning_thread_id == 7
    assert build.user_id is None
    assert build.parts[0].check_thread_id is None
