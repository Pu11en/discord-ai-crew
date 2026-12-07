"""Casey's Ultraplan history: every message, what the sorter decided, and corrections.

Append-only JSONL, their words unchanged, so the routing eval can use their real messages.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from claude_discord.ultraplan_history import RoutingHistory, latest
from claude_discord.ultraplan_sorters import Intake
from tests.test_ultraplan_sorters import FakePoster, Sorter, _folders, _lane, _now


def _lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_append_keeps_earlier_lines_and_words_unchanged(tmp_path: Path) -> None:
    path = tmp_path / "history.jsonl"
    path.write_text('{"event": "old"}\n')
    history = RoutingHistory(path)
    words = "No, that was for Atlas.\nThat wasn't for Vega. ✅ “quotes”"
    history.append({"event": "sorted", "id": 5, "text": words})
    lines = _lines(path)
    assert lines[0] == {"event": "old"}
    assert lines[1]["text"] == words and lines[1]["id"] == 5
    assert isinstance(lines[1]["at"], float)


def test_unwritable_history_never_breaks_sorting(tmp_path: Path) -> None:
    (tmp_path / "dir").mkdir()
    history = RoutingHistory(tmp_path / "dir")  # a folder, not a file: append fails
    history.append({"event": "sorted", "id": 1})  # no exception


async def test_lane_saves_each_message_with_its_pieces_and_line(tmp_path: Path) -> None:
    folders = _folders(tmp_path)
    poster = FakePoster()
    history = RoutingHistory(tmp_path / "history.jsonl")
    lane, said = _lane(tmp_path, Sorter(folders), poster, history=history)
    text = "Fix the email thing today. Then the gaming note."
    lane.take(Intake(11, text, 1000.0))
    await lane.drain()
    [event] = _lines(tmp_path / "history.jsonl")
    assert event["event"] == "sorted"
    assert (event["id"], event["text"], event["said_at"]) == (11, text, 1000.0)
    assert {p["folder"] for p in event["pieces"]} == {folders["email"], folders["gaming"]}
    assert all(p["kind"] == "send" and p["text"] in text for p in event["pieces"])
    assert event["line"] == said[-1][0]
    assert event["failed"] is False


async def test_lane_saves_a_correction_naming_the_earlier_message(tmp_path: Path) -> None:
    folders = _folders(tmp_path)
    sorter = Sorter(folders)
    history = RoutingHistory(tmp_path / "history.jsonl")
    lane, _said = _lane(tmp_path, sorter, FakePoster(), history=history)
    first = "Send the invoice reminder for gaming today."
    lane.take(Intake(1, first, _now()))
    await lane.drain()
    sorter.override[2] = json.dumps(
        {
            "pieces": [{"project": "email", "folder": folders["email"], "text": first}],
            "pull_back": [{"message": 1, "folder": folders["gaming"]}],
        }
    )
    lane.take(Intake(2, "no wait, I meant the email one", _now()))
    await lane.drain()
    events = _lines(tmp_path / "history.jsonl")
    fix = [e for e in events if e["event"] == "correction"]
    assert fix == [
        {
            "event": "correction",
            "at": fix[0]["at"],
            "id": 1,
            "by": 2,
            "from": folders["gaming"],
            "to": [folders["email"]],
            "how": "sorter",
        }
    ]


async def test_lane_saves_a_failed_sort_as_sent_whole_here(tmp_path: Path) -> None:
    folders = _folders(tmp_path)
    sorter = Sorter(folders)
    sorter.override[3] = "not json"
    history = RoutingHistory(tmp_path / "history.jsonl")
    lane, _said = _lane(tmp_path, sorter, FakePoster(), history=history)
    lane.take(Intake(3, "a long rant", _now()))
    await lane.drain()
    [event] = _lines(tmp_path / "history.jsonl")
    assert event["failed"] is True
    assert [p["kind"] for p in event["pieces"]] == ["here"]


def test_note_correction_by_hand_and_latest_view(tmp_path: Path) -> None:
    history = RoutingHistory(tmp_path / "history.jsonl")
    history.append({"event": "sorted", "id": 4, "text": "first", "pieces": []})
    history.append({"event": "sorted", "id": 4, "text": "first", "pieces": [{"kind": "here"}]})
    history.note_correction(4, from_folder="/p/blue-harbor", to=["here"], by=None, how="by hand")
    view = latest(tmp_path / "history.jsonl")
    assert view[4]["pieces"] == [{"kind": "here"}]  # the last decision wins
    assert view[4]["corrections"][0]["from"] == "/p/blue-harbor"
    assert view[4]["corrections"][0]["how"] == "by hand"


def test_live_lane_saves_history_next_to_the_sorters_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from claude_discord.ext.ultraplan_sorters_api import UltraplanSorters
    from tests.test_ultraplan_sorters import _server

    monkeypatch.setenv("CCDB_ULTRAPLAN_WORKERS_DIR", str(tmp_path / "state"))
    lane = UltraplanSorters(_server(tmp_path)).lane()
    assert lane.history is not None
    assert lane.history.path == tmp_path / "state" / "history.jsonl"
