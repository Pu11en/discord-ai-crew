"""'turn off recording' flips the Streaming recording switch; 'stop streaming' never
pauses the Streaming chat (sorter fix F, Casey 7 Dec 2026)."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from claude_discord import ultraplan_switches as sw
from claude_discord.ultraplan_rules import FixedRules
from claude_discord.ultraplan_switches import OFF, ON, Switch

STREAMING = "/p/streaming"


def _switch(tmp_path: Path, *, timeout: float = 10.0, code: str = "") -> Switch:
    """A stand-in for tools/recording.py: prints what the real one prints."""
    script = tmp_path / "recording.py"
    script.write_text(
        code
        or (
            "import os, sys\n"
            "print('recording:', sys.argv[1] == 'on', '| length: 00:00:00 | camera in it: True')\n"
            "print('env:', ','.join(sorted(os.environ)))\n"
        )
    )
    return Switch(
        name="Recording",
        words=("recording", "the recording", "streaming", "the stream"),
        on=(sys.executable, str(script), "on"),
        off=(sys.executable, str(script), "off"),
        cwd=str(tmp_path),
        timeout=timeout,
    )


@pytest.mark.parametrize(
    ("text", "state"),
    [
        ("Turn off recording.", OFF),
        ("turn off the recording", OFF),
        ("Stop streaming.", OFF),  # must not pause the Streaming chat
        ("Okay, stop recording, please.", OFF),
        ("recording off", OFF),
        ("turn the recording off", OFF),
        ("Turn on recording.", ON),
        ("turn the recording back on", ON),
        ("start recording again", ON),
        ("Atlas, start streaming now.", ON),
    ],
)
def test_his_switch_words(tmp_path: Path, text: str, state: str) -> None:
    found = sw.parse(text, [_switch(tmp_path)])
    assert found is not None and found[1] == state


@pytest.mark.parametrize(
    "text",
    [
        "stop the email one",
        "I want to start recording a video for Dana tomorrow, with the camera",
        "Why did the recording stop? It said it was on.",
        "stop",
    ],
)
def test_talk_is_not_a_switch(tmp_path: Path, text: str) -> None:
    assert sw.parse(text, [_switch(tmp_path)]) is None


def test_no_switches_by_default() -> None:
    assert sw.from_env({}) == []
    assert sw.parse("turn off recording", []) is None


def test_the_instance_file(tmp_path: Path) -> None:
    good = tmp_path / "switches.json"
    good.write_text(
        json.dumps(
            {
                "switches": [
                    {
                        "name": "Recording",
                        "words": ["Recording", "streaming"],
                        "on": ["python3", "tools/recording.py", "on"],
                        "off": ["python3", "tools/recording.py", "off"],
                        "cwd": "/home/x/streaming",
                    }
                ]
            }
        )
    )
    (switch,) = sw.from_env({sw.ENV: str(good)})
    assert switch.words == ("recording", "streaming") and switch.off[-1] == "off"
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"switches": [{"words": ["x"], "on": "rm -rf /"}]}))
    assert sw.load(bad) == [], "a command must be an argv list"


class Work:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []

    def projects(self) -> list[str]:
        return [STREAMING, "/p/acme-email-system"]

    async def stop(self, folder: str | None) -> list[str]:
        self.calls.append(("stop", folder))
        return ["streaming"]

    async def go_on(self, folder: str | None) -> list[str]:
        self.calls.append(("go_on", folder))
        return []

    async def deliver(self, folder: str, words: str, *, key: str) -> bool:
        return True


def test_stop_streaming_flips_the_switch_not_the_chat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CCDB_API_SECRET", "relay-secret")
    work = Work()
    rules = FixedRules(None, work)
    rules.switches = [_switch(tmp_path)]
    done = asyncio.run(rules.handle("Stop streaming.", key="110000000000000245"))
    assert done is not None
    (line,) = done.lines
    assert line.startswith("⏹️ Recording off.")
    assert work.calls == [], "the Streaming chat was not paused"
    assert "CCDB_API_SECRET" not in line, "no relay credential reaches the command"
    again = asyncio.run(rules.handle("Stop streaming.", key="110000000000000245"))
    assert again is not None and again.repeat, "a catch-up never flips it twice"


def test_without_a_switch_stop_streaming_still_stops_the_project() -> None:
    work = Work()
    done = asyncio.run(FixedRules(None, work).handle("stop streaming", key="1"))
    assert done is not None and work.calls == [("stop", STREAMING)]


def test_what_the_switch_prints_is_said(tmp_path: Path) -> None:
    line = asyncio.run(sw.flip(_switch(tmp_path), ON))
    assert line.startswith("⏺️ Recording on.")
    env_line = asyncio.run(sw.flip(_switch(tmp_path), OFF))
    assert "env: HOME,PATH" in env_line or env_line.endswith("PATH")


def test_a_failing_or_stuck_switch_says_so(tmp_path: Path) -> None:
    broken = _switch(tmp_path, code="import sys\nprint('OBS is not running')\nsys.exit(1)\n")
    assert asyncio.run(sw.flip(broken, OFF)) == "⚠️ Recording off failed: OBS is not running"
    stuck = _switch(tmp_path, timeout=1.0, code="import time\ntime.sleep(10)\n")
    assert "took over 1 s" in asyncio.run(sw.flip(stuck, OFF))
