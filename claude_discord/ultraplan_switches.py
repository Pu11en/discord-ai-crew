"""On/off switches said in Ultraplan ("turn off recording", "stop streaming"), no AI.

The owner, 7 Dec 2026: the Streaming project records always, "unless I say turn off". A
plain "stop streaming" hit the fixed stop rule and would have paused the Streaming
chat; "stop recording" fell through to a sorter. A switch is a fixed rule that runs
one command the instance names (for them: the Streaming project's ``tools/recording.py
on|off``) and says what it printed, in one line.

The instance lists its switches in a JSON file named by ``CCDB_ULTRAPLAN_SWITCHES``
(off when unset, so the library runs nothing by default)::

    {"switches": [{
        "name": "Recording",
        "words": ["recording", "the recording", "streaming", "the stream"],
        "on": ["/usr/bin/python3", "/path/tools/recording.py", "on"],
        "off": ["/usr/bin/python3", "/path/tools/recording.py", "off"],
        "cwd": "/path", "timeout": 30}]}

The words must be the whole message ("Turn off recording.", "stop streaming",
"turn the recording back on", "recording off"); a switch word wins over a project
of the same name for stop / go on. Commands are argv lists from the instance's own
file (never their words), run without a shell, with only HOME and PATH in their
environment and a time limit.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

ENV = "CCDB_ULTRAPLAN_SWITCHES"
DEFAULT_TIMEOUT = 30.0
MAX_TIMEOUT = 120.0
#: Longest message read as a switch.
MAX_CHARS = 120

ON, OFF = "on", "off"
_POLITE = r"(?:(?:ok(?:ay)?|hey|yo|please|atlas|ultraplan|so|and)\s+)*"
_TAIL = r"(?:\s+(?:please|now|for now|for me|right now|again))*"
_ON_VERBS = r"(?:turn on|switch on|start|resume|begin|start up)"
_OFF_VERBS = r"(?:turn off|switch off|stop|end|pause|kill|cut)"


@dataclass(frozen=True)
class Switch:
    name: str
    words: tuple[str, ...]
    on: tuple[str, ...]
    off: tuple[str, ...]
    cwd: str | None = None
    timeout: float = DEFAULT_TIMEOUT


def _argv(raw: object) -> tuple[str, ...]:
    if not isinstance(raw, list) or not raw or not all(isinstance(a, str) and a for a in raw):
        raise ValueError("a switch command must be a non-empty list of strings")
    return tuple(raw)


def load(path: str | os.PathLike[str]) -> list[Switch]:
    """The switches in an instance's file; a bad file is logged and gives none."""
    try:
        data = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
        out = []
        for item in data.get("switches") or []:
            words = tuple(
                " ".join(str(w).lower().split()) for w in item.get("words") or [] if str(w).strip()
            )
            if not words:
                raise ValueError("a switch needs words")
            timeout = float(item.get("timeout") or DEFAULT_TIMEOUT)
            out.append(
                Switch(
                    name=str(item.get("name") or words[0]).strip(),
                    words=words,
                    on=_argv(item.get("on")),
                    off=_argv(item.get("off")),
                    cwd=str(item["cwd"]) if item.get("cwd") else None,
                    timeout=min(max(timeout, 1.0), MAX_TIMEOUT),
                )
            )
        return out
    except (OSError, ValueError, TypeError, AttributeError, KeyError):
        logger.warning("Ultraplan switches: %s unreadable; none are on", path, exc_info=True)
        return []


def from_env(env: Mapping[str, str] | None = None) -> list[Switch]:
    raw = (env if env is not None else os.environ).get(ENV, "").strip()
    return load(raw) if raw else []


def parse(text: str, switches: Sequence[Switch]) -> tuple[Switch, str] | None:
    """(switch, "on"/"off") when the whole message flips one; else ``None``."""
    if not switches or len(text) > MAX_CHARS:
        return None
    words = " ".join(re.sub(r"[,.!?;:…]+", " ", text.lower().replace("’", "'")).split())
    for switch in switches:
        name = "(?:" + "|".join(re.escape(w) for w in sorted(switch.words, key=len)[::-1]) + ")"
        forms = [
            (ON, rf"^{_POLITE}{_ON_VERBS}\s+(?:the\s+)?{name}(?:\s+back)?(?:\s+on)?{_TAIL}$"),
            (OFF, rf"^{_POLITE}{_OFF_VERBS}\s+(?:the\s+)?{name}{_TAIL}$"),
            (ON, rf"^{_POLITE}(?:turn|switch|put)\s+(?:the\s+)?{name}\s+(?:back\s+)?on{_TAIL}$"),
            (OFF, rf"^{_POLITE}(?:turn|switch|put)\s+(?:the\s+)?{name}\s+off{_TAIL}$"),
            (ON, rf"^{_POLITE}{name}\s+(?:back\s+)?on{_TAIL}$"),
            (OFF, rf"^{_POLITE}{name}\s+off{_TAIL}$"),
        ]
        for state, pattern in forms:
            if re.match(pattern, words):
                return switch, state
    return None


def _env() -> dict[str, str]:
    """Only HOME and PATH: no relay or provider credentials reach the command."""
    return {"HOME": os.environ.get("HOME", ""), "PATH": os.environ.get("PATH", "/usr/bin:/bin")}


async def flip(switch: Switch, state: str) -> str:
    """Run the switch's command; the one line to say."""
    argv = switch.on if state == ON else switch.off
    icon = "⏺️" if state == ON else "⏹️"
    try:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            cwd=switch.cwd,
            env=_env(),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
    except OSError as exc:
        logger.warning("Ultraplan switch %s could not start", switch.name, exc_info=True)
        return f"⚠️ {switch.name} {state}: couldn't run its switch ({exc.strerror or exc})."
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), switch.timeout)
    except TimeoutError:
        proc.kill()
        await proc.wait()
        return f"⚠️ {switch.name} {state}: its switch took over {switch.timeout:.0f} s; stopped it."
    said = [line.strip() for line in out.decode(errors="replace").splitlines() if line.strip()]
    last = said[-1][:200] if said else ""
    if proc.returncode != 0:
        return f"⚠️ {switch.name} {state} failed: {last or f'exit {proc.returncode}'}"
    return f"{icon} {switch.name} {state}." + (f" {last}" if last else "")
