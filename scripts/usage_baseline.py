"""Measure how Discord-run Claude sessions use tokens and how often the person nudges.

Reads Claude Code's saved session logs (``~/.claude/projects/*/*.jsonl``) and keeps
only sessions run by the Discord bot: ``claude -p`` sessions (``entrypoint ==
"sdk-cli"``) whose log carries the bot's per-turn briefing. Other ``claude -p``
automation (cron jobs, research runs) has no briefing and is skipped.
Run it before and after a harness change and compare the JSON it writes.

    python3 -I scripts/usage_baseline.py --days 14 --out baseline.json

Read-only. Prints no message text, only counts.
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import os
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

#: Openings of prompts the bot writes itself; these are not the person talking.
BOT_PROMPT_PREFIXES = (
    "[gowork",
    "Nightly allwork",
    "Pick the AI",
    "The bot restarted",
    "Continue your autonomous /loop",
    "[MESSAGE FROM ANOTHER CLAUDE SESSION",
    "These are the steps still to do",
    "Is this step of a software build",
    "You are checking finished work",
    "A software build just finished",
    "You are the worker in a sequential task loop",
    "You read part of a voice transcript",
    "You grade one chatbot answer",
    "This session is getting long",
    "Continuing from ",
    "<command-",
    "<local-command",
    "<task-notification",
    "Caveat:",
)

NUDGE = re.compile(
    r"^\s*(continue|keep going|go on|go|carry on|proceed|next|ok go|keep working|resume)\W*$",
    re.I,
)
STATUS = re.compile(
    r"\b(is it done|are you done|what happened|status\??$|any update|still working|"
    r"did it work|where are we|how'?s it going)\b",
    re.I,
)
CONFUSED = re.compile(
    r"\b(confused|i don'?t understand|what does that mean|explain (it )?simpler|huh\??$)\b", re.I
)
CORRECTION = re.compile(r"^\s*(no\b|wait\b|stop\b|not that|wrong\b)", re.I)

#: Text only the bot's per-turn briefing contains (full and slim forms).
BOT_BRIEFING_MARKERS = (
    "[CONCURRENCY NOTICE",
    "[AI LOUNGE",
    "the bot attaches it when you finish",
)

COLD_MIN_TOKENS = 30_000
DUMB_ZONE_TOKENS = 150_000


def _text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"
        )
    return ""


def _is_tool_result(content: object) -> bool:
    return isinstance(content, list) and any(
        isinstance(b, dict) and b.get("type") == "tool_result" for b in content
    )


def _ts(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return dt.datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def measure(root: Path, days: int) -> dict[str, object]:
    cutoff = time.time() - days * 86400
    counts: Counter[str] = Counter()
    turn_context: list[int] = []
    cold_tokens = 0
    for path in glob.glob(str(root / "*" / "*.jsonl")):
        if os.path.getmtime(path) < cutoff:
            continue
        lines = []
        cli_session = briefed = False
        with open(path, errors="ignore") as fh:
            for raw in fh:
                try:
                    entry = json.loads(raw)
                except ValueError:
                    continue
                cli_session = cli_session or entry.get("entrypoint") == "sdk-cli"
                briefed = briefed or any(m in raw for m in BOT_BRIEFING_MARKERS)
                lines.append(entry)
        if not (cli_session and briefed):
            continue
        counts["sessions"] += 1
        awaiting_first_request = False
        first_turn = True  # a brand-new session must write its cache once
        seen: set[str] = set()
        for entry in lines:
            if entry.get("isSidechain"):
                continue
            when = _ts(entry.get("timestamp"))
            if when is not None and when < cutoff:
                continue
            message = entry.get("message") or {}
            kind = entry.get("type")
            if kind == "user" and not entry.get("isMeta"):
                content = message.get("content")
                if _is_tool_result(content):
                    continue
                text = _text(content).strip()
                if "[Request interrupted" in text:
                    counts["interruptions"] += 1
                    continue
                awaiting_first_request = True
                counts["turns"] += 1
                if text.startswith("The bot restarted"):
                    counts["restart_resumes"] += 1
                if text.startswith(BOT_PROMPT_PREFIXES):
                    counts["bot_written_turns"] += 1
                    continue
                counts["person_messages"] += 1
                if NUDGE.match(text):
                    counts["nudge_continue"] += 1
                elif STATUS.search(text):
                    counts["status_check"] += 1
                elif CONFUSED.search(text):
                    counts["confused"] += 1
                elif CORRECTION.match(text):
                    counts["correction"] += 1
                if len(text) <= 2:
                    counts["one_or_two_chars"] += 1
            elif kind == "assistant" and awaiting_first_request:
                mid = message.get("id")
                if not mid or mid in seen:
                    continue
                seen.add(mid)
                awaiting_first_request = False
                usage = message.get("usage") or {}
                read = int(usage.get("cache_read_input_tokens") or 0)
                written = int(usage.get("cache_creation_input_tokens") or 0)
                fresh = int(usage.get("input_tokens") or 0)
                total = read + written + fresh
                if total <= 0:
                    continue
                turn_context.append(total)
                if total >= DUMB_ZONE_TOKENS:
                    counts["turns_over_150k"] += 1
                if not first_turn and written >= COLD_MIN_TOKENS and written > read:
                    counts["cold_rereads"] += 1
                    cold_tokens += written
                first_turn = False
    measured = len(turn_context)
    return {
        "measured_at": dt.datetime.now().isoformat(timespec="seconds"),
        "days": days,
        "counts": dict(sorted(counts.items())),
        "turns_with_usage": measured,
        "context_tokens_per_turn": {
            "median": int(statistics.median(turn_context)) if turn_context else 0,
            "mean": int(statistics.fmean(turn_context)) if turn_context else 0,
            "max": max(turn_context, default=0),
        },
        "share_turns_over_150k": round(counts["turns_over_150k"] / measured, 3) if measured else 0,
        "cold_reread_tokens_total": cold_tokens,
        "nudges_per_100_person_messages": round(
            100
            * (counts["nudge_continue"] + counts["status_check"])
            / max(counts["person_messages"], 1),
            1,
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--days", type=int, default=14)
    parser.add_argument("--root", type=Path, default=Path.home() / ".claude" / "projects")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    result = measure(args.root, args.days)
    text = json.dumps(result, indent=2)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
