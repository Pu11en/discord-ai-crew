#!/usr/bin/env python3
"""One short weekly time-saved score, read-only; see claude_discord/time_saved.py.

Runs with plain python3 (standard library only) and writes nothing:
  python3 scripts/time_saved.py                    # the 7 days before today
  python3 scripts/time_saved.py --week 2026-12-02  # the week starting 2 Dec
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

sys.dont_write_bytecode = True  # writes nothing, not even __pycache__

_PACKAGE = Path(__file__).resolve().parents[1] / "claude_discord"

if "claude_discord" not in sys.modules:
    # The package's __init__ loads discord.py and the whole bot; the score needs only
    # a few standard-library modules, so they load from the folder without it.
    _stub = types.ModuleType("claude_discord")
    _stub.__path__ = [str(_PACKAGE)]
    sys.modules["claude_discord"] = _stub

from claude_discord import time_saved  # noqa: E402

if __name__ == "__main__":
    sys.exit(time_saved.main())
