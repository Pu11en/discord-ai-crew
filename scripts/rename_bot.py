#!/usr/bin/env python3
"""Move the bot to its new folder and fix every place that names it.

Runs with plain python3 (standard library only); see
claude_discord/rename_bot.py. Examples:
  python3 scripts/rename_bot.py --dry-run
  python3 scripts/rename_bot.py
  python3 scripts/rename_bot.py --undo <backup folder>
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_MODULE = Path(__file__).resolve().parents[1] / "claude_discord" / "rename_bot.py"


def _load():  # noqa: ANN202 - a module object
    # Loaded by file path so the bot package (and discord.py) need not be importable.
    spec = importlib.util.spec_from_file_location("rename_bot", _MODULE)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load {_MODULE}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


if __name__ == "__main__":
    sys.exit(_load().main())
