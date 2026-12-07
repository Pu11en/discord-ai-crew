#!/usr/bin/env python3
"""Ultrabuild lessons: add, list, undo and score the builder's own lessons.

Runs with plain python3 (standard library only); see
claude_discord/ultrabuild_lessons.py. Examples:
  python3 scripts/ultrabuild_lessons.py add --build <build id> "Run make verify early."
  python3 scripts/ultrabuild_lessons.py score          # prints one plain line
  python3 scripts/ultrabuild_lessons.py restore <lesson id>
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_MODULE = Path(__file__).resolve().parents[1] / "claude_discord" / "ultrabuild_lessons.py"


def _load():  # noqa: ANN202 - a module object
    # Loaded by file path so the bot package (and discord.py) need not be importable.
    spec = importlib.util.spec_from_file_location("ultrabuild_lessons", _MODULE)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load {_MODULE}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


if __name__ == "__main__":
    sys.exit(_load().main())
