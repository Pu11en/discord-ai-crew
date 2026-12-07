"""The owner's Ultraplan history: every message he sends, what the sorter decided, and corrections.

The owner (6 Dec 2026): "you should be saving my history ... use it as examples for testing."
One append-only JSONL file next to the sorters' database (``history.jsonl``). Each line
is one event, their words unchanged; nothing is ever rewritten, so a later decision or
correction is a new line and :func:`latest` folds them into one view per message.

Events:

- ``sorted``: ``id`` (the Discord message id), ``said_at``, ``text``, ``pieces``
  (``kind``, ``project``, ``folder``, ``text``, ``extra``), ``line`` (what he saw under
  their message) and ``failed`` (the sorter gave up; the whole message went here).
- ``correction``: ``id`` (the earlier message), ``from`` (the wrong folder), ``to``
  (where it belonged, when known), ``by`` (the message that said so) and ``how``
  (``sorter`` for a "no wait, that was for ..." the sorter caught, or ``by hand``).

The routing eval (``scripts/ultraplan_routing_eval.py``) labels from this file. Writing
never breaks sorting: a failed append is logged and skipped.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

FILE_NAME = "history.jsonl"


class RoutingHistory:
    """Append-only JSONL of what happened to each of their Ultraplan messages."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def append(self, event: dict[str, Any]) -> None:
        line = json.dumps({**event, "at": round(time.time(), 3)}, ensure_ascii=False)
        try:
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(line + "\n")
        except OSError:
            logger.warning("Ultraplan history: could not save to %s", self.path, exc_info=True)

    def note_sorted(
        self,
        *,
        intake_id: int,
        said_at: float,
        text: str,
        pieces: list[Any],
        line: str | None,
        failed: bool,
    ) -> None:
        self.append(
            {
                "event": "sorted",
                "id": int(intake_id),
                "said_at": float(said_at),
                "text": text,
                "pieces": [
                    {
                        "kind": p.kind,
                        "project": p.project,
                        "folder": p.folder,
                        "text": p.text,
                        "extra": p.extra,
                    }
                    for p in pieces
                ],
                "line": line,
                "failed": bool(failed),
            }
        )

    def note_correction(
        self,
        intake_id: int,
        *,
        from_folder: str,
        to: list[str],
        by: int | None,
        how: str,
    ) -> None:
        self.append(
            {
                "event": "correction",
                "id": int(intake_id),
                "by": by,
                "from": from_folder,
                "to": list(to),
                "how": how,
            }
        )


def latest(path: str | Path) -> dict[int, dict[str, Any]]:
    """One view per message: its last ``sorted`` event plus every correction of it."""
    out: dict[int, dict[str, Any]] = {}
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return out
    for raw in lines:
        try:
            event = json.loads(raw)
        except ValueError:
            continue
        if not isinstance(event, dict) or "id" not in event:
            continue
        try:
            key = int(event["id"])
        except (TypeError, ValueError):
            continue
        entry = out.setdefault(key, {"corrections": []})
        if event.get("event") == "sorted":
            entry.update({k: v for k, v in event.items() if k != "event"})
        elif event.get("event") == "correction":
            entry["corrections"].append(event)
    return out
