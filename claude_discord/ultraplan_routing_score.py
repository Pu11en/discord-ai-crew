"""How well the Ultraplan sorter routes the owner's words, scored against their labelled history.

Used by ``scripts/ultraplan_routing_eval.py``. A message's destinations are tokens:
``here`` (bot talk), a project folder's name, ``card:<project>`` (asked on the Deck),
``undo:<folder name>`` (a correction pulled an earlier piece back) and ``repeat`` (a
"said again" card, which is never counted against the sorter).
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from .ultraplan_sorters import CARD, HERE, REPEAT, SEND, Piece

NEUTRAL = frozenset({"repeat"})


def _name(folder: str) -> str:
    return os.path.basename(os.path.normpath(folder))


def tokens_for(planned: Iterable[Piece], pull_back: Iterable[dict[str, Any]] = ()) -> set[str]:
    """Where a planned message went, as score tokens."""
    out: set[str] = set()
    for p in planned:
        if p.kind == HERE:
            out.add("here")
        elif p.kind == SEND:
            out.add(_name(p.folder))
        elif p.kind == CARD:
            out.add(f"card:{p.project}")
        elif p.kind == REPEAT:
            out.add("repeat")
    # freeze() pulls back only pieces that were sent; a Deck card ("deck") moves no words.
    out.update(
        f"undo:{_name(str(item['folder']))}" for item in pull_back if item["folder"] != "deck"
    )
    return out


@dataclass(frozen=True)
class Outcome:
    id: int
    gold: set[str]
    got: set[str]
    failed: bool = False

    @property
    def exact(self) -> bool:
        return self.got - NEUTRAL == self.gold

    @property
    def whole(self) -> bool:
        """Every right destination got their words or was at least asked about."""
        return all(g in self.got or f"card:{g}" in self.got for g in self.gold)


@dataclass
class Score:
    total: int = 0
    exact: int = 0
    piece_hits: int = 0
    piece_total: int = 0
    bot_only: int = 0
    kept: int = 0
    whole: int = 0
    failed: int = 0
    misses: list[Outcome] = field(default_factory=list)

    @staticmethod
    def _pct(a: int, b: int) -> float:
        return 100.0 * a / b if b else 100.0

    @property
    def exact_pct(self) -> float:
        return self._pct(self.exact, self.total)

    @property
    def piece_pct(self) -> float:
        return self._pct(self.piece_hits, self.piece_total)

    @property
    def kept_pct(self) -> float:
        return self._pct(self.kept, self.bot_only)

    @property
    def whole_pct(self) -> float:
        return self._pct(self.whole, self.total)


def score(outcomes: Iterable[Outcome]) -> Score:
    s = Score()
    for o in outcomes:
        s.total += 1
        s.piece_total += len(o.gold)
        s.piece_hits += len(o.gold & o.got)
        s.failed += o.failed
        s.whole += o.whole
        if o.gold == {"here"}:
            s.bot_only += 1
            s.kept += o.got - NEUTRAL == {"here"}
        if o.exact:
            s.exact += 1
        else:
            s.misses.append(o)
    return s
