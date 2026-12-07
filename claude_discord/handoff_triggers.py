"""Natural-language triggers for cross-agent handoff requests."""

from __future__ import annotations

import re
from dataclasses import dataclass

MAX_LOOKUP_QUERY_CHARS = 500

_HOMEPC_NAME_RE = r"home\s*pc"
_SPACE_RE = re.compile(r"\s+")
_TRAILING_PUNCTUATION_RE = re.compile(r"[\s.?!,;:]+$")
_LOOKUP_PATTERNS = [
    re.compile(
        rf"\buse\s+{_HOMEPC_NAME_RE}\s+to\s+find(?:\s+info\s+(?:on|about))?\s+(?P<query>.+)",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        rf"\bask\s+{_HOMEPC_NAME_RE}\s+to\s+search\s+(?:the\s+)?\w+['’]?s\s+projects\s+for\s+"
        r"(?P<query>.+)",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        rf"\bask\s+{_HOMEPC_NAME_RE}\s+to\s+look\s+in\s+(?:the\s+)?\w+['’]?s\s+projects\s+for\s+"
        r"(?P<query>.+)",
        re.IGNORECASE | re.DOTALL,
    ),
]


@dataclass(frozen=True)
class HomePCLookupTrigger:
    """A parsed request for HomePC to search the owner's main project folders."""

    query: str
    agent_id: str = "homepc"
    intent: str = "project_lookup"


def parse_homepc_lookup_trigger(text: str) -> HomePCLookupTrigger | None:
    """Return a HomePC project lookup request parsed from ordinary Discord text."""
    normalized = _SPACE_RE.sub(" ", text.strip())
    if not normalized:
        return None

    for pattern in _LOOKUP_PATTERNS:
        match = pattern.search(normalized)
        if match is None:
            continue

        query = _clean_query(match.group("query"))
        if not query:
            return None
        return HomePCLookupTrigger(query=query[:MAX_LOOKUP_QUERY_CHARS])

    return None


def _clean_query(query: str) -> str:
    return _TRAILING_PUNCTUATION_RE.sub("", _SPACE_RE.sub(" ", query.strip()))


__all__ = [
    "HomePCLookupTrigger",
    "MAX_LOOKUP_QUERY_CHARS",
    "parse_homepc_lookup_trigger",
]
