"""A private place for passwords and keys the person hands to a session.

Pasting a password into Discord leaves it in the channel, the bot's database and
every transcript. The secret box takes it through a Discord pop-up instead and
writes it to one file per name (folder 0700, file 0600) outside any project.
Sessions use it inside a command, e.g. ``"$(cat <path>)"``, and never print it.
Nothing here logs or returns a value.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

#: Upper-case names like ``WP_ADMIN_PASSWORD``: safe as file names and in a custom_id.
NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]{1,63}$")
_SEPARATORS_RE = re.compile(r"[\s\-.]+")
MAX_VALUE_CHARS = 4000


def normalize_name(raw: str | None) -> str | None:
    """``"wp admin-password"`` → ``"WP_ADMIN_PASSWORD"``; None when it can't be a name."""
    if not raw:
        return None
    name = _SEPARATORS_RE.sub("_", raw.strip()).upper()
    return name if NAME_RE.fullmatch(name) else None


def secrets_dir() -> Path:
    """``CCDB_SECRETS_DIR``, else ``~/.local/state/ccdb/secrets``."""
    configured = os.environ.get("CCDB_SECRETS_DIR", "").strip()
    return (
        Path(configured).expanduser()
        if configured
        else (Path.home() / ".local" / "state" / "ccdb" / "secrets")
    )


def secret_path(name: str, directory: Path | None = None) -> Path:
    """Where *name* is kept. Raises ValueError for a name that isn't valid."""
    if not NAME_RE.fullmatch(name):
        raise ValueError("secret names are upper-case letters, digits and _")
    return (directory or secrets_dir()) / name


def save_secret(name: str, value: str, directory: Path | None = None) -> Path:
    """Write *value* atomically with owner-only permissions; returns the path."""
    path = secret_path(name, directory)
    value = value.strip()
    if not value:
        raise ValueError("the secret is empty")
    if len(value) > MAX_VALUE_CHARS:
        raise ValueError("the secret is too long")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.parent.chmod(0o700)
    tmp = path.with_name(f".{name}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(value)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    os.replace(tmp, path)
    return path
