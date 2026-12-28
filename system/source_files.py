"""Common source-file policy for Aiko's live reader and local code index."""
from __future__ import annotations

import os
import re
import stat
from contextlib import contextmanager
from pathlib import Path

_IGNORE = frozenset({
    "venv", "__pycache__", "node_modules", "build", "dist", "archive", "logs",
    "data", "datasets", "runs", "gtp_logs", "models", "checkpoints", "backups",
    "outputs", "workspace", "user_space", "userspace", "credentials", "secrets",
})
_PRIVATE = re.compile(
    r"(?:^|[._-])(?:credentials?|secrets?|passwords?|passwd|tokens?|private[-_]?key|"
    r"api[-_]?keys?|id_rsa|id_ed25519|cookies?|auth|oauth|keystore|\.env)(?:[._-]|$)", re.I,
)


def source_name(name: str) -> bool:
    """Apply to each path component, including an explicit search prefix."""
    return bool(name and (not name.startswith(".") or name == ".github")
                and name.casefold() not in _IGNORE and not _PRIVATE.search(name)
                and not any(ord(c) < 32 for c in name))


def source_path(relative: Path) -> bool:
    return not relative.is_absolute() and all(source_name(part) for part in relative.parts)


def open_source(root: Path, path: Path):
    if not source_path(path.relative_to(root)):
        raise ValueError("restricted source path")
    return open_regular(root, path)


@contextmanager
def open_regular(root: Path, path: Path):
    """Open one regular file without following links or blocking on FIFOs."""
    relative = path.relative_to(root)
    if not relative.parts or ".." in relative.parts:
        raise ValueError("invalid file path")
    flags = os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW
    parent = os.open(root, flags)
    try:
        for part in relative.parts[:-1]:
            child = os.open(part, flags, dir_fd=parent)
            os.close(parent)
            parent = child
        fd = os.open(relative.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
    finally:
        os.close(parent)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("source must be a regular file without links")
        yield stream, info.st_size
