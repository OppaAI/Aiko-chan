"""
toolkit/self_improve.py

Read-only repo inspection tools for Aiko architecture work.

This module provides utilities for exploring and analyzing the codebase:

  - repo_file_tree()    — generate a tree view of repository files
  - repo_read_file()    — read file contents with safety checks
  - repo_search_text()  — search for text patterns across repository files

All operations are read-only and respect repository boundaries.
"""

from __future__ import annotations

import os
import stat
from dataclasses import dataclass
from pathlib import Path

from cognition.memory.redaction import redact_text
from system.source_files import open_source, source_name, source_path

from agentic.toolkit.common import json_block
from agentic.registry import TOOLS, tool

REPO_ROOT = Path(__file__).resolve().parents[2]    # repo directory (the first 2 hierachy directories of this file)
MAX_REPO_READ_CHARS = 20_000                       # the characters allowed to be read in the repo
_ALLOWED_TEXT_SUFFIXES = {".py", ".md", ".toml", ".json", ".yaml", ".yml", ".txt", ".sh", ".html", ".css", ".js", ".ts"}   # file suffixes that allowed access
_MAX_SCAN_BYTES = 8 * 1024 * 1024
_MAX_LINE_BYTES = 64 * 1024
_MAX_ENTRIES = 12_000


@dataclass
class _Scan:
    remaining: int = _MAX_SCAN_BYTES
    entries: int = 0
    partial: bool = False


# ── Public API ──────────────────────────────────────────────────────────

@tool(TOOLS["repo_file_tree"])
def repo_file_tree(prefix: str = "", limit: int = 100) -> str:
    """
    List repository text files for architecture/code navigation.

    Walks the repository (or a subdirectory of it) and returns relative
    paths of files whose extension is in ``_ALLOWED_TEXT_SUFFIXES``,
    skipping ``_SKIP_DIRS``. If ``prefix`` is a single file, returns that
    file alone.

    Args:
        prefix: Repo-relative path to scope the listing. Empty = repo root.
            Confined to an admitted checkout by ``_location``.
        limit: Max files returned, clamped to [1, 1000]. Default 100 to
            fit an 8K context budget (~8-10 tokens/path). Ignored for
            single-file prefix.

    Returns:
        JSON block with ``root``, ``prefix``, ``count``, ``files``.
        Returns ``"[repo tree failed: ...]"`` on error.
    """
    try:
        root, base = _location(prefix)
        scan = _Scan()
        files = []
        for path in _files(root, base, scan):
            if len(files) >= max(1, min(limit, 1000)):
                scan.partial = True
                break
            files.append(_display_path(path))
        return json_block("repo file tree", {
            "root": str(root), "prefix": prefix or ".", "count": len(files),
            "files": files, "partial": scan.partial,
        })
    except Exception as e:
        return f"[repo tree failed: {e}]"


@tool(TOOLS["repo_read_file"])
def repo_read_file(relative_path: str, max_chars: int = MAX_REPO_READ_CHARS, offset: int = 0) -> str:
    """
    Read one repository text file without permitting path traversal.

    Args:
        relative_path: Repository-relative path to the file to read.
            Resolved and confined to the repo via ``_location``;
            paths that escape the repository, don't exist, aren't a file,
            or have a disallowed extension are reported as a failure
            rather than raising.
        max_chars: Maximum number of characters to return. Clamped to
            [1, 50_000]; defaults to ``MAX_REPO_READ_CHARS`` (20,000).
            NOTE (2026-10-06): for agent context safety, prefer small pages
            (<= 3000 chars). Use needle_subagent for bulk exploration.
        offset: Character offset to start reading from. Page through large
            files (offset=0, 3000, 6000...) instead of one big read.

    Returns:
        The file's text from ``offset``, truncated to ``max_chars``,
        with a ``[truncated ... use offset=N]`` hint when the file
        continues. On failure, returns ``"[repo read failed: ...]"``.
    """
    try:
        root, path = _location(relative_path)
        if path.suffix.lower() not in _ALLOWED_TEXT_SUFFIXES:
            return f"[repo read failed: unsupported file type: {path.suffix}]"
        offset = max(0, offset)
        end = offset + max(1, min(max_chars, 50_000))
        if offset >= _MAX_SCAN_BYTES:
            return "[repo read failed: offset exceeds the 8 MiB source limit]"
        scan = _Scan()
        pieces = []
        pos = 0
        consumed = 0
        with open_source(root, path) as (stream, size):
            file_size = size
            for _, line, raw_len in _lines(stream, size, scan):
                consumed += raw_len
                line = redact_text(line)
                if pos < end and pos + len(line) > offset:
                    pieces.append(line[max(0, offset - pos):end - pos])
                pos += len(line)
                # Keep an exact total on short source files. Large files
                # stop as soon as the requested page is complete; never
                # parse the following line (it may exceed the line limit
                # and must not discard a valid page).
                if pos >= end and size > 8192:
                    break
        # Early stop must not hide that the source runs past the scan
        # budget: a file larger than 8 MiB is a partial read even when
        # the requested page completed before the budget was spent.
        if file_size > _MAX_SCAN_BYTES:
            scan.partial = True
        chunk = "".join(pieces)
        if pos > end or (pos >= end and consumed < file_size):
            total = f"/{pos}" if file_size <= 8192 else ""
            if end < _MAX_SCAN_BYTES:
                chunk += f"\n[truncated at {end}{total} chars — use offset={end} for more]"
            else:
                # Continuation offset would fail the offset guard above;
                # the partial-read warning below is the honest signal.
                chunk += f"\n[truncated at {end}{total} chars]"
        if scan.partial:
            chunk += "\n[partial read: 8 MiB limit reached]"
        return chunk
    except Exception as e:
        return f"[repo read failed: {e}]"


@tool(TOOLS["repo_search_text"])
def repo_search_text(query: str, prefix: str = "", limit: int = 10) -> str:
    """
    Search repository text files with simple case-insensitive substring matching.

    Scans allowed text files line by line for ``query`` and records at
    most one match per file (the first matching line). Search scope can
    be narrowed to a subdirectory or a single file via ``prefix``.

    Args:
        query: Substring to search for, case-insensitive. Empty/whitespace
            queries are rejected as a failure.
        prefix: Repository-relative path to scope the search to. Empty
            string (default) searches the whole repo. Resolved and
            confined to the repo via ``_location``.
        limit: Maximum number of matching files to return. Clamped to
            [1, 200].

    Returns:
        A JSON block (via ``json_block``) containing ``query``, ``prefix``
        (as given, or ``"."``), ``count``, and ``matches`` — a list of
        ``{"file", "line", "text"}`` dicts, one per matching file, with
        the matched line truncated to 240 characters. On failure, returns
        a ``"[repo search failed: ...]"`` string instead of raising.
    """
    try:
        needle = query.casefold().strip()
        if not needle:
            return "[repo search failed: empty query]"
        if len(needle) > 500:
            return "[repo search failed: use a query of 500 characters or fewer]"
        root, base = _location(prefix)
        scan = _Scan()
        matches = []
        for path in _files(root, base, scan):
            if not scan.remaining or len(matches) >= max(1, min(limit, 200)):
                scan.partial = True
                break
            try:
                with open_source(root, path) as (stream, size):
                    for lineno, line, _raw_len in _lines(stream, size, scan, needle):
                        if needle not in line.casefold():
                            continue
                        line = redact_text(line)
                        if needle in line.casefold():
                            matches.append({"file": _display_path(path), "line": lineno, "text": line.strip()[:240]})
                            break
            except (OSError, ValueError):
                if path == base:
                    raise
                scan.partial = True
        return json_block("repo search", {
            "query": redact_text(query), "prefix": prefix or ".", "count": len(matches),
            "matches": matches, "partial": scan.partial,
        })
    except Exception as e:
        return f"[repo search failed: {e}]"


# ── Private Helpers ─────────────────────────────────────────────────────

def _location(value: str) -> tuple[Path, Path]:
    """Select a configured checkout first. Reject links even inside the checkout."""
    requested = Path(value.strip())
    path = requested if requested.is_absolute() else REPO_ROOT / requested
    root = REPO_ROOT
    if not path.is_relative_to(root):
        from agentic.toolkit.common import extra_jail_roots
        root = next((r for r in extra_jail_roots() if path.is_relative_to(r)), None)
        if root is None:
            raise ValueError("path escapes repository")
    if not source_path(path.relative_to(root)) or path.resolve() != path:
        raise ValueError("restricted or linked source path")
    return root, path


def _display_path(path: Path) -> str:
    return str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path)


def _files(root: Path, base: Path, scan: _Scan):
    """Prune before descending. Never traverse generated trees, links or state."""
    if not base.is_dir():
        if base.suffix.lower() not in _ALLOWED_TEXT_SUFFIXES:
            raise ValueError("unsupported file type")
        with open_source(root, base):
            pass
        yield base
        return

    def walk(folder: Path, fd: int, depth: int):
        if depth > 32:
            scan.partial = True
            return
        with os.scandir(fd) as entries:
            for entry in entries:
                scan.entries += 1
                if scan.entries > _MAX_ENTRIES:
                    scan.partial = True
                    return
                if not source_name(entry.name):
                    continue
                path = folder / entry.name
                try:
                    if entry.is_dir(follow_symlinks=False):
                        child = os.open(entry.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                        try:
                            yield from walk(path, child, depth + 1)
                        finally:
                            os.close(child)
                    elif path.suffix.lower() in _ALLOWED_TEXT_SUFFIXES:
                        info = entry.stat(follow_symlinks=False)
                        if stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                            yield path
                except OSError:
                    scan.partial = True

    fd = os.open(base, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        yield from walk(base, fd, 0)
    finally:
        os.close(fd)


def _lines(stream, size: int, scan: _Scan, needle: str = ""):
    """Keep complete lines across chunk boundaries and skip irrelevant blocks in C."""
    n = 0
    private = False
    pending = b""
    wanted = needle.encode("utf-8")
    chunk_size = _MAX_LINE_BYTES if needle else 4096
    while size > 0 and scan.remaining:
        raw = stream.read(min(chunk_size, size, scan.remaining))
        if not raw:
            break
        scan.remaining -= len(raw)
        size -= len(raw)
        block = pending + raw
        if size:
            # Universal newlines: LF, CRLF and CR-only all terminate a
            # line. Hold a trailing CR: it may be half of a CRLF split
            # across chunks.
            end = max(block.rfind(b"\n"), block.rfind(b"\r")) + 1
            if block.endswith(b"\r"):
                # Hold the whole final line with its CR until the next
                # chunk shows whether it was CRLF or CR-only. A CR with
                # bytes already after it is a complete CR-only line and
                # must not be held, or it merges with the next line.
                end = max(block.rfind(b"\n", 0, end - 1),
                          block.rfind(b"\r", 0, end - 1)) + 1
            pending, block = block[end:], block[:end]
            if len(pending) > _MAX_LINE_BYTES:
                raise ValueError("source line exceeds 64 KiB")
        if (wanted and not private and b"PRIVATE KEY-----" not in block and b"\r" not in block
                and block.isascii() and wanted not in block.lower()):
            n += block.count(b"\n")
            continue
        for row in block.splitlines(keepends=True):
            n += 1
            if len(row) > _MAX_LINE_BYTES:
                raise ValueError("source line exceeds 64 KiB")
            if b"-----BEGIN " in row and b"PRIVATE KEY-----" in row:
                private = True
            if private:
                if b"-----END " in row and b"PRIVATE KEY-----" in row:
                    private = False
                yield n, "[redacted]\n", len(row)
            else:
                text = row.decode("utf-8", "replace").replace("\r\n", "\n").replace("\r", "\n")
                yield n, text, len(row)
    if size > 0:
        scan.partial = True
