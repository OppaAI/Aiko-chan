"""Bounded, local CSV analysis. Return aggregates without sample rows."""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from decimal import Decimal, DecimalException, localcontext
from pathlib import Path

from agentic.registry import TOOLS, tool
from agentic.toolkit.common import json_block, workspace_root
from agentic.toolkit.everyday import decimal_text
from cognition.memory.redaction import redact_text
from system.source_files import open_regular, source_name

_MAX_BYTES = 2 * 1024 * 1024
_MAX_ROWS = 50_000
_MAX_GROUPS = 16
_MAX_RECORD = 64 * 1024


@dataclass
class _Stats:
    count: int = 0
    missing: int = 0
    total: Decimal = Decimal(0)
    low: Decimal | None = None
    high: Decimal | None = None

    def add(self, value: str, row: int):
        if not value:
            self.missing += 1
            return
        if len(value) > 28 or not re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)", value):
            raise ValueError(f"The selected column has a nonnumeric or oversized value at record {row}.")
        number = Decimal(value)
        self.count += 1
        self.total += number
        self.low = min(self.low, number) if self.low is not None else number
        self.high = max(self.high, number) if self.high is not None else number

    def summary(self) -> dict:
        output = {"count": self.count, "missing": self.missing}
        if self.count:
            with localcontext() as ctx:
                ctx.prec = 16
                mean = self.total / self.count
            output.update(sum=decimal_text(self.total), mean=decimal_text(mean),
                          min=decimal_text(self.low), max=decimal_text(self.high))
        return output


def _rows(stream):
    remaining, record = _MAX_BYTES, 0

    def lines():
        # Universal newlines: LF, CRLF and CR-only (classic Mac) endings
        # all terminate a physical line; a CRLF split across chunks is one
        # terminator, not two. Byte/record limits apply to raw bytes.
        nonlocal remaining, record
        first = True
        pending = b""
        while True:
            chunk = stream.read(8192)
            if chunk:
                remaining -= len(chunk)
                if remaining < 0:
                    raise ValueError("Use a CSV under 2 MiB with records up to 64 KiB.")
                pending += chunk
            while pending:
                cut = next((i for i, byte in enumerate(pending) if byte in (10, 13)), None)
                if cut is None:
                    if len(pending) > _MAX_RECORD:
                        raise ValueError("Use a CSV under 2 MiB with records up to 64 KiB.")
                    break
                if pending[cut] == 13 and cut == len(pending) - 1 and chunk:
                    break  # possible CRLF split across chunks; wait for more
                end = cut + 2 if pending[cut:cut + 2] == b"\r\n" else cut + 1
                raw, pending = pending[:end], pending[end:]
                record += len(raw)
                if record > _MAX_RECORD:
                    raise ValueError("Use a CSV under 2 MiB with records up to 64 KiB.")
                yield raw.decode("utf-8-sig" if first else "utf-8").rstrip("\r\n") + "\n"
                first = False
            if not chunk:
                break
        if pending:
            record += len(pending)
            if record > _MAX_RECORD:
                raise ValueError("Use a CSV under 2 MiB with records up to 64 KiB.")
            yield pending.decode("utf-8-sig" if first else "utf-8")

    for row in csv.reader(lines(), strict=True):
        record = 0
        if row:
            yield [field.strip() for field in row]


def _label(value: str) -> bool:
    return (0 < len(value) <= 48 and value.isprintable() and value[0] not in "=+@"
            and redact_text(value) == value)


def _aggregate(stream, column: str, group_by: str) -> dict:
    rows = _rows(stream)
    header = next(rows, [])
    keys = [name.casefold() for name in header]
    if not header or len(header) > 32 or len(set(keys)) != len(header) or not all(map(_label, header)):
        raise ValueError("Please provide a CSV with 1–32 unique, short column headers.")
    if group_by and not column:
        raise ValueError("Choose a numeric column before grouping.")
    if any(name and name.strip().casefold() not in keys for name in (column, group_by)):
        raise ValueError("I couldn’t find that column. Leave out the column name to list the headers.")
    field = keys.index(column.strip().casefold()) if column else None
    group = keys.index(group_by.strip().casefold()) if group_by else None
    if group is not None and not source_name(keys[group].replace(" ", "_")):
        raise ValueError("Please select a non-sensitive grouping column.")
    total = _Stats()
    groups = {}
    count = 0
    for count, row in enumerate(rows, start=1):
        if count > _MAX_ROWS:
            raise ValueError("Please split this file into at most 50,000 records per CSV.")
        if len(row) != len(header):
            raise ValueError(f"Record {count} has a different number of fields from the header.")
        if field is not None:
            total.add(row[field], count)
            if group is not None:
                label = row[group]
                if not _label(label):
                    raise ValueError(f"Record {count} needs a short, non-empty group label.")
                if label not in groups:
                    if len(groups) >= _MAX_GROUPS:
                        raise ValueError("Please choose a column with at most 16 groups.")
                    groups[label] = _Stats()
                groups[label].add(row[field], count)
    answer = {"ok": True, "rows": count}
    if field is None:
        answer["columns"] = header
    else:
        answer.update(column=header[field], **total.summary())
        if group is not None:
            answer.update(group_by=header[group], groups={k: s.summary() for k, s in groups.items()})
    return answer


@tool(TOOLS["csv_summary"])
def csv_summary(relative_path: str, column: str = "", group_by: str = "") -> str:
    """Inspect a workspace CSV or compute descriptive stats on one numeric field."""
    try:
        path = Path(relative_path)
        root = workspace_root()
        if (path.is_absolute() or path.suffix.casefold() != ".csv" or len(path.parts) > 15
                or any(part != "data" and not source_name(part) for part in path.parts)):
            raise ValueError("Choose a relative .csv path inside your workspace.")
        with open_regular(root, root / path) as (stream, size), localcontext() as ctx:
            if size > _MAX_BYTES:
                raise ValueError("Please use a CSV up to 2 MiB.")
            ctx.prec = 64
            return json_block("csv_summary", _aggregate(stream, column, group_by))
    except (OSError, csv.Error, UnicodeError, DecimalException, TypeError, AttributeError):
        message = "I couldn’t read a regular, UTF-8 CSV at that workspace path."
    except ValueError as exc:
        message = str(exc)
    return json_block("csv_summary", {"ok": False, "error": message})
