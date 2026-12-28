"""Small, deterministic tools for common questions on a single inference slot."""
from __future__ import annotations

import ast
import operator
import re
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, DecimalException, localcontext
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from agentic.registry import TOOLS, tool
from agentic.toolkit.common import json_block
from system import bioclock


_OPERATIONS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
_NUMBER = r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)"


def decimal_text(value: Decimal) -> str:
    if not value:
        return "0"
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def _arithmetic(text: str) -> str:
    """Read a short arithmetic tree. No names, calls, powers or evaluation of Python."""
    if len(text) > 160:
        raise ValueError
    text = text.strip().replace("×", "*").replace("÷", "/").replace("−", "-")
    percent = re.fullmatch(rf"([+-]?{_NUMBER})\s*%\s+of\s+([+-]?{_NUMBER})", text, re.I)
    if percent:
        text = f"({percent[1]} / 100) * {percent[2]}"
    if not re.fullmatch(r"[0-9. +*/()\-]+", text) or "**" in text or "//" in text:
        raise ValueError
    tree = ast.parse(text, mode="eval").body
    if sum(1 for _ in ast.walk(tree)) > 80:
        raise ValueError

    def evaluate(node):
        if isinstance(node, ast.Constant):
            raw = text[node.col_offset:node.end_col_offset]
            if not re.fullmatch(_NUMBER, raw) or len(raw) > 24:
                raise ValueError
            return Decimal(raw)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = evaluate(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPERATIONS:
            return _OPERATIONS[type(node.op)](evaluate(node.left), evaluate(node.right))
        raise ValueError

    with localcontext() as ctx:
        ctx.prec = 32
        output = evaluate(tree)
        if not output.is_finite() or abs(output.adjusted()) > 64:
            raise ValueError
        return decimal_text(output)


@tool(TOOLS["calculate"])
def calculate(expression: str) -> str:
    try:
        answer = _arithmetic(expression)
    except ZeroDivisionError:
        return json_block("calculate", {"ok": False, "error": "I can’t divide by zero."})
    except (TypeError, AttributeError, ValueError, SyntaxError, DecimalException):
        return json_block("calculate", {"ok": False, "error": "Use a short arithmetic expression with +, −, ×, ÷, parentheses or a percentage of a number."})
    return json_block("calculate", {"ok": True, "result": answer})


_CITIES = {
    "utc": "UTC", "gmt": "UTC", "vancouver": "America/Vancouver", "toronto": "America/Toronto",
    "new york": "America/New_York", "los angeles": "America/Los_Angeles", "seattle": "America/Los_Angeles",
    "san francisco": "America/Los_Angeles", "denver": "America/Denver", "chicago": "America/Chicago",
    "london": "Europe/London", "paris": "Europe/Paris", "berlin": "Europe/Berlin",
    "sydney": "Australia/Sydney", "auckland": "Pacific/Auckland", "tokyo": "Asia/Tokyo",
    "seoul": "Asia/Seoul", "taipei": "Asia/Taipei", "hong kong": "Asia/Hong_Kong",
    "shanghai": "Asia/Shanghai", "singapore": "Asia/Singapore", "kolkata": "Asia/Kolkata",
    "mumbai": "Asia/Kolkata", "delhi": "Asia/Kolkata", "dubai": "Asia/Dubai",
}
_ZONENAME = re.compile(r"[A-Za-z][A-Za-z_+-]*(?:/[A-Za-z0-9_+-]+){1,2}")
_DATE = r"\d{4}-\d{2}-\d{2}"


def zone_label(name: str) -> str | None:
    name = name.strip()
    if name.casefold() in {"local", "here"}:
        name = bioclock.timezone_name()
    return _CITIES.get(name.casefold()) or (name if _ZONENAME.fullmatch(name) else None)


def _zone(name: str) -> ZoneInfo:
    zone = zone_label(name)
    if not zone or len(zone) > 80 or zone.split("/")[0].lower() in {"posix", "right"}:
        raise ValueError
    return ZoneInfo(zone)


def _stamp(moment: datetime) -> str:
    return f"{moment.isoformat(sep=' ', timespec='minutes')} ({moment.tzinfo})"


@tool(TOOLS["convert_time"])
def convert_time(to_zone: str, at: str = "now", from_zone: str = "") -> str:
    """Convert one instant, rejecting nonexistent or ambiguous local wall times."""
    try:
        target = _zone(to_zone)
        if at.strip().casefold() == "now":
            source = _zone(from_zone or "UTC")
            moment = datetime.now(source)
        else:
            source = _zone(from_zone)
            if not re.fullmatch(rf"{_DATE}[ T]\d{{2}}:\d{{2}}", at):
                raise ValueError
            naive = datetime.fromisoformat(at)
            candidates = set()
            for fold in (0, 1):
                instant = naive.replace(tzinfo=source, fold=fold).astimezone(timezone.utc)
                if instant.astimezone(source).replace(tzinfo=None) == naive:
                    candidates.add(instant)
            if len(candidates) != 1:
                issue = "occurs twice" if candidates else "doesn’t exist"
                return json_block("convert_time", {"ok": False, "error":
                    f"That local time {issue} because the clock changes. Give me a UTC time or another local time."})
            moment = candidates.pop().astimezone(source)
        return json_block("convert_time", {"ok": True, "source": _stamp(moment),
                                            "result": _stamp(moment.astimezone(target))})
    except (AttributeError, TypeError, ValueError, OverflowError, ZoneInfoNotFoundError):
        return json_block("convert_time", {"ok": False, "error":
            "Please use a date and 24-hour time like 2026-12-30 09:00 with both time zones, such as America/Vancouver and Asia/Tokyo."})


def _day(text: str) -> date:
    if text == "today":
        return datetime.now(_zone("local")).date()
    if not re.fullmatch(_DATE, text):
        raise ValueError
    return date.fromisoformat(text)


@tool(TOOLS["calendar_math"])
def calendar_math(start: str, end: str = "", days: int | None = None) -> str:
    """Either count elapsed calendar days or shift the date by a signed number."""
    try:
        first = _day(start)
        if end and days is None:
            last = _day(end)
            days = (last - first).days
        elif not end and type(days) is int:
            last = first + timedelta(days=days)
        else:
            raise ValueError
        return json_block("calendar_math", {"ok": True, "start": str(first), "end": str(last), "days": days})
    except (TypeError, ValueError, OverflowError, ZoneInfoNotFoundError):
        return json_block("calendar_math", {"ok": False, "error":
            "Use YYYY-MM-DD or today, with either an end date or a whole number of days."})
