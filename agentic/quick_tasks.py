"""One explicit local question can use a single tool without generative routing."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace

from agentic.toolkit.everyday import zone_label
from agentic.toolkit.it_ops import _unit_name, _UNIT_TABLE, valid_language


@dataclass(frozen=True)
class LocalRequest:
    tool: str
    args: dict
    note_title: str = ""


_NUMBER = r"[+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)"
_UNIT = r"(?:degrees? )?°? *[a-zA-Z]+"
_DATE = r"(?:[0-9]{4}-[0-9]{2}-[0-9]{2}|today)"
_ZONE = r"[A-Za-z][A-Za-z0-9 /_+-]{0,60}"
_UNITS = frozenset({"c", "f", "k"}).union(*_UNIT_TABLE.values())
_FIELD = r"[\w][\w.-]{0,47}"
_CSV = r"(?:[\w-]+/){0,10}[\w-]+\.csv"


_PREFIX = re.compile(r"^(?:(?:hey )?aiko[, ]+)?(?:(?:can|could|would) you )?(?:please )?", re.I)
_SAVE = re.compile(
    r'(.+?),? (?:and |then |and then )save (?:it |that |the (?:result|answer|summary|translation) )?'
    r'(?:as |in )(?:a )?note (?:titled|called|named) ["“]([^"”\r\n]{1,64})["”][.!?]?', re.I,
)


def local_request(text: str) -> LocalRequest | None:
    """Full utterances only. After a colon the complete source stays data."""
    if not text or len(text) > 3300:
        return None
    phrase = _PREFIX.sub("", text.strip(), count=1)
    match = re.fullmatch(r"translate (?:this )?(?:to|into) ([^:\n]{1,40}):\s*(.+)", phrase, re.I | re.S)
    if match and valid_language(match[1]):
        return LocalRequest("text_translate", {"text": match[2], "target": match[1]})
    match = re.fullmatch(r"summari[sz]e(?: this)?:\s*(.+)", phrase, re.I | re.S)
    if match:
        return LocalRequest("text_summarize", {"text": match[1]})
    if "\n" in phrase:
        return None
    save = _SAVE.fullmatch(phrase)
    if save:
        phrase = save[1].strip()
        if not save[2].strip():
            return None
    phrase = phrase.removesuffix("?").removesuffix("!").removesuffix(".")
    request = _single(phrase)
    if save and request:
        return replace(request, note_title=save[2].strip())
    return request


def _single(phrase: str) -> LocalRequest | None:
    match = re.fullmatch(r'translate ["“]([^"”]+)["”] (?:to|into) (.+)', phrase, re.I)
    if match and valid_language(match[2]):
        return LocalRequest("text_translate", {"text": match[1], "target": match[2]})
    match = re.fullmatch(r'summari[sz]e ["“]([^"”]+)["”]', phrase, re.I)
    if match:
        return LocalRequest("text_summarize", {"text": match[1]})
    if len(phrase) > 240:
        return None
    phrase = " ".join(phrase.split())
    match = re.fullmatch(
        rf"(?:(?:convert|what is|what's|how much is) )?({_NUMBER}) *({_UNIT}) (?:to|in|into) ({_UNIT})", phrase, re.I)
    if not match:
        reverse = re.fullmatch(rf"how many ({_UNIT}) (?:are )?in ({_NUMBER}) *({_UNIT})", phrase, re.I)
        if reverse:
            return _conversion(reverse[2], reverse[3], reverse[1])
    else:
        return _conversion(*match.groups())

    match = re.fullmatch(rf"(?:(?:what is|what's|calculate|/calc) )?({_NUMBER} *(?:%|percent) of {_NUMBER})", phrase, re.I)
    if match:
        return LocalRequest("calculate", {"expression": re.sub("percent", "%", match[1], flags=re.I)})
    match = re.fullmatch(r"(what is|what's|calculate|compute|/calc) ([0-9. ()+*/×÷−\-]+)", phrase, re.I)
    if match and re.search(r"[+*/×÷−\-]", match[2]):
        if match[1].lower().startswith("what") and re.fullmatch(_DATE, match[2]):
            return None
        return LocalRequest("calculate", {"expression": match[2]})

    match = re.fullmatch(rf"(?:how many |count )?days between ({_DATE}) and ({_DATE})", phrase, re.I)
    if match:
        return LocalRequest("calendar_math", {"start": match[1].lower(), "end": match[2].lower()})
    match = re.fullmatch(rf"(?:(?:what (?:day|date) is|what's|what is) )?([0-9]{{1,6}}) days? (after|before|from) ({_DATE})", phrase, re.I)
    if match:
        days = int(match[1]) * (-1 if match[2].lower() == "before" else 1)
        return LocalRequest("calendar_math", {"start": match[3].lower(), "days": days})

    match = re.fullmatch(rf"(?:what time is it in|what's the time in|time in|/time) ({_ZONE})", phrase, re.I)
    if match and zone_label(match[1]):
        return LocalRequest("convert_time", {"to_zone": match[1]})
    match = re.fullmatch(rf"(?:convert|/time) ([0-9]{{4}}-[0-9]{{2}}-[0-9]{{2}}[ T][0-9]{{2}}:[0-9]{{2}}) (?:in |from )?({_ZONE}) to ({_ZONE})", phrase, re.I)
    if match and zone_label(match[2]) and zone_label(match[3]):
        return LocalRequest("convert_time", {"at": match[1], "from_zone": match[2], "to_zone": match[3]})

    match = re.fullmatch(rf"/csv ({_CSV})(?: ({_FIELD})(?: by ({_FIELD}))?)?", phrase, re.I)
    if match:
        return _table(match[1], match[2], match[3])
    match = re.fullmatch(rf"(?:summari[sz]e|inspect) ({_CSV})", phrase, re.I)
    if match:
        return _table(match[1])
    match = re.fullmatch(rf"(?:sum|average|summari[sz]e) ({_FIELD}) (?:in|from) ({_CSV})(?: by ({_FIELD}))?", phrase, re.I)
    if match:
        return _table(match[2], match[1], match[3])
    return None


def _conversion(value: str, source: str, target: str) -> LocalRequest | None:
    if _unit_name(source) not in _UNITS or _unit_name(target) not in _UNITS or len(value) > 16:
        return None
    return LocalRequest("unit_convert", {"value": float(value), "from_unit": source, "to_unit": target})


def _table(path, column=None, group=None) -> LocalRequest:
    return LocalRequest("csv_summary", {"relative_path": path, "column": column or "", "group_by": group or ""})


def _stats(row):
    if not row["count"]:
        return "no numeric values"
    return (f'{row["count"]} values, sum {row["sum"]}, mean {row["mean"]}, '
            f'range {row["min"]} to {row["max"]}')


def _format(request: LocalRequest, data: dict) -> str:
    args = request.args
    if request.tool == "text_translate":
        return data["translation"]
    if request.tool == "text_summarize":
        label = "Extract from the source\n" if data.get("mode") == "extract" else ""
        return label + data["summary"]
    if request.tool == "calculate":
        return f'{args["expression"]} = {data["result"]}'
    if request.tool == "unit_convert":
        return f'{data["value"]:.16g} {args["from_unit"]} ≈ {data["result"]} {args["to_unit"]}'
    if request.tool == "calendar_math":
        if "end" in args:
            days = abs(data["days"])
            return f'{days} elapsed day{"s" if days != 1 else ""} between {data["start"]} and {data["end"]}.'
        return f'{data["end"]} ({data["days"]:+d} days from {data["start"]}).'
    if request.tool == "convert_time":
        return f'{data["source"]} is {data["result"]}.' if "at" in args else data["result"]
    if request.tool == "csv_summary":
        if "columns" in data:
            return f'{data["rows"]} rows. Columns include {", ".join(data["columns"])}.'
        lines = [f'{data["column"]} — {_stats(data)}. Missing values excluded — {data["missing"]}.']
        for group, row in data.get("groups", {}).items():
            lines.append(f'• {group} — {_stats(row)} ({row["missing"]} missing)')
        return "\n".join(lines)
    raise ValueError("unexpected local tool")


def _payload(result) -> dict:
    return json.loads(result.content.split("\n", 1)[1])


def run_local(owner, request: LocalRequest, task_run=None) -> tuple[str, bool]:
    """Compute once. Save and verify only when explicitly requested."""
    from agentic.agentic import AGENT_NOTE_MAX_CHARS, TaskState, _approval_reply, execute_tool_with_policy
    from agentic.toolkit.common import MAX_READ_CHARS, MAX_WRITE_CHARS

    state = TaskState(request.tool)

    def execute(name, args, *, write=False):
        if task_run is not None and write:
            task_run.before_write(name)
        result = execute_tool_with_policy(name, args, state, owner=owner)
        if task_run is not None:
            task_run.record(result, write=write)
        return result

    previous = None
    if request.note_title and task_run is not None and "save_note" in task_run.completed_writes:
        # Approval happened in another turn or the process stopped after
        # saving. Never create a second copy, even if the original is gone.
        previous = next((s for s in reversed(task_run.steps) if s["tool"] == "save_note" and s["ok"]), None)
        if not previous or not previous.get("path"):
            return "🤔: A save was already recorded. I don’t have a path to verify, so I left it alone.", False

    try:
        if previous:
            path = previous["path"]
            answer = None
        else:
            result = execute(request.tool, request.args)
            if result.error_type == "needs_approval":
                return _approval_reply(result), False
            if not result.ok and result.error_type != "tool_error":
                return "🤔: I couldn’t use that tool safely. I left the request unfinished.", False
            data = _payload(result)
            if not result.ok or data.get("ok") is not True:
                return "🤔: " + data.get("error", "I couldn’t verify the result."), False
            answer = _format(request, data)
            if not request.note_title:
                return "🙂: " + answer, True
            # Live GF interrupt first: keep the read-only answer, never
            # write. Checking the note length limit first would replace
            # the answer with a length error on an interrupted plan.
            from cognition.fly_behavior import should_abort_plan
            from system.userspace import current_user_id
            uid = (getattr(owner, "user_id", None) or getattr(owner, "_user_id", None)
                   or current_user_id())
            if should_abort_plan(uid):
                return f"🙂: {answer}\nI didn’t save the note because you interrupted.", False
            if len(answer) > min(AGENT_NOTE_MAX_CHARS, MAX_READ_CHARS, MAX_WRITE_CHARS):
                return "🤔: The result is too long for one verified note. Please narrow the request.", False
            saved = execute("save_note", {"title": request.note_title, "content": answer}, write=True)
            if saved.error_type == "needs_approval":
                return _approval_reply(saved), False
            if not saved.ok:
                return "🤔: I couldn’t confirm the save. Please check the workspace before retrying.", False
            path = _payload(saved)["path"]
        checked = execute("read_workspace_file", {"relative_path": path})
        if checked.error_type == "needs_approval":
            return _approval_reply(checked), False
        if not checked.ok or (answer is not None and checked.content != answer):
            return f"🤔: I couldn’t verify the saved content at {path}. I won’t create another copy.", False
        if previous:
            return f"🙂: I found the previously saved note at {path} and left it unchanged.", True
        return f"🙂: {answer}\nI saved and checked the note at {path}.", True
    except (KeyError, IndexError, ValueError, TypeError, AttributeError):
        return "🤔: I couldn’t verify the result.", False
