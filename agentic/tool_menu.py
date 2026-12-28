"""Fit tools on small context windows, with local search over the permitted set."""
from __future__ import annotations

import json
import re

# This control is private to one conversation. It never calls a handler or
# expands the role/domain/approval boundary of the supplied schema list.
SEARCH = {
    "type": "function",
    "function": {
        "name": "find_tools",
        "description": "Find other available tools for the next step. Request this alone. No action runs.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
    },
}
_ALWAYS = {"ask_user", "final_answer"}
_STOP = frozenset("a an the for of to in on and or with my me is are this that please can you".split())
_HINTS = (
    (r"\b(?:calculate|arithmetic|percent of|percentage)\b|%\s+of\b", ("calculate",)),
    (r"\b(?:days? (?:between|after|before|from)|date|calendar math)\b", ("calendar_math",)),
    (r"\b(?:time ?zones?|what time|utc|gmt)\b|[0-9]:[0-9]{2}", ("convert_time",)),
    (r"\b(?:csv|spreadsheet)\b", ("csv_summary",)),
    (r"\b(?:convert|conversion|miles?|kilomet(?:er|re)s?|fahrenheit|celsius)\b", ("unit_convert",)),
    (r"\b(?:translate|translation)\b", ("text_translate",)),
    (r"\b(?:summari[sz]e|summary)\b", ("text_summarize",)),
    (r"\b(?:save|note|notes|remember)\b", ("save_note", "read_workspace_file", "retrieve_context")),
    (r"\b(?:remind|reminders?|alarm)\b", ("schedule_reminder", "list_reminders", "cancel_reminder")),
    (r"\b(?:schedule|daily|recurring|weekly)\b", ("schedule_job", "list_schedule", "cancel_schedule")),
    (r"\b(?:email|e-mail|mail)\b", ("email_send", "check_owner_email")),
    (r"\b(?:research|weather|lookup|look up|search|sources?|latest|review)\b",
     ("adaptive_search", "deep_read", "deep_research", "write_report")),
    (r"\b(?:playground|sandbox|python|script|code|debug|refactor|patch|implement|tests?)\b",
     ("repo_read_file", "repo_write_file", "code_diff_preview", "code_apply_patch", "sandbox_run",
      "repo_search_text", "repo_file_tree", "code_lint")),
    (r"\b(?:cpu|ram|processes|disk|health|jetson)\b", ("sys_health", "process_top", "disk_large_files")),
    (r"\b(?:skills?|recipe|health check|checkup)\b", ("skills_list", "skill_jetson_health_check")),
    (r"\b(?:screenshot|desktop|screen|mouse|keyboard)\b",
     ("computer_status", "computer_screenshot", "computer_click", "computer_type", "computer_key")),
    (r"\b(?:opencode|open code)\b", ("opencode_coder",)),
)
_HINTS = tuple((re.compile(pattern), names) for pattern, names in _HINTS)


def _terms(text: str) -> set[str]:
    return set(re.findall(r"[^\W_]+", text.casefold())) - _STOP


def permitted_menu(schemas: list[dict], user_input: str) -> list[dict]:
    """Avoid implicit delegation of source or credentials to a second model."""
    use_bridge = bool(re.search(r"\bopen\s?code\b", user_input, re.I))
    if re.search(r"\b(?:without|avoid|never|do not|don['’]t|no)\s+(?:us(?:e|ing)\s+)?open\s?code\b",
                 user_input, re.I):
        use_bridge = False
    excluded = {"pass_gen"}
    if not use_bridge:
        excluded.add("opencode_coder")
    if re.search(r"\bplayground\b", user_input, re.I):
        excluded.update({"shell_run", "ssh_run", "code_run_tests", "code_apply_correction"})
    return [s for s in schemas if s["function"]["name"] not in excluded]


def select_tools(schemas: list[dict], query: str, *, max_chars: int = 5100) -> list[dict]:
    """Rank by requested action, name and description. Preserve closing controls."""
    if len(schemas) <= 12 and len(json.dumps(schemas)) <= max_chars:
        return schemas
    text = query[:2000].casefold()
    terms = _terms(text)
    hints = {}
    for pattern, names in _HINTS:
        if pattern.search(text):
            for i, name in enumerate(names):
                hints[name] = max(hints.get(name, 0), 80 - 3 * i)

    def rank(schema):
        fn = schema["function"]
        name = fn["name"]
        score = 150 if name in text else 0
        score += hints.get(name, 0)
        score += 12 * len(terms & _terms(name))
        score += 2 * len(terms & _terms(fn.get("description", "")))
        if name in {"make_plan", "retrieve_context", "read_workspace_file", "save_note"}:
            score += 4
        return score

    chosen = [s for s in schemas if s["function"]["name"] in _ALWAYS]
    chosen.append(SEARCH)
    size = len(json.dumps(chosen))
    for schema in sorted(schemas, key=rank, reverse=True):
        if schema["function"]["name"] in _ALWAYS:
            continue
        cost = len(json.dumps(schema)) + 2
        if len(chosen) >= 12:
            break
        if size + cost <= max_chars:
            chosen.append(schema)
            size += cost
    return chosen
