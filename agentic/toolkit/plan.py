"""
toolkit/plan.py

Planning, note, and workspace file tools.

This module provides task planning and note-taking capabilities:

  - make_plan()           — create a pragmatic step-by-step plan
  - create_checklist()    — build a markdown checklist from items
  - save_note()           — save a note, plan, draft, or task artifact
  - read_workspace_file() — read a text file from workspace root
  - summarize_task_state() — produce a compact task-state snapshot

All file operations respect the per-user workspace isolation.
"""

from __future__ import annotations

import re
import textwrap
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from system.bioclock import local_now
from agentic.toolkit.common import MAX_READ_CHARS, MAX_WRITE_CHARS, json_block, now_stamp, safe_path, slugify, workspace_root
from agentic.registry import TOOLS, tool


@tool(TOOLS["make_plan"])
def make_plan(goal: str, constraints: str = "", max_steps: int = 8) -> str:
    """Create a pragmatic step-by-step plan for a real-world or digital task."""
    max_steps = max(3, min(max_steps, 12))
    generic_steps = [
        "Clarify the desired outcome and success criteria.",
        "List known facts, constraints, deadlines, and missing information.",
        "Gather the minimum information needed before acting.",
        "Break the work into small reversible actions.",
        "Do the highest-impact safe action first.",
        "Check the result against the success criteria.",
        "Adjust the plan if new information changes the situation.",
        "Summarize what was done, what remains, and the next best action.",
    ][:max_steps]
    return json_block("plan created", {
        "goal": goal,
        "constraints": constraints or "none stated",
        "created_at": now_stamp(),
        "steps": generic_steps,
    })


@tool(TOOLS["create_checklist"])
def create_checklist(title: str, items: list[str] | str) -> str:
    """Build a markdown checklist from a list or newline-separated string."""
    if isinstance(items, str):
        parts = items.splitlines() if "\n" in items else re.split(r"[,;]", items)
        item_list = [re.sub(r"^\s*(?:[-*]\s*|\d+\.\s*|\[[ xX]\]\s*)+", "", part).strip()
                     for part in parts if part.strip()]
    else:
        item_list = [str(item).strip() for item in items if str(item).strip()]
    if not item_list:
        item_list = ["Define the first concrete action."]
    markdown = [f"# {title}", "", f"Created: {now_stamp()}", ""]
    markdown.extend(f"- [ ] {item}" for item in item_list)
    return "\n".join(markdown)


@tool(TOOLS["save_note"])
def save_note(title: str, content: str, folder: str = "notes") -> str:
    """Save a note, plan, draft, or task artifact under WORKSPACE_ROOT."""
    base = safe_path(folder)
    base.mkdir(parents=True, exist_ok=True)
    filename = f"{local_now().strftime('%Y%m%d-%H%M%S')}-{slugify(title)}.md"
    path = base / filename
    body = content[:MAX_WRITE_CHARS]
    try:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(body)
    except FileExistsError:
        path = path.with_name(f"{path.stem}-{uuid4().hex[:8]}{path.suffix}")
        with path.open("x", encoding="utf-8") as stream:
            stream.write(body)
    return json_block("note saved", {"path": str(path), "chars": len(body)})


@tool(TOOLS["read_workspace_file"])
def read_workspace_file(relative_path: str, max_chars: int = MAX_READ_CHARS) -> str:
    """Read a text file from WORKSPACE_ROOT for continuation or review."""
    try:
        supplied = Path(relative_path)
        root = workspace_root()
        if supplied.is_absolute() and supplied.is_relative_to(root):
            relative_path = str(supplied.relative_to(root))
        path = safe_path(relative_path)
        if not path.exists() or not path.is_file():
            return f"[read failed: file not found: {relative_path}]"
        with path.open(encoding="utf-8", errors="replace") as stream:
            return stream.read(max(0, min(int(max_chars), MAX_READ_CHARS)))
    except Exception as e:
        return f"[read failed: {e}]"


@tool(TOOLS["summarize_task_state"])
def summarize_task_state(goal: str, done: str = "", next_action: str = "", risks: str = "") -> str:
    """Produce a compact task-state snapshot."""
    return textwrap.dedent(f"""
        # Task State

        **Goal:** {goal}
        **Updated:** {now_stamp()}

        ## Done
        {done or 'Nothing completed yet.'}

        ## Next Action
        {next_action or 'Choose the smallest safe next step.'}

        ## Risks / Unknowns
        {risks or 'No specific risks recorded.'}
    """).strip()
