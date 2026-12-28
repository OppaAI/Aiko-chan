"""Derive a coding worker's progress from actual tool receipts for this tick."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class WorkerEvidence:
    goal: Path | None = None
    checked: bool = False
    checkpointed: bool = False
    reported: bool = False

    def check_target(self, root: Path, path: Path, tool: str) -> None:
        """Only a verified, checkpointed goal may acquire its completion marker."""
        goal = root / "work" / path.relative_to(root / "work").parts[0]
        if self.goal is not None and goal != self.goal:
            raise ValueError("Keep this worker session in its original work/<goal>/ directory.")
        if self.reported:
            raise ValueError("This goal already has a completion report. Finish this session.")
        if tool != "sandbox_run" and path == goal / "REPORT.md":
            if not self.checked or not self.checkpointed:
                raise ValueError("Run sandbox_run successfully, then write CHECKPOINT.md before REPORT.md.")

    def missing_step(self) -> str:
        if self.goal is None:
            return "No build or test has run. Perform a step, or stop with a clear blocker."
        if not self.checked:
            return "Run the goal's Python check with sandbox_run after the last edit. If blocked, checkpoint the blocker."
        if not self.checkpointed:
            return "Save CHECKPOINT.md with the observed result before finishing."
        return ""


def worker_evidence(steps: list[dict], root: Path) -> WorkerEvidence:
    """Ignore model claims, unrelated files and tests predating the latest edit."""
    progress = WorkerEvidence()
    for step in steps:
        tool = step.get("tool")
        if tool not in {"repo_write_file", "code_apply_patch", "sandbox_run"}:
            continue
        if not step.get("ok") and tool != "sandbox_run":
            continue
        path = Path((step.get("args") or {}).get("relative_path") or "")
        if not path.is_relative_to(root / "work"):
            continue
        relative = path.relative_to(root / "work")
        if len(relative.parts) < 2 or ".." in relative.parts:
            continue
        goal = root / "work" / relative.parts[0]
        if progress.goal is not None and progress.goal != goal:
            continue
        progress.goal = goal
        if tool == "sandbox_run":
            progress.checked = bool(step.get("ok"))
            progress.checkpointed = False
        elif path == goal / "CHECKPOINT.md":
            progress.checkpointed = True
        elif path == goal / "REPORT.md":
            progress.reported = True
        else:
            progress.checked = False
            progress.checkpointed = False
    return progress
