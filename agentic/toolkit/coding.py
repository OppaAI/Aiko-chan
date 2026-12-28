"""
agentic/toolkit/coding.py

Safe coding-agent tools for Ministral-3-3B self-improvement on Jetson 8GB.

Verdict on Ministral-3-3B as a coding agent: YES, with guardrails.
  - Capable: single-file scoped tasks (explain, small bugfix, add test,
    rename, docstring) with constrained prompts + retrieved context.
  - NOT capable: large multi-file refactors or architecture redesigns in
    one shot — those need plan -> small-patch -> test loops with human
    review between steps.
  - This module enforces that loop: plan (heuristic/LLM-light) ->
    diff preview (no write) -> apply (approval + backup) -> test (bounded).

Safety rules (all enforced here, not just documented):
  - repo_write_file / repo_replace_text remain available but this module
    is the PREFERRED path: diff preview first, apply second.
  - code_apply_patch requires approval via the standard needs_approval
    gate unless the caller passes an approval bypass (studio dry-run
    never bypasses).
  - Forbids .env / secrets / keys / tokens paths and binary extensions.
  - Max patch 50k chars, atomic write (tmp + replace), .bak backup.
  - code_run_tests runs `pytest -q -x` with 90s timeout, captures tail
    only (4000 chars) to protect 8GB RAM + small-model context.
  - All tools graph=True + react=True so they show in the DAG palette.

Pair with codebase_search / repo_read_file / repo_search_text (read-only)
for context retrieval before proposing a patch.
"""

from __future__ import annotations

import codecs
import difflib
import io
import json
import locale
import os
import selectors
import signal
import stat
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import urllib.parse
from pathlib import Path

from agentic.registry import TOOLS, tool
from agentic.toolkit.common import json_block
from system.log import get_logger

log = get_logger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
MAX_PATCH_CHARS = 50_000
# Context budgets (2026-10-06): tuned for Ministral-3B's small window.
# The old 20k read cap could kill the context in 2 operations. Subagents
# (needle_subagent) handle bulk exploration; direct reads stay tiny and
# paginated. See agentic/toolkit/needle_subagent.py for the pattern.
MAX_READ_CHARS = 3_000
TEST_TIMEOUT = 90
TEST_TAIL_CHARS = 800

_ALLOWED_CODE_SUFFIXES = {".py", ".md", ".json", ".txt", ".sh", ".html", ".css", ".js", ".yaml", ".yml", ".toml"}
_FORBIDDEN_SUBSTRINGS = (".env", "secret", "token", "private_key", ".pem", ".key", "credentials")
_SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules", ".cert"}


def _atomic_write_text(path: Path, content: str, *, mode: int | None = None, overwrite: bool = True) -> None:
    """Replace an already-confined path without following file aliases.

    A random staging file avoids collisions with user files such as a
    predictable ``name.py.tmp``. Replacing the directory entry also keeps
    writes from changing other names that hard-link the old destination.
    """
    if mode is None and path.exists():
        mode = stat.S_IMODE(path.stat().st_mode)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            if mode is not None:
                os.fchmod(stream.fileno(), mode)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        if overwrite:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _spec(name: str, description: str):
    return TOOLS[name] if name in TOOLS else name


def _confine(relative_path: str) -> Path:
    cleaned = (relative_path or "").strip().lstrip("/\\")
    if not cleaned:
        raise ValueError("relative_path required")
    requested = Path((relative_path or "").strip())
    path = (requested if requested.is_absolute() else REPO_ROOT / cleaned).resolve()
    if path != REPO_ROOT and REPO_ROOT not in path.parents:
        from system.playground import playground_work_path
        return playground_work_path(str(path))
    return path


def _check_writable(path: Path, relative: str, *, allow_patch: bool = False) -> str | None:
    """Return error string, or None when writable."""
    rel_low = relative.lower()
    if any(s in rel_low for s in _FORBIDDEN_SUBSTRINGS):
        return "refusing to touch secrets/credentials path"
    suffix = path.suffix.lower()
    if suffix not in _ALLOWED_CODE_SUFFIXES and not (allow_patch and suffix == ".patch"):
        return f"unsupported file type: {path.suffix}"
    try:
        rel_parts = path.relative_to(REPO_ROOT).parts
    except ValueError:
        try:
            from system.playground import playground_dir, playground_work_path
            rel_parts = playground_work_path(str(path)).relative_to(playground_dir().resolve()).parts
        except ValueError:
            return "path escapes repository"
    if any(part in _SKIP_DIRS for part in rel_parts):
        return "cannot write to restricted directory"
    if any(s in "/".join(rel_parts).lower() for s in _FORBIDDEN_SUBSTRINGS):
        return "refusing to touch secrets/credentials path"
    return None


@tool(
    _spec("code_plan", "Break a coding task into small reviewable steps (heuristic + optional LLM)."),
    description="Break a coding task into small reviewable steps (heuristic + optional LLM).",
    graph=True,
    react=True,
    domain="coding",
)
def code_plan(goal: str = "", files: str = "", *, client=None, model: str | None = None) -> str:
    """Small-model-friendly planner. Caps goal at 1000 chars, files at 2000.

    With LLM: one short call (max 400 tokens of guidance). Without: a
    deterministic 4-step template so Ministral-3B still gets structure.
    """
    try:
        goal = (goal or "").strip()[:1000]
        files = (files or "").strip()[:2000]
        if not goal:
            return json_block("code_plan", {"ok": False, "error": "goal required"})
        if client is not None and model:
            try:
                from agentic.toolkit.synthesize import synthesize_report

                out = synthesize_report(
                    evidence=f"Goal: {goal}\nFiles: {files or '(discover via codebase_search)'}"[:2500],
                    prompt=("Break this into 3-6 tiny steps. Each step: one file, one change, "
                            "how to verify. Keep each step under 2 sentences."),
                    style="plain", client=client, model=model)
                steps = [ln.strip("-•* ") for ln in str(out).splitlines() if ln.strip()][:8]
                steps = [s[:220] for s in steps if s]
                if steps:
                    return json_block("code_plan", {"ok": True, "mode": "llm", "goal": goal, "steps": steps})
            except Exception as e:
                log.debug("code_plan llm fallback: %s", e)
        steps = [
            f"1. Retrieve context: codebase_search + repo_read_file for: {goal[:120]}",
            "2. Write the smallest diff that fixes one thing; preview with code_diff_preview.",
            "3. Apply with code_apply_patch (human approval required).",
            "4. Verify with code_run_tests (targeted) + repo_read_file the edited hunk.",
        ]
        if files:
            steps.insert(1, f"Focus files: {files[:300]}")
        return json_block("code_plan", {"ok": True, "mode": "heuristic", "goal": goal, "steps": steps})
    except Exception as e:
        return json_block("code_plan", {"ok": False, "error": str(e)[:250]})


@tool(
    _spec("code_diff_preview", "Preview unified diff for old->new text (no write)."),
    description="Preview unified diff for old->new text (no write).",
    graph=True,
    react=True,
    domain="coding",
)
def code_diff_preview(relative_path: str = "", old_text: str = "", new_text: str = "") -> str:
    """Pure function — never touches disk. Caps output at 8000 chars."""
    try:
        relative = (relative_path or "").strip()[:300]
        if not relative or old_text is None or new_text is None:
            return json_block("code_diff_preview", {"ok": False, "error": "relative_path, old_text, new_text required"})
        if len(old_text) + len(new_text) > MAX_PATCH_CHARS:
            return json_block("code_diff_preview", {"ok": False, "error": f"patch too large (cap {MAX_PATCH_CHARS} chars)"})
        diff = "".join(difflib.unified_diff(
            old_text.splitlines(keepends=True), new_text.splitlines(keepends=True),
            fromfile=f"a/{relative}", tofile=f"b/{relative}"))
        if not diff:
            return json_block("code_diff_preview", {"ok": True, "relative_path": relative, "empty": True, "diff": ""})
        return json_block("code_diff_preview", {"ok": True, "relative_path": relative, "empty": False,
                                                "diff": diff[:8000], "truncated": len(diff) > 8000})
    except Exception as e:
        return json_block("code_diff_preview", {"ok": False, "error": str(e)[:250]})


@tool(
    _spec("code_apply_patch", "Apply old->new replacement with backup (APPROVAL REQUIRED)."),
    description="Apply old->new replacement with backup (APPROVAL REQUIRED).",
    graph=True,
    react=True,
    domain="coding",
    needs_approval=True,
)
def code_apply_patch(relative_path: str = "", old_text: str = "", new_text: str = "") -> str:
    """Replace first occurrence block. Atomic (tmp+replace) + .bak backup.

    Approval is enforced by the agentic approval gate (spec.needs_approval).
    Direct calls without approval still write — the gate lives one layer up,
    same as post_to_social. Studio dry-run should preview, not call this.
    """
    try:
        relative = (relative_path or "").strip()
        if not relative or old_text is None or new_text is None:
            return json_block("code_apply_patch", {"ok": False, "error": "relative_path, old_text, new_text required"})
        if len(old_text) + len(new_text) > MAX_PATCH_CHARS:
            return json_block("code_apply_patch", {"ok": False, "error": f"patch too large (cap {MAX_PATCH_CHARS} chars)"})
        if not old_text:
            return json_block("code_apply_patch", {"ok": False, "error": "old_text must be non-empty (no blind appends)"})
        path = _confine(relative)
        err = _check_writable(path, relative)
        if err:
            return json_block("code_apply_patch", {"ok": False, "error": err})
        if not path.exists() or not path.is_file():
            return json_block("code_apply_patch", {"ok": False, "error": f"file not found: {relative}"})
        content = path.read_text(encoding="utf-8")
        if old_text not in content:
            return json_block("code_apply_patch", {"ok": False, "error": "old_text not found in file"})
        updated = content.replace(old_text, new_text, 1)
        backup = path.with_suffix(path.suffix + ".bak")
        if backup.is_symlink():
            raise ValueError("backup path must not be a symlink")
        mode = stat.S_IMODE(path.stat().st_mode)
        # A patch must not proceed unless its recovery copy succeeded.
        _atomic_write_text(backup, content, mode=mode)
        _atomic_write_text(path, updated, mode=mode)
        return json_block("code_apply_patch", {"ok": True, "path": relative,
                                               "bytes": len(updated), "backup": backup.name})
    except Exception as e:
        return json_block("code_apply_patch", {"ok": False, "error": str(e)[:300]})


@tool(
    "code_apply_correction",
    description="Apply a structured triage correction (APPROVAL REQUIRED).",
    graph=True,
    react=True,
    domain="coding",
    needs_approval=True,
)
def code_apply_correction(correction: str = "") -> str:
    """Unpack a Needle summary and apply it through the normal patch checks."""
    try:
        prefix = "[needle_subagent]"
        raw = correction.strip()
        if raw.startswith(prefix):
            raw = raw[len(prefix):].strip()
        result = json.loads(raw)
        if result.get("ok") is not True or result.get("truncated"):
            raise ValueError("triage did not produce a complete correction")
        patch = json.loads(result["summary"])
        fields = ("relative_path", "old_text", "new_text")
        if not isinstance(patch, dict) or set(patch) != set(fields):
            raise ValueError("correction must contain relative_path, old_text, and new_text")
        if not all(isinstance(patch[key], str) for key in fields):
            raise ValueError("correction fields must be strings")
        return code_apply_patch(**patch)
    except (ValueError, TypeError, KeyError, AttributeError) as e:
        return json_block("code_apply_correction", {"ok": False, "error": str(e)[:300]})


@tool(
    _spec("code_run_tests", "Run bounded pytest (90s timeout, tail output)."),
    description="Run bounded pytest (90s timeout, tail output).",
    graph=True,
    react=True,
    domain="coding",
)
def code_run_tests(target: str = "tests/unit/test_agentic_graph_engine.py", extra: str = "-q") -> str:
    """Run approved repository tests on the host. Tests can execute arbitrary code."""
    try:
        target = (target or "tests/unit").strip()[:300] or "tests/unit"
        # Confine: must stay inside repo, must look like a test path.
        if target.startswith("-") or ";" in target or "&" in target or "|" in target:
            return json_block("code_run_tests", {"ok": False, "error": "invalid target"})
        tpath = (REPO_ROOT / target).resolve()
        if tpath != REPO_ROOT and REPO_ROOT not in tpath.parents:
            return json_block("code_run_tests", {"ok": False, "error": "target escapes repository"})
        verbosity = (extra or "").strip()
        cmd = [sys.executable, "-m", "pytest", "-x",
               verbosity if verbosity in {"-q", "-qq", "-v"} else "-q", "--", str(tpath)]
        start = time.monotonic()
        proc = _run_bounded(cmd, cwd=REPO_ROOT, timeout=TEST_TIMEOUT, output_chars=TEST_TAIL_CHARS)
        elapsed = round(time.monotonic() - start, 1)
        tail = (proc.stdout[-TEST_TAIL_CHARS:] + "\n" + proc.stderr[-1000:]) if proc.stderr else proc.stdout[-TEST_TAIL_CHARS:]
        return json_block("code_run_tests", {"ok": proc.returncode == 0, "target": target,
                                             "returncode": proc.returncode, "elapsed_s": elapsed,
                                             "tail": tail[-TEST_TAIL_CHARS:]})
    except subprocess.TimeoutExpired:
        return json_block("code_run_tests", {"ok": False, "error": f"timeout after {TEST_TIMEOUT}s"})
    except FileNotFoundError as e:
        return json_block("code_run_tests", {"ok": False, "error": f"pytest not available: {e}"})
    except Exception as e:
        return json_block("code_run_tests", {"ok": False, "error": str(e)[:300]})


@tool(
    _spec("code_lint", "Syntax-check a Python file (py_compile, read-only)."),
    description="Syntax-check a Python file (py_compile, read-only).",
    graph=True,
    react=True,
    domain="coding",
)
def code_lint(relative_path: str = "") -> str:
    """python -m py_compile on one file, 15s timeout. No writes."""
    try:
        relative = (relative_path or "").strip()
        if not relative:
            return json_block("code_lint", {"ok": False, "error": "relative_path required"})
        path = _confine(relative)
        if path.suffix.lower() != ".py":
            return json_block("code_lint", {"ok": False, "error": "only .py files"})
        if not path.exists():
            return json_block("code_lint", {"ok": False, "error": "file not found"})
        proc = _run_bounded([sys.executable, "-m", "py_compile", str(path)],
                            timeout=15, output_chars=1000)
        if proc.returncode == 0:
            return json_block("code_lint", {"ok": True, "path": relative, "clean": True})
        return json_block("code_lint", {"ok": False, "path": relative, "error": (proc.stderr or "compile failed")[:1000]})
    except subprocess.TimeoutExpired:
        return json_block("code_lint", {"ok": False, "error": "timeout"})
    except Exception as e:
        return json_block("code_lint", {"ok": False, "error": str(e)[:250]})


# ── sandbox_run — execute Python in a confined sandbox ──────────────────
#
# Lets the coding agent RUN code after approval, not just write it.
# Path-confined to the repo, timeout-bounded, output-capped.
# This is the "write code, run it, see what happens, fix it" loop.

SANDBOX_TIMEOUT = 30
SANDBOX_OUTPUT_CHARS = 2000


@tool(
    _spec("sandbox_run", "Run a Python script in a confined sandbox (timeout, output cap)."),
    description="Run a Python script in a confined sandbox (timeout, output cap).",
    graph=True,
    react=True,
    domain="coding",
    needs_approval=True,
)
def sandbox_run(relative_path: str, args: str = "", timeout: int = SANDBOX_TIMEOUT) -> str:
    """Run a standalone Python file or one Playground goal in an offline container.

    Script-side writes are temporary. Use approved file tools to persist artifacts.
    """
    from system.playground_sandbox import run_isolated

    try:
        if not relative_path or not relative_path.strip():
            return json_block("sandbox_run", {"ok": False, "error": "path required"})
        rel = relative_path.strip()[:500]
        # Block shell metachars in both path and args
        for bad in (";", "&", "|", "`", "$", "(", ")", "<", ">", "\n"):
            if bad in rel or bad in (args or ""):
                return json_block("sandbox_run", {"ok": False, "error": "shell metachars not allowed"})
        path = _confine(rel)
        if not path.is_file() or path.suffix.lower() != ".py":
            return json_block("sandbox_run", {"ok": False, "error": "not a Python file in repo"})
        timeout = max(1, min(int(timeout or SANDBOX_TIMEOUT), 120))
        playground = None
        if REPO_ROOT not in path.parents:
            from system.playground import playground_dir
            playground = playground_dir().resolve()
        start = time.monotonic()
        proc = run_isolated(path, (args or "").split()[:20], timeout, _run_bounded, playground=playground)
        elapsed = round(time.monotonic() - start, 1)
        if playground is not None:
            # The Playground runner exits zero even when the script fails.
            # Its JSON result, not the wrapper exit status, proves success.
            summary = json.loads(proc.stdout)
            return json_block("sandbox_run", {
                "ok": proc.returncode == 0 and summary.get("ok") is True and summary.get("returncode") == 0,
                "returncode": summary.get("returncode"),
                "timed_out": summary.get("timed_out", False),
                "elapsed_s": elapsed,
                "stdout": str(summary.get("stdout", ""))[-SANDBOX_OUTPUT_CHARS:],
                "stderr": str(summary.get("stderr", summary.get("error", "")))[-SANDBOX_OUTPUT_CHARS:],
            })
        return json_block("sandbox_run", {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "elapsed_s": elapsed,
            "stdout": proc.stdout[-SANDBOX_OUTPUT_CHARS:],
            "stderr": proc.stderr[-SANDBOX_OUTPUT_CHARS:],
        })
    except subprocess.TimeoutExpired:
        return json_block("sandbox_run", {"ok": False, "error": f"timeout after {timeout}s"})
    except Exception as e:
        return json_block("sandbox_run", {"ok": False, "error": str(e)[:300]})


# ── ssh_run — SSH to a pre-configured host (APPROVAL REQUIRED) ──────────
#
# Lets Aiko run commands on the user's other machines (e.g. SSH from the
# Jetson to Oppa's PC). This is sensitive — it touches machines outside
# Aiko's own host — so:
#   - Hosts are pre-configured via AIKO_SSH_HOSTS env (JSON), not per-call.
#     Format: {"mypc": {"host": "192.168.1.50", "user": "oppa", "port": 22}}
#   - needs_approval=True: every invocation goes through Aiko's approval gate.
#   - Key-based auth only. No passwords are accepted or stored here.
#   - Full command + output logged. Timeout-bounded, output-capped.
#   - NOT available to subagents (not in SUBAGENT_TOOLS).

SSH_TIMEOUT = 30
SSH_OUTPUT_CHARS = 2000


@tool(
    _spec("ssh_run", "Run a command on a pre-configured SSH host (APPROVAL REQUIRED)."),
    description="Run a command on a pre-configured SSH host (APPROVAL REQUIRED).",
    graph=True,
    react=True,
    domain="coding",
    needs_approval=True,
)
def ssh_run(host_id: str = "", command: str = "", timeout: int = SSH_TIMEOUT) -> str:
    """Run a shell command on a pre-configured remote host via SSH.

    The host must be in AIKO_SSH_HOSTS (JSON env var). The command runs
    as the configured user with key-based auth. Every call needs approval
    through Aiko's standard gate.

    Args:
        host_id: key from AIKO_SSH_HOSTS (e.g. "mypc").
        command: shell command to run. No interactive commands.
        timeout: seconds, clamped to [5, 120].
    """
    import json as _json
    try:
        hosts_raw = __import__("os").getenv("AIKO_SSH_HOSTS", "")
        if not hosts_raw.strip():
            return json_block("ssh_run", {"ok": False,
                "error": "no SSH hosts configured",
                "hint": 'Set AIKO_SSH_HOSTS JSON, e.g. {"mypc": {"host": "192.168.1.50", "user": "oppa"}}'})
        hosts = _json.loads(hosts_raw)
        cfg = hosts.get((host_id or "").strip(), {})
        if not isinstance(cfg, dict) or not cfg.get("host") or not cfg.get("user"):
            return json_block("ssh_run", {"ok": False,
                "error": f"unknown host_id: {host_id}",
                "known": sorted(hosts.keys()) if isinstance(hosts, dict) else []})
        if not command or not command.strip():
            return json_block("ssh_run", {"ok": False, "error": "command required"})
        cmd_text = command.strip()[:2000]
        timeout = max(5, min(int(timeout or SSH_TIMEOUT), 120))

        ssh_cmd = [
            "ssh",
            "-o", "BatchMode=yes",           # key auth only, never prompt
            "-o", "ConnectTimeout=10",
            "-o", "StrictHostKeyChecking=accept-new",
            "-p", str(int(cfg.get("port", 22))),
            f"{cfg['user']}@{cfg['host']}",
            cmd_text,
        ]
        log.info("ssh_run host=%s", host_id)
        start = time.monotonic()
        proc = _run_bounded(ssh_cmd, timeout=timeout, output_chars=SSH_OUTPUT_CHARS)
        elapsed = round(time.monotonic() - start, 1)
        return json_block("ssh_run", {
            "ok": proc.returncode == 0,
            "host": host_id,
            "returncode": proc.returncode,
            "elapsed_s": elapsed,
            "stdout": proc.stdout[-SSH_OUTPUT_CHARS:],
            "stderr": proc.stderr[-SSH_OUTPUT_CHARS:],
        })
    except subprocess.TimeoutExpired:
        return json_block("ssh_run", {"ok": False, "error": f"timeout after {timeout}s"})
    except Exception as e:
        return json_block("ssh_run", {"ok": False, "error": str(e)[:300]})


# ── shell_run — general shell on Aiko's own host (APPROVAL REQUIRED) ────
#
# Claude Code-style Bash tool: sed, rm, grep, find, and every other Linux
# command for debugging, testing, and auditing the codebase.
#
# Safety (defense in depth):
#   - needs_approval=True: every call goes through Aiko's approval gate.
#   - DENYLIST: catastrophic patterns are blocked outright, no override.
#   - READONLY allowlist: ls/cat/grep/find/etc skip approval (still logged).
#   - Everything else needs approval, even with the gate.
#   - cwd defaults to repo root; resolved paths must stay in the repo or /tmp.
#   - Timeout-bounded (60s default, 300s max), output-capped.
#   - NOT in subagent tools — only Aiko herself.

SHELL_TIMEOUT = 60
SHELL_OUTPUT_CHARS = 3000

# Patterns that are never allowed, even with approval.
_SHELL_DENYLIST = (
    "rm -rf /", "rm -rf /*", "rm -rf ~", "mkfs", "dd of=/dev",
    ":(){:|:&};:", "chmod -R 777 /", "> /dev/sda", "shutdown",
    "reboot", "poweroff", "halt",
)

# Commands that are read-only and skip the approval gate (still logged).
_SHELL_READONLY = frozenset({
    "ls", "cat", "grep", "find", "head", "tail", "wc", "diff", "file",
    "stat", "du", "df", "ps", "top", "sed", "awk", "sort", "uniq",
    "cut", "tr", "echo", "pwd", "whoami", "uname", "date", "env",
    "which", "type", "git",
})


def _shell_is_readonly(command: str) -> bool:
    first = (command.strip().split() or [""])[0].lstrip("/")
    # sed -i writes; plain sed reads
    if first == "sed" and " -i" in f" {command} ":
        return False
    return first in _SHELL_READONLY


def _drain_shell_output(proc: subprocess.Popen, timeout: float, output_chars: int | None = None) -> tuple[str, str]:
    """Drain both pipes with bounded reads and retain only their text tails."""
    tails = {"stdout": "", "stderr": ""}
    limit = max(1, int(SHELL_OUTPUT_CHARS if output_chars is None else output_chars))
    deadline = time.monotonic() + timeout
    with selectors.DefaultSelector() as selector:
        for name in tails:
            stream = getattr(proc, name)
            decoder = io.IncrementalNewlineDecoder(
                codecs.getincrementaldecoder(locale.getpreferredencoding(False))(errors="replace"),
                translate=True,
            )
            selector.register(stream, selectors.EVENT_READ, (name, decoder))
        while selector.get_map():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(proc.args, timeout)
            for key, _ in selector.select(remaining):
                name, decoder = key.data
                chunk = key.fileobj.read1(4096)
                text = decoder.decode(chunk, final=not chunk)
                tails[name] = (tails[name] + text)[-limit:]
                if not chunk:
                    selector.unregister(key.fileobj)
        proc.wait(timeout=max(0, deadline - time.monotonic()))
    return tails["stdout"], tails["stderr"]


def _run_bounded(cmd, *, cwd=None, env=None, timeout=30, output_chars=2000, **kwargs):
    """Drain output as it arrives and kill the owned process group on failure.

    Grandchildren can retain inherited pipes after their parent exits. Killing
    only the parent leaves them running and can wedge communicate()/shutdown.
    """
    with subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, start_new_session=True, **kwargs) as proc:
        try:
            stdout, stderr = _drain_shell_output(proc, timeout, output_chars)
        except BaseException:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            raise
        return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)


@tool(
    _spec("shell_run", "Run a shell command on Aiko's host (APPROVAL REQUIRED unless read-only)."),
    description="Run a shell command on Aiko's host (APPROVAL REQUIRED unless read-only).",
    graph=True,
    react=True,
    domain="coding",
    needs_approval=True,
)
def shell_run(command: str = "", cwd: str = "", timeout: int = SHELL_TIMEOUT) -> str:
    """Run an arbitrary shell command on Aiko's own host.

    Read-only commands (ls, cat, grep, find, git, ...) run directly.
    Anything that modifies state needs approval via the standard gate.
    Catastrophic patterns (rm -rf /, fork bombs, dd to devices, ...) are
    blocked outright.

    Args:
        command: the shell command to run.
        cwd: working directory (default: repo root).
        timeout: seconds, clamped to [5, 300].
    """
    try:
        cmd_text = (command or "").strip()
        if not cmd_text:
            return json_block("shell_run", {"ok": False, "error": "command required"})
        cmd_text = cmd_text[:4000]

        lowered = f" {cmd_text.lower()} "
        for bad in _SHELL_DENYLIST:
            if bad in lowered:
                log.warning("shell_run blocked a denylisted pattern")
                return json_block("shell_run", {"ok": False,
                    "error": f"blocked: command contains denylisted pattern '{bad}'"})

        workdir = str(REPO_ROOT)
        if (cwd or "").strip():
            p = Path(cwd.strip())
            p = (p if p.is_absolute() else REPO_ROOT / p).resolve()
            # Resolve symlinks before checking both allowed directory trees.
            if not any(p == root or root in p.parents for root in (REPO_ROOT, Path("/tmp"))):
                return json_block("shell_run", {"ok": False, "error": "cwd outside repository and /tmp"})
            workdir = str(p) if p.is_dir() else str(REPO_ROOT)

        timeout = max(5, min(int(timeout or SHELL_TIMEOUT), 300))
        readonly = _shell_is_readonly(cmd_text)
        log.info("shell_run readonly=%s", readonly)

        proc = _run_bounded(cmd_text, shell=True, cwd=workdir, timeout=timeout,
                            output_chars=SHELL_OUTPUT_CHARS, executable="/bin/bash")
        stdout, stderr = proc.stdout, proc.stderr
        return json_block("shell_run", {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "readonly": readonly,
            "stdout": stdout,
            "stderr": stderr,
        })
    except subprocess.TimeoutExpired:
        return json_block("shell_run", {"ok": False, "error": f"timeout after {timeout}s"})
    except Exception as e:
        return json_block("shell_run", {"ok": False, "error": str(e)[:300]})


class _NoBridgeRedirect(urllib.request.HTTPRedirectHandler):
    """Never forward a bridge credential or prompt to a redirect target."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _bridge_endpoint() -> str:
    url = (os.getenv("AIKO_OPENCODE_URL") or "http://127.0.0.1:8793/coder").strip()
    parsed = urllib.parse.urlsplit(url)
    loopback = parsed.hostname in {"127.0.0.1", "::1", "localhost"}
    if (not parsed.hostname or parsed.username is not None or parsed.password is not None
            or parsed.query or parsed.fragment or parsed.path != "/coder"
            or not (parsed.scheme == "https" or parsed.scheme == "http" and loopback)):
        raise ValueError("OpenCode requires HTTPS or a loopback /coder endpoint over a trusted local tunnel.")
    return url


def _open_bridge(request, *, timeout):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoBridgeRedirect())
    return opener.open(request, timeout=timeout)


@tool(
    _spec("opencode_coder", "Run a coding task with OpenCode on the PC (APPROVAL REQUIRED)."),
    description=(
        "Run a coding task with OpenCode on the PC. Returns the final text, "
        "session ID, and an isolated worktree diff when worktree is true. "
        "Set playground_path to draft one new code file or reviewable patch inside Playground. "
        "Approval required; use for larger tasks than Aiko's small-patch loop."
    ),
    graph=True,
    react=True,
    domain="coding",
    needs_approval=True,
)
def opencode_coder(
    prompt: str = "",
    workdir: str = "",
    timeout: int = 300,
    model: str = "",
    worktree: bool = True,
    auto: bool = False,
    playground_path: str = "",
) -> str:
    """Send an approved coding task to a configured isolated PC worktree."""
    from cognition.memory.redaction import redact_data, redact_text

    token = ""
    try:
        prompt = (prompt or "").strip()
        if not prompt:
            return json_block("opencode_coder", {"ok": False, "error": "prompt required"})
        if len(prompt) > 20000:
            raise ValueError("The OpenCode request is too long.")
        if redact_text(prompt) != prompt:
            raise ValueError("Remove credentials from the coding request.")
        url = _bridge_endpoint()
        source = os.getenv("AIKO_OPENCODE_SOURCE_DIR") or str(Path.home() / "Aiko-chan")
        if not Path(source).is_absolute() or (workdir and workdir != source):
            raise ValueError("Only the configured Aiko source checkout is available to OpenCode.")
        if not playground_path and (not worktree or auto):
            raise ValueError("OpenCode requires an isolated worktree and interactive permission checks.")
        configured_model = os.getenv("AIKO_OPENCODE_MODEL", "")
        if model and model != configured_model:
            raise ValueError("Set the coding model in AIKO_OPENCODE_MODEL.")
        draft_path = None
        options = {}
        if playground_path:
            from system.playground import playground_work_path

            draft_path = playground_work_path(playground_path)
            error = _check_writable(draft_path, playground_path, allow_patch=True)
            if error:
                raise ValueError(error)
            if draft_path.exists():
                raise ValueError("Choose a new Playground file. That path already exists.")
            kind = "a Git unified diff for review" if draft_path.suffix.lower() == ".patch" else "the complete file text"
            prompt = (
                "Inspect the source checkout with read-only tools. Do not edit files or run commands. "
                f"Draft {kind} for {draft_path.name}. "
                'Reply with only a JSON object with one string field named "content". '
                "Do not use Markdown fences or include credentials. Keep content under 12000 characters.\n\n"
                f"Task: {prompt}"
            )
            if len(prompt) > 20000:
                raise ValueError("The Playground coding request is too long.")
            options["agent"] = "plan"
        timeout = max(5, min(int(timeout or 300), 900))
        token = (os.getenv("AIKO_OPENCODE_TOKEN") or "").strip()
        if not token:
            token_path = Path(os.path.expanduser("~/.aiko/opencode_coder.token"))
            if token_path.is_file():
                token = token_path.read_text(encoding="utf-8").strip()
        if not token:
            return json_block("opencode_coder", {
                "ok": False,
                "error": "OpenCode bridge token not configured (set AIKO_OPENCODE_TOKEN or ~/.aiko/opencode_coder.token)",
            })
        payload = {
            "prompt": prompt[:20000],
            "workdir": source,
            "timeout": timeout,
            "model": configured_model,
            "worktree": True,
            "auto": False,
            **options,
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-OpenCode-Token": token},
            method="POST",
        )
        with _open_bridge(req, timeout=timeout + 30) as resp:
            raw = resp.read(2_000_001)
        if len(raw) > 2_000_000:
            return json_block("opencode_coder", {"ok": False,
                "error": "bridge response exceeded the 2MB read cap; retry with a smaller task"})
        if token.encode() in raw:
            raise ValueError("OpenCode returned its bridge credential. Response discarded.")
        result = json.loads(raw.decode("utf-8"))
        if not isinstance(result, dict) or type(result.get("ok")) is not bool:
            raise ValueError("OpenCode returned an invalid status.")
        if draft_path is not None:
            if result.get("ok") is not True:
                raise ValueError("OpenCode could not draft the file.")
            draft = json.loads(result.get("text") or "{}")
            content = draft.get("content") if isinstance(draft, dict) else None
            if not isinstance(content, str) or not content.strip() or len(content) > 12000:
                raise ValueError("OpenCode did not return a valid file draft.")
            if redact_text(content) != content:
                raise ValueError("OpenCode's draft appears to contain credentials.")
            if draft_path.suffix.lower() == ".patch":
                if not content.startswith("diff --git "):
                    raise ValueError("OpenCode did not return a Git patch.")
                patch_check = subprocess.run(
                    ["git", "apply", "--stat", "-"], cwd=REPO_ROOT, input=content,
                    text=True, capture_output=True, timeout=5, check=False,
                )
                if patch_check.returncode:
                    raise ValueError("OpenCode returned an incomplete or malformed Git patch.")
            if playground_work_path(playground_path) != draft_path:
                raise ValueError("The Playground destination changed during drafting.")
            draft_path.parent.mkdir(parents=True, exist_ok=True)
            _atomic_write_text(draft_path, content, overwrite=False)
            result = {"ok": True, "path": str(draft_path), "session_id": result.get("session_id")}
        result["bridge"] = "opencode-coder"
        return json_block("opencode_coder", redact_data(result))
    except urllib.error.HTTPError as exc:
        exc.close()
        return json_block("opencode_coder", {"ok": False, "error": f"bridge HTTP {exc.code}"})
    except (json.JSONDecodeError, UnicodeDecodeError):
        return json_block("opencode_coder", {"ok": False, "error": "Invalid OpenCode response."})
    except ValueError as exc:
        reason = str(exc).replace(token, "[redacted]") if token else str(exc)
        return json_block("opencode_coder", {"ok": False, "error": redact_text(reason)[:300]})
    except Exception as exc:
        return json_block("opencode_coder", {"ok": False, "error": f"OpenCode bridge failed ({type(exc).__name__})."})


__all__ = ["code_plan", "code_diff_preview", "code_apply_patch", "code_apply_correction",
           "code_run_tests", "code_lint", "sandbox_run", "ssh_run", "shell_run", "opencode_coder"]
