"""Declarative skill layer: small, repo-owned recipes over Aiko's tools.

A skill is a directory under skills/<name>/ containing a skill.yaml manifest:

    name: jetson_health_check
    description: One-shot Jetson health snapshot (CPU/RAM, top processes, big files).
    when_to_use: Ask for a health check, or before debugging performance problems.
    inputs:
      directory: {type: string, description: Repo-relative dir for disk_large_files}
    policy:
      approval: false   # true -> calling the skill needs interactive approval
      timeout_s: 45     # soft per-step timeout
    steps:
      - tool: sys_health
      - tool: process_top
        args: {limit: 8, sort_by: ram}
      - tool: disk_large_files
        args: {directory: logs, limit: 8}

Every manifest registers one tool named skill_<name> so the model can call it
directly; skills_list browses the catalog. Steps run real registered tools in
process (no subprocess, no LLM). $input.<key> and $last are substituted into
step args before each call. Skills are data, not code: adding one requires no
Python change, and per-skill approval reuses the standard agentic approval
gate (needs_approval), so interactive confirmation behaves like any other
protected tool.
"""
from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any, Callable

from system.log import get_logger
from agentic.registry import registry, tool

log = get_logger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
SKILLS_DIR = REPO_ROOT / "skills"
MAX_STEPS = 8
DEFAULT_TIMEOUT_S = 60.0
_INPUT_KEY_RE = re.compile(r"\$input\.([A-Za-z_][A-Za-z0-9_]*)")

_CACHED_MANIFESTS: list[dict] | None = None


def json_block(tool: str, payload: dict) -> str:
    return json.dumps({"tool": tool, **payload}, ensure_ascii=False, default=str)


def discover_skills(directory: Path | None = None) -> list[dict]:
    """Load and validate every skills/<name>/skill.yaml, sorted by name.

    Invalid manifests are logged and skipped so one bad file cannot break
    tool registration at import time.
    """
    base = Path(directory) if directory else SKILLS_DIR
    manifests: list[dict] = []
    if not base.is_dir():
        return manifests
    import yaml

    for manifest_path in sorted(base.glob("*/skill.yaml")):
        skill_dir = manifest_path.parent
        try:
            data = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
        except Exception as exc:
            log.warning("skill manifest %s is not valid YAML: %s", manifest_path, exc)
            continue
        if not isinstance(data, dict):
            log.warning("skill manifest %s must be a mapping", manifest_path)
            continue
        name = str(data.get("name") or skill_dir.name).strip()
        steps = data.get("steps") or []
        if not isinstance(steps, list) or not steps:
            log.warning("skill %s: manifest needs a non-empty 'steps' list", name)
            continue
        if len(steps) > MAX_STEPS:
            log.warning("skill %s: %d steps exceeds MAX_STEPS=%d — truncating", name, len(steps), MAX_STEPS)
            steps = steps[:MAX_STEPS]
        manifests.append(
            {
                "name": name,
                "dir": skill_dir.name,
                "description": str(data.get("description", "")).strip(),
                "when_to_use": str(data.get("when_to_use", "")).strip(),
                "inputs": data.get("inputs") or {},
                "policy": data.get("policy") or {},
                "steps": steps,
            }
        )
    return manifests


def _coerce(value: Any, schema: Any) -> Any:
    """Coerce one declared input to its manifest type (LLM JSON is strings)."""
    want = schema.get("type") if isinstance(schema, dict) else None
    try:
        if want == "integer":
            return int(value)
        if want == "number":
            return float(value)
        if want == "boolean":
            if isinstance(value, bool):
                return value
            return str(value).strip().lower() in {"1", "true", "yes", "on"}
    except (TypeError, ValueError):
        return value
    return value


def _substitute(value: Any, ctx: dict) -> Any:
    """Replace $input.<key> and $last placeholders in step args."""
    if isinstance(value, str):
        text = value
        if text == "$last":
            return ctx.get("last")
        match = _INPUT_KEY_RE.fullmatch(text)
        if match:
            return ctx["input"].get(match.group(1))
        return _INPUT_KEY_RE.sub(lambda m: str(ctx["input"].get(m.group(1), "")), text)
    if isinstance(value, dict):
        return {k: _substitute(v, ctx) for k, v in value.items()}
    if isinstance(value, list):
        return [_substitute(v, ctx) for v in value]
    return value


def _run_step(handler: Callable[..., Any], args: dict, timeout_s: float) -> tuple[bool, Any]:
    """Run one tool step with a soft timeout. Daemon thread: a hung handler
    is abandoned (logged), never allowed to block the skill run forever."""
    result: dict[str, Any] = {}

    def target() -> None:
        try:
            result["value"] = handler(**args)
        except TypeError as exc:
            result["error"] = f"bad arguments for step: {exc}"
        except Exception as exc:
            result["error"] = str(exc)[:300]

    thread = threading.Thread(target=target, daemon=True, name="aiko-skill-step")
    thread.start()
    thread.join(timeout=max(1.0, float(timeout_s)))
    if thread.is_alive():
        return False, f"step timed out after {timeout_s}s"
    if "error" in result:
        return False, result["error"]
    return True, result.get("value", "")


def _step_summary(value: Any, limit: int = 400) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return text[:limit]


def run_skill_manifest(
    manifest: dict,
    args: dict | None,
    lookup: Callable[[str], Callable[..., Any] | None],
) -> str:
    """Execute one manifest's steps in order. lookup() resolves tool handlers
    (injected so tests can pass a fake registry)."""
    name = manifest["name"]
    policy = manifest.get("policy") or {}
    timeout_s = float(policy.get("timeout_s") or DEFAULT_TIMEOUT_S)
    inputs = dict(args or {})
    declared = manifest.get("inputs") or {}
    for key, schema in declared.items():
        if key in inputs:
            inputs[key] = _coerce(inputs[key], schema)

    ctx: dict = {"input": inputs, "last": None}
    step_reports: list[dict] = []
    for index, step in enumerate(manifest["steps"], start=1):
        tool_name = str((step or {}).get("tool", "")).strip()
        if not tool_name:
            return json_block(f"skill_{name}", {"ok": False, "error": f"step {index} has no 'tool'"})
        handler = lookup(tool_name)
        if handler is None:
            return json_block(
                f"skill_{name}",
                {"ok": False, "error": f"step {index}: tool '{tool_name}' is not registered"},
            )
        raw_args = _substitute((step or {}).get("args") or {}, ctx)
        if not isinstance(raw_args, dict):
            return json_block(f"skill_{name}", {"ok": False, "error": f"step {index}: args must be a mapping"})
        ok, value = _run_step(handler, raw_args, timeout_s)
        step_reports.append(
            {"tool": tool_name, "ok": ok, "summary": _step_summary(value) if ok else str(value)}
        )
        if not ok:
            return json_block(
                f"skill_{name}",
                {"ok": False, "error": str(value), "steps": step_reports, "completed": index - 1},
            )
        ctx["last"] = value
    return json_block(
        f"skill_{name}",
        {"ok": True, "steps": step_reports, "result": _step_summary(ctx["last"], limit=4000)},
    )


def _registry_lookup(name: str) -> Callable[..., Any] | None:
    spec = registry.get(name)
    return spec.handler if spec else None


def _make_runner(manifest: dict) -> Callable[..., str]:
    def _run(**kwargs: Any) -> str:
        return run_skill_manifest(manifest, kwargs, _registry_lookup)

    _run.__name__ = f"run_skill_{manifest['name']}"
    return _run


def _skill_props(manifest: dict) -> tuple[dict, list[str]]:
    props: dict[str, Any] = {}
    required: list[str] = []
    for key, schema in (manifest.get("inputs") or {}).items():
        if isinstance(schema, dict):
            props[key] = {
                "type": schema.get("type", "string"),
                "description": str(schema.get("description", "")),
            }
            if schema.get("required"):
                required.append(key)
        else:
            props[key] = {"type": "string", "description": str(schema)}
    return props, required


_registered: set[str] = set()


def register_skill_tools(directory: Path | None = None) -> int:
    """Register one skill_<name> tool per valid manifest. Re-runnable."""
    global _CACHED_MANIFESTS
    manifests = discover_skills(directory)
    if directory is None:
        _CACHED_MANIFESTS = manifests
    count = 0
    for manifest in manifests:
        tool_name = f"skill_{manifest['name']}"
        props, required = _skill_props(manifest)
        description = manifest["description"] or f"Run the {manifest['name']} skill."
        when = manifest["when_to_use"]
        if when:
            description = f"{description} Use when: {when}"
        registry.register(
            name=tool_name,
            description=description[:500],
            handler=_make_runner(manifest),
            props=props,
            required=required,
            domain="skills",
            scope=str((manifest.get("policy") or {}).get("scope", "local")),
            react=True,
            graph=False,
            wiki=False,
            skill=True,
            needs_approval=bool((manifest.get("policy") or {}).get("approval", False)),
        )
        _registered.add(tool_name)
        count += 1
    return count


@tool(
    "skills_list",
    "List available skills (declarative tool recipes under skills/). No action runs.",
    props={},
    domain="skills",
    scope="local",
    skill=True,
)
def skills_list() -> str:
    try:
        manifests = discover_skills()
        entries = [
            {
                "name": m["name"],
                "tool": f"skill_{m['name']}",
                "description": m["description"],
                "when_to_use": m["when_to_use"],
                "steps": [str((s or {}).get("tool", "")) for s in m["steps"]],
                "needs_approval": bool((m.get("policy") or {}).get("approval", False)),
            }
            for m in manifests
        ]
        return json_block("skills_list", {"ok": True, "count": len(entries), "skills": entries})
    except Exception as exc:
        log.warning("skills_list failed: %s", exc)
        return json_block("skills_list", {"ok": False, "error": str(exc)[:300]})


def register_default_skills() -> int:
    """Register every repo manifest. Called once from agentic.tools import."""
    try:
        return register_skill_tools()
    except Exception:
        log.exception("skill tool registration failed")
        return 0
