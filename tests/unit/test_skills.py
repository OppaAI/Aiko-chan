"""Unit tests for the declarative skill layer (agentic/toolkit/skills.py)."""
from __future__ import annotations

import json
import time

import pytest

from agentic.toolkit import skills
from agentic.toolkit.skills import (
    discover_skills,
    register_skill_tools,
    run_skill_manifest,
)


VALID = {
    "name": "zz_test_skill",
    "description": "Test skill.",
    "when_to_use": "Testing.",
    "inputs": {"topic": {"type": "string", "description": "topic"}},
    "policy": {"approval": False, "timeout_s": 5},
    "steps": [
        {"tool": "echo_tool", "args": {"q": "$input.topic"}},
        {"tool": "upper_tool"},
    ],
}


@pytest.fixture()
def skill_dir(tmp_path):
    base = tmp_path / "skills"
    (base / "zz_test_skill").mkdir(parents=True)
    import yaml

    (base / "zz_test_skill" / "skill.yaml").write_text(yaml.safe_dump(VALID), encoding="utf-8")
    (base / "zz_broken").mkdir()
    (base / "zz_broken" / "skill.yaml").write_text("steps: []\n", encoding="utf-8")
    (base / "zz_badyaml").mkdir()
    (base / "zz_badyaml" / "skill.yaml").write_text("a: [unclosed\n", encoding="utf-8")
    return base


def _lookup(handlers):
    return lambda name: handlers.get(name)


def test_discover_skips_invalid_but_keeps_valid(skill_dir):
    manifests = discover_skills(skill_dir)
    names = [m["name"] for m in manifests]
    assert names == ["zz_test_skill"], names
    assert manifests[0]["policy"]["timeout_s"] == 5


def test_run_chain_with_substitution():
    manifest = dict(VALID)
    seen = {}

    def echo_tool(q=""):
        seen["q"] = q
        return f"echo:{q}"

    def upper_tool():
        return seen["q"].upper()

    handlers = {"echo_tool": echo_tool, "upper_tool": upper_tool}
    out = run_skill_manifest(manifest, {"topic": "jets on"}, _lookup(handlers))
    data = json.loads(out)
    assert data["ok"] is True
    assert seen["q"] == "jets on"
    assert data["result"] == "JETS ON"
    assert [s["tool"] for s in data["steps"]] == ["echo_tool", "upper_tool"]


def test_run_failure_midway_reports_completed():
    manifest = dict(VALID)

    def boom(q=""):
        raise RuntimeError("kaboom")

    handlers = {"echo_tool": boom, "upper_tool": lambda: "x"}
    out = run_skill_manifest(manifest, {"topic": "t"}, _lookup(handlers))
    data = json.loads(out)
    assert data["ok"] is False
    assert "kaboom" in data["error"]
    assert data["completed"] == 0


def test_run_missing_tool_aborts():
    manifest = dict(VALID)
    out = run_skill_manifest(manifest, {"topic": "t"}, _lookup({}))
    data = json.loads(out)
    assert data["ok"] is False
    assert "not registered" in data["error"]


def test_step_timeout():
    manifest = json.loads(json.dumps(VALID))
    manifest["policy"]["timeout_s"] = 1.0

    def slow():
        time.sleep(1.3)

    handlers = {"echo_tool": lambda q="": "ok", "upper_tool": slow}
    out = run_skill_manifest(manifest, {"topic": "t"}, _lookup(handlers))
    data = json.loads(out)
    assert data["ok"] is False
    assert "timed out" in data["error"]
    assert data["completed"] == 1


def test_integer_coercion():
    manifest = json.loads(json.dumps(VALID))
    manifest["inputs"] = {"limit": {"type": "integer", "description": "n"}}
    manifest["steps"] = [{"tool": "take", "args": {"n": "$input.limit"}}]
    seen = {}

    def take(n=0):
        seen["n"] = n
        return "ok"

    run_skill_manifest(manifest, {"limit": "7"}, _lookup({"take": take}))
    assert seen["n"] == 7


def test_register_skill_tools_registers_schema_and_approval(skill_dir):
    from agentic.registry import registry

    try:
        count = register_skill_tools(skill_dir)
        assert count == 1
        spec = registry.get("skill_zz_test_skill")
        assert spec is not None
        assert spec.skill is True
        assert spec.needs_approval is False
        assert spec.props["topic"]["type"] == "string"
    finally:
        registry._tools.pop("skill_zz_test_skill", None)


def test_approval_policy_propagates(tmp_path):
    from agentic.registry import registry

    import yaml

    gated = json.loads(json.dumps(VALID))
    gated["name"] = "zz_gated_skill"
    gated["policy"] = {"approval": True}
    base = tmp_path / "skills" / "zz_gated_skill"
    base.mkdir(parents=True)
    (base / "skill.yaml").write_text(yaml.safe_dump(gated), encoding="utf-8")
    try:
        register_skill_tools(tmp_path / "skills")
        assert registry.get("skill_zz_gated_skill").needs_approval is True
    finally:
        registry._tools.pop("skill_zz_gated_skill", None)


def test_repo_skills_discoverable():
    """The repo ships two starter skills; both must validate."""
    manifests = discover_skills()
    names = {m["name"] for m in manifests}
    assert {"jetson_health_check", "web_research_brief"} <= names


def test_skills_list_tool_shape():
    out = skills.skills_list()
    data = json.loads(out)
    assert data["ok"] is True
    assert any(s["name"] == "jetson_health_check" for s in data["skills"])
