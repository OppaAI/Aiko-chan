"""Small-model routing and live tool schema contracts."""
from unittest.mock import Mock

import numpy as np
import pytest

from agentic import agentic as agent
from agentic import capability
from agentic.registry import PROTECTED_TOOLS, TOOLS, ToolRegistry, registry


@pytest.mark.parametrize(("request_text", "required"), [
    ("Write a Python script in my playground", {"repo_write_file", "sandbox_run", "code_apply_patch"}),
    ("Convert 50 km to miles", {"unit_convert"}),
    ("Translate this and send it via Telegram", {"text_translate", "telegram_send"}),
    ("Get the weather forecast for Tokyo", {"adaptive_search"}),
    ("List running processes", {"process_top"}),
    ("Delegate to agents", {"needle_team_run"}),
])
def test_targeted_small_model_toolsets(request_text, required, monkeypatch):
    monkeypatch.setattr(capability, "_get_trigger_embedding", lambda *a: np.array([0., 1.]))
    embedder = Mock()
    embedder.embed_query.return_value = [1., 0.]
    all_tools = agent.tool_schemas()
    for backend in (None, embedder):
        matched = capability.match_capabilities(request_text, embedder=backend)
        schemas = capability.filtered_tool_schemas(all_tools, matched)
        names = {s["function"]["name"] for s in schemas}
        assert required <= names
        assert len(names) < len(all_tools) / 2
        if "social" not in matched:
            assert not names.intersection({"discord_send", "telegram_send", "email_send"})


@pytest.mark.parametrize(("tool", "args"), [
    ("repo_write_file", {"relative_path", "content"}),
    ("sandbox_run", {"relative_path"}),
    ("code_apply_patch", {"relative_path", "old_text", "new_text"}),
    ("text_translate", {"text", "target"}),
    ("unit_convert", {"value", "from_unit", "to_unit"}),
    ("email_send", {"body"}),
    ("telegram_send", {"message"}),
    ("needle_team_run", {"task"}),
])
def test_schema_matches_runtime_validation(tool, args):
    parameters = registry.get(tool).to_openai_schema()["function"]["parameters"]
    assert set(parameters["required"]) == args
    assert args <= parameters["properties"].keys()
    assert agent._validate_args(tool, {}).error_type == "missing_args"


def test_required_replacement_may_be_empty():
    args = {"relative_path": "test.py", "old_text": "remove", "new_text": ""}
    assert agent._validate_args("code_apply_patch", args) is None
    del args["new_text"]
    assert agent._validate_args("code_apply_patch", args).error_type == "missing_args"


def test_schemas_do_not_leak_mutations_and_approvals_survive_reregistration():
    for tool in ("repo_read_file", "sandbox_run"):
        spec = registry.get(tool)
        spec.to_openai_schema()["function"]["parameters"]["properties"].clear()
        assert "relative_path" in spec.to_openai_schema()["function"]["parameters"]["properties"]
    local = ToolRegistry()
    for tool in PROTECTED_TOOLS:
        assert local.register(tool, "test").needs_approval
        assert TOOLS[tool].needs_approval
        # Workflow-specific tools are registered lazily.
        if registry.get(tool) is not None:
            assert registry.get(tool).needs_approval


@pytest.mark.parametrize(("question", "required"), [
    ("convert 50 km to miles", {"unit_convert"}),
    ("schedule a reminder for tomorrow", {"schedule_reminder"}),
    ("write a Python script in the Playground", {"repo_read_file", "repo_write_file", "sandbox_run"}),
    ("translate and send by email", {"email_send", "text_translate"}),
    ("Use OpenCode in my Playground", {"opencode_coder"}),
    ("look up weather", {"adaptive_search"}),
    ("What is happening?", {"final_answer"}),
])
def test_small_menu_is_bounded_and_task_relevant(question, required):
    import json
    from agentic.tool_menu import permitted_menu, select_tools
    schemas = capability.filtered_tool_schemas(agent.tool_schemas(), capability.match_capabilities(question))
    allowed = permitted_menu(schemas, question)
    tools = select_tools(allowed, question)
    names = {s["function"]["name"] for s in tools}
    assert required <= names
    assert "final_answer" in names
    assert "pass_gen" not in names
    assert len(json.dumps(tools)) <= 5100 and len(tools) <= 12
    if "OpenCode" not in question:
        assert "opencode_coder" not in {s["function"]["name"] for s in select_tools(allowed, "opencode_coder")}


@pytest.mark.parametrize("question", ["Use the playground", "Don't use OpenCode", "without using OpenCode"])
def test_no_unrequested_pc_handoff(question):
    from agentic.tool_menu import permitted_menu
    assert "opencode_coder" not in {s["function"]["name"] for s in permitted_menu(agent.tool_schemas(), question)}


@pytest.mark.parametrize(("value", "source", "destination", "expected"), [
    (50, "km", "miles", 31.06856), (32, "degrees Fahrenheit", "°C", 0),
    (1, "week", "hours", 168), (3, "litres", "ml", 3000),
    (2, "mebibytes", "KiB", 2048), (8, "bits", "bytes", 1), (1, "B", "b", 8),
])
def test_natural_units(value, source, destination, expected):
    import json
    from agentic.toolkit.it_ops import unit_convert
    result = json.loads(unit_convert(value, source, destination).split("\n", 1)[1])
    assert result["ok"] and result["result"] == pytest.approx(expected)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), True, -300])
def test_impossible_conversions_are_failures(value):
    from agentic.outcomes import tool_outcome
    from agentic.toolkit.it_ops import unit_convert
    assert not tool_outcome(unit_convert(value, "c", "kelvin")).ok
