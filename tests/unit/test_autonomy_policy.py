"""Scheduling and one-shot approval use the interactive security boundary."""
import json
from unittest.mock import Mock

import pytest

from agentic import agentic as agent
from agentic.registry import ToolSpec
from agentic.workflows.common.chain import run_chain


@pytest.fixture
def identity(tmp_path, monkeypatch):
    monkeypatch.setattr(agent, "current_user_id", lambda: "owner")
    monkeypatch.setattr(agent, "user_state_dir", lambda uid=None: tmp_path)
    monkeypatch.setattr(agent, "user_workspace_root", lambda uid=None: tmp_path)
    monkeypatch.setattr(agent, "can_approve", lambda uid: uid == "owner")
    monkeypatch.setattr(agent, "_gate_tool_call", lambda *a, **k: None)
    monkeypatch.setattr(agent, "_preference_requires_approval", lambda name: False)
    monkeypatch.setattr(agent, "_append_step_trace", lambda *a, **k: None)
    monkeypatch.setattr("cognition.fly_behavior.gf_global.should_cancel_tools", lambda uid: False)
    state = Mock()
    monkeypatch.setattr("cognition.attention.for_identity", lambda uid: state)
    return state


def test_policy_dispatch_binds_kwargs_and_records_once(identity, monkeypatch):
    def echo(*, text):
        return "[echo]\n" + json.dumps({"ok": True, "value": text})
    spec = ToolSpec("echo", "test", handler=echo, required=["text"])
    monkeypatch.setitem(agent.registry._tools, "echo", spec)
    assert "one" in agent.invoke_registered_tool("echo", {"text": "one"})
    identity.record_tool_outcome.assert_called_once()
    identity.persist.assert_called_once()
    with pytest.raises(RuntimeError, match="missing_args"):
        agent.invoke_registered_tool("echo", {})


@pytest.mark.parametrize("name,args", [
    ("email_send", {"to": "test@example.invalid", "body": "test"}),
    ("repo_write_file", {"relative_path": "test.py", "content": "example"}),
    ("shell_run", {"command": "example"}),
    ("code_run_tests", {"target": "tests/unit"}),
    ("sandbox_run", {"relative_path": "demo.py"}),
    ("opencode_coder", {"prompt": "demo"}),
])
def test_no_implicit_approval_or_orphan_request(identity, monkeypatch, name, args):
    dispatch = Mock()
    persist = Mock()
    monkeypatch.setattr(agent, "dispatch_tool", dispatch)
    monkeypatch.setattr(agent, "_persist_pending_approval", persist)
    with pytest.raises(PermissionError, match="needs_approval"):
        agent.invoke_registered_tool(name, args)
    dispatch.assert_not_called()
    persist.assert_not_called()


def test_schedule_cannot_replace_the_active_identity(identity, monkeypatch):
    for name in ("schedule_job", "schedule_reminder", "list_schedule", "cancel_reminder"):
        assert "user_id" not in agent.registry.get(name).to_openai_schema()["function"]["parameters"]["properties"]
        with pytest.raises(PermissionError, match="identity_scope"):
            agent.invoke_registered_tool(name, {"user_id": "elsewhere"})
    monkeypatch.setattr(agent, "can_approve", lambda uid: False)
    with pytest.raises(PermissionError, match="identity_scope"):
        agent.invoke_registered_tool("schedule_job", {"worker_mode": True})


def test_preference_and_conscience_block_scheduled_action(identity, monkeypatch):
    dispatch = Mock()
    monkeypatch.setattr(agent, "dispatch_tool", dispatch)
    monkeypatch.setattr(agent, "_preference_requires_approval", lambda name: True)
    with pytest.raises(PermissionError, match="needs_approval"):
        agent.invoke_registered_tool("save_note", {"title": "title", "content": "text"})
    monkeypatch.setattr(agent, "_preference_requires_approval", lambda name: False)
    monkeypatch.setattr(agent, "_gate_tool_call", lambda *a, **k: {"status": "conscience_refuse", "decision": "refuse"})
    with pytest.raises(PermissionError, match="conscience"):
        agent.invoke_registered_tool("save_note", {"title": "title", "content": "text"})
    dispatch.assert_not_called()


def test_chain_parses_titled_json_and_stops_enclosing_branch():
    called = []
    def invoke(name, args):
        called.append((name, args))
        if name == "read":
            return '[read]\n{"ok":true,"value":"found"}'
        raise PermissionError("no")
    summary = run_chain([
        {"tool": "read", "as": "r"},
        {"if": {"field": "r.ok", "op": "==", "value": True},
         "then": [{"tool": "denied", "args": {"text": "{r.value}"}}, {"tool": "later"}]},
        {"tool": "after"},
    ], invoke)
    assert not summary["ok"]
    assert called == [("read", {}), ("denied", {"text": "found"})]


def test_protected_approval_requires_an_exact_code_and_current_role(identity, monkeypatch):
    dispatch = Mock(return_value="done")
    monkeypatch.setattr(agent, "dispatch_tool", dispatch)
    ctx = agent.AgentContext(user_id="owner", run_id="run-abcdef")
    result = agent.execute_tool_with_policy("email_send", {"body": "private", "to": "test@example.invalid"},
                                            agent.TaskState("reply"), ctx=ctx)
    review = agent._approval_reply(result)
    assert "test@example.invalid" in review and "private" not in review
    path = agent._pending_approval_path(ctx)
    for reply in ("yes", "continue", "confirm run-abcdef"):
        assert "paused" in agent._maybe_resume_approval(None, reply)
        assert path.exists()
    monkeypatch.setattr(agent, "can_approve", lambda uid: False)
    assert "administrator" in agent._maybe_resume_approval(None, "approve run-abcdef")
    dispatch.assert_not_called()
    monkeypatch.setattr(agent, "can_approve", lambda uid: True)
    assert "done" in agent._maybe_resume_approval(None, "approve run-abcdef")
    assert agent._maybe_resume_approval(None, "approve run-abcdef") is None
    dispatch.assert_called_once()


def test_credential_like_input_never_persisted_for_approval(identity, monkeypatch):
    persist = Mock()
    monkeypatch.setattr(agent, "_persist_pending_approval", persist)
    result = agent.execute_tool_with_policy("shell_run", {"command": "password=secret-example"},
                                             agent.TaskState("test"))
    assert result.error_type == "sensitive_input"
    assert "secret-example" not in result.observation()
    persist.assert_not_called()
