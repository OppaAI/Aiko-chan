"""Regression tests for the unfixed CodeRabbit findings from PR #330."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from agentic import agentic as ag
from agentic.capability import match_capabilities, resolve_handoff
from agentic.quick_tasks import local_request, run_local
from agentic.toolkit import self_improve as src
from agentic.toolkit.tables import csv_summary
from cognition.attention import EdgeCognitiveState
from cognition.reflection import conversation_cue


def payload(text):
    return json.loads(text.split("\n", 1)[1])


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    root = tmp_path / "workspace"
    root.mkdir()
    monkeypatch.setenv("WORKSPACE_ROOT", str(root))
    monkeypatch.setenv("USER_SPACE_ROOT", str(tmp_path / "users"))
    return root


def test_spreadsheet_topic_does_not_zero_research_budget():
    caps = match_capabilities(
        "Research the latest spreadsheet software and write a report")
    assert "research" in caps
    assert "everyday" not in caps
    profile = resolve_handoff(caps, default_max_iter=10, default_research_budget=3)
    assert profile.research_budget == 3
    # A local spreadsheet action still routes to everyday.
    assert "everyday" in match_capabilities("Summarize my spreadsheet file")


def test_csv_cr_only_newlines(workspace):
    (workspace / "v.csv").write_bytes(b"v\r1\r2\r")
    report = payload(csv_summary("v.csv", "v"))
    assert report["ok"] and report["rows"] == 2 and report["sum"] == "3"


def test_csv_crlf_and_mixed_newlines(workspace):
    (workspace / "v.csv").write_bytes(b"v\r\n1\n2\r3\r\n")
    report = payload(csv_summary("v.csv", "v"))
    assert report["ok"] and report["rows"] == 3 and report["sum"] == "6"


@pytest.fixture
def repo(tmp_path, monkeypatch):
    root = tmp_path / "source"
    root.mkdir()
    monkeypatch.setattr(src, "REPO_ROOT", root)
    return root


def test_repo_read_cr_only_lines(repo):
    (repo / "a.txt").write_bytes(b"word\r" * 20000)
    text = src.repo_read_file("a.txt", max_chars=10)
    assert text.startswith("word\nword\n")
    assert "failed" not in text


def test_repo_read_page_complete_before_oversized_line(repo):
    (repo / "a.txt").write_text("ok\n" + "x" * 65537 + "\n" + "y" * 9000)
    text = src.repo_read_file("a.txt", max_chars=3)
    assert text.startswith("ok\n")
    assert "truncated at 3" in text
    assert "failed" not in text


def test_reset_feedback_and_support_together():
    state = EdgeCognitiveState()
    state.set_response_preference("feedback_style", "gentle")
    state.set_response_preference("support_style", "listen")
    state.record("Please forget my feedback and support preferences.", "")
    prefs = state.snapshot()["preferences"]
    assert "feedback_style" not in prefs
    assert "support_style" not in prefs


def test_feedback_negation_overrides_and_clears_default():
    stored = {"feedback_style": "challenge"}
    cue = conversation_cue(
        "What do you think of my plan? Do not challenge my assumptions.", stored)
    assert "Test one consequential assumption" not in cue
    cue = conversation_cue(
        "What do you think of my plan? Don't be gentle.", {"feedback_style": "gentle"})
    assert "gently" not in cue
    cue = conversation_cue(
        "What do you think of my plan? Be gentle, don't challenge my assumptions.", stored)
    assert "gently" in cue


def test_dispatcher_failure_is_not_file_content(workspace, monkeypatch):
    (workspace / "note.txt").write_text("[tool error: not really an error]\nhello")
    monkeypatch.setattr(ag, "_gate_tool_call", lambda *a, **kw: None)
    # Extra argument makes the handler bind fail in the dispatcher.
    result = ag.dispatch_tool_checked(
        "read_workspace_file", {"relative_path": "note.txt", "bogus": 1})
    assert not result.ok
    assert result.error_type == "tool_error"
    # A legit file starting with that text still reads successfully.
    result = ag.dispatch_tool_checked(
        "read_workspace_file", {"relative_path": "note.txt"})
    assert result.ok
    assert result.content.startswith("[tool error: not really an error]")


def test_gf_interrupt_keeps_answer_but_skips_note_save(workspace, monkeypatch):
    monkeypatch.setattr(ag, "_gate_tool_call", lambda *a, **kw: None)
    monkeypatch.setattr(
        "cognition.fly_behavior.should_abort_plan", lambda uid=None: True)
    request = local_request(
        'What is 17% of 239.50 and save it as a note titled "Pct"')
    assert request and request.note_title
    reply, success = run_local(SimpleNamespace(_user_id="rowan"), request)
    assert "40.715" in reply
    assert not success
    assert not list(workspace.rglob("*.md"))


def test_goal_source_fingerprint_binds_receipts(tmp_path):
    goal = tmp_path / "work" / "demo"
    goal.mkdir(parents=True)
    (goal / "main.py").write_text("print(1)\n")
    receipts = [{"tool": "sandbox_run", "ok": True,
                 "args": {"relative_path": str(goal / "main.py")}}]
    before = ag._goal_source_fingerprint(tmp_path, receipts)
    assert before and "main.py" in before
    (goal / "CHECKPOINT.md").write_text("done\n")
    assert ag._goal_source_fingerprint(tmp_path, receipts) == before
    (goal / "main.py").write_text("print(2)\n")
    assert ag._goal_source_fingerprint(tmp_path, receipts) != before
