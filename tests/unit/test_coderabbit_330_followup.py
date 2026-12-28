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


# --- Round 2 findings on PR #331 ---

def test_dispatcher_exception_log_is_redacted_without_traceback(monkeypatch, caplog):
    monkeypatch.setattr(ag, "_gate_tool_call", lambda *a, **kw: None)
    secret = "sk-" + "x" * 32
    def boom(name, args, owner=None):
        raise RuntimeError(f"failed with {secret}")
    monkeypatch.setattr(ag, "_dispatch_tool_impl", boom)
    with caplog.at_level("WARNING"):
        result = ag.dispatch_tool_checked("calculate", {"expression": "1+1"})
    assert not result.ok and result.error_type == "tool_error"
    assert secret not in result.content
    assert secret not in caplog.text
    assert "Traceback" not in caplog.text
    assert all(record.exc_info is None for record in caplog.records)


def test_fingerprint_ignores_failed_non_sandbox_receipts(tmp_path):
    goal = tmp_path / "work" / "demo"
    goal.mkdir(parents=True)
    (goal / "main.py").write_text("print(1)\n")
    other = tmp_path / "work" / "other"
    other.mkdir(parents=True)
    (other / "main.py").write_text("print(9)\n")
    receipts = [
        {"tool": "repo_write_file", "ok": False,
         "args": {"relative_path": str(other / "main.py")}},
        {"tool": "sandbox_run", "ok": True,
         "args": {"relative_path": str(goal / "main.py")}},
    ]
    fingerprint = ag._goal_source_fingerprint(tmp_path, receipts)
    assert fingerprint == {"main.py": fingerprint["main.py"]}
    (other / "main.py").write_text("print(10)\n")
    assert ag._goal_source_fingerprint(tmp_path, receipts) == fingerprint
    # A failed sandbox run still establishes the goal (worker_evidence rule).
    receipts[1] = {**receipts[1], "ok": False}
    assert ag._goal_source_fingerprint(tmp_path, receipts) == fingerprint


def test_repo_read_partial_warning_past_scan_budget(repo):
    (repo / "big.txt").write_bytes(b"word\n" * (2 * 1024 * 1024))  # >8 MiB
    text = src.repo_read_file("big.txt", max_chars=10)
    assert text.startswith("word\nword\n")
    assert "[partial read: 8 MiB limit reached]" in text
    assert "use offset=10" in text  # continuation stays inside offset guard


def test_repo_read_no_offset_hint_past_guard(repo):
    (repo / "big.txt").write_bytes(b"word\n" * (2 * 1024 * 1024))
    offset = 8 * 1024 * 1024 - 5
    text = src.repo_read_file("big.txt", max_chars=10, offset=offset)
    assert "[partial read: 8 MiB limit reached]" in text
    assert f"use offset={offset + 10}" not in text


def test_compound_csv_request_keeps_everyday_and_social():
    from agentic.capability import filtered_tool_schemas
    caps = match_capabilities(
        "Total the amount column in sales.csv and email it to me")
    assert "everyday" in caps and "social" in caps
    schemas = [{"function": {"name": name}} for name in
               ("csv_summary", "send_email", "adaptive_search")]
    kept = {s["function"]["name"] for s in filtered_tool_schemas(schemas, caps)}
    assert "csv_summary" in kept
    # Bare topic words still do not select everyday.
    assert "everyday" not in match_capabilities(
        "Research the latest spreadsheet software and write a report")
    assert "everyday" not in match_capabilities(
        "Research csv parsers and write a report")


def test_gf_interrupt_uid_falls_back_to_current_user(workspace, monkeypatch):
    monkeypatch.setattr(ag, "_gate_tool_call", lambda *a, **kw: None)
    seen = {}
    def abort(uid=None):
        seen["uid"] = uid
        return uid == "rowan"
    monkeypatch.setattr("cognition.fly_behavior.should_abort_plan", abort)
    monkeypatch.setattr("system.userspace.current_user_id", lambda: "rowan")
    request = local_request(
        'What is 17% of 239.50 and save it as a note titled "Pct"')
    # Owner carries no user_id/_user_id at all.
    reply, success = run_local(SimpleNamespace(), request)
    assert seen["uid"] == "rowan"
    assert "40.715" in reply and not success
    assert not list(workspace.rglob("*.md"))


def test_category_style_reset_preserves_other_preferences():
    state = EdgeCognitiveState()
    state.set_response_preference("feedback_style", "gentle")
    state.set_response_preference("support_style", "listen")
    state.set_response_preference("tone", "casual")
    state.record("Please forget my feedback style preferences.", "")
    prefs = state.snapshot()["preferences"]
    assert "feedback_style" not in prefs
    assert prefs.get("support_style") == "listen"
    assert prefs.get("tone") == "casual"
    state.record("Please forget my support style preferences.", "")
    prefs = state.snapshot()["preferences"]
    assert "support_style" not in prefs
    assert prefs.get("tone") == "casual"
    # A general reset still clears response style.
    state.record("Please forget my style preferences.", "")
    assert "tone" not in state.snapshot()["preferences"]


def test_negation_about_another_person_keeps_explicit_style():
    cue = conversation_cue(
        "Review my plan. Be direct, my boss is not direct.", {})
    assert "independent assessment" in cue
    cue = conversation_cue(
        "Review my plan. Be gentle, my boss is not gentle.", {})
    assert "gently" in cue
    # Directed negation still wins.
    cue = conversation_cue(
        "Review my plan. Don't be direct.", {"feedback_style": "direct"})
    assert "independent assessment" not in cue


def test_research_file_reference_does_not_select_everyday():
    for text in (
        "Research how Excel handles workbook.xlsx files",
        "Read a csv parsing paper and cite the findings",
    ):
        caps = match_capabilities(text)
        assert "research" in caps
        assert "everyday" not in caps
        profile = resolve_handoff(caps, default_max_iter=10,
                                  default_research_budget=3)
        assert profile.research_budget == 3
    # Strong local actions and compound requests still select everyday.
    assert "everyday" in match_capabilities(
        "Total the amount column in sales.csv and email it to me")
    assert "everyday" in match_capabilities("Open sales.csv")
    assert "everyday" in match_capabilities(
        "Research the sales.csv column totals and email them")


def test_dotted_text_filename_scan_is_not_quadratic():
    import time
    start = time.monotonic()
    caps = match_capabilities("Research " + "a." * 8000 + "a")
    assert time.monotonic() - start < 0.5
    assert "everyday" not in caps
    # A supported extension at a token start still matches.
    assert "everyday" in match_capabilities("Open my.workbook.xlsx")


def test_interrupt_checked_before_note_length_limit(workspace, monkeypatch):
    monkeypatch.setattr(ag, "_gate_tool_call", lambda *a, **kw: None)
    monkeypatch.setattr(ag, "AGENT_NOTE_MAX_CHARS", 10)
    monkeypatch.setattr("cognition.fly_behavior.should_abort_plan",
                        lambda uid=None: True)
    request = local_request(
        'What is 17% of 239.50 and save it as a note titled "Pct"')
    reply, success = run_local(SimpleNamespace(user_id="rowan"), request)
    assert "40.715" in reply and "interrupted" in reply and not success
    assert not list(workspace.rglob("*.md"))


def test_repo_read_cr_only_long_lines_within_limit(repo):
    (repo / "a.txt").write_bytes((b"a" * 40000 + b"\r") * 2)
    text = src.repo_read_file("a.txt", max_chars=3)
    assert text.startswith("aaa")
    assert "exceeds 64 KiB" not in text
    (repo / "a.txt").write_bytes((b"a" * 60000 + b"\r") * 3)
    found = src.repo_search_text("aaaa", prefix="a.txt")
    assert "exceeds 64 KiB" not in found
    assert "a.txt" in found


def test_directed_not_be_negation_preserved():
    cue = conversation_cue(
        "Review my plan. I would prefer you not be gentle.", {})
    assert "gently" not in cue
    cue = conversation_cue(
        "Review my plan. I would prefer you not be direct.",
        {"feedback_style": "direct"})
    assert "independent assessment" not in cue
    # Descriptions of another person still do not negate.
    cue = conversation_cue(
        "Review my plan. Be gentle, my boss is not gentle.", {})
    assert "gently" in cue


def test_escaping_transient_exception_stays_retryable(monkeypatch):
    monkeypatch.setattr(ag, "_gate_tool_call", lambda *a, **kw: None)
    def boom(*a, **kw):
        raise TimeoutError("connection timeout")
    monkeypatch.setattr(ag, "_dispatch_tool_impl", boom)
    result = ag.dispatch_tool_checked("csv_summary", {})
    assert not result.ok and result.error_type == "tool_error"
    assert result.retryable
    def fatal(*a, **kw):
        raise ValueError("bad argument")
    monkeypatch.setattr(ag, "_dispatch_tool_impl", fatal)
    assert not ag.dispatch_tool_checked("csv_summary", {}).retryable
