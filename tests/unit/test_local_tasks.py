"""Typed local tools, explicit intent boundaries, and small-context discovery."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from agentic import agentic as ag
from agentic import capability
from agentic.quick_tasks import local_request, run_local
from agentic.tool_menu import permitted_menu, select_tools
from agentic.toolkit.everyday import calculate, calendar_math, convert_time
from agentic.toolkit.tables import csv_summary


def payload(text):
    return json.loads(text.split("\n", 1)[1])


@pytest.mark.parametrize("expression, expected", [
    ("0.1 + 0.2", "0.3"), ("(5 - 2) × 4 / 2", "6"), ("17% of 239.50", "40.715"),
    ("(-3 + 2) * 0.004", "-0.004"), ("-.03 ÷ 3", "-0.01"), ("1 - -2", "3"),
])
def test_calculator_keeps_decimal_precision(expression, expected):
    assert payload(calculate(expression)) == {"ok": True, "result": expected}


@pytest.mark.parametrize("expression", [
    "", "3 ** 400", "1//2", "2e7", "1/0", "0/0", "name + 2", "x()", "1;2", "17%5",
    "1 + '2'", "4+5\n6", "1+" * 90 + "1", "7" * 25, "9" * 23 + ("*" + "9" * 23) * 3,
])
def test_incomplete_unsupported_or_expensive_math_is_declined(expression):
    assert not payload(calculate(expression))["ok"]


def test_calendar_days_and_clock_changes():
    assert payload(calendar_math("2028-02-28", days=2))["end"] == "2028-03-01"
    assert payload(calendar_math("2026-01-01", days=-1))["end"] == "2025-12-31"
    assert payload(calendar_math("2028-03-01", end="2028-02-28"))["days"] == -2
    assert not payload(calendar_math("2027-02-29", days=2))["ok"]
    assert not payload(calendar_math("2028-01-01", "2028-01-02", days=1))["ok"]
    assert "doesn’t exist" in payload(convert_time("UTC", "2025-03-09 02:30", "New York"))["error"]
    assert "twice" in payload(convert_time("UTC", "2025-11-02 01:15", "America/New_York"))["error"]
    assert "2025-06-02 01:30" in payload(convert_time("Tokyo", "2025-06-01 09:30", "Vancouver"))["result"]
    assert "Asia/Seoul" in payload(convert_time("Seoul"))["result"]
    assert not payload(convert_time("CST"))["ok"]
    assert not payload(convert_time("Asia/Nowhere"))["ok"]
    assert not payload(convert_time("UTC", "2026-01-02 10:00"))["ok"]


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "data").mkdir()
    monkeypatch.setenv("WORKSPACE_ROOT", str(root))
    monkeypatch.setenv("USER_SPACE_ROOT", str(tmp_path / "users"))
    return root


def test_csv_multiline_decimal_groups_and_headers(workspace):
    path = workspace / "data/costs.csv"
    path.write_text('\ufeffTeam,Item,Cost\nEast,"indoor,\ngarden",0.1\nEast,extra,0.2\nWest,entry,-1.50\nEast,missing,\n')
    report = payload(csv_summary("data/costs.csv"))
    assert report["rows"] == 4 and report["columns"] == ["Team", "Item", "Cost"]
    report = payload(csv_summary("data/costs.csv", column="cost", group_by="TEAM"))
    assert "indoor" not in str(report)
    assert report["count"] == 3 and report["missing"] == 1 and report["sum"] == "-1.2"
    assert report["mean"] == "-0.4" and report["groups"]["East"]["sum"] == "0.3"
    assert report["groups"]["East"]["missing"] == 1


@pytest.mark.parametrize("data", [
    "value,Value\n1,2", "value\n1\n2oops", 'value\n"unterminated', "value\nNaN", "value\n1,2",
    "value\n=4+2", "value\n2e5", "value\n1\n" + "3" * 66000,
])
def test_csv_never_returns_a_partial_total(workspace, data):
    (workspace / "bad.csv").write_text(data)
    answer = payload(csv_summary("bad.csv", "value"))
    assert not answer["ok"] and "sum" not in answer


def test_csv_bounded_groups_and_private_files(workspace, tmp_path):
    (workspace / "values.csv").write_text("group,value\n" + "".join(f"{i},{i}\n" for i in range(17)))
    assert not payload(csv_summary("values.csv", "value", "group"))["ok"]
    (workspace / "large.csv").write_bytes(b"n\n" * (1024 * 1024 + 1))
    (workspace / "tokens.csv").write_text("n\n4")
    hidden = tmp_path / "hidden.csv"
    hidden.write_text("n\n5")
    (workspace / "link.csv").symlink_to(hidden)
    (workspace / "hard.csv").hardlink_to(hidden)
    for name in ["../hidden.csv", str(hidden), "tokens.csv", "link.csv", "hard.csv", "large.csv"]:
        assert not payload(csv_summary(name, "n"))["ok"]


@pytest.mark.parametrize("text, name, expected", [
    ("How many miles are in 50 km?", "unit_convert", "31.06856"),
    ("Convert 3.5 hours to minutes", "unit_convert", "210"),
    ("Aiko, convert 1 byte to GiB", "unit_convert", "9.313"),
    ("What is -40 °C in Fahrenheit?", "unit_convert", "-40.0"),
    ("Aiko, what is 0.1 + 0.2?", "calculate", "0.3"),
    ("calculate 20 percent of 120", "calculate", "24"),
    ("/calc (10-3)*2", "calculate", "14"),
    ("How many days between 2028-02-28 and 2028-03-01?", "calendar_math", "2 elapsed"),
    ("what date is 7 days before 2027-01-03?", "calendar_math", "2026-12-27"),
    ("What time is it in Tokyo?", "convert_time", "Asia/Tokyo"),
    ("Convert 2026-05-15 08:15 in Vancouver to Tokyo", "convert_time", "2026-05-16 00:15"),
    ("Sum costs in table.csv by team", "csv_summary", "sum 3.5"),
    ("/csv table.csv costs", "csv_summary", "mean 1.75"),
    ("inspect table.csv", "csv_summary", "2 rows"),
])
def test_direct_local_results_follow_policy(workspace, monkeypatch, text, name, expected):
    (workspace / "table.csv").write_text("team,costs\nA,1.25\nB,2.25\n")
    checked = []
    monkeypatch.setattr(ag, "_gate_tool_call", lambda name, *a, **kw: checked.append(name))
    request = local_request(text)
    assert request and request.tool == name
    reply, success = run_local(SimpleNamespace(_user_id="rowan"), request)
    assert success and checked == [name] and expected in reply, reply


@pytest.mark.parametrize("text", [
    "What is 2026-12-31?", "How many km are in a mile and how long will it take?",
    "Convert 50 km to miles and email it", "Aiko, calculate 1+2 then save a note", "50 km to miles for my trip",
    "Do not calculate 10/2", "Here is a quote: 'time in Vancouver'", "What time is it in Vancouver and Tokyo?",
    "/csv ../private.csv value", "Summarize a.csv\nsend a copy", "Convert 17 text to Python",
    "Remind me 3 days after 2026-12-28", "Why is 1+2 three?", "I'm feeling a bit low.",
])
def test_ambiguous_or_compound_requests_stay_on_normal_route(text):
    assert local_request(text) is None


@pytest.mark.parametrize("text, expected", [
    ("Calculate 1 plus 2 and explain", "calculate"),
    ("Count the days between the dates", "calendar_math"),
    ("What time is it near me?", "convert_time"),
    ("Analyze this CSV and summarize costs by team", "csv_summary"),
])
def test_new_tools_are_available_in_bounded_menu(text, expected):
    schemas = capability.filtered_tool_schemas(ag.tool_schemas(), capability.match_capabilities(text))
    tools = select_tools(permitted_menu(schemas, text), text)
    assert expected in {schema["function"]["name"] for schema in tools}
    assert len(tools) <= 12 and len(json.dumps(tools)) <= 5100


@pytest.mark.parametrize("sentence, target, text", [
    ('Translate "This is the source." into French.', "French", "This is the source."),
    ('Translate “Good to see you.” to Japanese', "Japanese", "Good to see you."),
    ('Can you please translate to Simplified Chinese: First line.\nSecond line!', "Simplified Chinese", "First line.\nSecond line!"),
    ('Translate to German: Hello and save it as a note titled "Example".', "German", 'Hello and save it as a note titled "Example".'),
])
def test_translation_preserves_the_literal_source(sentence, target, text):
    local = local_request(sentence)
    assert local.tool == "text_translate" and local.args == {"text": text, "target": target}
    assert not local.note_title


@pytest.mark.parametrize("sentence", [
    'Translate "text" to French and email it', 'Translate "example"', "Translate the first note into French",
    'Translate "text" to French or Spanish', 'Summarize "a" and send it to my friend',
    'Translate "text" to German and save it as a note titled "My note" then send it',
])
def test_compound_language_requests_are_never_silently_shortened(sentence):
    assert local_request(sentence) is None


def _model(output="bonjour", reason="stop"):
    from unittest.mock import Mock
    choice = SimpleNamespace(message=SimpleNamespace(content=output), finish_reason=reason)
    model = Mock()
    model.chat.completions.create.return_value = SimpleNamespace(choices=[choice])
    return model


@pytest.mark.parametrize("reason, output", [("stop", ""), ("length", "an unfinished"), ("content_filter", "withheld")])
def test_translation_fails_closed_on_empty_or_unfinished_generations(reason, output):
    from agentic.toolkit.it_ops import text_translate
    data = payload(text_translate("source", "French", client=_model(output, reason), model="sample"))
    assert not data["ok"] and "translation" not in data


def test_translation_never_passes_through_original_as_success():
    from agentic.toolkit.it_ops import text_translate, text_summarize
    source = "private example source."
    failed = _model()
    failed.chat.completions.create.side_effect = RuntimeError("private example error")
    for client in (None, failed):
        data = payload(text_translate(source, "French", client=client, model="test"))
        assert not data["ok"] and "private example" not in str(data)
    assert not payload(text_translate(source, ""))["ok"]
    assert not payload(text_translate(source * 100, "French"))["ok"]
    assert payload(text_summarize("One. Two. Three.", 1))["summary"] == "One."


def test_explicit_language_note_saved_verbatim_and_verified(workspace, monkeypatch):
    from agentic.tasks import open_task

    model = _model('{"error":"this is literal translated text"}')
    owner = SimpleNamespace(_client=model, _llm_model="test", _user_id="rowan")
    monkeypatch.setattr(ag, "_gate_tool_call", lambda *a, **k: None)
    monkeypatch.setattr(ag, "_preference_requires_approval", lambda *a: False)
    raw = 'Translate "hello" into French and save it as a note titled "Example".'
    with open_task("rowan", goal=raw) as task:
        reply, ok = run_local(owner, local_request(raw), task_run=task)
        assert ok and "saved and checked" in reply
        assert [s["tool"] for s in task.steps] == ["text_translate", "save_note", "read_workspace_file"]
        assert "literal translated text" not in str(task.steps)
        tid = task.id
    files = list(workspace.rglob("*.md"))
    assert len(files) == 1 and files[0].read_text() == '{"error":"this is literal translated text"}'
    with open_task("rowan", resume=tid) as task:
        reply, ok = run_local(owner, local_request(raw), task_run=task)
        assert ok and "left it unchanged" in reply
        assert task.steps[-1]["tool"] == "read_workspace_file"
        task.finish(ok)
    assert list(workspace.rglob("*.md")) == files
    model.chat.completions.create.assert_called_once()
    messages = model.chat.completions.create.call_args.kwargs["messages"]
    assert "French" in messages[0]["content"] and messages[1]["content"] == "hello"


def test_no_note_created_unless_requested_and_source_succeeds(workspace, monkeypatch):
    owner = SimpleNamespace(_client=_model(), _llm_model="test", _user_id="rowan")
    monkeypatch.setattr(ag, "_gate_tool_call", lambda *a, **k: None)
    msg, ok = run_local(owner, local_request('Translate "hello" to French'))
    assert ok and "bonjour" in msg
    owner._client = None
    msg, ok = run_local(owner, local_request('Translate "hello" to French and save it as a note titled "Hi"'))
    assert not ok and "translation" in msg
    assert not list(workspace.rglob("*.md"))


def test_local_note_save_respects_preference_and_does_not_read_before_approval(workspace, monkeypatch):
    from agentic.tasks import open_task

    monkeypatch.setattr(ag, "_gate_tool_call", lambda *a, **k: None)
    monkeypatch.setattr(ag, "_preference_requires_approval", lambda name: name == "save_note")
    raw = 'Calculate 8*15 and save the result as a note titled "Test"'
    with open_task("rowan", goal=raw) as task:
        result, ok = run_local(SimpleNamespace(_user_id="rowan"), local_request(raw), task_run=task)
        assert not ok and task.status == "approval"
        assert task.approval in result and "deny run-" in result
        assert [s["tool"] for s in task.steps] == ["calculate", "save_note"]
        assert not list(workspace.rglob("*.md"))


def test_wrong_readback_prevents_success(workspace, monkeypatch):
    raw = 'Calculate 2*2 then save it as a note titled "Test"'
    monkeypatch.setattr(ag, "_gate_tool_call", lambda *a, **k: None)
    monkeypatch.setattr(ag, "_preference_requires_approval", lambda name: False)
    dispatch = ag._dispatch_tool_impl
    def changed(name, *args, **kwargs):
        if name == "read_workspace_file":
            return "something else"
        return dispatch(name, *args, **kwargs)
    monkeypatch.setattr(ag, "_dispatch_tool_impl", changed)
    result, ok = run_local(SimpleNamespace(_user_id="rowan"), local_request(raw))
    assert not ok and "couldn’t verify" in result
    assert len(list(workspace.rglob("*.md"))) == 1


def test_language_graph_rebinds_old_seed_without_persisting_a_note(monkeypatch):
    from agentic import graph_engine as graph
    old = {"id": "everyday_translate_save", "name": "translate prose", "triggers": ["translate"],
           "capabilities": ["everyday"], "nodes": [{"id": "tr", "tool": "text_translate",
           "args": {"target": "Japanese", "text": "$prompt"}}, {"id": "save", "tool": "save_note"}]}
    monkeypatch.setattr(graph, "GRAPH_AGENT_ENABLED", True)
    monkeypatch.setattr(graph, "load_playbooks", lambda: [old])
    raw = 'Translate "The symbol $prompt is data." to French.'
    plan = graph.plan_from_master(raw, ["everyday"])
    assert plan and [node.tool for node in plan.nodes] == ["text_translate"]
    assert graph._substitute(plan.nodes[0].args, raw, {}, plan._extras) == {
        "target": "French", "text": "The symbol $prompt is data."}
    assert graph.plan_from_master("Translate the last file", ["everyday"]) is None
    assert graph.plan_from_master("Translate this and email it", ["everyday"]) is None
    assert len(old["nodes"]) == 2
