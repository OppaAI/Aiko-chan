"""Restart, identity, approval and evidence boundaries for tracked tasks."""
import json
import threading
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

import agentic.agentic as ag
from agentic.tasks import TaskUnavailable, open_task, record_approval, task_overview


@pytest.fixture(autouse=True)
def task_root(tmp_path, monkeypatch):
    monkeypatch.setenv("USER_SPACE_ROOT", str(tmp_path / "users"))
    monkeypatch.setenv("WORKSPACE_ROOT", str(tmp_path / "work"))


def test_resume_persists_only_confirmed_artifacts():
    with open_task("rowan", goal="Write and review a note") as run:
        tid = run.id
        run.before_write("save_note")
        run.record(ag.ToolResult(True, "save_note", {"private": "secret material"},
                                 'note saved\n{"path":"notes/a.md","body":"do not retain"}'), write=True)
        with pytest.raises(TaskUnavailable, match="still working"):
            with open_task("rowan", resume=tid):
                pytest.fail("claimed concurrently")
    assert "paused" in task_overview("rowan")
    assert tid not in task_overview("another")
    with pytest.raises(TaskUnavailable):
        with open_task("another", resume=tid):
            pytest.fail("wrong owner")
    with open_task("rowan", resume=tid) as run:
        assert run.completed_writes == {"save_note"}
        assert "notes/a.md" in run.context()
        assert "do not retain" not in run.context() and "secret material" not in run.context()
        run.finish(True)
    assert "done" in task_overview("rowan", tid)
    with pytest.raises(TaskUnavailable, match="complete"):
        with open_task("rowan", resume=tid):
            pytest.fail("completed tasks must not run again")


def test_uncertain_side_effect_never_restarts():
    with pytest.raises(RuntimeError):
        with open_task("rowan", goal="Save note") as run:
            tid = run.id
            run.before_write("save_note")
            raise RuntimeError("process interrupted")
    with pytest.raises(TaskUnavailable, match="can’t confirm"):
        with open_task("rowan", resume=tid):
            pytest.fail("unknown write replayed")
    assert "check save_note" in task_overview("rowan")


def test_approval_is_a_separate_claim():
    with open_task("rowan", goal="Create a note") as run:
        tid = run.id
        run.before_write("save_note")
        run.record(ag.ToolResult(False, "save_note", {}, '{"run_id":"run-ab12cd"}',
                                 error_type="needs_approval"), write=True)
    with pytest.raises(TaskUnavailable, match="approval"):
        with open_task("rowan", resume=tid):
            pytest.fail("task resume is not approval")
    result = ag.ToolResult(True, "save_note", {}, '{"path":"notes/new.md"}')
    record_approval("someone", "run-ab12cd", result)
    assert "run-ab12cd" in task_overview("rowan")
    record_approval("rowan", "run-ab12cd", result)
    record_approval("rowan", "run-ab12cd", result)
    with open_task("rowan", resume=tid) as run:
        assert run.completed_writes == {"save_note"}
        assert len(run.steps) == 2


def test_journal_rejects_guest_and_credential():
    for uid, goal in (("guest", "create checklist"), ("rowan", "Save my token=abc123")):
        with pytest.raises(TaskUnavailable):
            with open_task(uid, goal=goal):
                pytest.fail("unsafe request recorded")


def test_checklist_and_saved_path_round_trip():
    from agentic.toolkit.plan import create_checklist, read_workspace_file, save_note
    draft = create_checklist("Picnic", "water, a blanket, sunscreen")
    assert draft.count("- [ ] ") == 3
    first = json.loads(save_note("Picnic", draft).split("\n", 1)[1])
    second = json.loads(save_note("Picnic", "Other list").split("\n", 1)[1])
    assert first["path"] != second["path"]
    assert read_workspace_file(first["path"]) == draft
    assert read_workspace_file(second["path"]) == "Other list"


def test_stop_batch_on_first_approval(monkeypatch):
    dispatched = []
    def approval(name, args, state, **kw):
        dispatched.append(name)
        result = ag.ToolResult(False, name, args, '{"run_id":"run-aabbcc"}', error_type="needs_approval")
        state.record(result)
        return result
    monkeypatch.setattr(ag, "execute_tool_with_policy", approval)
    calls = [("a", "save_note", {}), ("b", "save_note", {"title": "b"}), ("c", "repo_read_file", {})]
    results = list(ag._run_tool_batch(calls, ag.TaskState("save"), None, None, [], set()))
    assert dispatched == ["save_note"]
    assert [r[2].error_type for r in results] == ["needs_approval", "batch_paused", "batch_paused"]


def _message(text="", calls=()):
    defs = [dict(id=str(i), type="function", function=dict(name=n, arguments=a))
            for i, (n, a) in enumerate(calls)]
    return SimpleNamespace(
        content=text,
        tool_calls=[SimpleNamespace(id=d["id"], function=SimpleNamespace(**d["function"])) for d in defs],
        model_dump=lambda **kw: {"role": "assistant", "content": text, "tool_calls": defs},
    )


@pytest.fixture
def loop(monkeypatch):
    owner = SimpleNamespace(
        user_id="rowan", _persona="Aiko", _persona_core=lambda: "Aiko", _history_lock=threading.RLock(),
        _history=[], _get_memorize=lambda: None, _store_async=lambda *a: None,
        _fetch_memory_and_knowledge=lambda *a, **kw: ([], ""),
        _emit=lambda text, token_callback: token_callback(text) if token_callback else None,
    )
    profile = SimpleNamespace(capability_ids=[], tool_domains=set(), system_overlay="", max_iter=4, research_budget=1)
    monkeypatch.setattr(ag, "AGENT_EXECUTOR_MODE", "react")
    monkeypatch.setattr(ag, "AGENT_VERIFY_FINAL", True)
    monkeypatch.setattr(ag, "AGENT_VERIFY_LLM_MODE", "off")
    monkeypatch.setattr(ag, "AGENT_MAX_FINAL_REPAIRS", 1)
    monkeypatch.setattr(ag, "_append_step_trace", lambda *a, **kw: None)
    monkeypatch.setattr(ag, "match_capabilities", lambda *a, **kw: [])
    monkeypatch.setattr(ag, "resolve_handoff", lambda *a, **kw: profile)
    monkeypatch.setattr(ag, "_recent_history_messages", lambda *a, **kw: [])
    monkeypatch.setattr(ag, "failure_lessons_context", lambda *a, **kw: "")
    monkeypatch.setattr(ag, "_similar_successful_experience", lambda *a, **kw: "")
    monkeypatch.setattr(ag, "tool_schemas", lambda: [{"function": {"name": "save_note"}}])
    monkeypatch.setattr(ag, "_enforce_agentic_context_budget", lambda *a, **kw: ("", "", "", ""))
    monkeypatch.setattr(ag.experience, "record_experience", lambda *a, **kw: None)
    monkeypatch.setattr(ag.skill_learning, "propose_skill_from_run", lambda *a, **kw: None)
    monkeypatch.setattr("cognition.fly_behavior.should_abort_plan", lambda *_: False)
    return owner


def test_rejected_answer_never_emitted_or_remembered(monkeypatch, loop):
    sent = []
    def model(owner, messages, tools, callback):
        assert callback is None
        return _message("Unverified draft"), None
    monkeypatch.setattr(ag, "_stream_agent_message", model)
    monkeypatch.setattr(ag, "_verify_final_answer", lambda *a: ag.VerificationResult(False, "unsupported", 0))
    loop._store_async = lambda *_: pytest.fail("failed draft remembered")
    result = ag.run_agentic_chat(loop, "check", token_callback=sent.append)
    assert "Unverified draft" not in str(sent) + str(loop._history)
    assert "verify" in result and sent.count(result) == 1


@pytest.mark.parametrize("as_call", [False, True])
def test_schema_failure_at_zero_repairs(monkeypatch, loop, as_call):
    class Model(BaseModel):
        answer: int
    msg = _message(calls=[("final_answer", '{"answer":"bad"}')]) if as_call else _message("bad")
    monkeypatch.setattr(ag, "AGENT_MAX_FINAL_REPAIRS", 0)
    monkeypatch.setattr(ag, "_stream_agent_message", lambda *a: (msg, None))
    answer = ag.run_agentic_chat(loop, "give a number", output_model=Model)
    assert json.loads(answer)["error_type"] == "structured_output_validation_failed"


def test_malformed_and_unoffered_calls_never_dispatched(monkeypatch, loop):
    first = _message(calls=[("save_note", "[]"), ("send_message", "{}")])
    msgs = iter([first, _message("I could not save or send anything.")])
    monkeypatch.setattr(ag, "_stream_agent_message", lambda *a: (next(msgs), None))
    monkeypatch.setattr(ag, "execute_tool_with_policy", lambda *a, **kw: pytest.fail("unsafe dispatch"))
    result = ag.run_agentic_chat(loop, "save it", include_history=False)
    assert "could not save" in result
    assert loop._history == []


def test_resume_removes_completed_writes_from_tools(monkeypatch, loop):
    with open_task("rowan", goal="make a note") as run:
        tid = run.id
        run.before_write("save_note")
        run.record(ag.ToolResult(True, "save_note", {}, '{"path":"notes/a.md"}'), write=True)
    def model(owner, messages, tools, callback):
        assert [tool["function"]["name"] for tool in tools] == ["ask_user"]
        assert "notes/a.md" in messages[0]["content"]
        return _message("I saved it in notes/a.md."), None
    monkeypatch.setattr(ag, "_stream_agent_message", model)
    with open_task("rowan", resume=tid) as run:
        ag.run_agentic_chat(loop, run.goal, task_run=run)
    assert "done" in task_overview("rowan")


def test_tracked_readback_uses_verified_saved_path(monkeypatch, loop):
    offered = [{"function": {"name": name}} for name in ("save_note", "read_workspace_file")]
    monkeypatch.setattr(ag, "tool_schemas", lambda: offered)
    monkeypatch.setattr(ag, "filtered_tool_schemas", lambda tools, caps: tools)
    msgs = iter([
        _message(calls=[("read_workspace_file", '{"relative_path":"notes/Picnic"}')]),
        _message(calls=[("save_note", '{"title":"Picnic","content":"Water"}')]),
        _message("The note is saved at notes/picnic.md and contains Water."),
    ])
    def model(owner, messages, tools, callback):
        if len(messages) > 4:
            assert messages[-1]["role"] == "tool"
            assert "Requested readback result" in messages[-1]["content"]
        return next(msgs), None
    monkeypatch.setattr(ag, "_stream_agent_message", model)
    calls = []
    def dispatch(name, args, state, **kw):
        calls.append((name, args))
        content = '{"path":"notes/picnic.md"}' if name == "save_note" else "Water"
        result = (ag.ToolResult(False, name, args, "[read failed: file not found: notes/Picnic]",
                                error_type="read_failed")
                  if args.get("relative_path") == "notes/Picnic" else ag.ToolResult(True, name, args, content))
        state.record(result)
        return result
    monkeypatch.setattr(ag, "execute_tool_with_policy", dispatch)
    with open_task("rowan", goal="Save a note named Picnic and read it back.") as run:
        result = ag.run_agentic_chat(loop, run.goal, task_run=run)
        assert "notes/picnic.md" in result
        assert run.status == "done"
    assert calls[-1] == ("read_workspace_file", {"relative_path": "notes/picnic.md"})


def test_clarify_before_writing_and_resume_with_answer(monkeypatch, loop):
    calls = [
        ("save_note", '{"title":"Guess","content":"Guessed content"}'),
        ("ask_user", '{"question":"What should the note say?"}'),
    ]
    monkeypatch.setattr(ag, "_stream_agent_message", lambda *a: (_message(calls=calls), None))
    monkeypatch.setattr(ag, "execute_tool_with_policy", lambda *a, **kw: pytest.fail("write before clarification"))
    with open_task("rowan", goal="Make a note") as run:
        result = ag.run_agentic_chat(loop, run.request(), task_run=run)
        tid = run.id
        assert "What should the note say?" in result
        assert "My answer to your task question is" in result
        assert run.status == "waiting for answer"
    with pytest.raises(TaskUnavailable, match="What should the note say"):
        with open_task("rowan", resume=tid):
            pytest.fail("resumed without answering")
    assert "What should the note say?" in task_overview("rowan", tid)
    with open_task("rowan", resume=tid, answer="Pack three clean mugs.") as run:
        assert run.goal == "Make a note"
        assert "Pack three clean mugs." in run.request()
        assert "What should the note say?" in run.request()
        assert not run.steps
    with open_task("rowan", resume=tid) as run:
        assert "Pack three clean mugs." in run.request()


def test_questions_for_explicit_ask_first_and_title_only_notes():
    from agentic.tasks import first_question
    assert first_question("Save a note titled Morning.")
    assert first_question("Save a note titled Morning. Ask me for the exact text before creating the note.")
    assert not first_question("Save a note titled Morning with the text: Coffee.")
    assert not first_question("Save a note titled Morning with the text Coffee.")


def test_resume_without_id_requires_one_unfinished_task():
    with pytest.raises(TaskUnavailable, match="don’t have an unfinished task"):
        with open_task("rowan", resume=""):
            pytest.fail("nothing to resume")
    with open_task("rowan", goal="Draft a note") as run:
        task_id = run.id
    with open_task("rowan", resume="") as run:
        assert run.id == task_id
        assert run.resumed
    with open_task("rowan", goal="Review a report"):
        pass
    with pytest.raises(TaskUnavailable, match="several unfinished tasks"):
        with open_task("rowan", resume=""):
            pytest.fail("ambiguous task silently selected")


def test_resume_saves_the_supplied_note_text_verbatim(monkeypatch, loop, tmp_path):
    from agentic.tasks import first_question
    from agentic.toolkit.plan import save_note

    goal = 'Save a note titled "Morning checklist". Ask me for the exact text before creating the note.'
    answer = "Pack three clean mugs.\n\n  Leave two here."
    with open_task("rowan", goal=goal) as run:
        run.ask(first_question(goal))
        task_id = run.id
    assert not list((tmp_path / "work").rglob("*.md"))

    saved_paths = []

    def model(owner, messages, tools, callback):
        if saved_paths:
            return _message(f"I saved the note at {saved_paths[0]}."), None
        return _message(calls=[("save_note", '{"title":"Guess","content":"Rewritten text","folder":"wrong"}')]), None

    monkeypatch.setattr(ag, "_stream_agent_message", model)

    def dispatch(name, args, state, **kwargs):
        assert name == "save_note"
        assert args == {"title": "Morning checklist", "content": answer}
        result = ag.ToolResult(True, name, args, save_note(**args))
        saved_paths.append(json.loads(result.content.split("\n", 1)[1])["path"])
        state.record(result)
        return result

    monkeypatch.setattr(ag, "execute_tool_with_policy", dispatch)
    with open_task("rowan", resume=task_id, answer=answer) as run:
        ag.run_agentic_chat(loop, run.request(), task_run=run)
        assert run.status == "done"
        saved = list((tmp_path / "work" / "notes").glob("*.md"))
        assert len(saved) == 1
        assert saved[0].read_text(encoding="utf-8") == answer


def test_conversational_answer_refuses_to_choose_between_waiting_tasks():
    for goal in ("Make a shopping list", "Plan the picnic"):
        with open_task("rowan", goal=goal) as run:
            run.ask("Which day?")
    with pytest.raises(TaskUnavailable, match="answers on several tasks"):
        with open_task("rowan", resume="", answer="Friday"):
            pytest.fail("answer was attached to an arbitrary task")
    assert task_overview("rowan").count("waiting for answer") == 2
    with pytest.raises(TaskUnavailable, match="don’t have a task question"):
        with open_task("another", resume="", answer="Friday"):
            pytest.fail("answer leaked across owners")


def test_task_recap_reports_only_verified_artifacts_and_uncertain_state():
    from agentic.tasks import task_recap

    assert "don’t have" in task_recap("rowan")
    with open_task("rowan", goal="Make a packing note") as run:
        run.before_write("save_note")
        run.record(ag.ToolResult(True, "save_note", {}, '{"path":"notes/packing.md","body":"private"}'), write=True)
        run.finish(True)
    recap = task_recap("rowan")
    assert "We finished" in recap and "notes/packing.md" in recap and "private" not in recap
    assert "packing" not in task_recap("another")
    with open_task("rowan", goal="Write another note") as run:
        run.before_write("save_note")
    recap = task_recap("rowan")
    assert "couldn’t verify" in recap and "continue my task" not in recap


@pytest.mark.parametrize("outcome", ["completed", "not-run"])
def test_resolution_keeps_evidence_and_controls_replay(outcome):
    from agentic.tasks import resolve_task

    with open_task("rowan", goal="Save the note") as run:
        tid = run.id
        run.before_write("save_note")
        with pytest.raises(TaskUnavailable, match="still working"):
            resolve_task("rowan", tid, outcome)

    with pytest.raises(TaskUnavailable, match="find"):
        resolve_task("another", tid, outcome)

    report = resolve_task("rowan", tid, outcome)
    assert f"/resume {tid}" in report
    assert f"confirmed by you ({outcome})" in task_overview("rowan", tid)
    with pytest.raises(TaskUnavailable, match="no unverified"):
        resolve_task("rowan", tid, outcome)
    with open_task("rowan", resume=tid) as run:
        assert run.completed_writes == ({"save_note"} if outcome == "completed" else set())
        assert run.steps[-1]["user_verified"] == outcome
        assert not run.pending and not run.approval


def test_resolving_an_unknown_write_cannot_resolve_an_approval():
    from agentic.tasks import resolve_task

    with open_task("rowan", goal="Save a note") as run:
        tid = run.id
        run.before_write("save_note")
        run.record(ag.ToolResult(False, "save_note", {}, '{"run_id":"run-ab12cd"}',
                                 error_type="needs_approval"), write=True)
    with pytest.raises(TaskUnavailable, match="no unverified"):
        resolve_task("rowan", tid, "completed")
    assert "run-ab12cd" in task_overview("rowan", tid)


def test_task_list_keeps_older_open_work_visible():
    with open_task("rowan", goal="Plan a picnic") as run:
        tid = run.id
    for i in range(9):
        with open_task("rowan", goal=f"Completed item {i}") as run:
            run.finish(True)
    assert task_overview("rowan").splitlines()[1].startswith(f"• {tid}")


def test_menu_search_changes_the_next_step_and_cannot_run_sibling_calls(monkeypatch, loop):
    names = ["final_answer", "save_note", "lookup_wildflowers"] + [f"lookup_{n}" for n in range(15)]
    monkeypatch.setattr(ag, "tool_schemas", lambda: [{"function": {"name": name}} for name in names])
    monkeypatch.setattr(ag, "execute_tool_with_policy", lambda *a, **kw: pytest.fail("unexpected dispatch"))
    calls = []
    def model(owner, messages, tools, callback):
        present = {t["function"]["name"] for t in tools}
        calls.append(present)
        if len(calls) == 1:
            assert "find_tools" in present
            return _message(calls=[("find_tools", '{"query":"lookup_13"}'), ("save_note", "{}")]), None
        assert "lookup_13" in present and "lookup_13" not in calls[0]
        assert "Skipped" in messages[-1]["content"]
        return _message("I found the matching tool."), None
    monkeypatch.setattr(ag, "_stream_agent_message", model)
    ag.run_agentic_chat(loop, "find a tool for flora", include_history=False)
    assert len(calls) == 2


@pytest.mark.parametrize("verb", ["approve", "deny"])
def test_conscience_review_tracks_real_ids_and_keeps_reads_repeatable(monkeypatch, verb):
    from cognition.conscience import hooks
    from agentic.tasks import task_recap

    uid = "rowan"
    code = "abcdef123456"
    monkeypatch.setenv("AIKO_ADMIN_IDS", uid)
    monkeypatch.setattr(ag, "current_user_id", lambda: uid)
    owner = SimpleNamespace(_user_id=uid)
    ctx = ag.AgentContext(user_id=uid, run_id="run-abcdef")
    state = ag.TaskState("read")
    gate = {"decision": "escalate", "escalation_id": code}
    result = ag._tool_gate_result("repo_read_file", {}, gate)
    ag._persist_ccc_approval(ctx, code, "repo_read_file", {"relative_path": "README.md"}, state)
    with open_task(uid, goal="Read project docs") as run:
        run.record(result, write=False, run_id=ctx.run_id)
        tid = run.id
    for message in (ag._approval_reply(result), task_overview(uid), task_recap(uid)):
        assert "approve ccc-" + code in message and "deny ccc-" + code in message
    core = SimpleNamespace(resolve_escalation=lambda *a, **k: True)
    monkeypatch.setattr("cognition.conscience.conscience_for", lambda *a, **k: core)
    calls = []
    def execute(name, args, state, **kwargs):
        calls.append(name)
        return ag.ToolResult(True, name, args, "docs")
    monkeypatch.setattr(ag, "execute_tool_with_policy", execute)
    hooks.resolve_ccc_approval(f"{verb} ccc-{code}", user_id=uid, owner=owner)
    assert calls == (["repo_read_file"] if verb == "approve" else [])
    assert "paused" in task_overview(uid)
    with open_task(uid, resume=tid) as run:
        assert not run.completed_writes
        assert run.steps[-1]["ok"] is (verb == "approve")
        if verb == "deny":
            assert run.steps[-1]["error"] == "approval_denied"


def test_decline_exact_run_only_while_interactive(monkeypatch):
    from system.schedule import scheduled_execution

    uid = "rowan"
    monkeypatch.setattr(ag, "current_user_id", lambda: uid)
    monkeypatch.setattr(ag, "can_approve", lambda uid: False)
    monkeypatch.setattr(ag, "execute_tool_with_policy", lambda *a, **k: pytest.fail("denial dispatched an action"))
    owner = SimpleNamespace(_user_id=uid)
    ctx = ag.AgentContext(user_id=uid, run_id="run-123abc")
    ag._persist_pending_approval(ctx, "email_send", {"body": "private"}, ag.TaskState("test"))
    path = ag._pending_approval_path(ctx)
    with open_task(uid, goal="Share the plan") as run:
        run.record(ag.ToolResult(False, "email_send", {}, '{"run_id":"run-123abc"}',
                                 error_type="needs_approval"), write=True)
        tid = run.id
    for phrase in ("no", "please explain deny run-123abc", "deny run-123abc then send it", "deny run-999999"):
        assert ag._maybe_resume_approval(owner, phrase) is None
    token = scheduled_execution.set(True)
    try:
        assert ag._maybe_resume_approval(owner, "deny run-123abc") is None
    finally:
        scheduled_execution.reset(token)
    assert path.exists()
    emitted = []
    reply = ag._maybe_resume_approval(owner, "  DENY RUN-123ABC ", token_callback=emitted.append)
    assert emitted == [reply] and "private" not in reply and "declined" in reply
    assert not path.exists()
    assert ag._maybe_resume_approval(owner, "approve run-123abc") is None
    with open_task(uid, resume=tid) as run:
        assert not run.approval and not run.completed_writes
        assert run.steps[-1]["error"] == "approval_denied"


def test_approval_can_lead_to_a_separate_conscience_decision():
    with open_task("rowan", goal="Save a note") as run:
        run.record(ag.ToolResult(False, "save_note", {}, '{"run_id":"run-abcdef"}',
                                 error_type="needs_approval"), write=True)
        tid = run.id
    record_approval("rowan", "run-abcdef", ag.ToolResult(False, "save_note", {},
                    '{"escalation_id":"123456789abc"}', error_type="needs_approval"))
    assert "ccc-123456789abc" in task_overview("rowan")
    record_approval("rowan", "run-abcdef", None)
    assert "ccc-123456789abc" in task_overview("rowan")
    record_approval("rowan", "ccc-123456789abc", ag.ToolResult(True, "save_note", {}, '{"path":"notes/a.md"}'))
    with open_task("rowan", resume=tid) as run:
        assert run.completed_writes == {"save_note"} and "notes/a.md" in run.context()
