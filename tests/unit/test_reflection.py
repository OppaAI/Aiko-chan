"""Grounded self-reports and support preferences across real state transitions."""
import pytest

from cognition.attention import EdgeCognitiveState
from cognition.reflection import (
    answer_reflection, conversation_cue, reflection_request, support_preference,
)


@pytest.mark.parametrize("text,kind", [
    ("/reflect", "overview"),
    ("Hey Aiko, how are you feeling today?", "mood"),
    ("Are you self-aware, Aiko?", "awareness"),
    ("Are you conscious?", "awareness"),
    ("How do I like you to respond?", "style"),
    ("How did your last tool calls go?", "tools"),
    ("What have you learned about yourself?", "overview"),
    ('Translate "are you conscious?"', None),
    ("Are you conscious? Also email me.", None),
    ("What do you remember about me?", None),
    ("/reflect for someone else", None),
])
def test_only_direct_questions(text, kind):
    assert reflection_request(text) == kind


def test_support_style_is_learned_overridden_and_forgotten():
    state = EdgeCognitiveState()
    def prefs():
        return state.snapshot()["preferences"]
    state.record("Just listen.", "")
    state.record('Translate "when I vent, listen first"', "")
    assert "support_style" not in prefs()
    state.record("From now on, be concise.", "")
    state.record("When I vent, please listen first.", "")
    assert prefs()["support_style"] == "listen"
    assert "listener" in conversation_cue("I had a rough day.", prefs())
    assert "next step" in conversation_cue("I'm frustrated. What should I do?", prefs())
    state.record("When I vent, give me advice.", "")
    assert prefs()["support_style"] == "practical"
    assert "next step" in conversation_cue("I feel overwhelmed.", prefs())
    assert "Listen first" in conversation_cue("I'm overwhelmed, just listen.", prefs())
    state.record("Please forget my support preferences.", "")
    assert prefs() == {"response_length": "concise"}
    assert support_preference("When I vent, don't give me advice.") is None
    assert not conversation_cue('Translate "just listen" into Japanese.', prefs())


def test_evidence_only_no_raw_text_no_false_failure():
    state = EdgeCognitiveState()
    state.record_tool_outcome("calendar", ok=True, detail="SECRET")
    state.record_tool_outcome("report", ok=False, detail="SECRET", error_type="needs_approval")
    assert state.evaluation_snapshot()["tool_success_rate"] == 1
    assert not state.snapshot()["lessons"]
    state.record_tool_outcome("calendar", ok=False, detail="SECRET", error_type="Timeout")
    snapshot = state.snapshot()
    assert "SECRET" not in str(snapshot["tool_outcomes"])
    snapshot["self_notes"] = ["PRIVATE"]
    snapshot["preferences"] = {"tone": "casual", "unknown": "PRIVATE"}
    reply = answer_reflection("overview", snapshot, user_id="guest")
    assert "PRIVATE" not in reply and "SECRET" not in reply
    assert "1 succeeded" in reply and "1 failed" in reply and "1 needed approval" in reply
    assert "speak casually" in reply
    assert "SECRET" not in state.grounded_context()


def test_awareness_describes_a_simulation_and_mood_changes_with_evidence():
    assert "simulate" in answer_reflection("awareness", {}, user_id="guest")
    assert "cautious" in answer_reflection("mood", {"uncertainty": .8}, user_id="guest")
    assert "quieter" in answer_reflection("mood", {"energy": .2}, user_id="guest")
    assert "upbeat" in answer_reflection("mood", {"mood": "positive"}, user_id="guest")
    assert "don’t have" in answer_reflection("tools", {}, user_id="guest")


def test_reflection_task_summary_is_user_scoped(tmp_path, monkeypatch):
    from agentic.tasks import open_task, open_task_count
    monkeypatch.setenv("USER_SPACE_ROOT", str(tmp_path / "users"))
    with open_task("alice", goal="Private note alpha"):
        pass
    with open_task("bob", goal="Private note beta"):
        pass
    assert open_task_count("alice") == 1
    reply = answer_reflection("overview", {}, user_id="alice")
    assert "1 unfinished task" in reply and "Private" not in reply
    assert "unfinished" not in answer_reflection("overview", {}, user_id="charlie")
    assert "unfinished" not in answer_reflection("overview", {}, user_id="guest")


def test_feedback_abridged_in_memory_and_reversible_across_restarts(tmp_path, monkeypatch):
    import sqlite3
    from cognition import attention
    monkeypatch.setattr(attention, "EDGE_COGNITION_PERSIST", True)
    db = tmp_path / "memory.db"
    monkeypatch.setattr("cognition.memory.vecstore.connect_sqlite_db", lambda *a, **kw: sqlite3.connect(db))

    first = EdgeCognitiveState("rowan")
    first.record("Please be more formal.", "")
    first.record("When I ask for feedback, challenge my assumptions.", "")
    assert "tone" not in first.snapshot()["preferences"]
    first._do_persist()
    restored = EdgeCognitiveState("rowan")
    restored.load_persistent()
    restored.record("Please be more formal.", "")
    snapshot = restored.snapshot()
    assert snapshot["preferences"] == {"feedback_style": "challenge", "tone": "formal"}
    reply = answer_reflection("learning", snapshot, user_id="rowan")
    assert "asked me directly" in reply and "challenge" in reply
    assert "repeated requests" in reply and "formal" in reply
    other = EdgeCognitiveState("other")
    other.load_persistent()
    assert not other.snapshot()["preferences"]
    restored.record("Forget my feedback preferences.", "")
    restored._do_persist()
    cleared = EdgeCognitiveState("rowan")
    cleared.load_persistent()
    assert cleared.snapshot()["preferences"] == {"tone": "formal"}
    assert "feedback_style" not in cleared.snapshot()["preference_origins"]
    cleared.record("Forget all my preferences.", "")
    cleared._do_persist()
    final = EdgeCognitiveState("rowan")
    final.load_persistent()
    assert not final._preference_counts and not final.snapshot()["preference_origins"]


def test_feedback_requests_have_priority_and_keep_personality_contextual():
    from cognition.reflection import style_request
    state = EdgeCognitiveState()
    state.record("From now on, challenge my assumptions.", "")
    prefs = state.snapshot()["preferences"]
    assert "assumption" in conversation_cue("What do you think of my plan?", prefs)
    assert "gently" in conversation_cue("Review my plan and be gentle.", prefs)
    assert "Listen first" in conversation_cue("I need to vent. Just listen.", prefs)
    assert not conversation_cue("What time is it?", prefs)
    assert "challenge" in prefs["feedback_style"]
    assert style_request('Translate "when I ask for feedback, be direct".') is None
    assert style_request("When I ask for feedback, be direct and send an email") is None
    state.record("When I ask for feedback, be gentle.", "")
    assert state.snapshot()["preferences"] == {"feedback_style": "gentle"}
    state.record("Forget my response style preferences.", "")
    assert not state.snapshot()["preferences"]


def test_one_off_requests_and_repeated_tasks_are_not_enduring_preferences():
    state = EdgeCognitiveState()
    for _ in range(3):
        state.record("Please explain the space shuttle.", "")
        state.record("Please be formal just this once.", "")
    assert not state.snapshot()["preferences"]
    state.record("Please be casual.", "")
    state.record("Please be formal.", "")
    state.record("Please be casual.", "")
    assert not state.snapshot()["preferences"]


def test_tool_recovery_is_scoped_reversible_and_excludes_raw_text():
    from cognition.reflection import recovery_cue
    state = EdgeCognitiveState()
    for _ in range(2):
        state.record_tool_outcome("csv_summary", ok=False, error_type="tool_error", detail="PRIVATE DATA")
    state.record_tool_outcome("email_send", ok=False, error_type="needs_approval")
    state.record_tool_outcome("PRIVATE", ok=True)
    snapshot = state.snapshot()
    assert not recovery_cue(snapshot, {"email_send"})
    assert "headers" in recovery_cue(snapshot, {"csv_summary"})
    reply = answer_reflection("skills", snapshot, user_id="guest")
    assert "PRIVATE" not in reply and "headers" in reply and "failed" in reply
    state.record_tool_outcome("csv_summary", ok=True)
    snapshot = state.snapshot()
    assert not recovery_cue(snapshot, {"csv_summary"})
    assert "succeeded after" in answer_reflection("skills", snapshot, user_id="guest")
    assert reflection_request("/reflect skills") == "skills"
    assert reflection_request("How did you learn my preferences?") == "learning"
