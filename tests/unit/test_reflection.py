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
