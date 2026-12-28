"""Unit tests for cognition.think intent routing shortcuts."""
from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
import pytest

from cognition import think as think_module
from cognition.think import AikoThink, _load_route_examples


class FakeEmbedder:
    def __init__(self):
        self.calls: list[tuple[str, str]] = []

    def embed_query(self, text: str, instruct: str = ""):
        self.calls.append((text, instruct))
        return np.array([1.0, 0.0], dtype=np.float32)


class FakeMemoryInner:
    def __init__(self, embedder):
        self._embedder = embedder


class FakeMemorize:
    def __init__(self, embedder):
        self._mem = FakeMemoryInner(embedder)


def _bare_think(embedder: FakeEmbedder | None = None) -> AikoThink:
    think = object.__new__(AikoThink)
    think._memorize = FakeMemorize(embedder or FakeEmbedder())
    think._memorize_lock = threading.Lock()
    think._active_user_ids = set()
    think._active_users_lock = threading.Lock()
    think._last_chat_time = 0.0
    think._proactive_lock = threading.Lock()
    think._proactive_resting = False
    return think


def test_route_examples_include_greeting_label():
    examples = _load_route_examples()

    assert "greeting" in examples
    assert any("hello" in example.lower() for example in examples["greeting"])


def test_ternary_route_examples_exclude_greeting_label():
    examples = _load_route_examples(include_greeting=False)

    assert set(examples) == {"agentic", "webchat", "localchat"}


def test_route_intent_falls_back_to_llm_when_embedder_raises(monkeypatch):
    """A RAISING embedder (HTTP 500/timeout/circuit-open) must degrade
    exactly like a MISSING one — never kill the turn. Previously this
    bubbled out of _route_intent and killed every Playground idle build
    during embedding outages."""

    class RaisingEmbedder:
        def embed_query(self, text: str, instruct: str = ""):
            raise RuntimeError("500 Server Error for url: /embedding")

    think = _bare_think(RaisingEmbedder())
    monkeypatch.setattr(
        think, "_classify_quaternary_intent_llm",
        lambda user_input, allow_agentic=True: "localchat",
    )
    intent, query_vec = think._route_intent("research the history of this project")
    assert intent == "localchat"
    assert query_vec is None


def test_route_intent_can_return_greeting_from_semantic_scores(monkeypatch):
    embedder = FakeEmbedder()
    think = _bare_think(embedder)
    monkeypatch.setattr(think_module, "_is_greeting_only", lambda text: False)
    monkeypatch.setattr(think, "_semantic_example_vectors", lambda examples, instruct: (["greeting"], np.array([[1.0, 0.0]], dtype=np.float32)))
    monkeypatch.setattr(think_module.reason, "label_scores_topk", lambda *a, **kw: {"greeting": 0.95, "localchat": 0.10})

    intent, query_vec = think._route_intent("good to see you")
    assert intent == "greeting"
    assert query_vec is not None
    assert embedder.calls == [("good to see you", think_module._ROUTE_INSTRUCT_QUATERNARY)]


def test_standalone_greeting_skips_embedding():
    embedder = FakeEmbedder()
    think = _bare_think(embedder)
    assert think._route_intent("hello there") == ("greeting", None)
    assert embedder.calls == []


def test_greeting_route_skips_memory_recall_and_writeback(monkeypatch):
    from cognition.conscience import ledger

    think = _bare_think()
    calls = {}
    monkeypatch.setattr(ledger, "ledger_for", lambda *_args: SimpleNamespace(flush=lambda: calls.setdefault("flushed", True)))

    monkeypatch.setattr(think, "_route_intent", lambda user_input: ("greeting", None))
    monkeypatch.setattr(think, "_fetch_memory_and_knowledge", lambda *a, **kw: calls.setdefault("fetch", True))

    def fake_chat(user_input, **kwargs):
        assert calls["flushed"] is True
        calls["chat_kwargs"] = kwargs
        return "hi!"

    monkeypatch.setattr(think, "chat", fake_chat)

    assert think.route("hi") == "hi!"
    assert "fetch" not in calls
    assert calls["chat_kwargs"]["skip_memory"] is True
    assert calls["chat_kwargs"]["store_turn"] is False


def test_refusal_route_flushes_before_reply(monkeypatch):
    from cognition.conscience import hooks, ledger

    think = _bare_think()
    think._history_lock = threading.Lock()
    think._history = []
    events = []
    monkeypatch.setattr(hooks, "gate_respond", lambda **_kwargs: ("refuse", "No thanks", ""))
    monkeypatch.setattr(ledger, "ledger_for", lambda *_args: SimpleNamespace(flush=lambda: events.append("flush")))
    monkeypatch.setattr(think, "_emit", lambda *_args, **_kwargs: events.append("emit"))
    # Gate and intent overlap: intent always runs now (its result is only
    # unused on refusal). The invariant under test is flush-before-reply.
    monkeypatch.setattr(think, "_route_intent", lambda *_args: events.append("route") or ("localchat", None))

    assert think.route("Please do the wrong thing") == "No thanks"
    assert events == ["route", "flush", "emit"]


def test_non_greeting_route_starts_memory_after_intent(monkeypatch):
    # Chained recall: localchat runs recall sequentially inside chat(), so
    # route() must NOT start the shared memory+KB future for it.
    think = _bare_think()
    events: list[str] = []

    monkeypatch.setattr(think, "_route_intent", lambda user_input: events.append("intent") or ("localchat", None))
    # Pin the attention gate open: global energy state leaks between tests
    # (a depleted-energy run defers before intent, which is what this test
    # measures — not what it intends to test).
    from cognition.attention import EdgeCognitiveState
    monkeypatch.setattr(EdgeCognitiveState, "should_attempt",
                        lambda self, user_input, **kw: (True, "test", "proceed"))

    class ImmediatePool:
        def submit(self, fn, *args):
            events.append("submit_mem_kb")

            class Future:
                def result(self_inner):
                    return fn(*args)

            return Future()

    monkeypatch.setattr(think_module, "CONTEXT_POOL", ImmediatePool())
    monkeypatch.setattr(think, "chat", lambda *a, **kw: events.append("chat") or "ok")

    assert think.route("tell me about routers") == "ok"
    assert events == ["intent", "chat"]
    assert "submit_mem_kb" not in events


def test_agentic_route_starts_shared_mem_kb_future(monkeypatch):
    # Agentic keeps the shared future until piece 2 reworks it.
    think = _bare_think()
    events: list[str] = []

    monkeypatch.setattr(think, "_route_intent", lambda user_input: events.append("intent") or ("agentic", None))

    class ImmediatePool:
        def submit(self, fn, *args):
            events.append("submit_mem_kb")

            class Future:
                def result(self_inner):
                    return ([], "<knowledge_context />")

            return Future()

    monkeypatch.setattr(think_module, "CONTEXT_POOL", ImmediatePool())
    monkeypatch.setattr(think, "_fetch_memory_and_knowledge", lambda *a, **kw: ([], "<knowledge_context />"))

    def fake_agentic(user_input, **kwargs):
        assert kwargs.get("mem_kb_future") is not None
        return "agentic ok"

    monkeypatch.setattr(think, "agentic_chat", fake_agentic)

    assert think.route("research quantum error correction for me") == "agentic ok"
    assert events == ["intent", "submit_mem_kb"]


def test_ccc_approval_route_clears_active_user(monkeypatch):
    from cognition.conscience import hooks

    think = _bare_think()
    emitted = []
    monkeypatch.setattr(think_module, "current_user_id", lambda: "user-1")
    monkeypatch.setattr(think, "_note_user_activity", lambda: None)
    monkeypatch.setattr(think, "_emit", lambda text, token_callback=None: emitted.append(text))
    monkeypatch.setattr(hooks, "resolve_ccc_approval", lambda *args, **kwargs: "approved")

    assert think.route("approve ccc-abcdef") == "approved"
    assert emitted == ["approved"]
    assert "user-1" not in think._active_user_ids


def test_degrade_chat_is_recorded_without_promoting_agency(monkeypatch):
    from cognition import attention

    think = _bare_think()
    state = attention.EdgeCognitiveState()
    monkeypatch.setattr(attention, "for_identity", lambda _identity: state)
    monkeypatch.setattr(think, "chat", lambda *_args, **_kwargs: "soft reply")

    assert think._soft_gate_reply("draft this", "degrade_chat", "low confidence") == "soft reply"

    assert state.snapshot()["self_decisions"][0]["kinds"] == ["degrade_chat"]
    assert not state.snapshot()["self_preference_evidence"]


class FakeCompletions:
    def __init__(self, label: str):
        self.label = label
        self.last_messages = None

    def create(self, **kwargs):
        self.last_messages = kwargs["messages"]
        message = SimpleNamespace(content=self.label)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class FakeClient:
    def __init__(self, label: str):
        self.chat = SimpleNamespace(completions=FakeCompletions(label))


def test_ternary_llm_classifier_preserves_three_way_labels():
    think = _bare_think()
    think._client = FakeClient("greeting")
    think._router_model = "router"

    assert think._classify_ternary_intent_llm("hello") == "localchat"
    prompt = think._client.chat.completions.last_messages[0]["content"]
    assert "Labels: [agentic, webchat, chat]" in prompt
    assert "Label: greeting" not in prompt


def test_quaternary_llm_classifier_allows_greeting_label():
    think = _bare_think()
    think._client = FakeClient("greeting")
    think._router_model = "router"

    assert think._classify_quaternary_intent_llm("hello") == "greeting"
    prompt = think._client.chat.completions.last_messages[0]["content"]
    assert "Labels: [greeting, agentic, webchat, chat]" in prompt
    assert "Label: greeting" in prompt


def test_ambiguous_semantic_scores_default_to_localchat_no_llm(monkeypatch):
    """Ambiguous gap defaults to localchat without spending an LLM tiebreak
    call (~1-3s TTFT). The fly tiebreak runs first (free); if it can't
    decide, localchat is the safe default. Explicit opt-in via ROUTE_MODE=llm.
    """
    think = _bare_think(FakeEmbedder())
    monkeypatch.setenv("ROUTE_WEBCHAT_THRESHOLD", "0.60")
    monkeypatch.setattr(think_module, "_SEMANTIC_ROUTE_MIN_GAP", 0.05)
    monkeypatch.setattr(
        think, "_semantic_example_vectors",
        lambda examples, instruct: (["webchat", "agentic"], np.zeros((2, 2), dtype=np.float32)),
    )
    monkeypatch.setattr(
        think_module.reason, "label_scores_topk",
        lambda *a, **kw: {"webchat": 0.65, "agentic": 0.63, "localchat": 0.10},
    )
    # Fly tiebreak abstains (not decisive).
    monkeypatch.setattr(think, "_fly_route_tiebreak", lambda *a, **kw: None)
    tiebreak_calls = []
    monkeypatch.setattr(
        think, "_classify_quaternary_intent_llm",
        lambda text, allow_agentic=True: tiebreak_calls.append(text) or "webchat",
    )

    intent, _ = think._route_intent("what does PNE stand for")
    # No LLM tiebreak spent; safe default.
    assert tiebreak_calls == []
    assert intent == "localchat"


def test_ambiguous_semantic_scores_llm_mode_still_tiebreaks(monkeypatch):
    """ROUTE_MODE=llm explicitly opts back into the LLM tiebreak for
    ambiguous gaps."""
    think = _bare_think(FakeEmbedder())
    monkeypatch.setenv("ROUTE_WEBCHAT_THRESHOLD", "0.60")
    monkeypatch.setattr(think_module, "_SEMANTIC_ROUTE_MIN_GAP", 0.05)
    monkeypatch.setattr(think_module, "_ROUTE_MODE", "llm")
    monkeypatch.setattr(
        think, "_semantic_example_vectors",
        lambda examples, instruct: (["webchat", "agentic"], np.zeros((2, 2), dtype=np.float32)),
    )
    monkeypatch.setattr(
        think_module.reason, "label_scores_topk",
        lambda *a, **kw: {"webchat": 0.65, "agentic": 0.63, "localchat": 0.10},
    )
    monkeypatch.setattr(think, "_fly_route_tiebreak", lambda *a, **kw: None)
    tiebreak_calls = []
    monkeypatch.setattr(
        think, "_classify_quaternary_intent_llm",
        lambda text, allow_agentic=True: tiebreak_calls.append(text) or "webchat",
    )

    intent, _ = think._route_intent("what does PNE stand for")
    assert tiebreak_calls == ["what does PNE stand for"]
    assert intent == "webchat"


def test_ambiguous_semantic_scores_pass_current_user_to_fly(monkeypatch):
    think = _bare_think(FakeEmbedder())
    monkeypatch.setenv("ROUTE_WEBCHAT_THRESHOLD", "0.60")
    monkeypatch.setattr(think_module, "_SEMANTIC_ROUTE_MIN_GAP", 0.05)
    monkeypatch.setattr(think_module, "current_user_id", lambda: "route-user")
    monkeypatch.setattr(think, "_semantic_example_vectors", lambda *_args: (["webchat", "agentic"], np.zeros((2, 2), dtype=np.float32)))
    monkeypatch.setattr(think_module.reason, "label_scores_topk", lambda *args, **kwargs: {"webchat": 0.65, "agentic": 0.63})
    seen = []
    monkeypatch.setattr(think, "_fly_route_tiebreak", lambda _text, _scores, uid, _ctx, _vec: seen.append(uid) or "webchat")

    intent, _ = think._route_intent("what does PNE stand for")

    assert intent == "webchat"
    assert seen == ["route-user"]


def test_recall_query_resolves_pronouns_from_recent_history():
    think = _bare_think()
    think._history_lock = threading.Lock()
    think._history = [
        {"role": "user", "content": "Do you know what PNE is?"},
        {"role": "assistant", "content": "PNE? You mean Playland?"},
    ]
    q = think._recall_query("We went there yesterday together. Did you enjoy?")
    assert "We went there yesterday" in q
    assert "Playland" in q  # antecedent context folded in


def test_recall_query_is_plain_input_with_empty_history():
    think = _bare_think()
    assert think._recall_query("hello there") == "hello there"


def test_fetch_memory_uses_enriched_query(monkeypatch):
    think = _bare_think()
    think._history_lock = threading.Lock()
    think._history = [
        {"role": "user", "content": "Do you know what PNE is?"},
        {"role": "assistant", "content": "PNE? Playland."},
    ]
    captured = {}

    class FakeMemorizeWrapper:
        _mem = SimpleNamespace(_embedder=None)

        def search(self, query, limit=3, query_vector=None, **kw):
            captured["query"] = query
            return []

    think._memorize = FakeMemorizeWrapper()
    monkeypatch.setattr(think_module, "knowledge_context_for", lambda *a, **kw: "")

    memories, kb = think._fetch_memory_and_knowledge("We went there yesterday. Did you enjoy?")
    assert (memories, kb) == ([], "")
    assert "PNE? Playland." in captured["query"]


class CountingCompletions:
    """Fake completions endpoint that counts create() calls and can fail once."""

    def __init__(self, label: str = "webchat", fail_first: bool = False, labels: list | None = None):
        self.label = label
        self.fail_first = fail_first
        self.labels = list(labels) if labels else []
        self.calls = 0

    def create(self, **kwargs):
        self.calls += 1
        if self.fail_first:
            self.fail_first = False
            raise RuntimeError("transient LLM outage")
        label = self.labels.pop(0) if self.labels else self.label
        message = SimpleNamespace(content=label)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class CountingClient:
    def __init__(self, label: str = "webchat", fail_first: bool = False, labels: list | None = None):
        self.chat = SimpleNamespace(completions=CountingCompletions(label, fail_first, labels))

    @property
    def calls(self) -> int:
        return self.chat.completions.calls


def _clear_intent_cache() -> None:
    think_module._intent_llm_cache.clear()


def test_intent_llm_cache_skips_repeat_call():
    _clear_intent_cache()
    try:
        think = _bare_think()
        think._client = CountingClient("webchat")
        think._router_model = "router"

        assert think._classify_quaternary_intent_llm("will it rain on tuesday") == "webchat"
        assert think._classify_quaternary_intent_llm("will it rain on tuesday") == "webchat"
        assert think._client.calls == 1
    finally:
        _clear_intent_cache()


def test_intent_llm_cache_separates_flags_and_models():
    _clear_intent_cache()
    try:
        think = _bare_think()
        think._client = CountingClient("webchat")
        think._router_model = "router"

        # Same input, different classifier flags -> distinct cache entries.
        assert think._classify_quaternary_intent_llm("cache probe alpha") == "webchat"
        assert think._classify_ternary_intent_llm("cache probe alpha") == "webchat"
        assert think._client.calls == 2
        # Repeats hit both entries.
        assert think._classify_quaternary_intent_llm("cache probe alpha") == "webchat"
        assert think._classify_ternary_intent_llm("cache probe alpha") == "webchat"
        assert think._client.calls == 2
        # Same input, different router model -> cache miss.
        think._router_model = "router2"
        assert think._classify_quaternary_intent_llm("cache probe alpha") == "webchat"
        assert think._client.calls == 3
    finally:
        _clear_intent_cache()


def test_intent_llm_cache_never_stores_failures():
    _clear_intent_cache()
    try:
        think = _bare_think()
        think._client = CountingClient("webchat", fail_first=True)
        think._router_model = "router"

        # Exception fallback must not be cached: the retry goes to the LLM.
        assert think._classify_quaternary_intent_llm("cache probe beta") == "localchat"
        assert think._client.calls == 1
        assert think._classify_quaternary_intent_llm("cache probe beta") == "webchat"
        assert think._client.calls == 2
        # The successful classification is cached from here on.
        assert think._classify_quaternary_intent_llm("cache probe beta") == "webchat"
        assert think._client.calls == 2
    finally:
        _clear_intent_cache()


def test_intent_llm_cache_retries_after_empty_response():
    _clear_intent_cache()
    try:
        think = _bare_think()
        think._client = CountingClient(labels=["", "webchat"])
        think._router_model = "router"

        # Empty LLM content -> localchat, but NOT cached.
        assert think._classify_quaternary_intent_llm("cache probe gamma") == "localchat"
        assert think._client.calls == 1
        # The retry re-asks the LLM instead of replaying the cached fallback.
        assert think._classify_quaternary_intent_llm("cache probe gamma") == "webchat"
        assert think._client.calls == 2
        # The valid label is cached from here on.
        assert think._classify_quaternary_intent_llm("cache probe gamma") == "webchat"
        assert think._client.calls == 2
    finally:
        _clear_intent_cache()


def test_intent_llm_cache_retries_after_invalid_label():
    _clear_intent_cache()
    try:
        think = _bare_think()
        think._client = CountingClient(labels=["???", "webchat"])
        think._router_model = "router"

        # Unparseable label -> localchat, but NOT cached.
        assert think._classify_quaternary_intent_llm("cache probe delta") == "localchat"
        assert think._client.calls == 1
        # The retry re-asks the LLM instead of replaying the cached fallback.
        assert think._classify_quaternary_intent_llm("cache probe delta") == "webchat"
        assert think._client.calls == 2
        # The valid label is cached from here on.
        assert think._classify_quaternary_intent_llm("cache probe delta") == "webchat"
        assert think._client.calls == 2
    finally:
        _clear_intent_cache()


def test_intent_llm_cache_key_is_stable_and_scoped():
    key1 = think_module._intent_llm_cache_key(
        "hello", model="router", allow_agentic=True, include_greeting=True
    )
    key2 = think_module._intent_llm_cache_key(
        "hello", model="router", allow_agentic=True, include_greeting=True
    )
    assert key1 == key2
    assert len(key1) == 64  # sha256 hex
    other_flag = think_module._intent_llm_cache_key(
        "hello", model="router", allow_agentic=True, include_greeting=False
    )
    other_model = think_module._intent_llm_cache_key(
        "hello", model="other", allow_agentic=True, include_greeting=True
    )
    other_input = think_module._intent_llm_cache_key(
        "hello!", model="router", allow_agentic=True, include_greeting=True
    )
    assert len({key1, other_flag, other_model, other_input}) == 4


def test_worker_entry_skips_memory_and_capability_embedding(monkeypatch):
    from unittest.mock import Mock
    think = _bare_think()
    monkeypatch.setattr(think, '_get_memorize', Mock(side_effect=AssertionError('worker fetched memory')))
    runner = Mock(return_value='checkpoint saved')
    monkeypatch.setattr(think_module, 'run_agentic_chat', runner)
    out = think.agentic_chat('Build one small Playground step', worker_mode=True,
                            gate_result=(True, 'authorized idle job', 'proceed'))
    assert out == 'checkpoint saved'
    think._get_memorize.assert_not_called()
    assert runner.call_args.kwargs['worker_mode'] is True
    assert runner.call_args.kwargs['cap_vec'] is None


def test_route_setup_failure_always_clears_active_tracking(monkeypatch):
    import pytest
    think = _bare_think()
    monkeypatch.setattr(think_module, 'current_user_id', lambda: 'alice')
    def fail():
        raise RuntimeError('activity setup failed')
    monkeypatch.setattr(think, '_note_user_activity', fail)
    with pytest.raises(RuntimeError, match='activity setup failed'):
        think.route('hello')
    assert think._active_user_ids == set()


def test_route_does_not_reuse_classifier_embedding_for_memory(monkeypatch):
    from cognition.attention import EdgeCognitiveState
    from cognition.conscience import hooks
    think = _bare_think()
    route_vector = np.array([1.0, 0.0], dtype=np.float32)
    retrieval_vector = np.array([0.0, 1.0], dtype=np.float32)
    instructions = []
    monkeypatch.setattr(EdgeCognitiveState, 'should_attempt', lambda *a, **kw: (True, 'test', 'proceed'))
    monkeypatch.setattr(hooks, 'gate_respond', lambda **kw: ('allow', '', ''))
    monkeypatch.setattr(think, '_route_intent', lambda text: ('localchat', route_vector))
    def embed(embedder, text, instruct=''):
        instructions.append(instruct)
        return retrieval_vector
    monkeypatch.setattr(think_module.reason, 'cached_embed_query', embed)
    def chat(text, **kwargs):
        assert kwargs['query_vec'] is retrieval_vector
        return 'answer'
    monkeypatch.setattr(think, 'chat', chat)
    assert think.route('tell me about my project') == 'answer'
    assert instructions == [think_module._QUERY_INSTRUCT]


def test_conversation_recaps_and_answers_a_saved_task_without_an_id(monkeypatch, tmp_path):
    from agentic.tasks import open_task
    from cognition.attention import EdgeCognitiveState
    from cognition.conscience import hooks

    monkeypatch.setenv("USER_SPACE_ROOT", str(tmp_path / "users"))
    monkeypatch.setattr(think_module, "current_user_id", lambda: "alice")
    monkeypatch.setattr(think_module, "_AGENTIC_MODE_ON", True)
    monkeypatch.setattr(EdgeCognitiveState, "should_attempt", lambda *a, **kw: (True, "test", "proceed"))
    gated = []

    def gate(**kwargs):
        gated.append(kwargs["user_input"])
        return "allow", "", ""

    monkeypatch.setattr(hooks, "gate_respond", gate)
    with open_task("alice", goal="Plan the picnic") as task:
        task.ask("Which park?")
        task_id = task.id
    with open_task("alice", goal="Check the weather"):
        pass
    with open_task("bob", goal="Private travel plan") as task:
        task.ask("Which station?")

    think = _bare_think()
    think._client = None
    monkeypatch.setattr(think, "_finalize_response", lambda raw, reply, **kw: reply)

    assert "Check the weather" in think.route("Aiko, where did we leave off?")
    seen = []

    def run(request, *, task_run, **kwargs):
        assert task_run.id == task_id
        assert "Which park?" in request
        assert "Queen Elizabeth Park." in request
        assert "Private travel plan" not in request
        seen.append(request)
        return "Okay, I’ll use Queen Elizabeth Park."

    monkeypatch.setattr(think, "agentic_chat", run)
    assert not seen
    assert "Okay" in think.route("My answer to your task question is Queen Elizabeth Park.")
    assert gated[-1] == seen[0]


def test_route_records_interrupted_outcome_without_executing_tools(monkeypatch, tmp_path):
    from agentic.tasks import open_task, task_overview
    from cognition.attention import EdgeCognitiveState
    from cognition.conscience import hooks

    monkeypatch.setenv("USER_SPACE_ROOT", str(tmp_path / "users"))
    monkeypatch.setattr(think_module, "current_user_id", lambda: "alice")
    monkeypatch.setattr(EdgeCognitiveState, "should_attempt", lambda *a, **kw: (True, "test", "proceed"))
    monkeypatch.setattr(hooks, "gate_respond", lambda **kw: ("allow", "", ""))
    with open_task("alice", goal="Save a picnic note") as task:
        task_id = task.id
        task.before_write("save_note")
    think = _bare_think()
    monkeypatch.setattr(think, "_finalize_response", lambda raw, reply, **kw: reply)

    def unexpected(*args, **kwargs):
        raise AssertionError("recording an outcome must not dispatch tools")

    monkeypatch.setattr(think, "agentic_chat", unexpected)
    assert "I recorded your confirmation" in think.route(f"/resolve-task {task_id} completed")
    assert "confirmed by you (completed)" in task_overview("alice", task_id)


def test_reflection_checks_inbound_and_outbound_without_model_recall(monkeypatch):
    from cognition.attention import EdgeCognitiveState
    from cognition.conscience import hooks

    state = EdgeCognitiveState()
    state.record("When I vent, please just listen.", "")
    monkeypatch.setattr("cognition.attention.for_identity", lambda uid: state)
    monkeypatch.setattr(state, "should_attempt", lambda *a, **kw: (True, "test", "proceed"))
    monkeypatch.setattr(think_module, "current_user_id", lambda: "guest")
    think = _bare_think()
    think._client = None
    think._history = []
    think._history_lock = threading.RLock()
    seen = []
    monkeypatch.setattr(hooks, "gate_respond", lambda **kw: seen.append("in") or ("allow", "", ""))
    monkeypatch.setattr(think, "_route_intent", lambda *a, **kw: pytest.fail("unexpected route"))
    monkeypatch.setattr(think, "_finalize_response", lambda raw, reply, **kw: seen.append("out") or reply)
    reply = think.route("/reflect")
    assert "listen first" in reply and seen == ["in", "out"]
    assert think.last_prompt_debug == {"mode": "reflection", "topic": "overview"}
    monkeypatch.setattr(hooks, "gate_respond", lambda **kw: ("refuse", "blocked", ""))
    monkeypatch.setattr(think, "_emit", lambda *a, **kw: None)
    assert think.route("How are you feeling?") == "blocked"


@pytest.fixture
def local_think(tmp_path, monkeypatch):
    from agentic import agentic as ag
    from cognition.attention import EdgeCognitiveState
    from cognition.conscience import hooks

    monkeypatch.setenv("USER_SPACE_ROOT", str(tmp_path / "users"))
    monkeypatch.setenv("WORKSPACE_ROOT", str(tmp_path / "work"))
    monkeypatch.setattr(think_module, "_AGENTIC_MODE_ON", True)
    monkeypatch.setattr(think_module, "current_user_id", lambda: "test-local")
    monkeypatch.setattr(ag, "current_user_id", lambda: "test-local")
    monkeypatch.setattr(EdgeCognitiveState, "should_attempt", lambda *a, **kw: (True, "", "proceed"))
    think = _bare_think()
    think._client = None
    think._history = []
    think._history_lock = threading.RLock()
    calls = []
    monkeypatch.setattr(hooks, "gate_respond", lambda **kw: calls.append("in") or ("allow", "", ""))
    monkeypatch.setattr(ag, "_gate_tool_call", lambda name, *a, **kw: calls.append(name))
    monkeypatch.setattr(think, "_route_intent", lambda *a, **kw: pytest.fail("unexpected intent model"))
    monkeypatch.setattr(think, "agentic_chat", lambda *a, **kw: pytest.fail("unexpected agent model"))
    monkeypatch.setattr(think, "_emit", lambda *a, **kw: None)
    monkeypatch.setattr(think, "_finalize_response", lambda raw, reply, **kw: calls.append("out") or reply)
    return think, calls


def test_local_route_keeps_policy_and_history_without_generative_routing(local_think, monkeypatch):
    from cognition.conscience import hooks
    from agentic import agentic as ag

    think, calls = local_think
    raw = "Convert 50 km to miles"
    reply = think.route(raw)
    assert "31.06856" in reply and calls == ["in", "unit_convert", "out"]
    assert think.last_turn() == (raw, reply)
    assert not think._active_user_ids
    calls.clear()
    monkeypatch.setattr(ag, "_gate_tool_call", lambda *a, **kw: {"decision": "refuse"})
    assert "31.06856" not in think.route(raw) and calls == ["in", "out"]
    calls.clear()
    monkeypatch.setattr(hooks, "gate_respond", lambda **kw: ("refuse", "blocked", ""))
    assert think.route(raw) == "blocked" and not calls


def test_tracked_calculation_journals_verified_output_only(local_think):
    from agentic.tasks import task_overview

    think, calls = local_think
    assert "0.3" in think.route("/task Calculate 0.1 + 0.2")
    assert calls == ["in", "calculate", "out"]
    assert "done" in task_overview("test-local")
    assert "divide by zero" in think.route("/task Calculate 1/0")
    assert "paused" in task_overview("test-local")
    assert "done" not in task_overview("someone-else")


def test_constraint_forwards_to_chat_without_local_tool(local_think, monkeypatch):
    from cognition.conscience import hooks
    think, calls = local_think
    monkeypatch.setattr(hooks, "gate_respond", lambda **kw: ("caution", "", "clarify"))
    monkeypatch.setattr(think, "chat", lambda *a, **kw: kw["system_note"])
    assert think.route("Calculate 1+2") == "clarify"
    assert not calls


def test_direct_feedback_is_gated_and_immediately_explainable(local_think, monkeypatch):
    from cognition.attention import EdgeCognitiveState
    from cognition.conscience import hooks

    think, calls = local_think
    state = EdgeCognitiveState()
    monkeypatch.setattr("cognition.attention.for_identity", lambda uid: state)
    assert "challenge" in think.route("When I ask for feedback, challenge my assumptions.")
    assert "challenge" in think.route("/reflect learning")
    assert calls == ["in", "out", "in", "out"]
    monkeypatch.setattr(hooks, "gate_respond", lambda **kw: ("refuse", "blocked", ""))
    assert think.route("When I ask for feedback, be gentle.") == "blocked"
    assert state.snapshot()["preferences"]["feedback_style"] == "challenge"


@pytest.mark.parametrize("action", ["clarify", "defer", "degrade_chat"])
def test_known_read_only_requests_stay_grounded_when_the_planner_is_uncertain(local_think, monkeypatch, action):
    from cognition.attention import EdgeCognitiveState
    from cognition.conscience import hooks
    from agentic.tasks import open_task

    think, calls = local_think
    monkeypatch.setattr(EdgeCognitiveState, "should_attempt", lambda *a, **k: (False, "low confidence", action))
    monkeypatch.setattr(think, "_soft_gate_reply", lambda *a, **k: "deferred heavy work")
    with open_task("test-local", goal="Example project"):
        pass
    assert "simulate self-awareness" in think.route("Are you conscious?")
    assert "Example project" in think.route("/tasks")
    assert "120" in think.route("/calc (12.5+2.5)*8")
    assert think.route("/reflect skills")
    assert think.last_prompt_debug == {"mode": "reflection", "topic": "skills"}
    assert calls == ["in", "out", "in", "out", "in", "calculate", "out", "in", "out"]
    for raw in ("Write me a program", "/task Save a note", 'Translate "Hi" into French',
                'Calculate 2+2 and save it as a note titled "New"'):
        assert think.route(raw) == "deferred heavy work"
    monkeypatch.setattr(hooks, "gate_respond", lambda **kw: ("refuse", "blocked", ""))
    assert think.route("Are you conscious?") == "blocked"
    assert think.route("/calc 2+2") == "blocked"
