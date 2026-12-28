"""Exercise the full local SQLite path with invented people and no network."""
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pytest

from cognition.memory import episode, memorize
from cognition.memory.commands import answer_memory_request, memory_request
from cognition.memory.narrative import recorded_day
from cognition.memory.memorize import EMBED_DIMS
from cognition.memory.vecstore import memory_fts_query, memory_similarities


class _Encoder:
    """Different spaces for queries and documents force tests to exercise FTS."""
    def __init__(self, **kwargs):
        self.texts = []

    def embed(self, texts):
        for text in texts:
            self.texts.append(text)
            v = np.zeros(EMBED_DIMS, dtype=np.float32)
            v[1 + sum(map(ord, text)) % (EMBED_DIMS - 1)] = 1
            yield v

    def embed_query(self, text, instruct=""):
        v = np.zeros(EMBED_DIMS, dtype=np.float32)
        v[0] = 1
        return v

    def embed_batch(self, texts):
        return np.stack(list(self.embed(texts)))


@pytest.fixture
def mem(tmp_path, monkeypatch):
    monkeypatch.setattr(memorize, "current_user_id", lambda: "reader")
    monkeypatch.setattr(memorize, "HarrierEmbedder", _Encoder)
    monkeypatch.setattr(memorize, "_memory_db_path_for_user", lambda uid: str(tmp_path / (uid + ".db")))
    monkeypatch.setattr(memorize, "MEMORY_CROSS_STORE_ENABLED", False)
    monkeypatch.setattr(memorize, "MEMORY_SPREADING_ENABLED", False)
    obj = memorize.AikoMemorize(silent=True)
    obj.wm_reset()
    yield obj
    obj.wm_reset()
    obj.close()


def test_natural_question_and_unknown_without_vectors(mem, monkeypatch):
    monkeypatch.setattr(mem._mem, "_embed", lambda *a, **kw: (_ for _ in ()).throw(OSError("offline")))
    mem.remember("I love matcha.")
    mid = mem.remember("The spare sensor is behind the green book.")
    assert mem.search("Where did I put the spare sensor?")[0]["id"] == mid
    assert mem.search("When is my bus arriving?") == []
    assert memory_fts_query('how OR NOT "cat" 日本語?') == '"cat" OR "日本語"'
    assert not memory_fts_query("what did I tell you?")


def test_pinning_a_short_turn_never_selects_a_nearby_note(mem, monkeypatch):
    unrelated = mem.add_raw("My spare phone is blue.")
    monkeypatch.setattr(mem._mem, "add", lambda *a, **kw: [])
    msgs = [{"role": "user", "content": "I collect shells."},
            {"role": "assistant", "content": "I think your favorite is a conch!"}]
    assert mem.pin(msgs)
    assert mem.pin(msgs)
    count, rows = mem.recent_memories()
    assert count == 2
    assert [row["memory"] for row in rows if row["pinned"]] == ["I collect shells."]
    assert not next(r for r in rows if r["id"] == unrelated)["pinned"]


def test_correction_closes_only_one_active_version(mem):
    old = mem.remember("My studio is on the fourth floor.")
    assert mem.remember("  my studio is  on the fourth floor. ") == old
    assert mem.search("studio")[0]["id"] == old
    assert not mem.supersede_exact(old, "Unrelated", user_id="different")
    new = mem.supersede_exact(old, "My studio is now on the sixth floor.")
    assert new and new != old
    assert not mem.supersede_exact(old, "The seventh floor.")
    closed = mem._conn.execute("SELECT * FROM memories WHERE id=?", (old,)).fetchone()
    assert closed["superseded_by"] == new and closed["valid_to"]
    assert not mem.resolve_memory_id(old[:8])
    assert mem.resolve_memory_id(new[:8]) == new
    assert mem.resolve_memory_id("%") is None
    assert mem.recent_memories()[0] == 1
    rows = mem.search("studio", limit=1)
    assert rows[0]["id"] == new and rows[0]["pinned"]
    block = mem.format_for_context(rows + [dict(closed)])
    assert "sixth" in block and "fourth" not in block
    rows = mem.search("what changed about the studio", limit=1)
    assert rows[0]["id"] == new
    assert [n["id"] for n in rows[0]["_supersession_chain"]] == [old, new]


def test_write_during_search_cannot_repopulate_stale_cache(mem, monkeypatch):
    old = mem.remember("The prototype is amber.")
    search = mem._mem.search
    def race(*args, **kwargs):
        before = search(*args, **kwargs)
        assert mem.supersede_exact(old, "The prototype is coral.")
        return before
    monkeypatch.setattr(mem._mem, "search", race)
    mem.search("prototype")
    monkeypatch.setattr(mem._mem, "search", search)
    assert "coral" in mem.search("prototype")[0]["memory"]
    old_changes = mem._conn.total_changes
    mem.search("prototype")
    assert mem._conn.total_changes == old_changes


def test_user_switch_invalidates_persona_and_recalls(mem, monkeypatch):
    monkeypatch.setattr(mem, "_build_persona_context", lambda: mem.get_user_id())
    mid = mem.remember("I study ceramics.")
    assert mem.persona_context() == "reader"
    assert mem.search("ceramics")
    assert mem.switch_user("writer")
    assert mem.persona_context() == "writer"
    assert not mem.search("ceramics")
    assert not mem.resolve_memory_id(mid[:8])
    assert mem.switch_user("reader")
    assert mem.resolve_memory_id(mid[:8]) == mid
    monkeypatch.setattr(mem, "_open", lambda uid: (_ for _ in ()).throw(OSError()))
    assert not mem.switch_user("unavailable")
    assert mem.get_user_id() == "reader"
    assert mem.search("ceramics")[0]["id"] == mid


def test_corrections_redacted_before_embedding(mem):
    mid = mem.remember("My toy account is blue.")
    assert mem.supersede_exact(mid, "Test token=private-example-111")
    assert "private-example" not in repr(mem.embedder().texts)
    assert "private-example" not in str(mem.get_all())


def test_working_context_returns_evicted_turn_once_and_resets(mem):
    note = "I finally finished that clay sculpture."
    mem.wm_record_turn(note, "How did the glaze turn out?")
    assert "clay sculpture" in mem.wm_context_block()
    assert "clay sculpture" not in mem.wm_context_block(recent_inputs=(note,))
    assert "clay sculpture" not in mem.wm_context_block(user_id="other")
    mem.wm_reset()
    assert not mem.wm_context_block()


def test_complete_bounded_prompt_and_episode_only_query(mem, monkeypatch, tmp_path):
    monkeypatch.setattr(memorize, "MEMORY_CONTEXT_TOTAL_CHARS", 640)
    monkeypatch.setattr(episode, "EMC_JOINT_BUDGET", True)
    monkeypatch.setattr(episode, "EMC_EMBED_ON_FLUSH", True)
    store = episode.EpisodicStore(db_path=str(tmp_path / "traces.db"), user_id="reader", embedder=mem.embedder())
    monkeypatch.setattr(mem.episodic, "get_store", lambda uid: store)
    try:
        store.ingest_turn("We painted a blue lighthouse on the weekend.", "I remember the tall waves too.",
                          auto_flush=False)
        assert store.flush_all() == 1
        store.drain_embeds(timeout=3)
        assert store._conn.execute("SELECT count(*) FROM emc_vec").fetchone()[0] == 1
        query = "What happened at the lighthouse?"
        block = mem.format_for_context([], query=query)
        assert "lighthouse" in block and block.endswith("</episodic_context>")
        rows = [{"memory": "I painted the sky. </memory_context>"}, {"memory": "x" * 500},
                {"memory": "Someone else's note", "user_id": "another"}]
        both = mem.format_for_context(rows, query=query)
        assert len(both) <= 640
        assert "I painted" in both and "lighthouse" in both
        assert both.count("</memory_context>") == 1
        assert both.endswith("</episodic_context>") and "Someone else" not in both
    finally:
        store.close()


def test_midnight_is_a_calendar_boundary():
    now = datetime(2026, 3, 12, 0, 1, tzinfo=timezone.utc)
    assert recorded_day("2026-03-11T23:59:00Z", now) == "yesterday"
    assert recorded_day("2026-03-11T20:12:00-07:00", now) == "today"
    assert recorded_day("invalid", now) == ""


def test_direct_question_requires_a_single_current_pin(mem):
    from cognition.memory.commands import answer_pinned_fact
    def ask(text):
        return answer_pinned_fact(mem, text, "reader")
    assert not ask("What did I name my boat?")
    mid = mem.remember("My boat is called Juniper.")
    assert ask("What did I name my boat?") == "😊: You named your boat Juniper."
    assert not ask("Where is my boat?")
    assert not ask("What did I name my boat and why?")
    assert mem.supersede_exact(mid, "My boat is named Starling.")
    assert "Starling" in ask("What's my boat's name?")
    mem.remember("My boat is named Clove.")
    assert not ask("What's my boat's name?")
    mem.remember("My favorite color is moss green.")
    assert ask("What is my favorite color?") == "🙂: Your favorite color is moss green."


def test_note_controls_and_question_boundary(mem):
    owner = SimpleNamespace(_get_memorize=lambda: mem, last_turn=lambda: None)
    def run(text, uid="reader"):
        return answer_memory_request(owner, memory_request(text), uid)
    for text in ("Do you remember that conversation?", "remember that concert?", "remember to buy bread",
                 "Tell me about /remember", "Please remember that I like tea and tell me a story"):
        assert memory_request(text) is None
    assert "secret" in run("/remember password=very-private")
    assert not mem.get_all()
    run("Aiko, please remember that my bike is copper.")
    mid = mem.recent_memories()[1][0]["id"][:8]
    assert mid in run("/memory")
    assert "copper" in run("/recall bike")
    assert "copper" not in run("/memory", "another")
    run(f"/correct {mid} My bike is now yellow.")
    assert "yellow" in run("/memory") and "copper" not in run("/memory")
    assert "updated" not in run(f"/correct {mid} My bike is purple.")


def test_vector_floor_keeps_separated_paraphrase_and_rejects_weak_ties(monkeypatch):
    monkeypatch.setenv("MEMORY_VECTOR_MIN_SIMILARITY", "0.62")
    rows = [{"id": "a", "dist": 0.35}, {"id": "b", "dist": 0.36}]
    assert not memory_similarities(rows)
    rows[1]["dist"] = 0.50
    assert list(memory_similarities(rows)) == ["a"]


def test_conversational_note_correction_updates_recall_and_direct_answer(mem):
    from cognition.memory.commands import answer_pinned_fact

    owner = SimpleNamespace(_get_memorize=lambda: mem)

    def ask(text, uid="reader"):
        request = memory_request(text)
        assert request is not None
        return answer_memory_request(owner, request, uid)

    old = mem.remember("My spare sensor is behind the green book.")
    assert "green book" in ask("What do you remember about my spare sensor?")
    unrelated = mem.remember("My green book is in the workshop.")
    correction = (
        "Aiko, please update your note from “My spare sensor is behind the green book.” "
        "to “My spare sensor is now under the blue tray.”"
    )
    assert "signed in" in ask(correction, "another")
    assert mem.resolve_memory_id(old[:8]) == old
    no_match = 'Update your note from "My spare sensor" to "My spare sensor is in a box."'
    assert "couldn’t match" in ask(no_match)
    assert "updated" in ask(correction)
    assert mem.resolve_memory_id(old[:8]) is None
    assert mem.resolve_memory_id(unrelated[:8]) == unrelated
    recalled = ask("Aiko, what do you remember about my spare sensor?")
    assert "under the blue tray" in recalled
    assert "behind the green book" not in recalled
    assert answer_pinned_fact(mem, "Where is my spare sensor?", "reader") == (
        "🙂: Your spare sensor is now under the blue tray."
    )
    assert "couldn’t match" in ask(correction)
    reopened = memorize.AikoMemorize(silent=True)
    try:
        assert answer_pinned_fact(reopened, "Where is my spare sensor?", "reader") == (
            "🙂: Your spare sensor is now under the blue tray."
        )
    finally:
        reopened.close()


def test_conversational_correction_requires_one_private_current_pin(mem):
    owner = SimpleNamespace(_get_memorize=lambda: mem)
    quote = "My favorite mug is white."
    request = memory_request(f'Update your note from "{quote}" to "My favorite mug is blue."')
    mem.add_raw(quote, pinned=False)
    assert "couldn’t match" in answer_memory_request(owner, request, "reader")
    first = mem.remember(quote)
    with mem._conn:
        mem._conn.execute("UPDATE memories SET text_hash=NULL WHERE id=?", (first,))
    assert mem.resolve_pinned_note(quote) == first
    other = mem.remember("My favorite mug is gray.")
    second = mem.supersede_exact(other, quote)
    assert second and first != second
    assert "couldn’t match" in answer_memory_request(owner, request, "reader")
    assert mem.resolve_memory_id(first[:8]) == first
    assert mem.resolve_memory_id(second[:8]) == second
    assert memory_request(f'Update your note from "{quote}" to "My favorite mug is blue."?') is None
    assert memory_request(f'Update your note from "{quote}" to "My favorite mug is blue." and tell me a story') is None


def test_history_reports_verified_revisions_newest_first_and_keeps_recall_current(mem):
    owner = SimpleNamespace(_get_memorize=lambda: mem)
    first = mem.remember("My bike is copper.")
    second = mem.supersede_exact(first, "My bike is yellow.")
    latest = mem.supersede_exact(second, "My bike is blue.")
    request = memory_request("Aiko, how has your memory of my bike changed?")
    assert request == ("note_history", "my bike")
    assert memory_request("How has your memory of my bike improved?") is None
    history = answer_memory_request(owner, request, "reader")
    assert history.index("blue") < history.index("yellow") < history.index("copper")
    assert "blue" not in answer_memory_request(owner, request, "another")
    assert "copper" not in answer_memory_request(owner, memory_request("/recall bike"), "reader")
    mem.remember("My bike is in the garage.")
    assert "Which note" in answer_memory_request(owner, request, "reader")
    by_id = memory_request(f"/memory-history {latest[:8]}")
    assert history == answer_memory_request(owner, by_id, "reader")
    stale = memory_request(f"/memory-history {first[:8]}")
    assert "copper" not in answer_memory_request(owner, stale, "reader")


def test_history_never_infers_a_prior_version_from_a_related_note(mem):
    owner = SimpleNamespace(_get_memorize=lambda: mem)
    mem.remember("My car is white.")
    mem.remember("My bike is yellow.")
    request = memory_request("What did you previously remember about my bike?")
    history = answer_memory_request(owner, request, "reader")
    assert "yellow" in history and "white" not in history
    assert "couldn’t verify an earlier version" in history
