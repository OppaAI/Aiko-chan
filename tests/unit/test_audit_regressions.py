"""Regression coverage for runtime failures found in the repository audit."""
from unittest.mock import Mock

import pytest


def test_spreading_activation_has_bounded_weighted_hops(monkeypatch):
    from cognition.memory import entity
    monkeypatch.setattr(entity, 'MEMORY_SPREADING_ENABLED', True)
    edges = [('a', 'b', 0.5), ('b', 'c', 1.0), ('c', 'd', 1.0), ('a', 'bad', float('nan'))]
    result = entity.spread_activation(['a'], edges, max_depth=2, decay=0.6, min_strength=0.1)
    assert result == pytest.approx({'a': 1.0, 'b': 0.3, 'c': 0.18})
    assert entity.spread_activation(['b'], [('a', 'b', 1.0)], max_depth=1)['a'] > 0


def test_attention_persist_batches_changes_on_one_bounded_timer(monkeypatch):
    from cognition import attention
    monkeypatch.setattr(attention, 'EDGE_COGNITION_PERSIST', True)
    monkeypatch.setattr(attention, '_persist_timer', None)
    monkeypatch.setattr(attention, '_persist_pending', set())
    timer = Mock()
    monkeypatch.setattr(attention.threading, 'Timer', Mock(return_value=timer))
    state = attention.EdgeCognitiveState.__new__(attention.EdgeCognitiveState)
    state._identity = 'audit-owner'
    saves = Mock()
    state._do_persist = saves
    monkeypatch.setattr(attention, '_states', {'audit-owner': state})
    for _ in range(100):
        state.persist()
    assert attention._persist_pending == {'audit-owner'}
    assert attention._persist_timer is timer
    timer.start.assert_called_once()
    timer.cancel.assert_not_called()
    attention._flush_persist_pending(scheduled=True)  # a stale timer has no claim
    saves.assert_not_called()
    attention.flush_all_persist()
    timer.cancel.assert_called_once()
    saves.assert_called_once()
    assert attention._persist_timer is None
    state.persist()
    assert timer.start.call_count == 2
    monkeypatch.setattr(attention.threading, 'current_thread', lambda: timer)
    attention._flush_persist_pending(scheduled=True)
    assert saves.call_count == 2 and not attention._persist_pending


def test_invalid_workflow_spec_falls_back_to_config(tmp_path, monkeypatch):
    from agentic.workflows.common import spec, config
    (tmp_path / 'spec.json').write_text('{}')
    monkeypatch.setattr(config, 'load_workflow_config', lambda _: {'name': 'fallback'})
    sentinel = object()
    fallback = Mock(return_value=sentinel)
    monkeypatch.setattr(spec, 'coerce_config_to_spec', fallback)
    assert spec.load_spec_for_workflow(tmp_path, graph_id='audit', name='Audit', goal='Check') is sentinel
    fallback.assert_called_once()
