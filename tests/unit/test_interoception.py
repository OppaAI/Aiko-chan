"""Unit tests for interoception (cognition/interoception.py)."""
from __future__ import annotations

import pytest

from cognition import interoception


@pytest.fixture(autouse=True)
def fresh_cache(monkeypatch):
    monkeypatch.setattr(interoception, "_cache", (0.0, {}))


def _read_override(**values):
    base = {"ram_percent": 50.0, "swap_gb": 0.0, "load1": 0.2, "temp_c": 45.0}
    base.update(values)
    return base


def test_calm_default(monkeypatch):
    monkeypatch.setattr(interoception, "_read", lambda: _read_override())
    line = interoception.body_line()
    assert "calm" in line
    assert "45.0°C" in line
    assert "simulated" in line


def test_memory_strain(monkeypatch):
    monkeypatch.setattr(interoception, "_read", lambda: _read_override(ram_percent=95.0, swap_gb=4.6))
    state = interoception.body_state()
    assert state["feeling"] == "strained"
    assert "economical" in state["guidance"]
    assert "4.6GB swap" in interoception.body_line()


def test_hot(monkeypatch):
    monkeypatch.setattr(interoception, "_read", lambda: _read_override(temp_c=76.0))
    assert interoception.body_state()["feeling"] == "hot"


def test_overheating(monkeypatch):
    monkeypatch.setattr(interoception, "_read", lambda: _read_override(temp_c=88.0, ram_percent=98.0))
    assert interoception.body_state()["feeling"] == "overheating"


def test_busy_load(monkeypatch):
    monkeypatch.setattr(interoception, "_read", lambda: _read_override(load1=5.0))
    assert interoception.body_state()["feeling"] == "busy"


def test_cache_holds_within_ttl(monkeypatch):
    calls = {"n": 0}

    def counting_read():
        calls["n"] += 1
        return _read_override()

    monkeypatch.setattr(interoception, "_read", counting_read)
    interoception.body_state()
    interoception.body_state()
    interoception.body_line()
    assert calls["n"] == 1


def test_no_telemetry_returns_empty(monkeypatch):
    monkeypatch.setattr(interoception, "_read", lambda: {})
    assert interoception.body_line() == ""
    assert interoception.body_state() == {}


def test_power_mode_included(monkeypatch):
    monkeypatch.setattr(interoception, "_read", lambda: {**_read_override(), "power_mode": "MAXN_SUPER"})
    line = interoception.body_line()
    assert "MAXN_SUPER" in line
