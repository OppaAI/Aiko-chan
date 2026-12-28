"""Unit tests for the autonomy night pass (cognition/autonomy.py)."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from cognition import autonomy


class _FakeMemorize:
    def __init__(self, uid="oppa"):
        self._uid = uid

    def get_user_id(self):
        return self._uid


def _now():
    return datetime(2026, 12, 27, 23, 30, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def user_space(tmp_path, monkeypatch):
    monkeypatch.setenv("USER_SPACE_ROOT", str(tmp_path))


@pytest.fixture(autouse=True)
def fixed_clock(monkeypatch):
    monkeypatch.setattr(autonomy, "local_now", _now, raising=False)
    import system.bioclock as bioclock

    monkeypatch.setattr(bioclock, "local_now", lambda *a, **kw: _now(), raising=False)


def test_run_creates_proposals_once_per_day(monkeypatch):
    monkeypatch.setenv("AUTONOMY_INTERESTS", "memory systems, jetson tuning")
    first = autonomy.run_night_pass(_FakeMemorize())
    assert first["success"] is True
    assert first["count"] >= 1
    second = autonomy.run_night_pass(_FakeMemorize())
    assert second.get("skipped") is True
    night = autonomy.read_night("oppa", "2026-12-27")
    ids = [p["id"] for p in night["proposals"]]
    assert ids == [f"night-2026-12-27-{i}" for i in range(1, first["count"] + 1)]


def test_budget_cap(monkeypatch):
    monkeypatch.setenv("AUTONOMY_MAX_PROPOSALS", "2")
    monkeypatch.setenv("AUTONOMY_INTERESTS", "a, b, c, d, e")
    result = autonomy.run_night_pass(_FakeMemorize(), now=_now())
    assert result["count"] == 2


def test_open_loops_come_first(monkeypatch):
    monkeypatch.setenv("AUTONOMY_INTERESTS", "interest-topic")
    monkeypatch.setattr(autonomy, "_open_loop_candidates", lambda uid: ["Why did the router drop requests yesterday?"])
    proposals = autonomy.build_proposals("oppa")
    assert proposals[0]["source"] == "open_loop"
    assert "router" in proposals[0]["goal"]
    assert any(p["source"] == "interest" for p in proposals)


def test_guest_and_none_skipped():
    assert autonomy.run_night_pass(_FakeMemorize("guest"))["skipped"] is True
    assert autonomy.run_night_pass(None)["skipped"] is True
    assert autonomy.run_night_pass(_FakeMemorize(None))["skipped"] is True


def test_dry_run_writes_nothing(monkeypatch):
    monkeypatch.setenv("AUTONOMY_INTERESTS", "topic")
    result = autonomy.run_night_pass(_FakeMemorize(), dry_run=True)
    assert result["success"] is True
    assert autonomy.read_night("oppa", "2026-12-27") is None


def test_pending_and_resolve(monkeypatch):
    monkeypatch.setenv("AUTONOMY_INTERESTS", "topic")
    autonomy.run_night_pass(_FakeMemorize())
    pending = autonomy.pending_proposals("oppa")
    assert len(pending) >= 1
    pid = pending[0]["id"]
    message = autonomy.resolve_proposal("oppa", pid, outcome="taken")
    assert "taken" in message
    assert all(p["id"] != pid for p in autonomy.pending_proposals("oppa"))


def test_schedule_hook_registers(monkeypatch):
    import system.schedule as schedule

    schedule._SYSTEM_HANDLERS.pop("autonomy_night_pass", None)
    autonomy.register_schedule_hook()
    assert "autonomy_night_pass" in schedule._SYSTEM_HANDLERS
    assert callable(schedule._SYSTEM_HANDLERS["autonomy_night_pass"])
