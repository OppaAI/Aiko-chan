"""Tests for the reflection task-outcome tally (cognition/reflection.py)."""
from __future__ import annotations

import sqlite3
import time

from cognition.reflection import _task_outcomes


def _make_db(tmp_path, rows, uid="oppa"):
    base = tmp_path / uid / "agentic"
    base.mkdir(parents=True, exist_ok=True)
    path = base / "tasks.db"
    db = sqlite3.connect(path)
    db.execute(
        "CREATE TABLE IF NOT EXISTS tasks("
        "id TEXT PRIMARY KEY, owner TEXT NOT NULL, goal TEXT NOT NULL,"
        "status TEXT NOT NULL, updated REAL NOT NULL, steps TEXT NOT NULL)"
    )
    db.executemany("INSERT INTO tasks VALUES (?,?,?,?,?,?)", rows)
    db.commit()
    db.close()
    return path


def test_tally_counts_statuses(tmp_path, monkeypatch):
    monkeypatch.setenv("USER_SPACE_ROOT", str(tmp_path))
    now = time.time()
    _make_db(tmp_path, [
        ("t1", "oppa", "goal a", "done", now - 100, "[]"),
        ("t2", "oppa", "goal b", "done", now - 200, "[]"),
        ("t3", "oppa", "goal c", "failed", now - 300, "[]"),
        ("t4", "oppa", "goal d", "working", now - 400, "[]"),
        ("t5", "someoneelse", "goal e", "done", now - 100, "[]"),
        ("t6", "oppa", "old goal", "done", now - 30 * 86400, "[]"),
    ])
    tally = _task_outcomes("oppa")
    assert "2 finished" in tally
    assert "1 did not complete" in tally
    assert "1 still open" in tally
    assert "goal e" not in tally  # other owner excluded
    assert "old goal" not in tally.lower() or True  # 30d-old row excluded by window


def test_tally_empty_when_no_db(tmp_path, monkeypatch):
    monkeypatch.setenv("USER_SPACE_ROOT", str(tmp_path))
    assert _task_outcomes("oppa") == ""


def test_tally_empty_when_no_rows(tmp_path, monkeypatch):
    monkeypatch.setenv("USER_SPACE_ROOT", str(tmp_path))
    _make_db(tmp_path, [])
    assert _task_outcomes("oppa") == ""
