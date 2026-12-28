"""Unit tests for the computer-use toolkit (agentic/toolkit/computer.py)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentic.toolkit import computer


@pytest.fixture()
def x11_session(monkeypatch):
    monkeypatch.setattr(computer, "_detect_session", lambda: {"kind": "x11", "display": ":0", "runtime_dir": "/run/user/0"})


@pytest.fixture()
def helpers_present(monkeypatch):
    """Pretend every helper binary is installed (seam: computer._which)."""
    monkeypatch.setattr(computer, "_which", lambda name: f"/usr/bin/{name}")


def test_headless_returns_clear_error(monkeypatch):
    monkeypatch.setattr(
        computer, "_detect_session",
        lambda: {"kind": None, "display": "", "reason": "no graphical session"},
    )
    out = json.loads(computer.computer_screenshot())
    assert out["ok"] is False
    assert "no graphical session" in out["error"]
    out = json.loads(computer.computer_click(x=5, y=6))
    assert out["ok"] is False


def test_status_reports_helpers(x11_session):
    out = json.loads(computer.computer_status())
    assert out["ok"] is True
    assert out["session"]["kind"] == "x11"
    assert "xdotool" in out["helpers"]


def test_x11_click_command(x11_session, helpers_present, monkeypatch):
    captured = {}

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        return 0, "", ""

    monkeypatch.setattr(computer, "_run", fake_run)
    out = json.loads(computer.computer_click(x=120, y=64, button="right"))
    assert out["ok"] is True
    assert captured["cmd"] == ["xdotool", "mousemove", "120", "64", "click", "3"]


def test_x11_type_uses_argument_separator(x11_session, helpers_present, monkeypatch):
    captured = {}

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        return 0, "", ""

    monkeypatch.setattr(computer, "_run", fake_run)
    out = json.loads(computer.computer_type(text="--delay 0; rm -rf /"))
    assert out["ok"] is True
    # "--" guards against the text being parsed as options; list args = no shell
    assert captured["cmd"][:4] == ["xdotool", "type", "--delay", "25"]
    assert captured["cmd"][-2] == "--"
    assert "rm -rf" in captured["cmd"][-1]


def test_type_empty_text_rejected(x11_session):
    out = json.loads(computer.computer_type(text=""))
    assert out["ok"] is False


def test_key_x11(x11_session, helpers_present, monkeypatch):
    captured = {}
    monkeypatch.setattr(computer, "_run", lambda cmd, **kw: (captured.update(cmd=cmd), (0, "", ""))[1])
    out = json.loads(computer.computer_key(key="Return"))
    assert out["ok"] is True
    assert captured["cmd"] == ["xdotool", "key", "Return"]


def test_screenshot_failure_surfaces_stderr(x11_session, helpers_present, monkeypatch, tmp_path):
    monkeypatch.setattr(computer, "SCREENSHOT_DIR", tmp_path)
    monkeypatch.setattr(computer, "_run", lambda cmd, **kw: (1, "", "scrot: no output"))
    out = json.loads(computer.computer_screenshot())
    assert out["ok"] is False
    assert "scrot" in out["error"]


def test_screenshot_success_writes_path(x11_session, helpers_present, monkeypatch, tmp_path):
    monkeypatch.setattr(computer, "SCREENSHOT_DIR", tmp_path)

    def fake_run(cmd, **kw):
        (tmp_path / Path(cmd[-1]).name).write_bytes(b"png")
        return 0, "", ""

    monkeypatch.setattr(computer, "_run", fake_run)
    out = json.loads(computer.computer_screenshot())
    assert out["ok"] is True
    assert out["bytes"] == 3
    assert out["session"] == "x11"
