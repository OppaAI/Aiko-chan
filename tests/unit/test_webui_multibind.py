"""WebUI listener isolation: one shared loop, per-listener failure containment.

Uses real sockets on loopback plus a non-routable TEST-NET address for the
failure cases (bind fails instantly with EADDRNOTAVAIL), so no full Aiko
boot is required. HTTP_PORT is redirected to a free ephemeral port to avoid
clashing with a running instance.
"""
from __future__ import annotations

import socket
import threading

import pytest

from interface.webui import webui as W

_TESTNET_BAD = "192.0.2.123"  # RFC 5737 — never assignable locally


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@pytest.fixture()
def inst(monkeypatch):
    monkeypatch.setattr(W, "_make_ssl_context", lambda *a, **k: None)
    monkeypatch.setattr("socket.gethostbyname", lambda host: "127.0.0.1")
    monkeypatch.setattr(W, "HTTP_PORT", _free_port())

    w = W.AikoWeb.__new__(W.AikoWeb)
    w._lock = threading.Lock()
    w._servers_started = False
    w._http_server = None
    w._http_extra_servers = {}
    w._http_extra_threads = []
    w._http_thread = None
    w._http_started = False
    w._http_error = None
    w._loop_ready = threading.Event()
    w._clients = set()
    w._client_users = {}
    yield w
    w.stop_servers()


def test_extra_listener_failure_does_not_stop_primary(inst, monkeypatch):
    monkeypatch.setattr(W, "WEBUI_BIND_HOST", f"127.0.0.1,{_TESTNET_BAD}")
    inst._start_servers()  # must NOT raise: the bad extra is contained
    assert inst._http_started is True
    assert inst._http_server is not None
    assert inst._http_server.started is True


def test_primary_listener_failure_fails_boot_loudly(inst, monkeypatch):
    monkeypatch.setattr(W, "WEBUI_BIND_HOST", f"{_TESTNET_BAD},127.0.0.1")
    with pytest.raises(RuntimeError, match="listener failed to start"):
        inst._start_servers()
    assert inst._http_started is False


def test_single_host_still_boots(inst, monkeypatch):
    monkeypatch.setattr(W, "WEBUI_BIND_HOST", "127.0.0.1")
    inst._start_servers()
    assert inst._http_started is True
    assert inst._http_server.started is True
