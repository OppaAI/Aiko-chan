"""
tests/conftest.py

Shared pytest fixtures and configuration.
"""
from __future__ import annotations

import hashlib
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

# Real-service runs require an explicit opt-in; normal tests get private paths
# before config/auth/log modules are imported, including during collection.
_LIVE = "--run-live" in sys.argv
# --run-live opts into real services (llama/embedders), never into writing test
# identities under the operator's real ~/.aiko. User space stays in /tmp unless
# AIKO_ALLOW_REAL_USER_DIRS=1 says otherwise on purpose.
_ALLOW_REAL_USER_DIRS = (os.getenv("AIKO_ALLOW_REAL_USER_DIRS") or "").strip().lower() in (
    "1", "true", "yes")
_TEST_ROOT = (tempfile.TemporaryDirectory(prefix="aiko-pytest-")
              if not _ALLOW_REAL_USER_DIRS else None)
if _TEST_ROOT is not None:
    for key, suffix in {"WORKSPACE_ROOT": "workspace", "USER_SPACE_ROOT": "users",
                        "ENV_AGE_PATH": "no-secrets.age", "AIKO_LOG_DIR": "logs",
                        "EMBED_CACHE_PATH": "embeddings",
                        "GRASP_LIVE_STATE_PATH": "grasp/live.json",
                        "GRASP_JOURNAL_DIR": "grasp/journal",
                        "AIKO_SESSION_FILE": "sessions.json"}.items():
        os.environ[key] = str(Path(_TEST_ROOT.name) / suffix)

# The Jetson's local services are often live during a test run. Keep unit
# verdicts and familiarity scores independent of their current model state.
if not _LIVE:
    os.environ.update(CCC_LAYA_BASE_URL="", CCC_SLM_BASE_URL="", PREF_SEMANTIC="0",
                      AIKO_FLY_CATALOG_PATH="")


def pytest_addoption(parser):
    parser.addoption("--run-live", action="store_true", default=False,
                     help="Allow explicitly selected perf tests to use real configured services.")


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--run-live"):
        for item in items:
            if item.get_closest_marker("perf"):
                item.add_marker(pytest.mark.skip(reason="real performance runs require --run-live"))

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# Mirror interface/mcp_server/social/server.py: it inserts interface/mcp_server
# so the social MCP package is importable as top-level `social`. Tests that
# import interface.mcp_server.social.* submodules directly need the same layout.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "interface" / "mcp_server"))
from system.config import load_config
load_config()


@pytest.fixture(scope="session", autouse=True)
def setup_test_env():
    """Session-wide test environment setup."""
    # Create temp workspace
    workspace = Path(tempfile.mkdtemp(prefix="aiko_test_"))
    os.environ["WORKSPACE_ROOT"] = str(workspace)
    yield workspace
    # Cleanup
    import shutil
    shutil.rmtree(workspace, ignore_errors=True)


@pytest.fixture
def fake_embedder():
    """Deterministic embedder for tests."""
    class FakeEmbedder:
        def __init__(self, dim=384):
            self.dim = dim

        def embed_query(self, text: str, instruct: str = "") -> np.ndarray:
            seed = int.from_bytes(hashlib.sha256((text + instruct).encode()).digest()[:8], "big")
            return np.random.default_rng(seed).normal(size=self.dim).astype(np.float32)

        def embed_batch(self, texts: list[str]) -> np.ndarray:
            return np.stack([self.embed_query(t) for t in texts]) if texts else np.empty((0, self.dim), dtype=np.float32)

    return FakeEmbedder()


@pytest.fixture
def mock_llm_client():
    """Mock LLM client with configurable responses."""
    class MockLLMClient:
        def __init__(self, responses: list[str] = None, latency_ms: float = 10):
            self.responses = responses or ["Mock response"]
            self.latency_ms = latency_ms
            self.call_count = 0
            self.idx = 0
            self.last_messages = None

        @property
        def chat(self):
            mock_chat = MagicMock()
            mock_chat.completions = MagicMock()
            mock_chat.completions.create = self._create
            return mock_chat

        def _create(self, model, messages, **kwargs):
            import time
            time.sleep(self.latency_ms / 1000.0)
            if self.idx < len(self.responses):
                resp = self.responses[self.idx]
            else:
                resp = self.responses[-1]
            self.idx += 1
            self.call_count += 1
            self.last_messages = messages
            mock_resp = MagicMock()
            mock_resp.choices = [MagicMock(message=MagicMock(content=resp))]
            return mock_resp

    return MockLLMClient


@pytest.fixture
def mock_owner(mock_llm_client, fake_embedder):
    """Mock AikoThink owner."""
    owner = MagicMock()
    owner._client = mock_llm_client()
    owner._llm_model = "test-model"
    owner._history = []
    owner._history_lock = MagicMock()
    owner._history_lock.__enter__ = MagicMock(return_value=None)
    owner._history_lock.__exit__ = MagicMock(return_value=False)
    owner._memorize = MagicMock()
    owner._memorize._mem = MagicMock()
    owner._memorize._mem._embedder = fake_embedder
    owner._store_async = MagicMock()
    owner._emit = MagicMock()
    return owner


@pytest.fixture
def temp_workspace(tmp_path, monkeypatch):
    """Temporary workspace directory."""
    monkeypatch.setenv("WORKSPACE_ROOT", str(tmp_path))
    return tmp_path


# ─── Test Data Fixtures ──────────────────────────────────────────────────────

@pytest.fixture
def seeded_knowledge_db(tmp_path, fake_embedder):
    """Create a knowledge DB with test data."""
    db_path = tmp_path / "knowledge.db"
    conn = _connect(str(db_path))

    import sqlite_vec
    now = "2024-01-01T00:00:00"

    # Insert test documents
    docs = [
        ("doc-1", "Quantum Computing", "Quantum computing uses qubits. Qubits can be in superposition and entanglement."),
        ("doc-2", "Classical Computing", "Classical computers use bits. Bits are either 0 or 1. No superposition."),
        ("doc-3", "Machine Learning", "Machine learning trains models on data. Neural networks are a common approach."),
        ("doc-4", "Quantum Algorithms", "Shor's algorithm factors integers. Grover's algorithm searches unstructured databases."),
    ]

    for doc_id, title, text in docs:
        conn.execute(
            "INSERT INTO learned_docs (id, user_id, title, source, kind, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (doc_id, "test_user", title, "test", "ingested", now)
        )
        chunks = [text[i:i+100] for i in range(0, len(text), 80)]
        for j, chunk in enumerate(chunks):
            chunk_id = f"{doc_id}-chunk-{j}"
            vec = fake_embedder.embed_query(chunk)
            conn.execute(
                "INSERT INTO learned_chunks (id, doc_id, chunk_index, text, created_at) VALUES (?, ?, ?, ?, ?)",
                (chunk_id, doc_id, j, chunk, now)
            )
            conn.execute(
                "INSERT INTO learned_chunks_vec (id, embedding) VALUES (?, ?)",
                (chunk_id, sqlite_vec.serialize_float32(vec.tolist()))
            )
            conn.execute(
                "INSERT INTO learned_chunks_fts (id, text) VALUES (?, ?)",
                (chunk_id, chunk)
            )

    conn.commit()
    yield conn
    conn.close()


# ─── Common Mock Patches ─────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def mock_external_services(request):
    """Auto-mock external services to prevent network calls in tests."""
    if request.node.get_closest_marker("perf") and request.config.getoption("--run-live"):
        yield
        return
    # Mock requests module at the system level so any import gets the mock,
    # while keeping the real exceptions namespace (raising/catching
    # requests.exceptions.* in retry logic requires real BaseException classes).
    import requests as _real_requests
    import sys
    original_requests = sys.modules.get('requests')
    mock_requests = MagicMock()
    mock_requests.exceptions = _real_requests.exceptions
    mock_requests.get.return_value = MagicMock(
        status_code=200,
        json=lambda: {"results": [{"title": "Test", "url": "https://example.com", "content": "Test"}]}
    )
    sys.modules['requests'] = mock_requests
    yield
    if original_requests:
        sys.modules['requests'] = original_requests
    else:
        del sys.modules['requests']


# ─── Import helpers (avoid circular imports) ──────────────────────────────────

def _connect(db_path: str):
    """Import connect function at runtime to avoid circular imports."""
    from cognition.knowledge import connect as connect_fn
    return connect_fn(db_path)
