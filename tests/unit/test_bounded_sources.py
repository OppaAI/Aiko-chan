"""Source access stays scoped, bounded and usable for multilingual work."""
import json
import tracemalloc

import pytest

from agentic.toolkit import self_improve as src
from cognition.knowledge import codebase


def result(text):
    return json.loads(text.split("\n", 1)[1])


@pytest.fixture
def root(tmp_path, monkeypatch):
    repo = tmp_path / "source"
    repo.mkdir()
    monkeypatch.setattr(src, "REPO_ROOT", repo)
    return repo


def test_unicode_pages_and_filtering_before_pagination(root):
    text = "🌷 こんにちは\napi_key = 'demo-value-for-test'\nPréférences\n"
    (root / "readme.txt").write_text(text)
    safe = src.repo_read_file("readme.txt")
    assert "demo-value" not in safe and "[redacted]" in safe
    for offset in range(0, len(safe), 5):
        page = src.repo_read_file("readme.txt", max_chars=5, offset=offset)
        assert page.split("\n[truncated at ")[0] == safe[offset:offset + 5]
    assert result(src.repo_search_text("préféRENCES"))["matches"][0]["line"] == 3
    assert result(src.repo_search_text("demo-value"))["count"] == 0


@pytest.mark.parametrize("name", [
    ".env.json", "credentials.json", "client-secret.yaml", "secrets/config.txt",
    "logs/private.txt", ".git/config.py", "runs/tools.json", ".venv/code.py",
    "build/generated.js", "node_modules/external.md", "data/notes.md", "private_key.txt",
])
def test_direct_prefix_cannot_override_exclusions(root, name):
    file = root / name
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text("hidden-test-value")
    assert src.repo_read_file(name).startswith("[repo read failed")
    assert src.repo_search_text("hidden", prefix=name).startswith("[repo search failed")
    assert src.repo_file_tree(name).startswith("[repo tree failed")
    assert result(src.repo_search_text("hidden"))["count"] == 0
    assert not result(src.repo_file_tree())["files"]
    assert not codebase._should_index(file, name)


def test_reject_links_including_parent_and_named_pipe(root, tmp_path):
    import os

    outside = tmp_path / "other.txt"
    outside.write_text("outside")
    (root / "link.txt").symlink_to(outside)
    (root / "folder").symlink_to(tmp_path)
    (root / "hard.txt").hardlink_to(outside)
    os.mkfifo(root / "pipe.txt")
    for name in ["link.txt", "folder/other.txt", "hard.txt", "pipe.txt", "../other.txt"]:
        assert src.repo_read_file(name).startswith("[repo read failed")
    assert result(src.repo_search_text("outside"))["count"] == 0
    assert not result(src.repo_file_tree())["files"]


def test_partial_scan_markers_and_no_split_secret(root, monkeypatch):
    (root / "main.py").write_text("some line\npassword = 'masked value'\nmore code\n")
    monkeypatch.setattr(src, "_Scan", lambda: scan_factory(remaining=29))
    assert "masked" not in src.repo_read_file("main.py")
    report = result(src.repo_search_text("more"))
    assert report["partial"] and report["count"] == 0


scan_factory = src._Scan


def test_private_key_and_search_match_across_chunk(root):
    body = "block\n" * 10922
    body += "a-cross-boundary-🌍-match\n"
    body += "-----BEGIN PRIVATE KEY-----\nsecret material\n-----END PRIVATE KEY-----\n"
    body += "hello\n"
    (root / "notes.txt").write_text(body)
    assert result(src.repo_search_text("CROSS-boundary-🌍"))["matches"][0]["line"] == 10923
    assert result(src.repo_search_text("hello"))["matches"][0]["line"] == 10927
    assert result(src.repo_search_text("secret material"))["count"] == 0
    page = src.repo_read_file("notes.txt", offset=len(body) - 115)
    assert "secret material" not in page and "hello" in page


def test_multiple_pages_keep_character_offsets_on_large_file(root):
    body = ("🕰️ blå 漢字\n" * 2000) + "finished"
    (root / "sample.md").write_text(body)
    for offset in (0, 3900, 8500, len(body)-8):
        page = src.repo_read_file("sample.md", offset=offset, max_chars=335)
        assert page.split("\n[truncated at ")[0] == body[offset:offset + 335]


def test_narrow_search_does_not_materialize_whole_file(root):
    with (root / "notes.txt").open("w") as stream:
        for _ in range(2048):
            stream.write("z" * 1023 + "\n")
        stream.write("found at the end")
    if tracemalloc.is_tracing():
        pytest.skip("memory tracing already active")
    tracemalloc.start()
    try:
        page = src.repo_read_file("notes.txt", max_chars=150)
        report = result(src.repo_search_text("found at the end"))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert "offset=150" in page
    assert report["matches"][0]["line"] == 2049 and not report["partial"]
    assert peak < 1_048_576


def test_prune_before_entering_and_stop_at_entry_limit(root, monkeypatch):
    (root / "dist").mkdir()
    for index in range(5):
        (root / "dist" / f"generated-{index}.txt").touch()
    (root / "real.py").touch()
    (root / "code.py").touch()
    monkeypatch.setattr(src, "_MAX_ENTRIES", 3)
    tree = result(src.repo_file_tree())
    assert set(tree["files"]) == {"real.py", "code.py"}
    assert not tree["partial"]
    assert result(src.repo_file_tree(limit=1))["partial"]
    (root / "extra.py").touch()
    assert result(src.repo_search_text("missing"))["partial"]
