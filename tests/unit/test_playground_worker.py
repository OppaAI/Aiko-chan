"""Exercise actual worker writes/execution and request assembly at 8K."""
from __future__ import annotations

import json
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from agentic import agentic as ag
from agentic.toolkit import coding, self_improve
from system.playground_sandbox import DOCKER, IMAGE
from system.playground import playground_work_path, worker_skill_text


def payload(text):
    return json.loads(text.split(']', 1)[1])


@pytest.fixture(scope="module")
def sandbox_runtime():
    if not Path(DOCKER[0]).is_file():
        pytest.skip("Docker is required to run isolated Playground scripts")
    probe = subprocess.run([*DOCKER, "image", "inspect", IMAGE], capture_output=True, timeout=10)
    if probe.returncode != 0:
        pytest.skip("The local sandbox image must be provisioned before running container tests")


@pytest.fixture
def playground(tmp_path, monkeypatch):
    root = tmp_path / 'Playground'
    (root / 'sandbox').mkdir(parents=True)
    (root / 'GOALS.md').write_text('# Goals\nBuild a greeting.\n')
    # A real subprocess wrapper with the Playground runner's JSON contract.
    # The marker is visible to the script in the same temporary container.
    (root / 'sandbox/run.py').write_text('''import json, os, pathlib, subprocess, sys
os.environ["PYTHONSAFEPATH"] = "1"
pathlib.Path("runner-used").touch()
sep = sys.argv.index("--")
r = subprocess.run([sys.executable, sys.argv[1], *sys.argv[sep+1:]],
                   cwd=pathlib.Path(sys.argv[1]).parent, capture_output=True, text=True)
print(json.dumps(dict(ok=r.returncode == 0, returncode=r.returncode,
                      stdout=r.stdout, stderr=r.stderr)))
''')
    monkeypatch.setenv('AIKO_PLAYGROUND_DIR', str(root))
    monkeypatch.setenv('USER_SPACE_ROOT', str(tmp_path / 'state'))
    monkeypatch.setattr(ag, '_append_step_trace', lambda *a, **k: None)
    monkeypatch.setattr(ag, '_preference_requires_approval', lambda name: False)
    monkeypatch.setattr(ag, 'current_user_id', lambda: 'worker-test')
    monkeypatch.setattr(ag, 'can_approve', lambda uid: uid == 'worker-test')
    return root


def context(root):
    return ag.AgentContext(user_id='worker-test', run_id='test', worker_root=root)


def execute(root, name, args):
    return ag.execute_tool_with_policy(name, args, ag.TaskState(goal='build'), ctx=context(root), guards=[])


def test_configured_checkout_reads_and_searches_absolute_paths(playground):
    assert 'Build a greeting' in self_improve.repo_read_file(str(playground / 'GOALS.md'))
    found = payload(self_improve.repo_search_text('greeting', prefix=str(playground)))
    assert found['count'] == 1
    assert found['matches'][0]['file'] == str(playground / 'GOALS.md')
    tree = payload(self_improve.repo_file_tree(prefix=str(playground)))
    assert str(playground / 'GOALS.md') in tree['files']


def test_worker_create_patch_and_execute_without_interactive_approval(sandbox_runtime, playground, monkeypatch):
    gate = Mock(return_value=None)
    monkeypatch.setattr(ag, '_gate_tool_call', gate)
    path = 'work/greeting/main.py'
    created = execute(playground, 'repo_write_file', {'relative_path': path, 'content': 'print("hello")\n'})
    assert created.ok, created.content
    changed = execute(playground, 'code_apply_patch', {'relative_path': str(playground / path),
                      'old_text': 'hello', 'new_text': 'hi'})
    assert changed.ok, changed.content
    ran = execute(playground, 'sandbox_run', {'relative_path': path})
    assert ran.ok, ran.content
    assert payload(ran.content)['stdout'] == 'hi\n'
    assert not (playground / 'runner-used').exists()
    assert gate.call_count == 3  # Scoped authorization does not bypass conscience.


@pytest.mark.parametrize('path', ['GOALS.md', 'sandbox/run.py', 'work/file.py',
    '../outside.py', 'work/.git/file.py', 'work/greeting/.git/config.py'])
def test_worker_rejects_writes_outside_goal_work(playground, monkeypatch, path):
    handler = Mock()
    monkeypatch.setattr(ag, '_dispatch_tool_impl', handler)
    result = execute(playground, 'repo_write_file', {'relative_path': path, 'content': 'bad'})
    assert result.error_type == 'worker_scope'
    handler.assert_not_called()


def test_worker_rejects_symlink_escape_and_kill_switch(playground, tmp_path, monkeypatch):
    (playground / 'work').mkdir()
    (playground / 'work/escape').symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match='escapes'):
        playground_work_path('work/escape/out.py')
    (playground / 'loop').mkdir()
    (playground / 'loop/disabled').touch()
    result = execute(playground, 'repo_write_file', {'relative_path': 'work/g/main.py', 'content': 'x=1'})
    assert result.error_type == 'worker_scope'
    assert not (playground / 'work/g/main.py').exists()


def test_worker_cannot_invoke_shell_or_bypass_conscience(playground, monkeypatch):
    assert execute(playground, 'shell_run', {'command': 'pwd'}).error_type == 'worker_scope'
    monkeypatch.setattr(ag, '_gate_tool_call', lambda *a, **k: {'decision': 'refuse'})
    result = execute(playground, 'repo_write_file', {'relative_path': 'work/g/main.py', 'content': 'x=1'})
    assert result.error_type == 'conscience_refuse'
    assert not (playground / 'work/g/main.py').exists()


def test_interactive_code_writes_still_require_approval(playground, monkeypatch):
    monkeypatch.setattr(ag, '_persist_pending_approval', Mock())
    result = ag.execute_tool_with_policy('repo_write_file', {
        'relative_path': str(playground / 'work/g/main.py'), 'content': 'x=1',
    }, ag.TaskState(goal='build'), ctx=ag.AgentContext(user_id='test'), guards=[])
    assert result.error_type == 'needs_approval'


def test_opencode_drafts_to_a_new_playground_file(playground, monkeypatch):
    monkeypatch.setenv("AIKO_OPENCODE_TOKEN", "synthetic-bridge-credential")
    monkeypatch.setenv("AIKO_OPENCODE_MODEL", "pc/coding-model")
    content = "print('Hello from Playground')\n"
    response = Mock()
    response.__enter__ = Mock(return_value=response)
    response.__exit__ = Mock(return_value=False)
    response.read.return_value = json.dumps({
        "ok": True, "text": json.dumps({"content": content}), "session_id": "test-session",
    }).encode()
    bridge = Mock(return_value=response)
    monkeypatch.setattr(coding, "_open_bridge", bridge)

    relative = "work/greeting/main.py"
    result = payload(coding.opencode_coder("Draft a greeting script", worktree=False, auto=True,
                                         playground_path=relative))
    assert result["ok"], result
    assert (playground / relative).read_text() == content
    request = json.loads(bridge.call_args.args[0].data)
    assert request["agent"] == "plan"
    assert request["worktree"] is True
    assert request["auto"] is False
    assert request["model"] == "pc/coding-model"
    assert not payload(coding.opencode_coder("Replace it", playground_path=relative))["ok"]
    assert not payload(coding.opencode_coder("Write here", playground_path="GOALS.md"))["ok"]
    assert bridge.call_count == 1
    patch = (
        "diff --git a/aiko.py b/aiko.py\n--- a/aiko.py\n+++ b/aiko.py\n"
        "@@ -1 +1 @@\n-print('Hello')\n+print('Welcome')\n"
    )
    response.read.return_value = json.dumps({
        "ok": True, "text": json.dumps({"content": patch}), "session_id": "patch-session",
    }).encode()
    artifact = "work/greeting/welcome.patch"
    result = payload(coding.opencode_coder("Propose a new greeting", playground_path=artifact))
    assert result["ok"], result
    assert (playground / artifact).read_text() == patch


def test_playground_opencode_still_requires_approval(playground, monkeypatch):
    monkeypatch.setattr(ag, "_persist_pending_approval", Mock())
    dispatch = Mock()
    monkeypatch.setattr(ag, "_dispatch_tool_impl", dispatch)
    result = ag.execute_tool_with_policy("opencode_coder", {
        "prompt": "Draft a greeting script", "playground_path": "work/greeting/main.py",
    }, ag.TaskState(goal="build"), ctx=ag.AgentContext(user_id="test"), guards=[])
    assert result.error_type == "needs_approval"
    dispatch.assert_not_called()


def test_sandbox_reports_script_failure_even_when_wrapper_exits_zero(sandbox_runtime, playground):
    path = playground / 'work/g/fail.py'
    path.parent.mkdir(parents=True)
    path.write_text('raise RuntimeError("failed goal test")\n')
    result = payload(coding.sandbox_run(str(path)))
    assert result['ok'] is False
    assert result['returncode'] != 0
    assert 'failed goal test' in result['stderr']


def test_worker_can_fix_script_and_repeat_same_test(sandbox_runtime, playground, monkeypatch):
    monkeypatch.setattr(ag, '_gate_tool_call', lambda *a, **k: None)
    state = ag.TaskState('fix script')
    path = 'work/retry/main.py'
    calls = [('1', 'repo_write_file', {'relative_path': path, 'content': 'raise ValueError("broken")'}),
             ('2', 'sandbox_run', {'relative_path': path}),
             ('3', 'repo_write_file', {'relative_path': path, 'content': 'print("fixed")'}),
             ('4', 'sandbox_run', {'relative_path': path})]
    results = list(ag._run_tool_batch(calls, state, context(playground), None, [], set()))
    assert [r[-1].ok for r in results] == [True, False, True, True]
    assert payload(results[-1][-1].content)['stdout'] == 'fixed\n'
    assert not state.failures


def test_worker_loop_fits_8k_without_persona_memory_or_chat_history(sandbox_runtime, playground, monkeypatch):
    monkeypatch.setattr(ag, 'LLM_CTX_SIZE', 8192)
    monkeypatch.setattr(ag, 'AGENT_REACT_BACKEND', 'openai')
    monkeypatch.setattr(ag, '_effective_max_tokens_safe', lambda: 512)
    monkeypatch.setattr(ag, '_gate_tool_call', lambda *a, **k: None)
    monkeypatch.setattr(ag.experience, 'record_experience', lambda *a, **k: None)
    monkeypatch.setattr(ag.skill_learning, 'propose_skill_from_run', lambda *a, **k: None)
    owner = NS(_client=None, _llm_model='test', user_id='worker-test', _memorize=None,
               _history=[{'role': 'user', 'content': 'PERSONAL_HISTORY' * 2000}],
               _history_lock=threading.Lock(), _emit=Mock(), _store_async=Mock(),
               _persona_core=Mock(side_effect=AssertionError('persona fetched')),
               _fetch_memory_and_knowledge=Mock(side_effect=AssertionError('memory fetched')))
    steps = iter([
        ('repo_read_file', {'relative_path': str(playground / 'GOALS.md')}),
        ('repo_write_file', {'relative_path': 'work/g/PLAN.md', 'content': 'Print hi, run and check output.'}),
        ('repo_write_file', {'relative_path': 'work/g/main.py', 'content': 'print("hi")\n'}),
        ('sandbox_run', {'relative_path': 'work/g/main.py'}),
        ('repo_write_file', {'relative_path': 'work/g/CHECKPOINT.md', 'content': 'status: done\nverified: hi'}),
        ('final_answer', {'answer': 'Built and ran greeting.'}),
    ])
    requests = []

    def stream(_owner, messages, tools, max_tokens):
        requests.append(json.loads(json.dumps(messages)))
        assert ag._estimate_messages_tokens(messages, tools) + max_tokens <= 8192
        assert 'PERSONAL_HISTORY' not in json.dumps(messages)
        assert messages[0]['content'] == ag.WORKER_SYSTEM_PROMPT
        assert {s['function']['name'] for s in tools} == ag.WORKER_TOOLS
        name, args = next(steps)
        call = NS(index=0, id=f'call-{len(requests)}', function=NS(name=name, arguments=json.dumps(args)))
        return [NS(usage=None, choices=[NS(delta=NS(content=None, tool_calls=[call]))])]

    monkeypatch.setattr(ag, '_create_agent_stream', stream)
    result = ag.run_agentic_chat(owner, worker_skill_text(), worker_mode=True, lean_context=True)
    assert result == 'Built and ran greeting.'
    assert len(requests) == 6
    assert (playground / 'work/g/main.py').read_text() == 'print("hi")\n'
    assert (playground / 'work/g/CHECKPOINT.md').exists()
    owner._persona_core.assert_not_called()
    owner._fetch_memory_and_knowledge.assert_not_called()
    observations = [m['content'] for m in requests[-1] if m['role'] == 'tool']
    assert any('hi' in s and 'stdout' in s for s in observations)
    assert all('needs_approval' not in s for s in observations)


def test_sandbox_exposes_only_a_disposable_goal_snapshot(sandbox_runtime, playground, monkeypatch):
    monkeypatch.setenv("AIKO_TEST_SENTINEL", "private")
    script = playground / "work/sample/check.py"
    script.parent.mkdir(parents=True)
    (script.parent / "input.txt").write_text("sample")
    (script.parent / ".env").write_text("PRIVATE=example")
    (playground / "work/other").mkdir()
    script.write_text("""
import os, pathlib, socket, sys
assert sys.argv[1:] == ["first", "second"]
assert "AIKO_TEST_SENTINEL" not in os.environ
assert pathlib.Path("../../runner-used").is_file()
assert pathlib.Path("input.txt").read_text() == "sample"
assert not pathlib.Path(".env").exists()
assert not pathlib.Path("../other").exists()
assert not pathlib.Path("../../GOALS.md").exists()
assert not pathlib.Path("/var/run/docker.sock").exists()
assert os.getuid() != 0
assert {name for index, name in socket.if_nameindex()} == {"lo"}
pathlib.Path("input.txt").write_text("temporary change")
print("isolated")
""")
    result = payload(coding.sandbox_run(str(script), "first second"))
    assert result["ok"], result
    assert result["stdout"] == "isolated\n"
    assert (script.parent / "input.txt").read_text() == "sample"


def test_unavailable_sandbox_never_falls_back_to_host_python(playground, monkeypatch):
    script = playground / "work/sample/check.py"
    script.parent.mkdir(parents=True)
    script.write_text("print(123)")
    blocked = Mock(side_effect=FileNotFoundError())
    monkeypatch.setattr(coding, "_run_bounded", blocked)
    result = payload(coding.sandbox_run(str(script)))
    assert not result["ok"] and "Docker" in result["error"]
    blocked.assert_called_once()
    command = blocked.call_args.args[0]
    assert command[0] == DOCKER[0]
    assert "--pull=never" in command and IMAGE in command
    assert "--network=none" in command and "--read-only" in command
    assert "--memory=128m" in command and "--pids-limit=16" in command
    assert str(playground) not in " ".join(command)


def test_sandbox_rejects_linked_inputs_before_dispatch(playground, monkeypatch):
    script = playground / "work/sample/check.py"
    script.parent.mkdir(parents=True)
    script.write_text("print(123)")
    (script.parent / "extra.txt").hardlink_to(playground / "GOALS.md")
    dispatch = Mock()
    monkeypatch.setattr(coding, "_run_bounded", dispatch)
    assert not payload(coding.sandbox_run(str(script)))["ok"]
    dispatch.assert_not_called()


def test_worker_does_not_inherit_authority_from_another_identity(playground, monkeypatch):
    monkeypatch.setattr(ag, "current_user_id", lambda: "other-user")
    denied = execute(playground, "repo_write_file", {"relative_path": "work/g/x.py", "content": "x=1"})
    assert denied.error_type == "worker_scope"
    assert not (playground / "work/g/x.py").exists()


def test_playground_multi_file_imports_with_safepath(sandbox_runtime, playground):
    goal = playground / "work/multi"
    tests = goal / "tests"
    tests.mkdir(parents=True)
    (goal / "demo_math.py").write_text("def twice(n): return n * 2\n")
    (tests / "inputs.py").write_text("VALUE = 21\n")
    check = tests / "check.py"
    check.write_text("from demo_math import twice\nfrom inputs import VALUE\nprint(twice(VALUE))\n")
    result = payload(coding.sandbox_run(str(check)))
    assert result["ok"] and result["stdout"] == "42\n", result


def test_worker_must_verify_after_last_edit_before_marking_goal_complete(playground, monkeypatch):
    monkeypatch.setattr(ag, "_gate_tool_call", lambda *a, **kw: None)
    state = ag.TaskState("build")
    ctx = context(playground)
    def call(name, path, **args):
        return ag.execute_tool_with_policy(name, {"relative_path": path, **args}, state, ctx=ctx)
    def write(path):
        return call("repo_write_file", "work/g/" + path, content="example")
    assert write("main.py").ok
    assert call("repo_write_file", "work/other/other.py", content="example").error_type == "worker_scope"
    assert write("CHECKPOINT.md").ok
    assert write("REPORT.md").error_type == "worker_scope"
    assert not (playground / "work/g/REPORT.md").exists()
    path = str(playground / "work/g/main.py")
    state.record(ag.ToolResult(True, "sandbox_run", {"relative_path": path}, "passed"))
    assert write("REPORT.md").error_type == "worker_scope"
    assert write("CHECKPOINT.md").ok
    assert write("main.py").ok
    assert write("REPORT.md").error_type == "worker_scope"
    state.record(ag.ToolResult(True, "sandbox_run", {"relative_path": path}, "passed"))
    state.record(ag.ToolResult(False, "sandbox_run", {"relative_path": path}, "failed"))
    assert write("CHECKPOINT.md").ok
    assert write("REPORT.md").error_type == "worker_scope"
    state.record(ag.ToolResult(True, "sandbox_run", {"relative_path": path}, "passed"))
    assert write("CHECKPOINT.md").ok
    assert write("REPORT.md").ok
    assert write("main.py").error_type == "worker_scope"


def test_worker_declines_unverified_success_without_tool_receipts(playground, monkeypatch):
    monkeypatch.setattr(ag, "AGENT_REACT_BACKEND", "openai")
    monkeypatch.setattr(ag, "AGENT_MAX_FINAL_REPAIRS", 1)
    monkeypatch.setattr(ag, "_effective_max_tokens_safe", lambda: 512)
    monkeypatch.setattr(ag, "failure_lessons_context", lambda *a, **kw: "")
    recorded = []
    monkeypatch.setattr(ag.CONTEXT_POOL, "submit", lambda fn, *args, **kw: recorded.append(kw))
    owner = NS(_client=None, _llm_model="test", user_id="worker-test", _memorize=None,
               _history=[], _history_lock=threading.Lock(), _emit=Mock(), _store_async=Mock())
    prompts = []
    def stream(_owner, messages, tools, max_tokens):
        prompts.append(json.dumps(messages))
        return [NS(usage=None, choices=[NS(delta=NS(content="Everything passed!", tool_calls=[]))])]
    monkeypatch.setattr(ag, "_create_agent_stream", stream)
    reply = ag.run_agentic_chat(owner, "Build a tool", worker_mode=True, lean_context=True)
    assert "Everything passed!" not in reply
    assert len(prompts) == 2 and "worker_evidence_missing" in prompts[-1]
    assert recorded and all(not entry["verified_ok"] for entry in recorded)


def test_interactive_playground_targets_bound_before_approval(playground, monkeypatch):
    ctx = ag.AgentContext(user_id="worker-test", playground_requested=True)
    save = Mock()
    monkeypatch.setattr(ag, "_persist_pending_approval", save)
    def request(name, **args):
        return ag.execute_tool_with_policy(name, args, ag.TaskState("playground"), ctx=ctx)
    assert request("repo_write_file", relative_path="main.py", content="print(1)").error_type == "playground_scope"
    assert request("code_run_tests", target="tests/unit").error_type == "playground_scope"
    assert request("opencode_coder", prompt="build").error_type == "playground_scope"
    assert request("sandbox_run", relative_path="work/g/main.py", args="print('x')\n").error_type == "invalid_args"
    save.assert_not_called()
    result = request("repo_write_file", relative_path="work/g/main.py", content="print(1)")
    assert result.error_type == "needs_approval"
    assert save.call_args.args[2]["relative_path"] == str(playground / "work/g/main.py")
    assert not (playground / "work/g/main.py").exists()


@pytest.mark.parametrize("url", [
    "http://example.invalid/coder", "https://user@example.invalid/coder",
    "https://example.invalid/another", "file:///tmp/coder", "https://example.invalid/coder?x=1",
])
def test_opencode_rejects_untrusted_transport_without_contact(monkeypatch, url):
    monkeypatch.setenv("AIKO_OPENCODE_URL", url)
    monkeypatch.setenv("AIKO_OPENCODE_TOKEN", "synthetic-bridge-credential")
    opener = Mock()
    monkeypatch.setattr(coding, "_open_bridge", opener)
    result = payload(coding.opencode_coder("Build"))
    assert not result["ok"] and "HTTPS" in result["error"]
    opener.assert_not_called()


def test_opencode_local_bridge_uses_only_the_configured_source_and_rejects_redirects(monkeypatch):
    from http.server import HTTPServer, BaseHTTPRequestHandler
    seen = []
    class Bridge(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, body))
            if len(seen) == 1:
                self.send_response(302)
                self.send_header("Location", "/elsewhere")
                self.end_headers()
                self.wfile.write(b"PRIVATE")
            else:
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"ok":true,"text":"draft"}')

        def do_GET(self):
            seen.append(("redirected", {}))
            self.send_response(400)
            self.end_headers()

        def log_message(self, *a):
            pass

    with HTTPServer(("127.0.0.1", 0), Bridge) as bridge:
        monkeypatch.setenv("AIKO_OPENCODE_URL", f"http://127.0.0.1:{bridge.server_port}/coder")
        monkeypatch.setenv("AIKO_OPENCODE_TOKEN", "synthetic-bridge-credential")
        monkeypatch.setenv("AIKO_OPENCODE_SOURCE_DIR", "/pc/Aiko-chan")
        monkeypatch.setenv("AIKO_OPENCODE_MODEL", "explicit-coder")
        monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
        monkeypatch.setenv("no_proxy", "")
        thread = threading.Thread(target=bridge.serve_forever, daemon=True)
        thread.start()
        try:
            first = payload(coding.opencode_coder("draft"))
            assert not first["ok"] and "302" in first["error"] and "PRIVATE" not in first["error"]
            result = payload(ag._dispatch_tool_impl("opencode_coder", {"prompt": "draft"},
                                                    ag.AgentContext(llm_model="local-chat")))
            assert result["ok"] and result["text"] == "draft"
            for args in ({"workdir": "/pc/AGi"}, {"worktree": False}, {"auto": True}, {"model": "other"}):
                assert not payload(coding.opencode_coder("draft", **args))["ok"]
            assert not payload(coding.opencode_coder("password=private-example"))["ok"]
        finally:
            bridge.shutdown()
            thread.join(2)
    assert [path for path, _ in seen] == ["/coder", "/coder"]
    for _, body in seen:
        assert body["workdir"] == "/pc/Aiko-chan" and body["worktree"] and not body["auto"]
        assert body["model"] == "explicit-coder"


def _worker_hold(playground, monkeypatch, *, tool="repo_write_file", path="work/g/main.py", state=None):
    from dataclasses import replace
    monkeypatch.setenv("AIKO_ADMIN_IDS", "worker-test")
    monkeypatch.setenv("WORKSPACE_ROOT", str(playground.parent / "workspace"))
    code = "abcd12345678"
    gate = Mock(return_value={"decision": "escalate", "escalation_id": code})
    monkeypatch.setattr(ag, "_gate_tool_call", gate)
    args = {"relative_path": path}
    if tool == "repo_write_file":
        args["content"] = "print(42)"
    result = ag.execute_tool_with_policy(
        tool, args, state or ag.TaskState("private original request"),
        ctx=replace(context(playground), unattended=True))
    assert result.error_type == "needs_approval"
    pending = ag._ccc_pending_approval_path("worker-test", code)
    assert pending.exists()
    assert pending.stat().st_mode & 0o077 == 0
    assert "private original request" not in pending.read_text()
    resolved = Mock(side_effect=[True, False])
    monkeypatch.setattr("cognition.conscience.conscience_for", lambda *_a, **_k: NS(resolve_escalation=resolved))
    return NS(_user_id="worker-test", _memorize=None), code, pending, gate


def test_idle_worker_hands_off_only_one_scoped_action(playground, monkeypatch):
    from cognition.conscience.hooks import resolve_ccc_approval
    owner, code, pending, gate = _worker_hold(playground, monkeypatch)
    target = playground / "work/g/main.py"
    assert not target.exists()
    assert ag._resume_ccc_approval(NS(_user_id="other"), code) is None
    assert pending.exists()
    reply = resolve_ccc_approval(f"approve ccc-{code}", user_id="worker-test", owner=owner)
    assert reply.startswith("{") and json.loads(reply)["ok"], reply
    assert target.read_text() == "print(42)"
    assert not pending.exists()
    assert "open question" in resolve_ccc_approval(f"approve ccc-{code}", user_id="worker-test", owner=owner)
    assert gate.call_count == 1


@pytest.mark.parametrize("reason", ["disabled", "file", "role", "account", "checkout", "deny"])
def test_worker_hold_refuses_stale_or_denied_action(playground, monkeypatch, reason):
    from cognition.conscience.hooks import resolve_ccc_approval
    owner, code, pending, _ = _worker_hold(playground, monkeypatch)
    target = playground / "work/g/main.py"
    if reason == "disabled":
        (playground / "loop").mkdir()
        (playground / "loop/disabled").touch()
    elif reason == "file":
        target.parent.mkdir(parents=True)
        target.write_text("user edit")
    elif reason == "role":
        monkeypatch.setattr(ag, "can_approve", lambda uid: False)
    elif reason == "account":
        monkeypatch.setattr(ag, "current_user_id", lambda: "another")
    elif reason == "checkout":
        monkeypatch.setenv("AIKO_PLAYGROUND_DIR", str(playground.parent / "other"))
    decision = "deny" if reason == "deny" else "approve"
    reply = resolve_ccc_approval(f"{decision} ccc-{code}", user_id="worker-test", owner=owner)
    assert ("alone" if reason == "deny" else "Nothing ran") in reply, reply
    assert not pending.exists()
    assert target.read_text() == "user edit" if reason == "file" else not target.exists()


def test_worker_report_keeps_receipts_but_no_tool_output(playground, monkeypatch):
    state = ag.TaskState("private original request")
    goal = playground / "work/g"
    goal.mkdir(parents=True)
    for tool, name in (("sandbox_run", "main.py"), ("repo_write_file", "CHECKPOINT.md")):
        (goal / name).write_text("test")
        state.record(ag.ToolResult(True, tool, {"relative_path": str(goal / name)}, "private tool output"))
    owner, code, pending, _ = _worker_hold(playground, monkeypatch, path="work/g/REPORT.md", state=state)
    assert "private tool output" not in pending.read_text()
    assert json.loads(ag._resume_ccc_approval(owner, code))["ok"]
    assert (goal / "REPORT.md").is_file()


@pytest.mark.parametrize("interactive", [True, False])
def test_relative_playground_reads_match_the_write_checkout(playground, monkeypatch, interactive):
    monkeypatch.setattr(ag, "_gate_tool_call", lambda *a, **kw: None)
    ctx = ag.AgentContext(user_id="worker-test", playground_requested=True) if interactive else context(playground)
    target = playground / "work/example/main.py"
    target.parent.mkdir(parents=True)
    target.write_text("print(193)")
    state = ag.TaskState("read a Playground file")
    result = ag.execute_tool_with_policy("repo_read_file", {"relative_path": "work/example/main.py"}, state, ctx=ctx)
    assert result.ok and result.content == "print(193)"
    search = ag.execute_tool_with_policy("repo_search_text", {"query": "193"}, state, ctx=ctx)
    assert search.ok and payload(search.content)["matches"][0]["file"] == str(target)
    wrong = ag.execute_tool_with_policy("repo_read_file", {"relative_path": "../README.md"}, state, ctx=ctx)
    assert wrong.error_type == ("playground_scope" if interactive else "worker_scope")
