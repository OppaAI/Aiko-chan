# Playground self-coding with an 8K context

Use a separate Aiko-Playground checkout (with `GOALS.md`, `loop/WORKER.md`,
and `sandbox/run.py`). Set `AIKO_PLAYGROUND_DIR` to its absolute path when
it is not beside Aiko-chan or at `~/Aiko-Playground`. The file tools use
that same setting; a separate `AIKO_WORKER_ROOTS` setting is unnecessary.

The ordinary **Aiko-Playground idle build** schedule record must have
`worker_mode: true` and `lean_context: true`. Startup re-syncs these owned
fields on existing records, preserving enabled/paused state and cadence.
It runs only after the configured idle threshold. `loop/disabled` stops it.
Restart Aiko after updating the code so the scheduler and tools reload.

Keep `LLM_CTX_SIZE=8192` in sync with the inference server's actual context.
Worker mode sends a short coding system prompt, seven tool schemas, and the
scheduled task. It does **not** inject SOUL/persona, personal memories,
knowledge retrieval, similar experiences, or previous chat. It also skips
capability embedding at the AikoThink entry point. Normal chat retains its
usual context and behavior.

Read the goal, relevant instructions and checkpoint in small pages. In a
Playground session, relative `repo_read_file` and `repo_search_text` paths
start in that checkout. `codebase_search` queries Aiko’s separate code index.
Use `offset` to continue a page and a narrower prefix when a search returns
`partial: true`. The source reader excludes hidden files, links, runtime data
and generated trees. It redacts recognizable credential patterns. Keep actual
secrets outside the source tree.

Work in one `work/<goal>/` folder. Create files with `repo_write_file`,
edit them with `code_apply_patch` and keep edits small enough for the
512-token generation budget. The completion sequence is enforced by tool
receipts from this session.

1. Run a Python check with `sandbox_run` after the last source edit.
2. Write `CHECKPOINT.md` with the observed result. If blocked, checkpoint
   the blocker and stop.
3. Only after a passing check and a later checkpoint, write `REPORT.md`.
   The worker stops editing that goal for this session after the report.

## Isolated Python checks

The host needs Docker and the exact multi-architecture Python image pinned
in [system/playground_sandbox.py](../system/playground_sandbox.py). An
operator can provision it from the repository root with the following command.

```bash
docker pull "$(.venv/bin/python -c 'from system.playground_sandbox import IMAGE; print(IMAGE)')"
```

Each run copies the wrapper and one goal into a fresh container. The input
limit is 8 MiB and 512 files. The container runs as a non-root user with
network access disabled, a read-only root, a private temporary filesystem,
a 128 MiB memory limit, 16 processes and a CPU quota. Script-side changes
disappear when it exits. The sandbox never downloads an image or falls back
to host Python. A passing exit code only verifies what the check exercised.

## Review and recovery

The scheduled worker can write and test only inside `work/<goal>/`. The
conscience gate, user-specific confirmation settings and `loop/disabled`
remain active. If a worker step needs review, the matching owner or admin
can decide one action with `approve ccc-<id>` or `deny ccc-<id>`. The target
file and active checkout are checked again on approval. A changed target
requires a fresh review. Ordinary interactive changes still require
approval. This worker has no shell, email, publication or PC delegation tool.

Generated source and checkpoints live in the Playground. A later session
uses the checkpoint to continue and needs fresh test evidence before a report.
When `MemAvailable` is below `AIKO_IDLE_MIN_AVAILABLE_MB` (default 256 MiB),
discretionary background jobs defer. The check is separate from reminders.

Validation (no live inference server needed):

```bash
.venv/bin/python -m pytest tests/unit/test_playground_worker.py tests/unit/test_worker_mode.py \
  tests/unit/test_agentic_context_fit.py tests/unit/test_coding_safety_retries.py \
  tests/unit/test_think_routing.py tests/unit/test_schedule_crud.py -q
```

The scripted-model test exercises real file creation, sandbox subprocesses,
and checkpointing while checking every assembled request against 8192 tokens.
It tests execution plumbing and budgeting; live model quality still requires
an actual model server and a real goal.

Normal interactive tool approvals are one-shot: the saved action is consumed
before execution, including when the tool reports failure. A failure may follow
an external side effect, so retry by making a fresh request after checking the
outcome. Calls receive unique resumable run IDs, and failed approval storage
reports that nothing executed. The scheduled worker's scoped authorization
remains separate from these interactive approvals.

Experience-promoted workflows retain sequential dependencies. Promotion uses
atomic file replacement and a shared write lock, preserves invalid existing
playbooks for repair, and reuses a source experience's existing plan rather
than creating duplicates on a retried promotion.

Within a model response, writes and executions finish in order; adjacent
read-only calls may run together. A successful edit permits the same read or
test to run again. Failed tests remain failures until a successful retest is
recorded. JSON tool results are checked before their output is shortened.
Subprocess pipes retain bounded tails while draining both streams; a timeout
kills the local process group, including children that inherited its pipes.
For SSH, killing the local connection does not establish whether a remote
command completed; inspect that outcome before requesting another execution.

Interactive playbooks with approval-required nodes use the normal ReAct
approval flow before graph execution begins. A failed or interrupted graph
that may have performed actions returns its partial result instead of
automatically restarting those actions through ReAct. Saved graph interrupts
wait for started siblings to finish and checkpoint, and resume checks the
graph definition. Direct graph execution keeps approval-required nodes blocked;
`resume_graph` supplies interrupt input and does not grant tool approval.

Graph execution submits at most the configured worker count per wave (two by
default). Tool-specific subprocess/client timeouts provide cancellation where
supported. An arbitrary in-process Python/native handler cannot safely be
force-killed: its deadline is checked on return, its result is marked uncertain
if late, and automatic fallback is suppressed. Graph cancellation stops later
waves after started handlers settle. Checkpoints cannot make remote side
effects and local persistence one transaction; inspect outcomes after a crash
between execution and checkpointing.
