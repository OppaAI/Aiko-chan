#!/usr/bin/env bash
# Run any Aiko command with all mutable state redirected to /tmp.
#
#   scripts/run_isolated.sh .venv/bin/python my_eval.py
#   scripts/run_isolated.sh .venv/bin/python -m pytest -q tests/unit
#
# Nothing lands in the operator's ~/.aiko; the sandbox dir is printed on stderr
# and left in place for inspection (delete it yourself when done).
set -Eeuo pipefail
root="${AIKO_SANDBOX_DIR:-$(mktemp -d /tmp/aiko-sandbox-XXXXXX)}"
export USER_SPACE_ROOT="$root/users"
export WORKSPACE_ROOT="$root/workspace"
export AIKO_LOG_DIR="$root/logs"
export AIKO_SESSION_FILE="$root/sessions.json"
echo "[aiko-sandbox] state -> $root" >&2
exec "$@"
