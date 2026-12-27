#!/usr/bin/env python3
"""Persistent Needle 3 worker for Aiko's local multi-worker backend.

Reads one JSON request per line from stdin:
    {"prompt": "...", "schemas": [{"name": ..., ...}, ...]}

Writes one JSON response per line to stdout:
    {"ok": true, "response": {...}}
    {"ok": false, "error": "..."}

The worker only calls Needle.complete(), which proposes tool calls. It never
executes them; Aiko validates, approves, and runs every call through its own
registry.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any


DEFAULT_WEIGHTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "needle3.cact")


def send(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS)
    args = parser.parse_args()

    # When run as agentic/needle_worker.py, sys.path[0] is agentic/,
    # which contains needle.py (the HTTP adapter). Remove it so this worker
    # imports the installed needle package, not Aiko's adapter.
    _script_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path = [
        entry for entry in sys.path
        if os.path.abspath(entry or os.getcwd()) != _script_dir
    ]
    from needle import Needle

    agent = None
    schemas_key = None
    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                request = json.loads(line)
            except json.JSONDecodeError as exc:
                send({"ok": False, "error": f"bad request: {exc}"})
                continue
            if request.get("shutdown"):
                break
            prompt = str(request.get("prompt") or "")
            schemas = request.get("schemas") or []
            key = json.dumps(schemas, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            try:
                if agent is None or key != schemas_key:
                    if agent is not None:
                        agent.close()
                        agent = None
                    # Keep the model warm, never another user's conversation.
                    agent = Needle(tools=schemas, weights=args.weights, stateless=True)
                    schemas_key = key
                response = agent.complete(prompt)
                send({"ok": True, "response": response})
            except Exception as exc:
                send({"ok": False, "error": str(exc)})
    finally:
        if agent is not None:
            try:
                agent.close()
            except Exception:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
