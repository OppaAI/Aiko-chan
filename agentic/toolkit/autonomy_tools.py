"""Autonomy surface tools: browse the nightly self-directed proposals."""
from __future__ import annotations

import json

from system.log import get_logger
from system.userspace import current_user_id
from agentic.registry import tool

log = get_logger(__name__)


def _json(tool_name: str, payload: dict) -> str:
    return json.dumps({"tool": tool_name, **payload}, ensure_ascii=False, default=str)


@tool(
    "autonomy_proposals",
    "List Aiko's pending self-directed task proposals from the nightly autonomy pass.",
    props={},
    domain="autonomy",
    scope="local",
)
def autonomy_proposals() -> str:
    try:
        from cognition.autonomy import pending_proposals

        uid = current_user_id()
        if not uid or uid == "guest":
            return _json("autonomy_proposals", {"ok": True, "proposals": [], "note": "sign in to see your proposals"})
        pending = pending_proposals(uid)
        return _json("autonomy_proposals", {"ok": True, "count": len(pending), "proposals": pending})
    except Exception as exc:
        log.warning("autonomy_proposals failed: %s", exc)
        return _json("autonomy_proposals", {"ok": False, "error": str(exc)[:300]})
