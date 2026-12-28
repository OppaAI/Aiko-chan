"""Autonomy night pass: small, safe, self-directed goals — proposed nightly.

Every night after the dream pass, Aiko proposes a handful of small
self-directed tasks (roadmap: "self-directed exploration of persistent
interests"). V1 is deliberately inert: proposals are written to user state
and surfaced via the autonomy_proposals tool — the person approves by turning
one into a real task (/task). No tool runs, nothing posts, nothing is
executed while the user sleeps. Self-execution with conscience gates and
budget caps is roadmap Phase 3+, not this module.

Deterministic candidates: configured interests + open loops noticed in
conversation (cognition/attention.py). No LLM call — the nightly pass must be
cheap and cannot fail loudly on a small model's bad JSON.
"""
from __future__ import annotations

import json
import os
import re
from datetime import timedelta
from pathlib import Path
from typing import Any

from system.log import get_logger

log = get_logger(__name__)

PROPOSAL_RE = re.compile(r"^[a-z0-9][a-z0-9-]{2,40}$")
MAX_PROPOSALS_DEFAULT = 3
MAX_OPEN_LOOP_TURNS = 40


def _interests() -> list[str]:
    raw = os.getenv("AUTONOMY_INTERESTS", "")
    return [part.strip() for part in raw.split(",") if part.strip()][:8]


def _max_proposals() -> int:
    try:
        return max(1, min(int(os.getenv("AUTONOMY_MAX_PROPOSALS", str(MAX_PROPOSALS_DEFAULT))), 6))
    except ValueError:
        return MAX_PROPOSALS_DEFAULT


def _open_loop_candidates(uid: str) -> list[str]:
    """Open questions the user left dangling in recent conversation, if the
    attention layer is available. Fail-soft: autonomy must never break boot."""
    try:
        from cognition.attention import for_identity

        state = for_identity(uid)
        snapshot = state.snapshot()
        loops = snapshot.get("open_questions") or snapshot.get("open_loops") or []
        candidates = []
        for loop in loops:
            if isinstance(loop, dict):
                text = str(loop.get("text") or loop.get("question") or "").strip()
            else:
                text = str(loop).strip()
            text = " ".join(text.split())
            if 15 <= len(text) <= 140:
                candidates.append(text)
            if len(candidates) >= 3:
                break
        return candidates
    except Exception:
        return []


def _proposal_id(date_str: str, index: int) -> str:
    return f"night-{date_str}-{index}"


def build_proposals(uid: str, *, interests: list[str] | None = None,
                    open_loops: list[str] | None = None) -> list[dict]:
    """Deterministic proposal list for one night. Newest context first."""
    interests = interests if interests is not None else _interests()
    open_loops = open_loops if open_loops is not None else _open_loop_candidates(uid)
    proposals: list[dict] = []
    for text in open_loops:
        proposals.append({
            "goal": f"Look into what was left open: {text}",
            "why": "You left this question open in conversation.",
            "source": "open_loop",
        })
    for topic in interests:
        proposals.append({
            "goal": f"Spend a short session learning something new about {topic}, and save one useful note.",
            "why": "One of your standing interests.",
            "source": "interest",
        })
    return proposals[:_max_proposals()]


def _state_dir(uid: str) -> Path:
    from system.userspace import user_state_path

    path = user_state_path("autonomy", user_id=uid)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _date_str(now) -> str:
    return now.strftime("%Y-%m-%d")


def read_night(uid: str, date_str: str) -> dict | None:
    path = _state_dir(uid) / f"night-{date_str}.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write_night(uid: str, date_str: str, payload: dict) -> Path:
    path = _state_dir(uid) / f"night-{date_str}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def pending_proposals(uid: str, *, limit: int = 7) -> list[dict]:
    """Proposals from the last few nights that nobody resolved yet."""
    from system.bioclock import local_now

    out: list[dict] = []
    base = local_now()
    for offset in range(7):
        date = _date_str(base - timedelta(days=offset))
        night = read_night(uid, date)
        if not night:
            continue
        for proposal in night.get("proposals", []):
            if proposal.get("status") == "proposed":
                out.append({**proposal, "date": date})
            if len(out) >= limit:
                return out
    return out


def run_night_pass(memorize: Any, *, now=None, dry_run: bool = False) -> dict:
    """System-handler body: propose once per day, idempotent by date gate."""
    if memorize is None:
        return {"skipped": True, "reason": "no memorize context"}
    try:
        uid = memorize.get_user_id()
    except Exception:
        uid = None
    if not uid or uid == "guest":
        return {"skipped": True, "reason": "no signed-in user"}

    from system.bioclock import local_now

    now = now or local_now()
    date_str = _date_str(now)
    existing = read_night(uid, date_str)
    if existing is not None:
        return {"skipped": True, "reason": f"already ran for {date_str}"}

    proposals = build_proposals(uid)
    for index, proposal in enumerate(proposals, start=1):
        proposal["id"] = _proposal_id(date_str, index)
        proposal["status"] = "proposed"
    payload = {"date": date_str, "proposals": proposals}
    if not dry_run:
        _write_night(uid, date_str, payload)
    log.info("autonomy night pass: %d proposal(s) for %s", len(proposals), date_str)
    return {"success": True, "date": date_str, "count": len(proposals)}


def resolve_proposal(uid: str, proposal_id: str, *, outcome: str) -> str:
    """Mark a proposal taken/declined — keeps the pending list honest."""
    date_match = re.match(r"night-(\d{4}-\d{2}-\d{2})-", proposal_id)
    if not date_match:
        return "Unknown proposal id."
    night = read_night(uid, date_match.group(1))
    if not night:
        return "No proposal night found for that id."
    for proposal in night.get("proposals", []):
        if proposal.get("id") == proposal_id:
            proposal["status"] = outcome if outcome in {"taken", "declined"} else "resolved"
            _write_night(uid, night["date"], night)
            return f"Proposal {proposal_id} marked {proposal['status']}."
    return "Proposal id not found."


def register_schedule_hook() -> None:
    """Idempotent: attach run_night_pass as a schedulable system handler."""
    from system.schedule import register_system_handler

    register_system_handler("autonomy_night_pass", run_night_pass)
