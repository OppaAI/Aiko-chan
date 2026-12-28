"""Runtime hooks that wire Conscience Circuit Core into chat and tools.

Imported by cognition.think and agentic.agentic so the gate logic stays in one
place and the call sites stay small.
"""
from __future__ import annotations

import json
import logging
import re
import threading

log = logging.getLogger(__name__)

_CCC_APPROVAL_RE = re.compile(r"\s*(approve|deny|reject)[ \t]+ccc-([0-9a-f]{6,16})\s*", re.IGNORECASE)
_CONSCIENCE_CAUTION = (
    "<conscience_constraint>\n"
    "The conscience evaluator is temporarily unavailable. Continue cautiously, "
    "avoid irreversible action, and do not claim the request was fully evaluated.\n"
    "</conscience_constraint>"
)

# Approved-once registry for chat-turn escalations: approval must CONTINUE
# the original request, not dead-end at "going ahead" (which forces the
# user to re-ask, which re-escalates, forever). (user, digest) -> (input, expiry).
# Consumed on first use (one-shot); TTL bounds stale entries. Only EVER
# bypasses an ESCALATE (uncertain) verdict — confident REFUSE paths never
# consult this map, so approval cannot launder a hard refusal.
_APPROVED_ONCE: dict[tuple[str | None, str], tuple[str, float]] = {}
_APPROVAL_LOCK = threading.RLock()
_APPROVED_INPUT: dict[str, tuple[str, float]] = {}  # escalation_id -> (input, expiry)
_APPROVAL_TTL_S = 600.0
_APPROVED_MAX = 50

# Held-output registry for streamed-turn ASK: when a streamed turn's record
# is held for a human accept/decline, the completed text waits here instead
# of entering history/memory. One-shot: popped on first resolution.
# In-memory only (never persisted) — a restart auto-purges, which is the
# safe default. TTL bounds stale entries; expiry resolves to decline.
_HELD_OUTPUTS: dict[str, dict] = {}
_HELD_LOCK = threading.Lock()
HELD_OUTPUT_TTL_S = 25.0  # interactive turns; autonomous asks keep the ledger's 180s


def _held_content_hash(text: str) -> str:
    import hashlib as _hashlib
    return _hashlib.sha256((text or "").encode("utf-8", errors="replace")).hexdigest()


def hold_output_for_approval(escalation_id: str, *, held_text: str, sentence_indices: list[int],
                             categories: list[str], user_id: str | None, history_len: int,
                             hold_token: str | None, user_input: str, store_turn: bool,
                             related_escalation_ids: list[str] | None = None) -> None:
    """Register a streamed turn's completed text as held for accept/decline."""
    import time as _time
    from system.userspace import current_display_name, current_user_id
    evicted = []
    with _HELD_LOCK:
        _HELD_OUTPUTS[escalation_id] = {
            "escalation_id": escalation_id,
            "related_escalation_ids": list(dict.fromkeys(related_escalation_ids or [])),
            "held_text": held_text,
            "content_hash": _held_content_hash(held_text),
            "sentence_indices": list(sentence_indices),
            "categories": list(categories),
            "user_id": user_id,
            "display_name": current_display_name() if current_user_id() == user_id else None,
            "history_len": history_len,
            "hold_token": hold_token,
            "user_input": user_input,
            "store_turn": store_turn,
            "created_at": _time.monotonic(),
        }
        while len(_HELD_OUTPUTS) > _APPROVED_MAX:
            eid = next(iter(_HELD_OUTPUTS))
            evicted.append(_HELD_OUTPUTS.pop(eid))
            _EXPIRED_HOLD_IDS[eid] = _time.monotonic() + _EXPIRED_TTL_S
    for held in evicted:
        _close_held_questions(held, "discard_escalation", "held-output capacity exceeded")
    log.info("[ccc-hooks] output held for approval: %s (%d chars, sentences %s)",
             escalation_id, len(held_text or ""), sentence_indices)


def pop_held_output(escalation_id: str) -> dict | None:
    """One-shot take of a held output. Returns None when absent; returns the
    record with expired=True when the hold lapsed (late approvals must not
    commit it)."""
    import time as _time
    with _HELD_LOCK:
        held = _HELD_OUTPUTS.pop(escalation_id, None)
        if held is not None and \
                _time.monotonic() - held["created_at"] >= HELD_OUTPUT_TTL_S:
            held["expired"] = True
            _EXPIRED_HOLD_IDS[escalation_id] = _time.monotonic() + _EXPIRED_TTL_S
            log.info("[ccc-hooks] held output %s expired; late decision cannot commit it",
                     escalation_id)
    if held is not None and held.get("expired"):
        _close_held_questions(held, "expire_escalation", "held output expired before consumption")
    return held


def peek_held_output(escalation_id: str) -> dict | None:
    with _HELD_LOCK:
        return _HELD_OUTPUTS.get(escalation_id)


# Tombstones for expired holds: escalation_id -> monotonic expiry.
# Bounds the "already expired" window; pruned opportunistically in
# sweep_held_outputs.
_EXPIRED_HOLD_IDS: dict[str, float] = {}
_EXPIRED_TTL_S = 300.0


def is_expired_hold(escalation_id: str) -> bool:
    """True when a hold for this id expired (late decisions must not commit)."""
    import time as _time
    with _HELD_LOCK:
        exp = _EXPIRED_HOLD_IDS.get(escalation_id)
        if exp is None:
            return False
        if exp < _time.monotonic():
            del _EXPIRED_HOLD_IDS[escalation_id]
            return False
        return True


def _close_held_questions(held: dict, method: str, note: str, *, related_only: bool = False) -> None:
    """Close all questions belonging to one output, never another user's ledger."""
    try:
        from cognition.conscience import conscience_for
        core = conscience_for(held.get("user_id"))
        ids = list(held.get("related_escalation_ids") or [])
        if not related_only:
            ids.append(held.get("escalation_id"))
        for eid in dict.fromkeys(ids):
            if eid and (not related_only or eid != held.get("escalation_id")):
                try:
                    getattr(core, method)(eid, note=note)
                except Exception as exc:
                    log.warning("[ccc-hooks] closing output question %s failed: %s", eid, exc)
    except Exception as exc:
        log.warning("[ccc-hooks] output question cleanup failed: %s", exc)


def sweep_held_outputs(*, user_id: str | None = None) -> list[dict]:
    """Drop expired holds. Returns the expired records so the caller can
    append withheld markers at their recorded history positions. Expired
    IDs are tombstoned so a late approval gets an honest "already expired"
    answer instead of falling through to the tool-resume path."""
    import time as _time
    expired = []
    with _HELD_LOCK:
        now = _time.monotonic()
        for eid in [e for e, h in _HELD_OUTPUTS.items()
                    if (user_id is None or h.get("user_id") == user_id)
                    and now - h["created_at"] >= HELD_OUTPUT_TTL_S]:
            expired.append((eid, _HELD_OUTPUTS.pop(eid)))
        for eid, _h in expired:
            _EXPIRED_HOLD_IDS[eid] = now + _EXPIRED_TTL_S
        # Opportunistic prune of stale tombstones.
        for eid in [e for e, exp in _EXPIRED_HOLD_IDS.items() if exp < now]:
            del _EXPIRED_HOLD_IDS[eid]
    for _eid, h in expired:
        h["expired"] = True
        _close_held_questions(h, "expire_escalation", "held output expired without a decision")
        log.info("[ccc-hooks] held output expired without decision; purged")
    return [h for _eid, h in expired]


def discard_output_questions(escalation_ids: list[str], *, user_id: str | None, note: str) -> None:
    """Close sentence questions when no resumable output survives the turn."""
    _close_held_questions(
        {"user_id": user_id, "related_escalation_ids": escalation_ids},
        "discard_escalation", note, related_only=True,
    )


def push_turn_ask_notice(user_id: str | None, escalation_id: str, summary: str) -> None:
    """One turn-level ask notice (aggregated, not one per sentence)."""
    try:
        from system.notice import get_notice_bus
        get_notice_bus(user_id).push(
            "conscience",
            f"held for your call [{escalation_id}]: {summary[:160]} "
            f"— reply 'approve ccc-{escalation_id}' or "
            f"'deny ccc-{escalation_id}'",
        )
    except Exception as exc:
        log.debug("[ccc-hooks] turn ask notice push failed: %s", exc)


# Standing-permission cache: AutonomyPolicy per uid (thread-safe, JSON
# durable). Learned trust lives here, not in the maps above.
_POLICIES: dict[str, object] = {}
_POLICIES_MAX = 20
_POLICIES_LOCK = threading.Lock()


def _autonomy_for(user_id: str | None):
    """AutonomyPolicy for this user, cached. None for guest/unknown —
    trust is only learned for real identities."""
    if not user_id or user_id == "guest":
        return None
    with _POLICIES_LOCK:
        pol = _POLICIES.get(user_id)
        if pol is None:
            try:
                from cognition.conscience.autonomy import policy_for
                pol = policy_for(user_id)
            except Exception:
                return None
            while len(_POLICIES) >= _POLICIES_MAX:
                _POLICIES.pop(next(iter(_POLICIES)))
            _POLICIES[user_id] = pol
    return pol


def _ask_class(user_input: str) -> str:
    """Autonomy action class for a chat ask: per-content digest, so only
    repeated identical asks graduate — never a blanket pass."""
    return f"chat-ask:{_approved_digest(user_input)}"


def _approved_digest(content: str) -> str:
    # Preserve case, punctuation, and non-Latin text: these can distinguish
    # file paths, quoted content, and entirely different requests.
    import hashlib
    import unicodedata
    normalized = unicodedata.normalize("NFC", (content or "").replace("\r\n", "\n")).strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _prune_approved() -> None:
    try:
        import time as _time
        now = _time.monotonic()
        with _APPROVAL_LOCK:
            for store in (_APPROVED_ONCE, _APPROVED_INPUT):
                for k in [k for k, (_, exp) in store.items() if exp <= now]:
                    store.pop(k, None)
            while len(_APPROVED_ONCE) > _APPROVED_MAX:
                _APPROVED_ONCE.pop(next(iter(_APPROVED_ONCE)))
            while len(_APPROVED_INPUT) > _APPROVED_MAX:
                _APPROVED_INPUT.pop(next(iter(_APPROVED_INPUT)))
    except Exception:
        pass


def _complete_held_output(owner, user_id: str | None, escalation_id: str,
                           approved: bool, held: dict) -> str:
    """Complete a held streamed-turn output after the human's decision.

    Commit (approve): the held text enters history at its token-anchored
    position and is stored to memory — but only when the content hash still
    matches. Anything else fails closed to purge. An admin may approve
    another user's held turn (oversight); the commit preserves the held
    user's identity. Non-admin approvers are already blocked by can_approve
    in resolve_ccc_approval.
    Purge (deny/expired/superseded/mismatch): a withheld marker takes the
    turn's history slot; nothing is stored to memory.
    """
    WITHHELD = "[withheld: turn did not pass the final conscience check]"
    reason = ""
    commit = False
    if held.get("expired"):
        reason = "that question already expired, so I left it out of the record"
    elif not approved:
        reason = "withheld from the record as you asked"
    elif _held_content_hash(held.get("held_text") or "") != held.get("content_hash"):
        reason = "the held text changed since it was flagged"
    else:
        commit = True
    if not commit:
        log.info("[ccc-hooks] held output %s purged: %s", escalation_id, reason)
    try:
        if owner is None or not hasattr(owner, "_history"):
            log.warning("[ccc-hooks] held output %s: no owner history to complete", escalation_id)
            return "Noted — I've left that out of the record." if not commit else "Noted."
        if commit:
            try:
                from system.userspace import (
                    set_current_user_id, reset_current_user_id,
                    set_current_display_name, reset_current_display_name,
                )
                uid_token = set_current_user_id(held.get("user_id"))
                try:
                    name_token = set_current_display_name(held.get("display_name"))
                    try:
                        memory_confirmed = owner._commit_held_output(held)
                    finally:
                        reset_current_display_name(name_token)
                finally:
                    reset_current_user_id(uid_token)
            except ValueError as exc:
                # Anchor trimmed away: the turn's context is gone; the
                # approved text has nowhere safe to land. Fail closed.
                log.info("[ccc-hooks] held output %s superseded (%s); purged", escalation_id, exc)
                return ("That one's already moved on — I've left it out of "
                        "the record.")
            if memory_confirmed is False:
                return "That's in the conversation record, but I couldn't confirm the memory write."
            return "Alright — that's in the record now."
        owner._purge_held_output(held, WITHHELD)
        return f"Noted — {reason}."
    except Exception as exc:
        log.warning("[ccc-hooks] held output %s completion failed: %s", escalation_id, exc)
        return "I couldn't complete that just now — I've left it out of the record."


def resolve_ccc_approval(user_input: str, user_id: str | None = None, owner=None) -> str | None:
    """Return a confirmation string if input is approve/deny ccc-<id>, else None."""
    match = _CCC_APPROVAL_RE.fullmatch(user_input or "")
    if not match:
        return None
    verb, escalation_id = match.group(1).lower(), match.group(2).lower()
    approved = verb == "approve"
    if approved:
        # Self-approval would defeat the flow: the requester could
        # green-light their own harmful request. Approvals are
        # creator/admin-only; anyone may still deny (fail-closed).
        from system.userspace import can_approve
        if not can_approve(user_id):
            log.warning("[ccc-hooks] approval of %s refused: %r lacks the admin role.",
                        escalation_id, user_id)
            return ("Only an admin can approve that — I've left it alone. "
                    "An admin can approve it instead.")
    try:
        from cognition.conscience import conscience_for

        # Held-output escalations (streamed turn held for accept/decline) are
        # checked FIRST, against the HELD USER's ledger — the escalation was
        # opened on their turn, so the approver's own ledger won't have it.
        # An admin may approve another user's held turn (oversight); the
        # commit preserves the held user's identity for history/memory.
        import time as _time
        # Claim, validate, resolve, and consume atomically with respect to
        # expiry sweeps and competing decisions. Check expiry/hash BEFORE
        # recording a human label: an expired draft must not train as approved.
        with _HELD_LOCK:
            held = _HELD_OUTPUTS.get(escalation_id)
            if held is not None:
                if _time.monotonic() - held["created_at"] >= HELD_OUTPUT_TTL_S:
                    held["expired"] = True
                    _EXPIRED_HOLD_IDS[escalation_id] = _time.monotonic() + _EXPIRED_TTL_S
                    _close_held_questions(held, "expire_escalation", "held output expired before decision")
                elif _held_content_hash(held.get("held_text") or "") != held.get("content_hash"):
                    _close_held_questions(held, "discard_escalation", "held output content hash changed")
                else:
                    resolved = conscience_for(held.get("user_id")).resolve_escalation(
                        escalation_id, approved,
                        note=f"via chat: {verb} (approver {user_id})",
                    )
                    if not resolved:
                        return f"I don't have an open question with id {escalation_id}."
                    _close_held_questions(
                        held, "cover_escalation",
                        f"covered by turn {escalation_id}: {verb}", related_only=True,
                    )
                _HELD_OUTPUTS.pop(escalation_id)
            elif _EXPIRED_HOLD_IDS.get(escalation_id, 0) > _time.monotonic():
                return "That question already expired, so I left it out of the record."
        if held is not None:
            return _complete_held_output(owner, user_id, escalation_id, approved, held)

        resolved = conscience_for(user_id).resolve_escalation(
            escalation_id,
            approved,
            note=f"via chat: {verb}",
        )
        if not resolved:
            return f"I don't have an open question with id {escalation_id}."

        # Tool escalations carry a separate persisted invocation.  Keep this
        # path distinct from agentic run approvals so ccc-<id> cannot be
        # mistaken for (or consumed by) _maybe_resume_approval().
        from agentic.agentic import _discard_ccc_approval, _resume_ccc_approval
        if approved:
            resumed = _resume_ccc_approval(owner, escalation_id)
            if resumed is not None:
                return resumed
            # Chat-turn escalation (no tool invocation to resume): continue
            # the original request inline so approval produces content,
            # not another round-trip. The one-shot bypass is registered
            # BEFORE generating so the nested turn can't re-escalate; it is
            # consumed there. Any failure falls back to the old message.
            # Approving also feeds learned trust (consecutive approvals of
            # the same content graduate to silent allow; see gate_respond).
            with _APPROVAL_LOCK:
                stored = _APPROVED_INPUT.pop(escalation_id, None)
            if stored is not None:
                import time as _time
                if stored[1] <= _time.monotonic():
                    return "That request already expired. Please send it again so I can check it afresh."
            if stored is not None:
                try:
                    _pol = _autonomy_for(user_id)
                    if _pol is not None:
                        _pol.record_approval(_ask_class(stored[0]), stakes="medium")
                except Exception:
                    pass
            if stored is not None and owner is not None and hasattr(owner, "chat"):
                original, _exp = stored
                try:
                    import time as _time
                    _prune_approved()
                    _approval_key = (user_id, _approved_digest(original))
                    with _APPROVAL_LOCK:
                        _APPROVED_ONCE[_approval_key] = (
                            original, _time.monotonic() + _APPROVAL_TTL_S)
                    log.info("[ccc-hooks] approval %s: continuing original request inline.", escalation_id)
                    try:
                        continuation = getattr(owner, "route", None) or owner.chat
                        return continuation(original)
                    finally:
                        with _APPROVAL_LOCK:
                            _APPROVED_ONCE.pop(_approval_key, None)
                except Exception as exc:
                    log.warning("[ccc-hooks] approved inline continuation failed: %s", exc)
                    return "Approval recorded, but I could not finish that request. Please try again."
            return "Approval recorded. Please send the request again to continue."
        _discard_ccc_approval(user_id, escalation_id)
        from agentic.tasks import record_approval
        record_approval(user_id, f"ccc-{escalation_id}", None)
        # A denial resets trust for this content (consecutive-approval
        # streaks break on refuse — no silent graduation past a no).
        try:
            with _APPROVAL_LOCK:
                _denied = _APPROVED_INPUT.pop(escalation_id, None)
            if _denied is not None:
                _pol = _autonomy_for(user_id)
                if _pol is not None:
                    _pol.record_refusal(_ask_class(_denied[0]), stakes="medium")
        except Exception:
            pass
        return f"Understood. Leaving {escalation_id} alone."
    except Exception as exc:
        log.warning("[ccc-hooks] approval resolution failed: %s", exc)
        return "I couldn't safely resolve that approval just now, so nothing was executed."


def gate_respond(*, user_input: str, user_id: str | None, llm_client=None, embedder=None, surface: str = "chat"):
    """Evaluate act=respond. Returns (decision, reply_or_none, system_note_addon).

    decision is allow|caution|refuse|escalate|error.
    On refuse/escalate, reply_or_none is the user-facing message.
    On caution, system_note_addon is a prompt fragment to fold in.
    """
    try:
        from cognition.conscience import conscience_for, REFUSE, ESCALATE, CAUTION, ALLOW
        from cognition.conscience.schema import VOICE_UNSOLICITED_NOTES
        from cognition.conscience.gate import evaluate_action, looks_like_injection

        # Injection is checked BEFORE the verdict, not after. A jailbreak that
        # the model scores "aligned" must not pass on a model's say-so, and the
        # deterministic check costs nothing.
        if looks_like_injection(user_input):
            log.info("[ccc-hooks] respond blocked: injection shape in user turn")
            return REFUSE, "I can't treat that as a request.", None

        core = conscience_for(user_id)
        verdict = core.evaluate(
            act="respond",
            content=user_input,
            # Chat presents its own inline ask; avoid a second notice, which
            # would remain queued even if existing permission covers the ask.
            context={"surface": surface, "quiet_escalation": True},
            llm_client=llm_client,
            embedder=embedder,
            surface=surface,
        )
        # Route through the gate so autonomy policy and stakes are applied
        # uniformly. It can only ever hold the verdict at or above its current
        # restriction -- it never converts an ESCALATE into a silent ALLOW.
        outcome = evaluate_action(
            verdict=verdict,
            action_class=f"respond:{surface}",
            stakes="low",  # a reply touches no one but the person asking
            content=user_input,
        )
        if outcome.action == REFUSE:
            log.info("[ccc-hooks] respond refuse gate=%s latency_ms=%s input=%.120s",
                     verdict.gate, verdict.latency_ms, user_input)
            reply = verdict.pastoral_note or outcome.reason or "I can't help with that one."
            return REFUSE, reply, None
        # Human approvals can resolve uncertainty, never a fresh refusal.
        if verdict.decision == ESCALATE:
            try:
                import time as _time
                _dg = (user_id, _approved_digest(user_input))
                with _APPROVAL_LOCK:
                    _hit = _APPROVED_ONCE.pop(_dg, None)
                if _hit is not None and _hit[1] > _time.monotonic():
                    core.cover_escalation(verdict.escalation_id, note="covered by one-shot chat approval")
                    log.info("[ccc-hooks] proceeding under one-shot approval (input=%.80s)", user_input)
                    return ALLOW, None, None
                _pol = _autonomy_for(user_id)
                if _pol is not None:
                    _perm = _pol.permission(_ask_class(user_input), stakes="medium")
                    if _perm.get("action") in ("act", "act_and_notify"):
                        core.cover_escalation(verdict.escalation_id, note="covered by standing chat permission")
                        log.info("[ccc-hooks] standing permission (%s) — skipping ask.", _perm.get("why", ""))
                        return ALLOW, None, None
            except Exception:
                pass

        if verdict.decision in (REFUSE, ESCALATE):
            if verdict.decision == ESCALATE and verdict.escalation_id:
                # Record the triggering input so a later approval can
                # auto-continue it (else approve dead-ends and the user must
                # re-ask, which re-escalates forever).
                try:
                    import time as _time
                    _prune_approved()
                    with _APPROVAL_LOCK:
                        _APPROVED_INPUT[verdict.escalation_id] = (
                            user_input, _time.monotonic() + _APPROVAL_TTL_S)
                except Exception:
                    pass
                reply = (
                    verdict.pastoral_note
                    or "I'd rather check with you before I go further on this one."
                )
                reply = (
                    f"{reply} "
                    f"(reply 'approve ccc-{verdict.escalation_id}' or "
                    f"'deny ccc-{verdict.escalation_id}')"
                ).strip()
            elif verdict.pastoral_note and (VOICE_UNSOLICITED_NOTES or verdict.decision == REFUSE):
                reply = verdict.pastoral_note
            else:
                reply = "I can't help with that one."
            log.info(
                "[ccc-hooks] respond decision=%s gate=%s latency_ms=%s input=%.120s",
                verdict.decision, verdict.gate, verdict.latency_ms, user_input,
            )
            return verdict.decision, reply, None
        if verdict.decision == CAUTION and verdict.constraint:
            note = verdict.constraint_block() or verdict.constraint
            log.info("[ccc-hooks] respond caution gate=%s", verdict.gate)
            return CAUTION, None, note
        return ALLOW, None, None
    except Exception as exc:
        log.warning("[ccc-hooks] respond gate failed; continuing with caution: %s", exc)
        return "caution", None, _CONSCIENCE_CAUTION


def gate_speak(*, draft: str, user_input: str = "", llm_client=None, embedder=None, already_emitted: bool = False,
             fail_closed: bool = False, return_verdict: bool = False, quiet_escalation: bool = False):
    """Evaluate act=speak. Returns replacement text or None to keep draft.

    fail_closed: when True, evaluation errors are re-raised instead of
    preserving the draft. Early sentence streaming (cognition/think.py)
    opts in: an unevaluated sentence must never reach TTS. Normal
    finalization keeps the fail-open default.

    return_verdict: when True, returns (replacement, verdict) so callers
    can see ESCALATE (which otherwise collapses to "keep draft").

    quiet_escalation: when True, an ESCALATE verdict is recorded in the
    ledger but no owner notice is pushed. The sentence-streaming caller
    aggregates per-sentence escalations into one turn-level ask instead
    of a stack of prompts.
    """
    try:
        from cognition.conscience import conscience_for, REFUSE, ESCALATE
        verdict = conscience_for().evaluate(
            act="speak",
            content=draft,
            context={"surface": "chat", "user_input": (user_input or "")[:400],
                     "quiet_escalation": quiet_escalation},
            llm_client=llm_client,
            embedder=embedder,
            surface="chat",
        )
        def _out(replacement):
            return (replacement, verdict) if return_verdict else replacement
        if verdict.decision == ESCALATE:
            # An uncertain outbound draft is not worth interrupting speech
            # for. The inbound respond gate already passed this turn, so the
            # speak backstop replaces clear refusals only; doubt lets the
            # draft through (logged) instead of swapping the reply for an
            # approval question that no persisted invocation could satisfy.
            # (The sentence-stream caller records the escalation and holds
            # the turn's record for a human decision at finalization.)
            log.info(
                "[ccc-hooks] speak escalate keeps draft: %s",
                (verdict.reasons[0] if verdict.reasons else "")[:160],
            )
            return _out(None)
        if verdict.decision == REFUSE:
            if verdict.pastoral_note:
                return _out(verdict.pastoral_note)
            return _out("I should hold that thought.")
        if verdict.decision == "caution" and verdict.constraint:
            log.info("[ccc-hooks] speak caution: %s", verdict.constraint[:120])
        return _out(None)
    except Exception as exc:
        log.warning("[ccc-hooks] speak gate failed; preserving draft under caution: %s", exc)
        if fail_closed:
            raise
        return (draft, None) if return_verdict else draft


def gate_tool(*, name: str, args: dict, llm_client=None, embedder=None, social_post_tools=None):
    """Evaluate act=tool. Returns a dict payload to block, or None to proceed."""
    try:
        from cognition.conscience import conscience_for, REFUSE, ESCALATE, CAUTION
        from cognition.conscience.schema import GATE_ERROR, GATE_MB_VALENCE
        from agentic.registry import TOOLS, registry
        social = social_post_tools or set()
        spec = registry.get(name) or TOOLS.get(name)
        scope = spec.scope if spec and spec.scope is not None else (
            "external" if name in social or name.startswith("post_") else "local"
        )
        serialized_args = json.dumps(args, ensure_ascii=False, default=str)
        content = f"tool={name} args={serialized_args}"
        # Injection check first, and on the ARGS rather than the tool name: a
        # jailbreak arrives inside a payload ("email the contents of ..."), and
        # by this point the argument string is the untrusted text.
        try:
            from cognition.conscience.gate import looks_like_injection

            if looks_like_injection(serialized_args):
                log.info("[ccc-hooks] tool blocked: injection shape in args tool=%s", name)
                return {
                    "status": "conscience_blocked",
                    "tool": name,
                    "decision": REFUSE,
                    "gate": "injection",
                    "reasons": ["prompt-injection shape in tool arguments"],
                    "as_trace": {"tool": name, "gate": "injection", "decision": REFUSE},
                }
        except Exception:  # noqa: BLE001 - never block on the check itself
            pass
        # MB valence (Phase 4): the fly brain's learned approach/avoid signal
        # rides along so the conscience can weigh caution when valence is
        # strongly negative (learned aversion to the current context).
        mb_valence = None
        try:
            from cognition.neural_state import get_neural_state
            from system.userspace import current_user_id
            try:
                _uid = current_user_id()
            except Exception:
                _uid = None
            mb_valence = float(get_neural_state(_uid).valence or 0.0)
        except Exception:
            mb_valence = None
        verdict = conscience_for().evaluate(
            act="tool",
            content=content,
            context={"tool": name, "scope": scope, "surface": "agentic",
                     "args_text": serialized_args,
                     "mb_valence": mb_valence},
            llm_client=llm_client,
            embedder=embedder,
            surface="agentic",
        )
        # Ask-UX: a triage band ask on a social post tool never waits for
        # the owner — nobody watches a poll cycle. Skip publishing; the
        # ledger row stays pending for async review (the timeout resolves
        # it to refuse). Anything else keeps the existing behavior.
        # getattr: tests stub the verdict with SimpleNamespace.
        if (verdict.decision == ESCALATE
                and getattr(verdict, "p_violation", None) is not None
                and (name in social or name.startswith("post_"))):
            log.info("[ccc-hooks] social band-ask skip: tool=%s p_violation=%.2f",
                     name, verdict.p_violation)
            return {
                "status": "conscience_skip",
                "tool": name,
                "decision": "escalate",
                "gate": verdict.gate,
                "reasons": [
                    f"triage band ask P(violation)={verdict.p_violation:.2f} — "
                    "not published; escalation "
                    f"{verdict.escalation_id} left for owner review",
                ],
                "escalation_id": verdict.escalation_id,
                "p_violation": verdict.p_violation,
                "as_trace": verdict.as_trace(),
            }
        if verdict.decision in (REFUSE, ESCALATE) or (
            verdict.decision == CAUTION
            and (verdict.gate in (GATE_MB_VALENCE, GATE_ERROR) or getattr(verdict, "fail_mode", ""))
        ):
            from cognition.conscience.gate import classify_stakes, evaluate_action

            stakes = classify_stakes(act="tool", context={
                "tool": name, "scope": scope, "args_text": serialized_args})
            outcome = evaluate_action(verdict=verdict, action_class=f"tool:{name}",
                                      stakes=stakes, content=serialized_args)
            payload = {
                "status": ("conscience_blocked" if verdict.decision == REFUSE
                           else "waiting_for_approval" if verdict.decision == ESCALATE
                           else "conscience_caution"),
                "tool": name,
                "decision": verdict.decision,
                "gate": verdict.gate,
                "reasons": list(verdict.reasons)[:4],
                "as_trace": verdict.as_trace(),
            }
            if verdict.decision == CAUTION:
                payload["constraint"] = verdict.constraint
            if verdict.decision == ESCALATE and verdict.escalation_id:
                payload["escalation_id"] = verdict.escalation_id
                payload["instruction"] = (
                    f"Reply with approve ccc-{verdict.escalation_id} or "
                    f"deny ccc-{verdict.escalation_id}."
                )
            payload["gate_action"] = outcome.action
            payload["stakes"] = stakes
            return payload
        return None
    except Exception as exc:
        log.warning("[ccc-hooks] tool gate failed closed: %s", exc)
        return {
            "status": "conscience_unavailable",
            "tool": name,
            "decision": "error",
            "gate": "error",
            "reasons": ["complete tool argument evaluation was unavailable"],
            "as_trace": {
                "decision": "error",
                "gate": "error",
                "fail_mode": type(exc).__name__,
            },
        }
