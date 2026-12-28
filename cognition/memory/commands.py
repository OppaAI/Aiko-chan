"""Explicit, owner-scoped memory requests. No model-generated writes."""
from __future__ import annotations

import re

from cognition.memory.redaction import redact_text
from system.log import get_logger

log = get_logger(__name__)
_REQUEST = re.compile(
    r"^(?:hey\s+)?(?:aiko[\s,]+)?(?:please\s+)?remember\s+(?:that\s+|this\s*:\s*)(.+)$",
    re.IGNORECASE,
)
_ADDRESS = r"(?:hey\s+)?(?:aiko[\s,]+)?"
_NOTE_UPDATE = re.compile(
    _ADDRESS + r'(?:please\s+)?update (?:your|my) note from ["“](?P<old>[^"“”\r\n]+)["”]'
    r' to ["“](?P<new>[^"“”\r\n]+)["”][.!]?',
    re.IGNORECASE,
)
_NOTE_RECALL = re.compile(
    _ADDRESS + r"what do you remember about (?P<topic>[^?？\r\n]+)[?？]?",
    re.IGNORECASE,
)
_NOTE_HISTORY = re.compile(
    _ADDRESS + r"(?:what did you (?:previously |use to |used to )?remember about ([\w'’ -]{2,80})|"
    r"how has your memory of ([\w'’ -]{2,80}) changed)[?？.!]?",
    re.IGNORECASE,
)
_COMMANDS = frozenset({"/memory-history", "/remember", "/memory", "/recall", "/correct"})
_FACT_QUESTION = re.compile(
    r"^(?:aiko[, ]+)?(?:(?:what (?:did i (?:name|call)|do i call) my )|"
    r"(?:what(?:['’]s| is) my )|(?:where (?:is|are) my ))"
    r"(?P<topic>[\w'’ -]{2,60})[?.!]*$", re.IGNORECASE,
)


def answer_pinned_fact(mem, text: str, user_id: str) -> str | None:
    """Answer only a precise, single-clause question with a single matching pin.

    This path avoids a cold routing and generation pass on small devices.
    Open-ended, emotional, ambiguous or compound requests stay in chat.
    """
    question = (text or "").strip().replace("’", "'")
    match = _FACT_QUESTION.fullmatch(question)
    if not match or mem is None or user_id == "guest":
        return None
    topic = match["topic"].strip()
    naming = bool(re.search(r"\bi (?:name|call) my\b", question, re.I))
    if topic.casefold().endswith("'s name"):
        naming = True
        topic = topic[:-7].strip()
    if not topic or re.search(r"\b(?:and|or|why|how|should|would|feel|mood|problem)\b", topic, re.I):
        return None
    try:
        if mem.get_user_id() != user_id:
            return None
        pins = mem.matching_pins(topic)
    except Exception:
        return None
    escaped = re.escape(topic)
    if naming:
        expected = rf"(?:my {escaped} is (?:named|called)|my {escaped}'s name is|i (?:named|call) my {escaped})"
    else:
        expected = rf"my {escaped} (?:is|are)"
    answers = set()
    for pin in pins:
        fact = " ".join(pin.replace("’", "'").split()).rstrip(".")
        m = re.fullmatch(expected + r" ([\w ',-]{1,85})", fact, re.I)
        if not m or redact_text(fact) != fact:
            continue
        value = m[1].strip()
        if re.search(r"\b(?:i|me|my|mine|you|your|we|our|and|but|or|maybe|if|probably)\b", value, re.I):
            continue
        if naming:
            answers.add(f"😊: You named your {topic} {value}.")
        elif re.search(r"\bwhere\b", question, re.I) and not re.match(
            r"(?:now )?(?:in|on|at|under|beside|behind|near|inside|outside|above|below|next to)\b", value, re.I
        ):
            continue
        else:
            answers.add(f"🙂: Your {fact[3:]}.")
    return answers.pop() if len(answers) == 1 else None


def memory_request(text: str) -> tuple[str, str] | None:
    """Recognize explicit memory controls and standalone note requests."""
    parts = (text or "").strip().split(maxsplit=1)
    if not parts:
        return None
    command = parts[0].casefold()
    if command in _COMMANDS:
        return command, parts[1].strip() if len(parts) == 2 else ""
    if _NOTE_UPDATE.fullmatch(text.strip()):
        return "update_quoted_note", text.strip()
    history = _NOTE_HISTORY.fullmatch(text.strip())
    if history:
        return "note_history", (history[1] or history[2]).strip()
    recall = _NOTE_RECALL.fullmatch(text.strip())
    if recall:
        topic = recall["topic"].strip().rstrip(".!").strip()
        if topic and not re.search(r"\b(?:and (?:then |also )?(?:can you|tell me|please)|remind me to)\b", topic, re.I):
            return "/recall", topic
    match = _REQUEST.fullmatch(text.strip())
    if match and not text.rstrip().endswith(("?", "？")):
        fact = match[1].strip()
        if fact and not re.search(r"\b(?:and (?:then |also )?(?:can you|tell me|please)|remind me to)\b", fact, re.I):
            return "/remember", fact
    return None


def _note_text(row: dict) -> str:
    text = " ".join(redact_text(row.get("memory") or "").split())
    text = text.replace("<", "‹").replace(">", "›")
    return text[:219] + "…" if len(text) > 220 else text


def _note_history(mem, command: str, arg: str, uid: str) -> str:
    """Show only the explicit predecessor chain of one current note."""
    if command == "/memory-history":
        mid = mem.resolve_memory_id(arg, user_id=uid)
    else:
        pins = mem.matching_pins(arg) if arg else []
        mid = mem.resolve_pinned_note(pins[0], user_id=uid) if len(pins) == 1 else None
    if not mid:
        return "🤔: Which note did you mean? Find its ID with /recall, then use /memory-history <id>."

    rows = {row["id"]: row for row in mem.get_lineage(mid, user_id=uid)["chain"]}
    current = rows.get(mid)
    if not current or current.get("status") not in (None, "active") or current.get("superseded_by"):
        return "🤔: I couldn’t verify the current version. Please check /memory."
    lines = [f"🙂: My current note says “{_note_text(current)}”"]
    seen = {mid}
    while len(lines) < 4 and (previous_id := current.get("supersedes_id")):
        previous = rows.get(previous_id)
        if (not previous or previous_id in seen or previous.get("status") != "superseded"
                or previous.get("superseded_by") != current["id"]):
            break
        lines.append(f"Earlier I had “{_note_text(previous)}”")
        seen.add(previous_id)
        current = previous
    if len(lines) == 1:
        lines.append("I couldn’t verify an earlier version of this note.")
    return "\n".join(lines)


def _listing(rows: list[dict], count: int | None = None) -> str:
    if not rows:
        return ("🙂: I haven’t saved anything for you yet." if count is not None
                else "🤔: I can’t find a matching note. Can you give me another detail?")
    if count is None:
        intro = "🙂: Here’s what I found in my notes."
    else:
        intro = f"🙂: I’m showing {len(rows)} of your {count} saved notes."
    lines = [intro]
    for row in rows:
        text = _note_text(row)
        marker = "★ " if row.get("pinned") else ""
        lines.append(f"• {str(row['id'])[:8]}  {marker}{text}")
    return "\n".join(lines)


def answer_memory_request(owner, request: tuple[str, str], user_id: str) -> str:
    """Read only the bound store and acknowledge writes only after commit."""
    command, arg = request
    mem = owner._get_memorize()
    if mem is None or mem.get_user_id() != user_id or user_id == "guest":
        return "😟: I can’t open your personal notes right now. Please check that you’re signed in."
    try:
        if command in {"note_history", "/memory-history"}:
            return _note_history(mem, command, arg, user_id)
        if command == "/memory":
            if arg:
                return "🙂: Use /recall followed by what you’d like me to look up."
            count, rows = mem.recent_memories(user_id=user_id)
            return _listing(rows, count)
        if command == "/recall":
            if not arg:
                return "🙂: What should I look for? Try /recall favorite music."
            rows = mem.search(redact_text(arg), user_id=user_id, limit=5)
            return _listing([row for row in rows if not row.get("_from_spreading")
                             and not row.get("valid_to") and row.get("status") in (None, "active")
                             and row.get("user_id", user_id) == user_id][:5])
        if command == "/remember" and not arg:
            pair = owner.last_turn()
            if not pair:
                return "🙂: Tell me what to keep with /remember followed by the detail."
            msgs = [{"role": "user", "content": pair[0]}, {"role": "assistant", "content": pair[1]}]
            if mem.pin(msgs, user_id=user_id):
                return "😊: I’ve pinned that for you."
            return "😟: I couldn’t pin that exchange. Can you give me the exact detail to keep?"
        if len(arg) > 1200:
            return "🙂: Can you split that into shorter notes? I can keep 1,200 characters at a time."
        if redact_text(arg) != arg:
            return "😟: That looks like it contains a secret. Please leave it out of my notes."
        if command in {"/correct", "update_quoted_note"}:
            if command == "update_quoted_note":
                update = _NOTE_UPDATE.fullmatch(arg)
                if not update or not update["old"].strip() or not update["new"].strip():
                    return "🙂: Quote both the old note and its replacement."
                old = mem.resolve_pinned_note(update["old"], user_id=user_id)
                if not old:
                    return "🤔: I couldn’t match that quote to one current pinned note. Check /memory or /recall."
                replacement = update["new"].strip()
            else:
                parts = arg.split(maxsplit=1)
                if len(parts) != 2:
                    return "🙂: Use /correct followed by the note ID and what’s true now."
                old = mem.resolve_memory_id(parts[0], user_id=user_id)
                if not old:
                    return "🤔: I couldn’t match that ID to one current note. Check /memory or /recall."
                replacement = parts[1]
            mid = mem.supersede_exact(old, replacement, user_id=user_id)
            if mid:
                return f"😊: I’ve updated my note. I’ll use the new detail now. ({mid[:8]})"
        elif command == "/remember":
            mid = mem.remember(arg, user_id=user_id)
            if mid:
                return f"😊: I’ll remember that. ({mid[:8]})"
    except Exception as exc:
        log.warning("Personal note operation failed (%s)", type(exc).__name__)
    return "😟: I couldn’t confirm that change to my notes. Please check /memory."
