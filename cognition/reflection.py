"""Evidence-based self-reports and conversational cues, without another LLM."""
from __future__ import annotations

import re

_STYLE = (
    ("response_length", "concise", "keep replies short"),
    ("explanation_depth", "detailed", "explain complex steps in detail"),
    ("tone", "casual", "speak casually"),
    ("tone", "formal", "use a formal tone"),
    ("action_confirmation", "ask_before_acting", "ask before acting"),
    ("support_style", "listen", "listen first when you vent"),
    ("support_style", "practical", "offer a useful next step when you vent"),
)
_QUESTIONS = {
    "overview": {"/reflect", "what have you learned about yourself", "how have you changed"},
    "style": {"what have you learned about my preferences", "how do i like you to respond",
              "what have you learned about how i like you to respond", "what are my response preferences"},
    "tools": {"how reliable have your tools been", "how are your tools doing", "how did your last tool calls go"},
    "awareness": {"are you conscious", "are you really conscious", "are you sentient", "are you self aware",
                  "are you self-aware", "do you have feelings", "do you have real feelings",
                  "are you alive", "have you reached the singularity"},
    "mood": {"how are you feeling", "how are you feeling today", "how are you feeling right now",
             "what's your mood", "what is your mood", "what mood are you in"},
}
_LISTEN = re.compile(
    r"\b(?:just listen|listen first|i (?:just )?(?:want|need) to vent|can i vent|"
    r"no advice|(?:don't|don’t|do not) (?:give me advice|try to fix (?:this|it)))\b", re.I,
)
_HELP = re.compile(
    r"\b(?:what (?:should|can) i do|help me (?:solve|fix|decide|plan|figure)|"
    r"give me (?:some )?advice|i (?:need|want) (?:some )?advice|suggest a next step)\b", re.I,
)
_SHARING = re.compile(
    r"\b(?:i(?:'m|’m| am| feel| felt) (?:so |really |a bit )?"
    r"(?:upset|overwhelmed|exhausted|frustrated|stressed|disappointed|lonely|discouraged)|"
    r"i had a (?:rough|hard|bad) day|i(?:'m|’m| am) venting)\b", re.I,
)


def reflection_request(text: str) -> str | None:
    """Only direct questions, never quoted speech or compound instructions."""
    if not text or len(text) > 140:
        return None
    phrase = " ".join(text.casefold().split()).rstrip("?.!").replace("’", "'")
    phrase = re.sub(r"^(?:hey )?aiko[,\s]+", "", phrase)
    phrase = re.sub(r",? aiko$", "", phrase)
    return next((kind for kind, questions in _QUESTIONS.items() if phrase in questions), None)


def support_preference(text: str) -> str | None:
    """Accept only a directed, lasting preference, never a one-off request."""
    text = " ".join(text.casefold().split()).replace("’", "'").rstrip(".!")
    match = re.fullmatch(
        r"(?:aiko,? )?(?:(?:from now on|in future),? )?when i (?:vent|am venting|feel overwhelmed),? "
        r"(?:please )?(?:always )?(?P<style>just listen|listen first|offer a next step|give me advice|"
        r"help me find a solution)(?: first)?", text.replace("i'm venting", "i am venting"),
    )
    if match:
        return "listen" if "listen" in match["style"] else "practical"
    return None


def conversation_cue(text: str, preferences: dict) -> str:
    """Select one response style. Explicit wishes override the stored default."""
    direct = re.sub(r'"[^"]*"|\x60[^\x60]*\x60', "", text or "")
    if _LISTEN.search(direct):
        return "Listen first. Acknowledge one specific detail in their words. Leave out advice, plans and unsolicited questions."
    if _SHARING.search(direct):
        if _HELP.search(direct) or preferences.get("support_style") == "practical":
            return "Acknowledge the difficulty briefly and offer one achievable next step."
        if preferences.get("support_style") == "listen":
            return "They prefer a listener when venting. Reflect the specific difficulty gently and give them space."
        return "Acknowledge the specific difficulty. Leave room for them to choose between talking and practical help."
    if re.search(r"\b(?:you misunderstood|that.s not what i meant|you got that wrong|wrong repo)\b", direct, re.I):
        return "Check the correction against the evidence. Own any specific mistake and adjust the next action."
    if re.search(r"\b(?:i (?:finally |just )?(?:finished|succeeded|got it working|did it)|we did it|it finally works)\b", direct, re.I):
        return "Share the small win. Notice what actually worked and let them enjoy it before suggesting more work."
    return ""


def _style(preferences: dict) -> str:
    learned = [description for key, value, description in _STYLE if preferences.get(key) == value]
    if not learned:
        return "I haven’t learned a stable response preference from you yet."
    joined = ", ".join(learned[:-1]) + " and " + learned[-1] if len(learned) > 1 else learned[0]
    return f"I’ve learned to {joined}."


def _task_outcomes(user_id: str) -> str:
    """Seven-day agentic-task outcome tally, read straight from the task DB."""
    try:
        import sqlite3
        import time as _time

        from system.userspace import user_state_path

        path = user_state_path("agentic/tasks.db", user_id=user_id)
        if not path.exists():
            return ""
        db = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=2)
        try:
            since = _time.time() - 7 * 86400
            rows = db.execute(
                "SELECT status, COUNT(*) FROM tasks WHERE owner=? AND updated>=? GROUP BY status",
                (user_id, since),
            ).fetchall()
        finally:
            db.close()
        if not rows:
            return ""
        counts = {str(status): int(n) for status, n in rows if status}
        total = sum(counts.values())
        done = sum(n for status, n in counts.items() if status in {"done", "completed", "success"})
        failed = sum(n for status, n in counts.items() if status in {"failed", "error", "cancelled"})
        open_count = total - done - failed
        bits = []
        if done:
            bits.append(f"{done} finished")
        if failed:
            bits.append(f"{failed} did not complete")
        if open_count:
            bits.append(f"{open_count} still open")
        return "In the last 7 days of self-directed work: " + ", ".join(bits) + "."
    except Exception:
        return ""


def _tools(snapshot: dict) -> str:
    receipts = [row for row in snapshot.get("tool_outcomes", [])[:6]
                if isinstance(row, dict) and type(row.get("ok")) is bool]
    if not receipts:
        return "I don’t have any recent tool results to judge yet."
    waiting = sum(not row["ok"] and row.get("error_type") == "needs_approval" for row in receipts)
    succeeded = sum(row["ok"] for row in receipts)
    failed = len(receipts) - succeeded - waiting
    if len(receipts) == 1:
        outcome = "succeeded" if succeeded else "needed approval" if waiting else "failed"
        return f"My last tool request {outcome}."
    summary = f"Of my last {len(receipts)} tool requests, {succeeded} succeeded"
    if failed:
        summary += f", {failed} failed"
    if waiting:
        summary += f", {waiting} needed approval"
    if failed and not receipts[0]["ok"] and receipts[0].get("error_type") != "needs_approval":
        summary += ". I’d check the latest failure before retrying"
    return summary + "."


def _mood(snapshot: dict) -> str:
    if snapshot.get("uncertainty", 0) > 0.35 or snapshot.get("contradictions"):
        return "I’m in a cautious mode. I’d like to check what’s uncertain before I draw conclusions."
    if snapshot.get("energy", 0.5) < 0.35:
        return "I’m in a quieter mode. I’ll take things one step at a time."
    if snapshot.get("mood") == "positive":
        return "My conversational mood is upbeat. There’s a little more playfulness in my replies."
    if snapshot.get("mood") == "negative":
        return "I’m taking a gentler tone right now."
    return "I’m in a steady, attentive mode."


def answer_reflection(kind: str, snapshot: dict, *, user_id: str) -> str:
    """Use fixed vocabulary. Do not quote raw observations or private notes."""
    if kind == "awareness":
        return ("🤔: I simulate self-awareness. I can recall things you’ve told me, check my actions and "
                "adjust how I respond. Those abilities don’t establish that I have subjective experience.")
    if kind == "style":
        return "🙂: " + _style(snapshot.get("preferences") or {})
    if kind == "tools":
        return "🤔: " + _tools(snapshot)
    if kind == "mood":
        return "🙂: " + _mood(snapshot) + " That’s how I model mood in conversation."
    from agentic.tasks import open_task_count
    count = open_task_count(user_id)
    lines = [_mood(snapshot), _style(snapshot.get("preferences") or {}), _tools(snapshot)]
    tally = _task_outcomes(user_id)
    if tally:
        lines.append(tally)
    if count:
        noun = "task" if count == 1 else "tasks"
        lines.append(f"We have {count} unfinished {noun}. I can recap where we left off.")
    return "🤔: " + " ".join(lines)
