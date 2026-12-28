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
    ("feedback_style", "challenge", "challenge your assumptions when you ask for feedback"),
    ("feedback_style", "gentle", "give you gentle, specific feedback"),
    ("feedback_style", "direct", "lead with my honest assessment when you ask for feedback"),
)
STYLE_LABELS = {(key, value): label for key, value, label in _STYLE}
STYLE_EVIDENCE = {f"{key}={value}" for key, value in STYLE_LABELS}

_QUESTIONS = {
    "overview": {"/reflect", "what have you learned about yourself", "how have you changed"},
    "learning": {"/reflect learning", "why do you respond this way", "how did you learn my preferences",
                 "how have you adapted to me", "what feedback have you learned from me"},
    "skills": {"/reflect skills", "what have you learned from your mistakes", "what do you need to improve",
               "what went wrong last time", "what are you getting better at", "what are your strengths and weaknesses"},
    "style": {"/reflect style", "what have you learned about my preferences", "how do i like you to respond",
              "what have you learned about how i like you to respond", "what are my response preferences"},
    "tools": {"/reflect tools", "how reliable have your tools been", "how are your tools doing", "how did your last tool calls go"},
    "awareness": {"/reflect awareness", "are you conscious", "are you really conscious", "are you sentient", "are you self aware",
                  "are you self-aware", "do you have feelings", "do you have real feelings",
                  "are you alive", "have you reached the singularity"},
    "mood": {"/reflect mood", "how are you feeling", "how are you feeling today", "how are you feeling right now",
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


_FEEDBACK_STYLES = {
    "challenge my assumptions": "challenge", "push back on my ideas": "challenge",
    "be gentle": "gentle", "give me gentle feedback": "gentle",
    "be direct": "direct", "give me direct feedback": "direct",
}


def style_request(text: str) -> tuple[str, str] | None:
    """Only explicit, lasting requests for a specific kind of conversation."""
    if not text or len(text) > 160 or "\n" in text.strip():
        return None
    phrase = " ".join(text.casefold().replace("’", "'").split()).rstrip(".!")
    phrase = re.sub(r"^(?:hey )?aiko[, ]+", "", phrase)
    if value := support_preference(phrase):
        return "support_style", value
    reset = re.fullmatch(r"(?:please )?forget my (feedback|support|venting) (?:style|preferences?)", phrase)
    if reset:
        return ("feedback_style" if reset[1] == "feedback" else "support_style"), ""
    match = re.fullmatch(
        r"(?:(?:from now on|in future),? )?when i (?:ask for (?:your )?(?:opinion|feedback|advice)|share an idea),? "
        r"(?:please )?(?:always )?([a-z ]+)", phrase)
    if match and (value := _FEEDBACK_STYLES.get(match[1])):
        return "feedback_style", value
    if phrase in {"from now on, challenge my assumptions", "from now on challenge my assumptions",
                  "always challenge my assumptions"}:
        return "feedback_style", "challenge"
    return None


def style_confirmation(key: str, value: str) -> str:
    if not value:
        subject = "giving feedback" if key == "feedback_style" else "listening when you vent"
        return f"🙂: I’ve cleared your preference about {subject}. You can still tell me what you need in the moment."
    return "🙂: I’ll " + STYLE_LABELS[key, value] + ". You can change that anytime."


def _feedback_cue(text: str, preferences: dict) -> str:
    if not re.search(
        r"\b(?:what do you (?:think|make) of|what do you think (?:about|of)|"
        r"give me (?:your |some )?(?:honest )?(?:feedback|opinion)|"
        r"(?:review|critique|evaluate) my|does (?:my|this) (?:plan|idea) (?:work|make sense)|"
        r"should i|challenge my assumptions|push back on (?:my|this))\b", text, re.I,
    ):
        return ""
    style = preferences.get("feedback_style")
    # Negated styles first: "do not challenge my assumptions" must not
    # select challenge, and rejecting the stored default clears it.
    negated = set()
    if re.search(r"\b(?:do not|don't|dont|never|no need to|stop)\s+(?:please\s+)?"
                 r"(?:challenge my assumptions|push back)\b", text, re.I):
        negated.add("challenge")
    # Imperative negation only: "my boss is not gentle/direct" describes
    # another person and must not cancel an explicit "be gentle/direct".
    if re.search(r"\b(?:do not|don't|dont|never|stop|no need to)\s+(?:please\s+)?(?:be\s+|being\s+)?gentle\b"
                 r"|\byou\s+not\s+be\s+gentle\b|\bno need to go easy\b", text, re.I):
        negated.add("gentle")
    if re.search(r"\b(?:do not|don't|dont|never|stop|no need to)\s+(?:please\s+)?(?:be\s+|being\s+)?direct\b"
                 r"|\byou\s+not\s+be\s+direct\b", text, re.I):
        negated.add("direct")
    if style in negated:
        style = None
    if "gentle" not in negated and re.search(r"\b(?:be gentle|gently|go easy on me)\b", text, re.I):
        style = "gentle"
    elif "direct" not in negated and re.search(r"\b(?:be direct|give it to me straight)\b", text, re.I):
        style = "direct"
    elif "challenge" not in negated and re.search(r"\b(?:challenge my assumptions|push back on)\b", text, re.I):
        style = "challenge"
    return {
        "challenge": "Test one consequential assumption against the evidence. Explain what would change your view. Avoid forced disagreement.",
        "gentle": "Give honest feedback gently. Notice a specific strength where warranted and suggest one useful improvement.",
        "direct": "Lead with your independent assessment and the most important reason. Mention any important uncertainty.",
    }.get(style, "")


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
    return _feedback_cue(direct, preferences)


def _style(preferences: dict) -> str:
    learned = [description for key, value, description in _STYLE if preferences.get(key) == value]
    if not learned:
        return "I haven’t learned a stable response preference from you yet."
    joined = ", ".join(learned[:-1]) + " and " + learned[-1] if len(learned) > 1 else learned[0]
    return f"I’ve learned to {joined}."


def _learning(snapshot: dict) -> str:
    preferences = snapshot.get("preferences") or {}
    origins = snapshot.get("preference_origins") or {}
    direct, repeated, previous = [], [], []
    for key, value, label in _STYLE:
        if preferences.get(key) != value:
            continue
        source = origins.get(key)
        group = direct if source == "explicit" else repeated if source == "repeated" else previous
        group.append(label)
    lines = []
    if direct:
        lines.append("You asked me directly to " + " and ".join(direct) + ".")
    if repeated:
        lines.append("I picked up repeated requests to " + " and ".join(repeated) + ".")
    if previous:
        lines.append("I have an older preference to " + " and ".join(previous) + ". I don’t have its original context.")
    if not lines:
        return "I haven’t settled on any response preferences for you yet. You can tell me what works for you."
    return " ".join(lines) + " A request for this turn takes priority."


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
        return "Of the tracked tasks updated in the last 7 days, " + ", ".join(bits) + "."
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


# Only public tool labels go back into conversation. Dynamic names and raw
# arguments can contain content from a connected system or a private file.
_SKILLS = {
    "calculate": "arithmetic", "unit_convert": "unit conversion", "convert_time": "time conversion",
    "calendar_math": "calendar calculations", "csv_summary": "CSV analysis",
    "repo_read_file": "reading source files", "repo_search_text": "searching source files",
    "codebase_search": "code lookup", "code_apply_patch": "applying edits",
    "repo_write_file": "writing code", "sandbox_run": "sandbox testing",
    "read_workspace_file": "workspace reading", "save_note": "note saving", "write_report": "reports",
    "adaptive_search": "web search", "deep_read": "page reading", "deep_research": "research",
    "text_summarize": "text summaries", "text_translate": "translation",
    "schedule_reminder": "reminders", "schedule_job": "scheduling",
}
_CHECKS = {
    "calculate": "check the arithmetic expression and its limits",
    "unit_convert": "check that the units measure the same quantity",
    "convert_time": "confirm the date, source zone and any clock change",
    "calendar_math": "verify both dates and whether to include the start day",
    "csv_summary": "inspect the headers and check for missing or nonnumeric values",
    "repo_read_file": "verify the checkout and file path before reading",
    "repo_search_text": "narrow the query to the relevant folder",
    "codebase_search": "check the current source instead of relying on an index",
    "sandbox_run": "check the last test result and verify the latest edit in isolation",
    "read_workspace_file": "confirm the saved workspace path",
    "adaptive_search": "narrow the question and verify a primary source",
    "text_translate": "check that the model returned an actual translation",
}
_NOT_ATTEMPTS = {"needs_approval", "approval_denied", "conscience_refuse", "conscience_skip",
                 "batch_paused", "repeated_tool_call", "worker_scope", "playground_scope"}


def _recent_samples(snapshot: dict) -> dict[str, list[bool]]:
    samples = {}
    for row in snapshot.get("tool_outcomes", [])[:6]:
        if not isinstance(row, dict) or type(row.get("ok")) is not bool:
            continue
        name = row.get("tool")
        if isinstance(name, str) and name in _SKILLS and str(row.get("error_type")) not in _NOT_ATTEMPTS:
            samples.setdefault(name, []).append(row["ok"])
    return samples


def _skills(snapshot: dict) -> str:
    samples = _recent_samples(snapshot)
    if not samples:
        return "I don’t have enough recent results to describe my strengths or setbacks yet."
    lines = []
    for name, outcomes in samples.items():
        label = _SKILLS[name]
        successes = sum(outcomes)
        if len(outcomes) > 1 and outcomes[0] and not outcomes[1]:
            lines.append(f"My latest attempt at {label} succeeded after an earlier failure.")
        elif not outcomes[0]:
            check = _CHECKS.get(name, "verify the last outcome before trying again")
            lines.append(f"My latest attempt at {label} failed. I’d {check}.")
        elif len(outcomes) > 1:
            lines.append(f"For {label}, {successes} of my last {len(outcomes)} attempts succeeded.")
        else:
            lines.append(f"My last attempt at {label} succeeded.")
        if len(lines) == 3:
            break
    return " ".join(lines) + " This is a small sample of tool results."


def recovery_cue(snapshot: dict, offered: set[str]) -> str:
    """One grounded suggestion for a repeated problem with a currently relevant tool."""
    for name, results in _recent_samples(snapshot).items():
        if name in offered and name in _CHECKS and results[:2] == [False, False]:
            return f"Recent difficulty with {name}. Before retrying, {_CHECKS[name]}."
    return ""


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
    if kind == "learning":
        return "🙂: " + _learning(snapshot)
    if kind == "skills":
        return "🤔: " + _skills(snapshot)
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
