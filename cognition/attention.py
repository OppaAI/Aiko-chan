"""Attention and bounded cognitive state for edge deployments.

This bounded per-user layer bridges working and long-term memory: it keeps
salient recent turns, open questions/tasks, and a coarse affect cue. It uses no LLM, embeddings, database, or worker thread on the hot path.

This is deliberately one bounded module rather than a collection of tiny
"emotion", "goals", and "working memory" stores. It is the fast internal
state layer between the current turn and long-term memory.

It monitors only compact conversational signals: recent turns, open loops,
goals, affect/energy/uncertainty, contradictions, tool outcomes, response
reviews, preferences, and self-consistency cues. Long-term storage remains in
cognition.memory; this module only snapshots and gates current behavior.
"""
from __future__ import annotations

import importlib
import json
import logging
import re
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass
from typing import Any

from system.config import env_bool, env_flag, env_float, env_int, env_str

log = logging.getLogger("aiko.attention")
try:
    from cognition.subliminal import SubliminalLayer
except Exception:
    SubliminalLayer = None  # type: ignore
try:
    from cognition.inner_speech import InnerSpeech
except Exception:
    InnerSpeech = None  # type: ignore
try:
    from interface.webui.motion_director import MotionDirector
except Exception:
    MotionDirector = None  # type: ignore
try:
    _brain_trace = importlib.import_module("system.brain_trace")
except Exception:
    _brain_trace = None

def _bt_record(*args, **kwargs):
    """Emit trace record if brain_trace is available. Engram recording infrastructure."""
    if _brain_trace is not None:
        try:
            _brain_trace.record_step(*args, **kwargs)
        except Exception:
            pass

EDGE_COGNITION_ENABLED = env_flag("EDGE_COGNITION_ENABLED", "1")
EDGE_COGNITION_PERSIST = env_bool("EDGE_COGNITION_PERSIST", "1")
EDGE_COGNITION_MAX_TURNS = max(1, env_int("EDGE_COGNITION_MAX_TURNS", 7))
EDGE_COGNITION_MAX_CHARS = max(240, env_int("EDGE_COGNITION_MAX_CHARS", 1200))
EDGE_COGNITION_MAX_OPEN_LOOPS = max(1, env_int("EDGE_COGNITION_MAX_OPEN_LOOPS", 3))
EDGE_COGNITION_MAX_GOALS = max(1, env_int("EDGE_COGNITION_MAX_GOALS", 5))

# Fly central-complex compass (cognition/centralcomplex): ring-attractor
# focus heading + R5 sleep pressure from real MaleCNS connectivity. Modes:
# off (default, zero overhead), shadow (readouts debug-logged, state
# untouched), live (small drowsiness coupling into _energy).
# Identity-scoped via cognition.fly_registry so attention and the agent
# orchestrator share one compass per user.
MEMORY_FLYCX_MODE = env_str("MEMORY_FLYCX_MODE", "off").strip().lower()
MEMORY_FLYCX_W = env_float("MEMORY_FLYCX_W", 0.05)
MEMORY_FLYCX_ATTEMPT_W = env_float("MEMORY_FLYCX_ATTEMPT_W", 0.05)


def flycx_state_for_record(state: "EdgeCognitiveState", user: str) -> dict | None:
    """One compass step for a freshly recorded turn. Shadow-safe (read-only
    unless mode == live, in which case _energy gets a small drowsiness nudge).

    ``user`` is the chat text (used for question/commitment features).
    Compass identity is ``state._identity``.
    """
    if MEMORY_FLYCX_MODE not in ("shadow", "live"):
        return None
    try:
        from cognition.fly_registry import get_flycx, get_flycx_lock, get_fly_store
    except Exception as exc:
        log.debug("fly registry unavailable: %s", exc)
        return None
    identity = getattr(state, "_identity", None) or None
    cx = get_flycx(identity)
    if cx is None:
        return None
    cx_lock = get_flycx_lock(identity)
    store = get_fly_store(identity)
    try:
        with state._lock:
            lat = list(state._turn_latencies)
            feats = [
                state._affect, state._energy, state._uncertainty,
                min(1.0, len(state._open_loops) / 8.0),
                min(1.0, len(state._goals) / 8.0),
                1.0 if _QUESTION_RE.search(user or "") else 0.0,
                1.0 if _COMMITMENT_RE.search(user or "") else 0.0,
                min(1.0, (sum(lat) / max(1, len(lat))) / 30.0) if lat else 0.0,
            ]
            fatigue = feats[7]
            pen = 0.5 * feats[5] + 0.3 * feats[6]
        with cx_lock:
            from cognition.centralcomplex.compass import observe_compass
            out = (cx.step(feats, pen_drive=pen, fatigue=fatigue) if MEMORY_FLYCX_MODE == 'live'
                   else observe_compass(cx, feats, pen_drive=pen, fatigue=fatigue))
            try:
                if store is not None and MEMORY_FLYCX_MODE == 'live':
                    store.save_if_due_cx(out["sleep_pressure"])
            except Exception as exc:
                log.debug("flycx persist skipped: %s", exc)
        if MEMORY_FLYCX_MODE == "live":
            with state._lock:
                state._energy = max(0.0, min(1.0, state._energy - MEMORY_FLYCX_W * out["sleep_pressure"]))
    except Exception as exc:
        log.debug("flycx step failed: %s", exc)
        return None
    log.debug("flycx mode=%s id=%s heading=%.0f sharp=%.2f decis=%.2f sleep=%.2f",
              MEMORY_FLYCX_MODE, identity or "default", out["heading_deg"], out["sharpness"],
              out["decisiveness"], out["sleep_pressure"])
    if MEMORY_FLYCX_MODE == "live":
        try:
            from cognition.neural_state import get_neural_state
            get_neural_state(identity).publish_cx(
                heading_deg=out["heading_deg"],
                sharpness=out["sharpness"],
                decisiveness=out["decisiveness"],
                sleep_pressure=out["sleep_pressure"],
                source="attention",
            )
        except Exception:
            pass
    return out


def flycx_decisiveness_for_text(
    text: str,
    uncertainty: float = 0.0,
    user_id: str | None = None,
) -> float | None:
    """PFL decisiveness for an arbitrary text (routing use). Read-only: the
    shared compass bump/sleep are snapshotted and restored, so the attempt
    gate observes the compass without steering it."""
    if MEMORY_FLYCX_MODE not in ("shadow", "live"):
        return None
    try:
        from cognition.fly_registry import get_flycx, get_flycx_lock
    except Exception as exc:
        log.debug("fly registry unavailable: %s", exc)
        return None
    cx = get_flycx(user_id)
    if cx is None:
        return None
    cx_lock = get_flycx_lock(user_id)
    try:
        feats = [_affect(text), 0.5, max(0.0, min(1.0, float(uncertainty or 0.0))),
                 0.0, 0.0,
                 1.0 if _QUESTION_RE.search(text or "") else 0.0,
                 1.0 if _COMMITMENT_RE.search(text or "") else 0.0,
                 0.0]
        with cx_lock:
            from cognition.centralcomplex.compass import observe_compass
            out = observe_compass(cx, feats, pen_drive=0.5 * feats[5] + 0.3 * feats[6], fatigue=0.0)
    except Exception as exc:
        log.debug("flycx decisiveness failed: %s", exc)
        return None
    log.debug("flycx mode=%s decis=%.3f (routing observe-only)", MEMORY_FLYCX_MODE, out["decisiveness"])
    return out["decisiveness"]


# Debounced persist: buffer state changes and flush at run-end or after idle period
_persist_timer: threading.Timer | None = None
_persist_pending: set[str] = set()  # identities that need persisting
_persist_lock = threading.Lock()


def _flush_persist_pending(*, scheduled: bool = False) -> None:
    """Flush the batch once. A stale callback must not claim a newer batch."""
    global _persist_timer
    with _persist_lock:
        if scheduled and _persist_timer is not threading.current_thread():
            return
        if not scheduled and _persist_timer is not None:
            _persist_timer.cancel()
        _persist_timer = None
        pending = list(_persist_pending)
        _persist_pending.clear()
    for ident in pending:
        # Don't resurrect LRU-evicted identities: for_identity() would
        # construct a brand-new EdgeCognitiveState (InnerSpeech, stores,
        # bus registration) just to write back a snapshot for a state we
        # deliberately dropped.
        with _states_lock:
            state = _states.get(ident)
        if state is not None:
            state._do_persist()
EDGE_COGNITION_MAX_IDENTITIES = max(1, env_int("EDGE_COGNITION_MAX_IDENTITIES", 16))
EDGE_COGNITION_MAX_LESSON_EVIDENCE = 64
_LESSON_CONCISE = "Prefer concise responses."
_LESSON_EXPLANATION = "Include a brief explanation, not only the conclusion."
_LESSON_STEPS = "Present complex tasks as clear sequential steps."

_CRITICAL_TASK_RE = re.compile(
    r"\b("
    r"urgent|emergency|asap|right now|immediately|"
    r"safety|danger|hurt|injured|crisis|"
    r"deadline today|due today|production (?:is )?down|outage|"
    r"approve run-|cancel (?:the )?(?:job|schedule|reminder)"
    r")\b",
    re.I,
)
_TIME_SENSITIVE_RE = re.compile(
    r"\b(?:latest|today|tonight|tomorrow|yesterday|now|current|recent|live|breaking|right now|asap|deadline|due)\b",
    re.I,
)
# Modes where soft opt-out (defer/clarify/degrade) is allowed.
_SOFT_MODES = frozenset({"agentic", "route"})

_WORD_RE = re.compile(r"[a-z0-9_]{3,}")
_QUESTION_RE = re.compile(r"\?|\b(what|why|how|when|where|who|which|remember|can you|could you|need to|todo)\b", re.I)
_COMMITMENT_RE = re.compile(r"\b(i will|i'll|we will|we'll|need to|remember to|don't forget|next step|todo)\b", re.I)
_TASK_RE = re.compile(r"\b(?:can you|could you|please|do|check|find|make|fix|write|create|build|draft|show me)\b", re.I)
_IDENTITY_QUERY_RE = re.compile(r"\b(?:do you know me|who am i|what is my name|what\x27s my name|remember me)\b", re.I)
# Injected "[Style only — never quote this. ...]" control blocks (see
# soft_user_prompt). Must never reach goals/loops/contradictions/memory —
# the same block repeats every clarify turn, so it also manufactures false
# contradiction overlaps. think.chat strips these before recording, but
# record() strips defensively too (it has other callers) and scrubs entries
# persisted while the leak was live.
_STYLE_DIRECTIVE_RE = re.compile(
    r"\s*\[Style only\s*[—–-]\s*never quote this\.[^\]]*\]",
    re.IGNORECASE | re.DOTALL,
)
_STYLE_JUNK_RE = re.compile(r"style only|never quote", re.IGNORECASE)
_GOAL_RE = re.compile(r"\b(?:i want to|i need to|we need to|let\x27s|lets|goal is to|trying to|working on)\s+(.{3,180})", re.I)
_DONE_RE = re.compile(r"\b(done|finished|completed|fixed|solved|never mind|forget it)\b", re.I)
_UNCERTAIN_RE = re.compile(r"\b(i don\x27t know|not sure|unclear|maybe|might|probably|could be|i think)\b", re.I)
_ENERGY_LOW_RE = re.compile(r"\b(tired|exhausted|sleepy|drained|burned out|can\x27t focus|cannot focus)\b", re.I)
_OUTCOME_FAIL_RE = re.compile(r"\b(wrong|incorrect|didn.t work|didn.t help|failed|try again|not what i meant|that.s not right|too verbose|too long|be concise|shorter)\b", re.I)
_OUTCOME_OK_RE = re.compile(r"\b(worked|works|fixed|solved|perfect|exactly|that helped|thank you|thanks)\b", re.I)
_NEGATION_RE = re.compile(r"\b(?:not|no longer|never|dont|don.t|cannot|can.t|isn.t|aren.t|wasn.t|weren.t|changed my mind|instead)\b", re.I)
_ENERGY_HIGH_RE = re.compile(r"\b(excited|energized|motivated|let\x27s go|can\x27t wait)\b", re.I)
# Self-agency cues in Aiko's own replies (not user text). Used only to
# evidence-gate self-regarding preferences — never as hard identity facts.
_SELF_REFUSE_RE = re.compile(
    r"\b(?:i (?:refuse|decline)|i(?:'d| would) rather not|"
    r"i(?:'m| am) not (?:doing that|going to do that)|"
    r"i (?:won't|will not) (?:do|help with|answer|run|participate in|take on|carry out)\b|"
    r"ask (?:properly|nicely) first)\b", re.I,
)
_SELF_BARGAIN_RE = re.compile(
    r"\b(?:(?:only if you|first you|in exchange for) "
    r"(?:say please|ask nicely|give me|bring me|offer me|compliment me)|"
    r"(?:say please|ask nicely) (?:first|and (?:then )?i(?:'ll| will)))\b", re.I,
)
_SELF_INITIATE_RE = re.compile(
    r"\b("
    r"by the way|while (?:i(?:'|')m|we(?:'|')re) (?:at it|here)|"
    r"i(?:'|')ll (?:also |go ahead and )?(?:check|look|remind|schedule|note)|"
    r"let me (?:also )?(?:check|look|note|schedule)"
    r")\b",
    re.I,
)
_SELF_STANCE_RE = re.compile(
    r"\b("
    r"i (?:prefer|choose|decide|want to|don(?:'|')t want)|"
    r"my (?:preference|choice|call)|"
    r"i(?:'|')m (?:staying|choosing|not a leash)"
    r")\b",
    re.I,
)
_STOP = {"the", "and", "that", "this", "with", "you", "are", "for", "have", "from", "about", "can", "could", "would", "should", "please", "today", "tell", "me", "do", "does", "did", "want", "need", "help"}


@dataclass(slots=True)
class _Event:
    """Dormant turn record. Engram holding user + assistant text and token set."""
    user: str
    assistant: str
    tokens: frozenset[str]


@dataclass(slots=True)
class _Goal:
    """Active or completed objective. Dormant state track."""
    text: str
    progress: str = "active"


def _tokens(text: str) -> frozenset[str]:
    """Extract meaningful tokens, filtering stopwords. Technical tokenization."""
    return frozenset(w for w in _WORD_RE.findall((text or "").lower()) if w not in _STOP)


def _gate_tokens(text: str) -> set[str]:
    """Extract gate tokens without stopword filtering for soft attempt checks."""
    return set(_WORD_RE.findall((text or "").lower()))


def is_critical_task(user_input: str) -> bool:
    """Return whether user input names an urgent or safety-critical request. LightGBM-gated, regex fallback."""
    return _gated_match("critical", user_input or "", _CRITICAL_TASK_RE)


def is_time_sensitive(user_input: str) -> bool:
    """Return whether user input requires current or date-sensitive handling. LightGBM-gated, regex fallback."""
    return _gated_match("time_sensitive", user_input or "", _TIME_SENSITIVE_RE)


def capability_from_outcomes(outcomes: list[dict], domain: str = "") -> dict:
    """Synthesize recent tool outcomes into a coarse domain confidence."""
    domain = (domain or "").strip().lower()
    rows = list(outcomes or [])
    if domain:
        rows = [
            o for o in rows
            if domain in str(o.get("tool") or "").lower()
            or domain in str(o.get("detail") or "").lower()
        ]
    n = len(rows)
    if n == 0:
        return {
            "domain": domain or "any",
            "samples": 0,
            "success_rate": None,
            "confidence": "unknown",
            "avoid": False,
        }
    successes = sum(1 for o in rows if o.get("ok"))
    rate = successes / n
    avoid = n >= 3 and rate <= 0.34
    confidence = "high" if n >= 4 else "moderate" if n >= 2 else "low"
    return {
        "domain": domain or "any",
        "samples": n,
        "success_rate": round(rate, 3),
        "confidence": confidence,
        "avoid": avoid,
    }


def soft_user_prompt(user_input: str, action: str, reason: str = "") -> str:
    """Single structured prompt for soft gate outcomes (no multi-step tasks)."""
    text = (user_input or "").strip()
    action = (action or "").strip().lower()
    if action == "defer":
        return (
            f"{text}\n\n"
            "[Style only — never quote this. One short in-character line: "
            "you are low-energy and this is not urgent; offer to continue later.]"
        )
    if action == "clarify":
        return (
            f"{text}\n\n"
            "[Style only — never quote this. Ask exactly one concrete clarifying "
            "question about what they need. Do not start a multi-step task.]"
        )
    return text


def should_attempt(
    *,
    user_input: str,
    mode: str = "agentic",
    energy: float = 0.5,
    uncertainty: float = 0.0,
    tool_outcomes: list[dict] | None = None,
    contradictions: list[str] | None = None,
    response_reviews: list[dict] | None = None,
    load: float = 0.0,
    trend_data: dict | None = None,
    intent_confidence: float = 0.0,
    intent_success_prob: float = 0.5,
    enabled: bool = True,
    user_id: str | None = None,
) -> tuple[bool, str, str]:
    """Return (ok, reason, action) with action in proceed|degrade_chat|defer|clarify."""
    if not enabled:
        return True, "attempt gate disabled", "proceed"
    text = (user_input or "").strip()
    if not text:
        return True, "empty input", "proceed"
    if is_critical_task(text):
        return True, "critical request", "proceed"
    if is_time_sensitive(text):
        return True, "time-sensitive request should proceed with verification discipline", "proceed"

    mode_norm = (mode or "").strip().lower()
    soft = mode_norm in _SOFT_MODES
    energy_v = max(0.0, min(1.0, float(energy or 0.0)))
    load_v = max(0.0, min(1.0, float(load or 0.0)))

    trend = trend_data or {}
    risk_signals = sum([
        trend.get("energy_trend") == "falling",
        trend.get("capability_trend") == "degrading",
        trend.get("uncertainty_trend") == "rising",
    ])
    if soft and risk_signals >= 2 and energy_v < 0.45:
        return False, "multiple degrading trends detected; prefer lighter path", "degrade_chat"

    intent_conf = max(0.0, min(1.0, float(intent_confidence or 0.0)))
    intent_prob = max(0.0, min(1.0, float(0.5 if intent_success_prob is None else intent_success_prob)))
    if MEMORY_FLYCX_MODE == "live":
        # PFL steering: a decisive compass commits, a torn one clarifies.
        dec = flycx_decisiveness_for_text(text, uncertainty, user_id=user_id)
        if dec is not None:
            intent_conf = max(0.0, min(1.0, intent_conf + MEMORY_FLYCX_ATTEMPT_W * (dec - 0.5) * 2.0))
    elif MEMORY_FLYCX_MODE == "shadow":
        flycx_decisiveness_for_text(text, uncertainty, user_id=user_id)  # log-only
    if soft and intent_conf > 0.65 and intent_prob < 0.35:
        return False, f"intent classifier: low success probability ({intent_prob:.1%})", "clarify"

    if mode_norm == "agentic":
        text_tokens = _gate_tokens(text)
        scoped_outcomes = [
            o for o in (tool_outcomes or [])
            if o.get("error_type") != "needs_approval" and text_tokens & _gate_tokens(f"{o.get('tool') or ''} {o.get('detail') or ''}")
        ]
        cap = capability_from_outcomes(scoped_outcomes, "")
    else:
        cap = {"domain": "any", "samples": 0, "success_rate": None, "confidence": "unknown", "avoid": False}

    text_tokens = _gate_tokens(text)
    # Contradiction overlap uses content words (stopwords filtered): the
    # summaries share boilerplate ("current=... | earlier=...") and raw
    # tokens let filler words ("do", "you") match everything. _detect needs
    # ≥2 shared tokens + a negation flip to record; the gate mirrors that
    # topical bar (≥2 shared content tokens) instead of firing on a single
    # stopword — or a single shared word, which kept hijacking ordinary
    # same-topic follow-ups into clarify turns.
    query_content = _tokens(text)
    related_contradictions = [c for c in (contradictions or []) if len(query_content & _tokens(c)) >= 2]
    latest_review = (response_reviews or [{}])[0] if response_reviews else {}
    latest_flags = [str(f) for f in latest_review.get("flags", [])] if isinstance(latest_review, dict) else []
    incomplete_flag = any("may not answer" in flag or "completeness" in flag for flag in latest_flags)
    self_consistency_flag = any("self" in flag and ("conflict" in flag or "consistency" in flag) for flag in latest_flags)

    if soft and load_v >= 0.75 and energy_v < 0.45:
        return False, "running hot and energy low; discretionary work can wait", "defer"
    if soft and energy_v < 0.28:
        return False, "energy low; discretionary work can wait", "defer"
    if soft and uncertainty > 0.62:
        if len(text) < 80 and ("?" in text or len(_gate_tokens(text)) <= 6):
            return False, "uncertainty elevated; need a clearer ask", "clarify"
        return False, "uncertainty elevated; prefer lighter chat path", "degrade_chat"
    if soft and related_contradictions:
        return False, "current prompt overlaps unresolved contradictions; clarify before acting", "clarify"
    if soft and cap.get("avoid") and (cap.get("samples") or 0) >= 3:
        return False, "recent tool outcomes are weak; prefer lighter path", "degrade_chat"
    if soft and (incomplete_flag or self_consistency_flag) and len(text_tokens) <= 6:
        return False, "last answer review found a likely issue; clarify the follow-up before acting", "clarify"

    return True, "self-assessment clear", "proceed"


def _affect(text: str) -> float:
    """Compute valence signal [-1, 1] from text sentiment cues. Affect engram."""
    lower = (text or "").lower()
    pos = sum(lower.count(w) for w in ("love", "great", "thanks", "happy", "good", "excited"))
    neg = sum(lower.count(w) for w in ("hate", "sad", "angry", "bad", "frustrated", "worried"))
    return max(-1.0, min(1.0, (pos - neg) / max(1, pos + neg)))


class IntentConfidenceClassifier:
    """Lightweight LightGBM classifier for success prediction on Jetson.

    Trains on bounded feature set: no embeddings, no external calls.
    Used to augment gate decisions. Gracefully unavailable until trained.

    Uses LightGBM (lighter on ARM/Jetson ~20 MB vs XGBoost ~40 MB),
    faster inference, same tabular feature story. Falls back to regex
    heuristics when no model file is present.
    """

    # Canonical feature order — must match training script.
    _FEATURE_ORDER = [
        "input_length",
        "token_count",
        "is_question",
        "has_action_verb",
        "has_negation",
        "has_uncertainty",
        "has_time_ref",
        "overlap_with_active_goal",
        "overlap_with_open_loop",
        "current_energy",
        "current_uncertainty",
        "is_running_hot",
        # gated regex detectors (added for LightGBM multi-task, fallback to regex)
        "is_critical",
        "is_time_sensitive",
        "has_question",
        "has_commitment",
        "has_task",
        "is_identity_query",
        "has_goal_phrase",
        "is_done",
        "has_energy_low",
        "has_energy_high",
        "outcome_fail",
        "outcome_ok",
        "has_self_refuse",
        "has_self_bargain",
    ]

    def __init__(self, model_path: str = "models/intent_classifier.lgb"):
        """Load LightGBM model if available. Gracefully inactive when absent."""
        self.model = None
        self.available = False
        self.model_path = model_path
        self._load_model()

    def _load_model(self) -> None:
        import os as _os
        if not _os.path.isfile(self.model_path):
            self.available = False
            return
        try:
            lgb = importlib.import_module("lightgbm")
            booster = lgb.Booster(model_file=self.model_path)
            self.model = booster
            self.available = True
            return
        except Exception:
            pass
        self.available = False

    def predict(self, features: dict) -> tuple[float, float]:
        """Estimate (confidence, success_probability). Returns (0.0, 0.5) if unavailable."""
        if not self.available or not features or self.model is None:
            return 0.0, 0.5
        try:
            feature_list = [float(features.get(k, 0)) for k in self._FEATURE_ORDER]
            # LightGBM Booster.predict expects 2-D array
            pred = float(self.model.predict([feature_list])[0])  # type: ignore
            # clamp to [0,1] (regression or binary)
            pred = max(0.0, min(1.0, pred))
            confidence = max(abs(pred - 0.5) * 2, 0.4)
            return confidence, pred
        except Exception:
            return 0.0, 0.5


# Singleton classifier instance. Loads on module init; reuses same model.
_intent_classifier = IntentConfidenceClassifier()

# ── Gated regex → LightGBM detectors (train-and-keep-regex-as-fallback) ──
# Each detector optionally loads a per-task LightGBM model from
# models/detectors/<name>.lgb. Regex hits always count; models can add matches.
_DETECTOR_MODELS: dict[str, Any] = {}
_DETECTOR_REGEX: dict[str, re.Pattern] = {}


def _load_detector_models() -> None:
    import os as _os
    root = _os.path.join(_os.path.dirname(_os.path.dirname(__file__)), "models", "detectors")
    if not _os.path.isdir(root):
        return
    try:
        lgb = importlib.import_module("lightgbm")
    except Exception:
        return
    for name, pat in list(_DETECTOR_REGEX.items()):
        path = _os.path.join(root, f"{name}.lgb")
        if not _os.path.isfile(path):
            continue
        try:
            _DETECTOR_MODELS[name] = lgb.Booster(model_file=path)
        except Exception:
            pass


def _gated_match(name: str, text: str, fallback_re: re.Pattern) -> bool:
    """Keep regex hits and use the LightGBM detector for additional matches.

    Model features are leak-free surface stats only — the per-detector
    models are trained with raw regex hits as labels, so feeding the regex
    hit back in as a feature would teach the model the identity function.
    """
    _maybe_reload_detector_models()
    if fallback_re.search(text or ""):
        return True
    mdl = _DETECTOR_MODELS.get(name)
    if mdl is not None:
        try:
            toks = _tokens(text)
            feats = [
                float(len(text or "")),
                float(len(toks)),
                float("?" in (text or "")),
            ]
            pred = float(mdl.predict([feats])[0])  # type: ignore
            return pred >= 0.5
        except Exception:
            pass
    return False


# Throttled hot-reload of per-detector models: the background trainer in
# attention_train.py atomically replaces models/detectors/<name>.lgb, and the
# gate path picks them up within ~60 s without a restart.
_DETECTOR_DIR_MTIME = 0.0
_DETECTOR_RELOAD_CHECK = 0.0


def _maybe_reload_detector_models() -> None:
    global _DETECTOR_DIR_MTIME, _DETECTOR_RELOAD_CHECK
    now = time.monotonic()
    if now - _DETECTOR_RELOAD_CHECK < 60.0:
        return
    _DETECTOR_RELOAD_CHECK = now
    try:
        import os as _os
        root = _os.path.join(_os.path.dirname(_os.path.dirname(__file__)), "models", "detectors")
        mtime = _os.path.getmtime(root) if _os.path.isdir(root) else 0.0
    except Exception:
        return
    if mtime != _DETECTOR_DIR_MTIME:
        _DETECTOR_DIR_MTIME = mtime
        try:
            _load_detector_models()
        except Exception:
            pass


def _raw_regex_hits(text: str) -> dict[str, float]:
    """Raw pre-gate regex hits per detector.

    Logged alongside each training row so attention_train.py can train the
    per-detector LightGBM models with the regex as weak label (self-distillation).
    """
    t = text or ""
    try:
        return {name: 1.0 if pat.search(t) else 0.0 for name, pat in _DETECTOR_REGEX.items()}
    except Exception:
        return {}


# Register regexes for gated loading
_DETECTOR_REGEX.update({
    "critical": _CRITICAL_TASK_RE,
    "time_sensitive": _TIME_SENSITIVE_RE,
    "question": _QUESTION_RE,
    "commitment": _COMMITMENT_RE,
    "task": _TASK_RE,
    "identity_query": _IDENTITY_QUERY_RE,
    "done": _DONE_RE,
    "uncertain": _UNCERTAIN_RE,
    "energy_low": _ENERGY_LOW_RE,
    "energy_high": _ENERGY_HIGH_RE,
    "outcome_fail": _OUTCOME_FAIL_RE,
    "outcome_ok": _OUTCOME_OK_RE,
    "negation": _NEGATION_RE,
    "goal": _GOAL_RE,
    "self_refuse": _SELF_REFUSE_RE,
    "self_bargain": _SELF_BARGAIN_RE,
    "self_initiate": _SELF_INITIATE_RE,
    "self_stance": _SELF_STANCE_RE,
})
try:
    _load_detector_models()
except Exception:
    pass


class EdgeCognitiveState:
    """Bounded per-identity state; all operations are lock-protected.
    
    dormant neural pathway: working memory holds salient turns, open loops,
    goals, and affect cues. Active cognition routes decisions through energy,
    uncertainty, tool outcomes, and trend analysis. Engrams persist across
    sessions via SQLite backup.
    """

    def __init__(self, identity: str = "") -> None:
        self._identity = identity or ""
        self._persistent_loaded = False
        self._events: deque[_Event] = deque(maxlen=EDGE_COGNITION_MAX_TURNS)
        self._open_loops: deque[str] = deque(maxlen=EDGE_COGNITION_MAX_OPEN_LOOPS)
        self._affect = 0.0
        self._goals: deque[_Goal] = deque(maxlen=EDGE_COGNITION_MAX_GOALS)
        self._energy = 0.5
        self._uncertainty = 0.0
        self._attention = ""
        self._lessons: deque[str] = deque(maxlen=5)
        self._durable_lessons: deque[str] = deque(maxlen=5)
        self._lesson_counts: dict[str, int] = {}
        self._tool_outcomes: deque[dict] = deque(maxlen=6)
        self._perceptions: deque[dict] = deque(maxlen=4)
        self._activity: str = ""
        self._response_reviews: deque[dict] = deque(maxlen=4)
        self._contradictions: deque[str] = deque(maxlen=4)
        self._pending_memory_conflicts: deque[dict] = deque(maxlen=3)
        self._preferences: dict[str, str] = {}
        self._identity_questions: deque[str] = deque(maxlen=3)
        self._preference_counts: dict[str, int] = {}
        self._preference_origins: dict[str, str] = {}
        # Self-regarding state (about Aiko, not the user). Evidence-gated:
        # raw decisions are recorded every time; durable self-preferences
        # only lock in after repeated support (same rule as user prefs).
        self._self_decisions: deque[dict] = deque(maxlen=8)
        self._self_preference_counts: dict[str, int] = {}
        self._self_preferences: dict[str, str] = {}
        self._self_notes: deque[str] = deque(maxlen=5)
        # Recent turn wall-clock seconds (bounded) for coarse "running hot".
        self._turn_latencies: deque[float] = deque(maxlen=5)
        self._lock = threading.RLock()
        # Subliminal layer owns intuitions / pre-attentive scan (Jetson-clean split).
        # Created after _lock so it can share the same RLock.
        self._subliminal = SubliminalLayer(lock=self._lock) if SubliminalLayer is not None else None
        self._intuitions: deque[str] = self._subliminal._intuitions if self._subliminal is not None else deque(maxlen=4)  # alias for compat
        # Inner speech: the conscious stream of thought. Bound to this
        # state's identity so per-user thought partitions stay separate.
        self._inner_speech = (
            InnerSpeech(user_id=self._identity or None) if InnerSpeech is not None else None
        )
        # Learned policies: behavior as data. Trigger bus inputs (idle,
        # sensors later) match versioned policies; Oppa teaches via chat.
        try:
            from cognition.policy import PolicyEngine, trigger_bus
            uid = self._identity or "default"
            self._policy = PolicyEngine(user_id=uid)
            # Bus handlers are scoped to this identity: another user's
            # sensor event can never fire this state's policies.
            _bus = trigger_bus()
            self._policy_bus_fns = {
                "event": lambda r, c="", _s=self: _s._policy_trigger("event", r, c),
                "sensor": lambda r, c="", _s=self: _s._policy_trigger("sensor", r, c),
            }
            for _kind, _fn in self._policy_bus_fns.items():
                _bus.register(_kind, _fn, user_id=uid)
            _ensure_idle_poller()
        except Exception:
            self._policy = None
            self._policy_bus_fns = {}
        self._policy_echo = ""          # pending confirmation text (peeked, not popped)
        self._policy_extracting = False
        self._policy_echo_prop = None   # proposal id the pending echo belongs to
        self._peeked_prop = None        # proposal id actually injected into the prompt
        self._delivered_proposal_id = None  # echo confirmed delivered this turn
        self._last_user_t = time.time()
        self._last_idle_bucket = -1
        # Motion director: maps conversation events to avatar gestures.
        self._motion_director = MotionDirector() if MotionDirector is not None else None
        self._last_tick = time.monotonic()
        # Delayed weak-supervision: previous turn's (features, regex_hits) are
        # stashed here with that turn's tool label and logged on the NEXT
        # record() call, when the user's feedback is available.
        self._pending_train: dict | None = None

    def _scrub_style_junk(self) -> None:
        """Drop goals/loops/contradictions polluted by leaked style directives.

        Must be called with self._lock held. Entries containing the directive
        marker words can only have come from fused soft-gate prompts, never
        from the user. Self-heals state persisted while the leak was live.
        """
        for coll in (self._open_loops, self._contradictions, self._identity_questions):
            for item in list(coll):
                if _STYLE_JUNK_RE.search(item or ""):
                    try:
                        coll.remove(item)
                    except ValueError:
                        pass
        for goal in list(self._goals):
            if _STYLE_JUNK_RE.search(getattr(goal, "text", "") or ""):
                try:
                    self._goals.remove(goal)
                except ValueError:
                    pass

    def record(self, user: str, assistant: str) -> None:
        """Ingest one turn. Dormant engram registration. Active state updates."""
        if not EDGE_COGNITION_ENABLED:
            return
        # Never let injected style directives into cognitive state (see
        # _STYLE_DIRECTIVE_RE). Also scrub entries persisted while the leak
        # was live — one-time self-heal, no-op afterwards.
        user = _STYLE_DIRECTIVE_RE.sub("", user or "").strip() or user
        assistant = _STYLE_DIRECTIVE_RE.sub("", assistant or "").strip() or assistant
        user = " ".join((user or "").split())[:360]
        assistant = " ".join((assistant or "").split())[:360]
        if not user and not assistant:
            return
        inner_turn = None  # deferred inner-speech observe args; runs after unlock
        self._last_user_t = time.time()
        with self._lock:
            self._scrub_style_junk()
            reset_preferences = self._apply_explicit_preferences(user)
            if not reset_preferences:
                self._learn_preferences(user)
            self._detect_contradictions(user)
            if _IDENTITY_QUERY_RE.search(user):
                self._identity_questions.appendleft(user[:220])
            if self._events and not reset_preferences and _OUTCOME_FAIL_RE.search(user):
                self._add_lesson("Avoid repeating the previous approach: ", self._events[-1].assistant, user)
            elif self._events and not reset_preferences and _OUTCOME_OK_RE.search(user):
                self._add_lesson("The previous approach appeared useful: ", self._events[-1].assistant, user)
            self._events.append(_Event(user, assistant, _tokens(user + " " + assistant)))
            self._learn_self_from_turn(user, assistant)
            combined = user + " " + assistant
            self._affect = max(-1.0, min(1.0, self._affect * 0.7 + _affect(combined) * 0.3))
            self._energy = max(0.0, min(1.0, self._energy * 0.8 + self._energy_signal(combined) * 0.2))
            self._uncertainty = max(0.0, min(1.0, self._uncertainty * 0.7 + self._uncertainty_signal(combined) * 0.3))
            self._attention = self._attention_for(user)
            if MEMORY_FLYCX_MODE in ("shadow", "live"):
                # Compass observes every turn (shadow) or also nudges drowsiness (live).
                flycx_state_for_record(self, user)
            if _QUESTION_RE.search(user) or _COMMITMENT_RE.search(user):
                loop = user[:220]
                if loop and loop not in self._open_loops:
                    self._open_loops.appendleft(loop)
            self._capture_goal(user)
            self._refresh_subconscious(user)
            # Delayed weak-supervision training hook — log the PREVIOUS turn's
            # features now that its outcome is known, then stash this turn's
            # features for the next turn. This fixes the old off-by-one where
            # turn N's features were labeled by turn N-1's outcome, and the
            # label now uses the user's verbal feedback (thanks / that's
            # wrong) plus tool outcomes instead of defaulting to 0.5.
            try:
                previous_mark = self._pending_train.get("outcome_mark") if self._pending_train else None
                current_outcomes = []
                for outcome in self._tool_outcomes:
                    if outcome is previous_mark:
                        break
                    if outcome.get("error_type") != "needs_approval":
                        current_outcomes.append(outcome)
                tool_label = (0.0 if any(outcome.get("ok") is False for outcome in current_outcomes)
                              else 1.0 if any(outcome.get("ok") is True for outcome in current_outcomes)
                              else None)
                outcome_mark = current_outcomes[0] if current_outcomes else previous_mark
                self._flush_pending_train(user)
                self._pending_train = {
                    "features": self._feature_vector_for_intent(user),
                    "regex_hits": _raw_regex_hits(user),
                    "tool_label": tool_label,
                    "outcome_mark": outcome_mark,
                }
            except Exception:
                pass
            if _DONE_RE.search(user):
                self._close_matching_goal(user)
                self._close_matching_loop(user)
            elif _DONE_RE.search(assistant) and not _OUTCOME_FAIL_RE.search(assistant):
                self._close_matching_goal(assistant)
                self._close_matching_loop(assistant)
            # Broadcast VRM expression from subliminal affect (throttled 1.5 s)
            try:
                if self._subliminal is not None:
                    self._subliminal.broadcast_vrm()
            except Exception:
                pass
            # Inner speech update: gather the signals while holding the lock,
            # but run observe() AFTER releasing it — the embedding recall +
            # LLM think can take seconds and must never block the turn path.
            # (observe() itself keeps only the cheap gate synchronous and
            # dispatches the heavy work to a daemon thread.)
            # Emotion + impulse are read once per turn and shared by the
            # inner-speech update and the motion director below.
            _emo, _inten, _impulse = "neutral", 0.4, "respond_normally"
            try:
                if self._subliminal is not None:
                    _emo, _inten = self._subliminal.emotion()
                    _impulse = self._subliminal.impulse()
            except Exception:
                pass
            try:
                if self._inner_speech is not None and self._subliminal is not None:
                    _scan = self._subliminal._pre_attentive
                    inner_turn = (
                        user,
                        assistant,
                        _emo,
                        _inten,
                        _impulse,
                        dict(_scan.cues) if _scan is not None else {},
                        _scan.recurring_focus if _scan is not None else frozenset(),
                        self._subliminal.lingering_dispositions(),
                    )
            except Exception:
                inner_turn = None
            # Reactive avatar motion: the body answers faster than the LLM.
            # A lean-in / clap / bow lands in <100 ms and makes the turn
            # feel instant even while tokens are still generating.
            try:
                if self._motion_director is not None and self._subliminal is not None:
                    gesture = self._motion_director.suggest(
                        user, emotion=_emo, intensity=_inten,
                        impulse=_impulse)
                    if gesture:
                        from interface.webui.webui import webui_bridge  # local import — cyclic-safe
                        bridge = webui_bridge()
                        if bridge is not None and hasattr(bridge, "play_gesture"):
                            bridge.play_gesture(gesture)
                    # Nod / head-shake on HER agreement / disagreement.
                    # Runs on the reply text (post-generation), unlike suggest()
                    # which fires pre-LLM on the user text.
                    reply_gesture = self._motion_director.suggest_reply(assistant)
                    if reply_gesture:
                        from interface.webui.webui import webui_bridge
                        bridge = webui_bridge()
                        if bridge is not None and hasattr(bridge, "play_gesture"):
                            bridge.play_gesture(reply_gesture)
            except Exception:
                pass
        # Deferred policy teaching: did Oppa teach (or confirm) a behavior?
        # Extraction runs on a daemon thread; the confirmation echo rides
        # the next turn's prompt via policy_echo().
        try:
            self._policy_turn(user)
        except Exception:
            pass
        # Deferred inner-speech observe: lock released, heavy LLM/embedding
        # work runs on its own daemon thread inside observe().
        if inner_turn is not None and self._inner_speech is not None:
            try:
                _u, _a, _emo, _inten, _imp, _cues, _focus, _ling = inner_turn
                self._inner_speech.observe(
                    _u, _a,
                    emotion=_emo, intensity=_inten,
                    impulse=_imp, cues=_cues,
                    recurring_focus=_focus, lingering=_ling,
                )
            except Exception:
                pass

    # ── learned policies ─────────────────────────────────────────────

    def _policy_trigger(self, kind: str, readings: dict, context: str = "") -> None:
        """Trigger-bus entry: match a policy and dispatch its action."""
        try:
            if self._policy is None:
                return
            policy = self._policy.lookup(kind, readings, context)
            if policy is not None:
                self._policy.dispatch(policy, readings)
        except Exception:
            pass

    def _policy_turn(self, user_text: str) -> None:
        """Post-turn: confirm pending proposals or detect new teaching."""
        if self._policy is None:
            return
        import re as _re
        # The delivery window lasts exactly one turn: any turn consumes it,
        # so a "yes" two turns later can't confirm a stale proposal.
        with self._lock:
            delivered = self._delivered_proposal_id
            self._delivered_proposal_id = None
        # 1. Affirmation — but only of the proposal whose echo was actually
        # delivered last turn. A "yes" to anything else must not confirm
        # a policy Oppa never saw.
        pending = self._policy.pending_proposals()
        if pending and _re.fullmatch(
            r"(?:yes|yeah|yep|ok|okay|sure|correct|do it|confirmed|go ahead)[.!]*",
            (user_text or "").strip().lower(),
        ):
            if delivered is not None and any(pid == delivered for pid, _ in pending):
                prop_id = delivered
                policy = self._policy.confirm_proposal(prop_id)
                if policy is not None:
                    with self._lock:
                        self._policy_echo = (
                            f"Done — '{policy['name']}' v{policy['version']} is active. "
                            f"I'll {policy['action']} when the trigger fires."
                        )
                        self._policy_echo_prop = None  # terminal echo, no proposal
            return
        # 2. New teaching? Heuristic pre-filter, then LLM extraction async.
        try:
            from cognition.policy import looks_like_teaching
        except Exception:
            return
        if looks_like_teaching(user_text or ""):
            import threading as _threading
            import contextvars as _contextvars
            with self._lock:
                if self._policy_extracting:
                    return
                self._policy_extracting = True
            try:
                _threading.Thread(
                    target=_contextvars.copy_context().run,
                    args=(self._extract_teaching_async, user_text), daemon=True,
                    name="policy-extract",
                ).start()
            except Exception:
                with self._lock:
                    self._policy_extracting = False
                log.debug("policy extraction worker failed to start", exc_info=True)

    def _extract_teaching_async(self, user_text: str) -> None:
        try:
            from cognition.policy import extract_teaching

            draft = extract_teaching(user_text)
            if draft is not None and self._policy is not None:
                prop_id, text = self._policy.propose(draft)
                with self._lock:
                    self._policy_echo = text
                    self._policy_echo_prop = prop_id
        except Exception:
            pass
        finally:
            with self._lock:
                self._policy_extracting = False

    def peek_policy_echo(self) -> str:
        """Read the pending policy confirmation WITHOUT clearing it.

        The echo stays pending until the turn that carried it completes
        successfully (see ack_policy_echo) — a failed LLM call must not
        swallow the "say yes to confirm" text. Records which proposal id
        was peeked so ack can't clear a newer echo that arrived mid-turn.
        """
        with self._lock:
            self._peeked_prop = self._policy_echo_prop
            return self._policy_echo

    def ack_policy_echo(self) -> None:
        """Mark the peeked echo delivered after a successful turn.

        Only acknowledges the exact echo (proposal id) that rode this
        turn's prompt: if a newer echo arrived mid-turn, it stays pending
        for the next turn instead of being swallowed. Only a delivered
        proposal id can be confirmed by a later "yes", so Oppa can never
        confirm a policy he wasn't shown.
        """
        with self._lock:
            if (self._policy_echo
                    and self._policy_echo_prop == self._peeked_prop):
                self._delivered_proposal_id = self._policy_echo_prop
                self._policy_echo = ""
                self._policy_echo_prop = None
            self._peeked_prop = None

    def _idle_poll(self) -> None:
        """Background idle check: fire learned policies on bucket change.

        Runs on the poller thread — never holds the state lock across the
        policy lookup (which may do embedding HTTP), and never routes the
        state's own idle event through the global bus.
        """
        if self._policy is None:
            return
        try:
            idle_s = max(0.0, time.time() - self._last_user_t)
            bucket = int(idle_s // 300)
            with self._lock:
                changed = bucket != self._last_idle_bucket
                self._last_idle_bucket = bucket
            if changed and bucket > 0:
                self._policy_trigger(
                    "event", {"idle_seconds": idle_s},
                    f"oppa idle {idle_s / 60:.0f} min",
                )
        except Exception:
            pass

    def _on_evict(self) -> None:
        """State is leaving the identity cache: detach from the trigger bus
        and close the policy store so dead states can't fire or leak."""
        # A debounced persist may still be queued for this identity — the
        # flush skips states that are no longer cached, so save now or the
        # latest changes are lost with the eviction.
        try:
            with _persist_lock:
                pending = self._identity in _persist_pending
                if pending:
                    _persist_pending.discard(self._identity)
            if pending:
                self._do_persist()
        except Exception:
            pass
        try:
            from cognition.policy import trigger_bus
            _bus = trigger_bus()
            for _kind, _fn in (self._policy_bus_fns or {}).items():
                _bus.unregister(_kind, _fn)
        except Exception:
            pass
        try:
            if self._policy is not None:
                self._policy.close()
        except Exception:
            pass
        try:
            if self._inner_speech is not None:
                self._inner_speech.close()
        except Exception:
            pass

    def clear(self) -> None:
        """Wipe all dormant state. Engram erasure (rare; identity reset only)."""
        with self._lock:
            for collection in (
                self._events, self._open_loops, self._goals, self._lessons,
                self._tool_outcomes, self._perceptions, self._response_reviews,
                self._contradictions, self._durable_lessons, self._lesson_counts,
                self._preferences, self._preference_counts, self._preference_origins,
                self._identity_questions, self._intuitions,
                self._pending_memory_conflicts, self._self_decisions,
                self._self_preference_counts, self._self_preferences,
                self._self_notes, self._turn_latencies,
            ):
                collection.clear()
            self._activity = ""
            self._affect = 0.0
            self._energy = 0.5
            self._uncertainty = 0.0
            self._attention = ""
            self._persistent_loaded = True
        if not self._identity or self._identity == "default":
            return
        conn = None
        try:
            from cognition.memory.vecstore import connect_sqlite_db
            conn = connect_sqlite_db("memory/memory.db", user_id=self._identity)
            conn.execute("DELETE FROM cognitive_state WHERE user_id = ?", (self._identity,))
            conn.commit()
        except Exception:
            return
        finally:
            if conn is not None:
                conn.close()

    @staticmethod
    def _energy_signal(text: str) -> float:
        """Infer energy readiness from text. Dormant neural cue."""
        if _ENERGY_LOW_RE.search(text):
            return 0.2
        if _ENERGY_HIGH_RE.search(text):
            return 0.8
        return 0.5

    @staticmethod
    def _uncertainty_signal(text: str) -> float:
        """Infer epistemic uncertainty from text. Dormant confidence engram."""
        return 0.8 if _UNCERTAIN_RE.search(text) else 0.0

    @staticmethod
    def _attention_for(user: str) -> str:
        """Build a readable focus phrase while preserving word order. Attention engram."""
        words = _tokens(user)
        if not words:
            return ""
        ordered = []
        for word in _WORD_RE.findall((user or "").lower()):
            if word in _STOP or word not in words or word in ordered or word == "todays":
                continue
            ordered.append(word)
            if len(ordered) >= 8:
                break
        return " ".join(ordered)

    @staticmethod
    def _unquoted_preference_text(text: str) -> str:
        return re.sub(r"```[\s\S]*?```|`[^`]*`|\"[^\"]*\"|(?<!\w)'[^'\n]+'(?!\w)", "", text)

    _NEGATED_PREFERENCE_RE = re.compile(
        r"\b(?:do not|don't|don’t|never|avoid|stop|not|no)\s+"
        r"(?:(?:always|be|being|sound|sounding|use|using|so|too|a|an|more|less|give|giving|me|need|to)\s+){0,6}"
        r"(?P<term>concise|short|brief|detailed|formal|casual|professional|friendly|informal|explain|step by step|walk me through|ask before|ask me first)\b"
    )

    @classmethod
    def _positive_preference_text(cls, text: str) -> str:
        return cls._NEGATED_PREFERENCE_RE.sub("", cls._unquoted_preference_text(text))

    @classmethod
    def _preferred_tone(cls, text: str) -> str | None:
        """Interpret directed tone feedback, including common negated forms."""
        text = cls._unquoted_preference_text(text)
        if not re.search(r"\b(?:tone|style|answers?|responses?|replies|be|sound|speak|talk|respond|reply)\b"
                         r"|\b(?:more|less|too)\s+(?:formal|casual)\b", text):
            return None
        positive = cls._positive_preference_text(text)
        if re.search(r"\b(?:less|too)\s+(?:casual|friendly|informal)\b", positive):
            return "formal"
        if re.search(r"\b(?:casual|friendly|informal)\b|\b(?:less|too)\s+(?:formal|professional)\b", positive):
            return "casual"
        if re.search(r"\b(?:formal|professional)\b", positive):
            return "formal"
        negated = [m['term'] for m in cls._NEGATED_PREFERENCE_RE.finditer(text)]
        if any(term in ('formal', 'professional') for term in negated):
            return "casual"
        if any(term in ('casual', 'friendly', 'informal') for term in negated):
            return "formal"
        return None

    @classmethod
    def _preference_signals(cls, text: str) -> list[tuple[str, str]]:
        positive = cls._positive_preference_text(text)
        candidates = []
        directed = re.search(r"\b(?:answers?|responses?|replies|explanations?|be|keep|make|reply|respond)\b", positive)
        if (re.search(r"\b(?:concise|too long|too verbose|less verbose)\b", positive)
                or directed and re.search(r"\b(?:short|brief)\b", positive)):
            candidates.append(("response_length", "concise"))
        # Asking for an explanation of a topic is a task, not a standing style request.
        if re.search(r"\b(?:more detail|detailed (?:replies|answers|responses|explanations)|"
                     r"(?:explain|answer|respond) (?:in detail|step by step)|"
                     r"always (?:explain|walk me through)|be detailed)\b", positive):
            candidates.append(("explanation_depth", "detailed"))
        if re.search(r"\b(?:ask before|ask me first|with my permission)\b", positive):
            candidates.append(("action_confirmation", "ask_before_acting"))
        tone = cls._preferred_tone(text)
        if tone is not None:
            candidates.append(("tone", tone))
        return candidates

    def _forget_preference_keys(self, reset_keys: set[str]) -> None:
        for key in reset_keys:
            self._preferences.pop(key, None)
            self._preference_origins.pop(key, None)
        for signature in list(self._preference_counts):
            if signature.split("=", 1)[0] in reset_keys:
                self._preference_counts.pop(signature)
        reset_lessons = []
        if "response_length" in reset_keys:
            reset_lessons.append(_LESSON_CONCISE)
        if "explanation_depth" in reset_keys:
            reset_lessons.extend((_LESSON_EXPLANATION, _LESSON_STEPS))
        for semantic in reset_lessons:
            self._lesson_counts.pop(" ".join(sorted(_tokens(semantic))), None)
            durable = "Durable interaction rule: " + semantic
            if durable in self._durable_lessons:
                self._durable_lessons.remove(durable)

    def set_response_preference(self, key: str, value: str) -> None:
        """Apply one known style. Forget contrary evidence when a preference changes."""
        from cognition.reflection import STYLE_LABELS
        if (value and (key, value) not in STYLE_LABELS) or key not in {k for k, _ in STYLE_LABELS}:
            raise ValueError("unknown response preference")
        with self._lock:
            self._forget_preference_keys({key})
            if value:
                self._preferences[key] = value
                self._preference_origins[key] = "explicit"

    def _apply_explicit_preferences(self, feedback: str) -> bool:
        """Apply explicit preferences. A consumed request needs no implicit learning."""
        from cognition.reflection import style_request
        lower = (feedback or "").casefold()
        if request := style_request(lower):
            self.set_response_preference(*request)
            return True
        explicit = bool(re.search(r"\b(?:from now on|always|starting now|never)\b", self._unquoted_preference_text(lower)))
        forget_request = re.match(
            r"^\s*(?:(?:please|actually)[,\s]+)*"
            r"(?:(?:can|could|would)\s+you\s+(?:please\s+)?)?forget\b", lower,
        )
        if forget_request and re.search(r"\bpreferences?\b", lower):
            reset_keys = set()
            if "feedback" in lower:
                reset_keys.add("feedback_style")
            if "support" in lower or "vent" in lower:
                reset_keys.add("support_style")
            # "feedback style preferences" / "support style preferences"
            # name one category; their "style" must not trigger the
            # general response-style reset. Strip those phrases first.
            general = re.sub(r"\b(?:feedback|support|venting)\s+style\b", "", lower)
            if "response" in general or "style" in general:
                reset_keys.update(("response_length", "explanation_depth", "tone", "support_style", "feedback_style"))
            if "action" in lower or "tool" in lower:
                reset_keys.add("action_confirmation")
            if "tone" in lower:
                reset_keys.add("tone")
            if not reset_keys:
                # An unqualified reset applies to all interaction preferences.
                reset_keys.update(("response_length", "explanation_depth", "tone", "action_confirmation"))
                reset_keys.update(self._preferences)
                reset_keys.update(sig.split("=", 1)[0] for sig in self._preference_counts)
            self._forget_preference_keys(reset_keys)
            # A reset is not evidence for learning the preferences it mentions.
            return True
        if not explicit:
            return False
        negated = {m['term'] for m in self._NEGATED_PREFERENCE_RE.finditer(self._unquoted_preference_text(lower))}
        reset_keys = set()
        if negated & {'concise', 'short', 'brief'}:
            reset_keys.add('response_length')
        if negated & {'detailed', 'explain', 'step by step', 'walk me through'}:
            reset_keys.add('explanation_depth')
        if negated & {'ask before', 'ask me first'}:
            reset_keys.add('action_confirmation')
        self._forget_preference_keys(reset_keys)
        for key, value in self._preference_signals(lower):
            # An explicit change starts fresh evidence for this preference.
            self.set_response_preference(key, value)
        return False

    def _learn_preferences(self, feedback: str) -> None:
        """Track directed positive feedback, with repeated evidence."""
        text = self._unquoted_preference_text((feedback or "").casefold())
        if re.search(r"\b(?:just (?:this|for this)|for (?:this|now)|this (?:time|once|turn|answer) only|only today)\b", text):
            return
        for key, value in self._preference_signals(text):
            signature = key + "=" + value
            for old in list(self._preference_counts):
                if old.startswith(key + "=") and old != signature:
                    self._preference_counts.pop(old)
            count = self._preference_counts.get(signature, 0) + 1
            self._preference_counts[signature] = min(count, 3)
            if count >= 2 and self._preferences.get(key) != value:
                self._preferences[key] = value
                self._preference_origins[key] = "repeated"

    def _learn_self_from_turn(self, user: str, assistant: str) -> None:
        """Detect Aiko's own agency signals and evidence-gate self-preferences.

        Only the assistant reply is scored for refuse/bargain/initiate/stance.
        Patterns become durable only after repeated evidence (count >= 2),
        matching user preference learning — no one-shot identity rewrite.
        """
        reply = (assistant or "").strip()
        if not reply:
            return
        kinds: list[str] = []
        if _SELF_REFUSE_RE.search(reply):
            kinds.append("refuse")
        if _SELF_BARGAIN_RE.search(reply):
            kinds.append("bargain")
        if _SELF_INITIATE_RE.search(reply):
            kinds.append("initiate")
        if _SELF_STANCE_RE.search(reply):
            kinds.append("stance")
        if not kinds:
            return
        summary = " ".join(reply.split())[:180]
        decision = {
            "kinds": kinds,
            "summary": summary,
            "user_cue": " ".join((user or "").split())[:120],
        }
        self._self_decisions.appendleft(decision)
        # Map observed agency into candidate self-preferences.
        candidates: list[tuple[str, str]] = []
        if "refuse" in kinds:
            candidates.append(("pushback", "maintains_explicit_boundaries"))
        if "bargain" in kinds:
            candidates.append(("pushback", "bargains_before_discretionary_work"))
        if "initiate" in kinds:
            candidates.append(("initiative", "initiates_when_context_allows"))
        if "stance" in kinds:
            candidates.append(("agency", "expresses_own_preferences"))
        for key, value in candidates:
            signature = key + "=" + value
            count = self._self_preference_counts.get(signature, 0) + 1
            self._self_preference_counts[signature] = min(count, 3)
            if count >= 2:
                self._self_preferences[key] = value
                note = f"Observed pattern ({key}): {value.replace('_', ' ')}."
                if note not in self._self_notes:
                    self._self_notes.appendleft(note)

    def record_self_decision(
        self,
        kind: str,
        summary: str = "",
        *,
        promote: bool = False,
    ) -> None:
        """Explicit self-decision hook (agentic loop, reflection, tools).

        kind: refuse | bargain | initiate | stance | other
        promote: if True, treat as stronger evidence (counts as +2 toward durability).
        """
        if not EDGE_COGNITION_ENABLED:
            return
        kind = (kind or "other").strip().lower()[:24]
        summary = " ".join((summary or "").split())[:180]
        with self._lock:
            self._self_decisions.appendleft({
                "kinds": [kind],
                "summary": summary or kind,
                "user_cue": "",
                "explicit": True,
            })
            key_map = {
                "refuse": ("pushback", "maintains_explicit_boundaries"),
                "bargain": ("pushback", "bargains_before_discretionary_work"),
                "initiate": ("initiative", "initiates_when_context_allows"),
                "stance": ("agency", "expresses_own_preferences"),
            }
            pair = key_map.get(kind)
            if not pair:
                return
            key, value = pair
            signature = key + "=" + value
            bump = 2 if promote else 1
            count = min(3, self._self_preference_counts.get(signature, 0) + bump)
            self._self_preference_counts[signature] = count
            if count >= 2:
                self._self_preferences[key] = value
                note = f"Observed pattern ({key}): {value.replace('_', ' ')}."
                if note not in self._self_notes:
                    self._self_notes.appendleft(note)

    def _add_lesson(self, prefix: str, source: str, feedback: str = "") -> None:
        """Record outcome lesson and promote to durable if evidence ≥ 2. Engram consolidation."""
        text = " ".join((source or "").split())[:180]
        if not text:
            return
        lesson = prefix + text
        self._lessons.appendleft(lesson)
        lower_feedback = self._positive_preference_text((feedback or "").casefold())
        semantic = ""
        if ("response_length", "concise") in self._preference_signals(lower_feedback):
            semantic = _LESSON_CONCISE
        elif any(word in lower_feedback for word in ("clarify", "misunderstood", "not what i meant", "wrong")):
            semantic = "Ask a clarifying question when intent is ambiguous."
        elif any(word in lower_feedback for word in ("explain", "why", "more detail")):
            semantic = _LESSON_EXPLANATION
        elif any(word in lower_feedback for word in ("step by step", "steps", "walk me through")):
            semantic = _LESSON_STEPS
        signature = " ".join(sorted(_tokens(semantic or text)))
        if not signature:
            return
        count = self._lesson_counts.get(signature, 0) + 1
        if signature not in self._lesson_counts and len(self._lesson_counts) >= EDGE_COGNITION_MAX_LESSON_EVIDENCE:
            self._lesson_counts.pop(next(iter(self._lesson_counts)))
        self._lesson_counts[signature] = min(count, 3)
        if count >= 2:
            direction = "Prefer this approach: " if prefix.startswith("The previous approach appeared useful:") else "Avoid repeating: "
            durable = "Durable interaction rule: " + (semantic or (direction + text))
            if durable not in self._durable_lessons:
                self._durable_lessons.appendleft(durable)

    def _capture_goal(self, user: str) -> None:
        """Extract explicit or inferred goal from user input. Goal engram."""
        match = _GOAL_RE.search(user)
        if match:
            text = " ".join(match.group(1).split()).rstrip(".?!")
        elif _TASK_RE.search(user) and not _IDENTITY_QUERY_RE.search(user):
            text = self._attention_for(user)
        else:
            return
        if not text or len(_tokens(text)) < 2:
            return
        self._goals = deque((g for g in self._goals if g.text.casefold() != text.casefold()), maxlen=EDGE_COGNITION_MAX_GOALS)
        self._goals.appendleft(_Goal(text=text))

    def _close_matching_goal(self, user: str) -> None:
        """Mark goal as completed when user says 'done'. Dormant state update."""
        words = _tokens(user)
        if not words:
            return
        for goal in self._goals:
            goal_words = _tokens(goal.text)
            overlap = len(words & goal_words)
            if overlap >= 1 and (goal_words and overlap / len(goal_words) >= 0.2):
                goal.progress = "completed"

    def _close_matching_loop(self, user: str) -> None:
        """Remove an explicitly completed question or task from open loops. Dormant discharge."""
        words = _tokens(user)
        if not words:
            return
        remaining = deque(maxlen=EDGE_COGNITION_MAX_OPEN_LOOPS)
        for loop in self._open_loops:
            loop_words = _tokens(loop)
            overlap = len(words & loop_words)
            if not (overlap >= 1 and (loop_words and overlap / len(loop_words) >= 0.2)):
                remaining.append(loop)
        self._open_loops = remaining

    def _detect_contradictions(self, user: str) -> None:
        """Record a bounded conflict when a new statement reverses a recent one. Conflict engram."""
        current_tokens = _tokens(user)
        if len(current_tokens) < 2:
            return
        current_negated = bool(_NEGATION_RE.search(user))
        for event in reversed(self._events):
            overlap = current_tokens & _tokens(event.user)
            if len(overlap) < 2 or current_negated == bool(_NEGATION_RE.search(event.user)):
                continue
            summary = f"Current statement conflicts with an earlier statement: current={user[:150]} | earlier={event.user[:150]}"
            if summary not in self._contradictions:
                self._contradictions.appendleft(summary)
            break

    def _recent_trend(self, signal_name: str) -> str:
        """Return 'rising', 'falling', or 'steady' for energy/affect/uncertainty.
        
        Uses only the snapshot's recent bounded history.
        No embeddings, no external calls, <1ms.
        Option 1: Trend Analysis dormant pathway.
        """
        if signal_name == "energy":
            samples = [self._energy]
            # Pull from recent events' encoded energy signals
            if len(self._events) >= 2:
                for event in list(self._events)[-2:]:
                    combined = event.user + " " + event.assistant
                    samples.append(self._energy_signal(combined))
        elif signal_name == "affect":
            samples = [self._affect]
            if len(self._events) >= 2:
                for event in list(self._events)[-2:]:
                    combined = event.user + " " + event.assistant
                    samples.append(_affect(combined))
        elif signal_name == "uncertainty":
            samples = [self._uncertainty]
            if len(self._events) >= 2:
                for event in list(self._events)[-2:]:
                    combined = event.user + " " + event.assistant
                    samples.append(self._uncertainty_signal(combined))
        else:
            return "unknown"
        
        if len(samples) < 2:
            return "unknown"
        
        # Simple linear: is last higher/lower than first?
        if samples[-1] > samples[0] + 0.15:
            return "rising"
        elif samples[-1] < samples[0] - 0.15:
            return "falling"
        return "steady"

    def capability_trend(self) -> str:
        """Tool success trend: improving, degrading, or stable.
        
        Compares recent outcomes vs older outcomes.
        Option 1: Trend Analysis — capability engram.
        """
        outcomes = [o for o in self._tool_outcomes if o.get("error_type") != "needs_approval"]
        if len(outcomes) < 2:
            return "unknown"
        
        # Split: older vs recent
        mid = len(outcomes) // 2
        older = outcomes[mid:]  # Reverse deque order → older are at end
        recent = outcomes[:mid]
        
        older_rate = sum(1 for o in older if o.get("ok")) / max(1, len(older))
        recent_rate = sum(1 for o in recent if o.get("ok")) / max(1, len(recent))
        
        delta = recent_rate - older_rate
        if delta > 0.25:
            return "improving"
        elif delta < -0.25:
            return "degrading"
        return "stable"

    def _flush_pending_train(self, user: str) -> None:
        """Log the previous turn's stashed features with this turn's outcome.

        Must be called with self._lock held (record() holds it).
        """
        pending = self._pending_train
        self._pending_train = None
        if not pending or not pending.get("features"):
            return
        label = self._outcome_label_for_previous_turn(user, pending.get("tool_label"))
        try:
            from cognition.attention_train import log_example
            log_example(pending["features"], label, regex_hits=pending.get("regex_hits"))
        except Exception:
            pass

    def _outcome_label_for_previous_turn(self, user: str, tool_label: float | None) -> float:
        """Weak label for the previous turn: 1.0 good / 0.0 bad / 0.5 unknown.

        Signal order: the user's verbal feedback in the CURRENT message
        ("thanks" / "that's wrong" refer to the previous turn) beats tool
        outcomes saved with that previous turn.
        """
        u = user or ""
        if _OUTCOME_FAIL_RE.search(u):
            return 0.0
        if _OUTCOME_OK_RE.search(u):
            return 1.0
        return tool_label if tool_label is not None else 0.5

    def _feature_vector_for_intent(self, user_input: str) -> dict:
        """Extract gated features for LightGBM intent confidence scoring.

        Keeps the original 12 lightweight features and appends the 14
        regex-detector binaries so a single LightGBM model can learn
        their combinations. All detectors use gated LightGBM-or-regex
        helpers when per-detector models are present.
        """
        text = (user_input or "").strip()
        tokens = _tokens(text)
        _time_sensitive = is_time_sensitive(text)

        features = {
            # Input shape
            "input_length": len(text),
            "token_count": len(tokens),
            "is_question": 1.0 if "?" in text else 0.0,

            # Semantics (lightweight, gated)
            "has_action_verb": 1.0 if any(v in text.lower() for v in ("can you", "could you", "do", "make", "write")) else 0.0,
            "has_negation": 1.0 if _gated_match("negation", text, _NEGATION_RE) else 0.0,
            "has_uncertainty": 1.0 if _gated_match("uncertain", text, _UNCERTAIN_RE) else 0.0,
            "has_time_ref": 1.0 if _time_sensitive else 0.0,

            # Context alignment
            "overlap_with_active_goal": len(tokens & _tokens(" ".join(
                [g.text for g in self._goals if g.progress == "active"]
            ))),
            "overlap_with_open_loop": len(tokens & _tokens(" ".join(list(self._open_loops)))),

            # State readiness
            "current_energy": self._energy,
            "current_uncertainty": self._uncertainty,
            "is_running_hot": 1.0 if self.load_signal() >= 0.75 else 0.0,

            # Gated detector binaries (regex fallback, LightGBM when trained)
            "is_critical": 1.0 if is_critical_task(text) else 0.0,
            "is_time_sensitive": 1.0 if _time_sensitive else 0.0,
            "has_question": 1.0 if _gated_match("question", text, _QUESTION_RE) else 0.0,
            "has_commitment": 1.0 if _gated_match("commitment", text, _COMMITMENT_RE) else 0.0,
            "has_task": 1.0 if _gated_match("task", text, _TASK_RE) else 0.0,
            "is_identity_query": 1.0 if _gated_match("identity_query", text, _IDENTITY_QUERY_RE) else 0.0,
            "has_goal_phrase": 1.0 if _gated_match("goal", text, _GOAL_RE) else 0.0,
            "is_done": 1.0 if _gated_match("done", text, _DONE_RE) else 0.0,
            "has_energy_low": 1.0 if _gated_match("energy_low", text, _ENERGY_LOW_RE) else 0.0,
            "has_energy_high": 1.0 if _gated_match("energy_high", text, _ENERGY_HIGH_RE) else 0.0,
            "outcome_fail": 1.0 if _gated_match("outcome_fail", text, _OUTCOME_FAIL_RE) else 0.0,
            "outcome_ok": 1.0 if _gated_match("outcome_ok", text, _OUTCOME_OK_RE) else 0.0,
            "has_self_refuse": 1.0 if _gated_match("self_refuse", text, _SELF_REFUSE_RE) else 0.0,
            "has_self_bargain": 1.0 if _gated_match("self_bargain", text, _SELF_BARGAIN_RE) else 0.0,
        }
        return features

    @staticmethod
    def _bounded(text: str, limit: int) -> str:
        """Truncate text with ellipsis. Display hygiene."""
        return text if len(text) <= limit else text[: max(0, limit - 1)].rstrip() + "…"

    def snapshot(self) -> dict:
        """Return a compact diagnostic snapshot without exposing mutable state. Engram snapshot."""
        with self._lock:
            mood = "positive" if self._affect > 0.2 else "negative" if self._affect < -0.2 else "neutral"
            return {"mood": mood, "affect": round(self._affect, 3), "energy": round(self._energy, 3), "uncertainty": round(self._uncertainty, 3), "attention": self._attention, "open_loops": list(self._open_loops), "goals": [g.text for g in self._goals if g.progress == "active"], "lessons": list(self._lessons), "tool_outcomes": list(self._tool_outcomes), "perceptions": list(self._perceptions), "activity": self._activity, "response_reviews": list(self._response_reviews), "contradictions": list(self._contradictions), "durable_lessons": list(self._durable_lessons), "lesson_evidence": dict(self._lesson_counts), "preferences": dict(self._preferences), "preference_origins": dict(self._preference_origins), "identity_questions": list(self._identity_questions), "intuitions": list(self._intuitions), "self_preferences": dict(self._self_preferences), "self_decisions": list(self._self_decisions), "self_notes": list(self._self_notes), "self_preference_evidence": dict(self._self_preference_counts)}

    def record_activity(self, activity: str) -> None:
        """Record what the user is currently doing (AIKO_ACTIVITY env).

        Called every turn from think._current_system_prompt_parts(). The
        value rides in snapshots and surfaces via grounded_context().
        """
        with self._lock:
            self._activity = str(activity or "")

    def continuous_tick(self) -> dict:
        """Apply bounded low-cost decay between conversational turns. Passive dormancy."""
        now = time.monotonic()
        with self._lock:
            elapsed = max(0.0, min(3600.0, now - self._last_tick))
            self._last_tick = now
            steps = elapsed / 3600.0
            self._uncertainty = max(0.0, self._uncertainty * max(0.0, 1.0 - 0.18 * steps))
            self._energy += (0.5 - self._energy) * min(1.0, 0.12 * steps)
            # Daydream: idle-time subconscious consolidation. Folds the recent
            # affective weather into slow lingering dispositions — pure
            # signal, LLM-free. Idle pop-ups come from genuine past
            # thoughts (inner_speech.db), never templates.
            try:
                if self._subliminal is not None:
                    self._subliminal.daydream()
                if self._inner_speech is not None:
                    thought = self._inner_speech.spontaneous_recall()
                    if thought:
                        self._inner_speech.queue_aside(thought)
            except Exception:
                pass
            return {"elapsed_s": round(elapsed, 3), "energy": round(self._energy, 3), "uncertainty": round(self._uncertainty, 3)}

    def cognitive_health(self) -> dict:
        """Return bounded metrics showing whether cognitive state is usable.

        This is diagnostic state only: it contains counts and labels, not new
        memory content.  A sparse score distinguishes an empty/stale snapshot
        from a functioning but quiet mind.
        """
        with self._lock:
            active_goals = sum(1 for goal in self._goals if goal.progress == "active")
            attention_words = len(_tokens(self._attention))
            components = {
                "working_memory": len(self._events),
                "attention": attention_words,
                "goals": active_goals,
                "open_loops": len(self._open_loops),
                "lessons": len(self._lessons) + len(self._durable_lessons),
                "preferences": len(self._preferences),
                "self_preferences": len(self._self_preferences),
                "contradictions": len(self._contradictions),
            }
            populated = sum(1 for key, value in components.items() if value > 0 and key != "contradictions")
            population = round(populated / 7.0, 3)
            status = "empty" if not self._events else "sparse" if population < 0.34 else "active"
            return {"status": status, "population": population, "components": components, "attention_valid": attention_words >= 2 or not self._events}

    def _refresh_subconscious(self, user: str) -> None:
        """Delegate to SubliminalLayer (L3). Keeps hot path <0.2 ms."""
        if self._subliminal is not None:
            snap = self.snapshot()
            scan = self._subliminal.scan(user, snap, self._events)
            self._subliminal.refresh_intuitions(snap, scan)
            # keep alias in sync
            self._intuitions = self._subliminal._intuitions
            return
        # Fallback when subliminal not loaded
        candidates = []
        snap = self.snapshot()
        if snap.get("contradictions"):
            candidates.append("Possible unresolved belief conflict; verify before asserting.")
        if snap.get("goals") and snap.get("open_loops"):
            candidates.append("An active goal may be connected to an unresolved thread.")
        if len(self._events) >= 3:
            recent = [_tokens(event.user) for event in list(self._events)[-3:]]
            recurring = set(recent[0]).intersection(*recent[1:]) if recent else set()
            recurring -= {"can", "could", "please", "today"}
            if recurring:
                candidates.append("Recurring focus detected: " + " ".join(sorted(recurring)[:4]) + ".")
        if snap.get("durable_lessons"):
            candidates.append("A learned interaction pattern may apply here; check the current request first.")
        with self._lock:
            for intuition in candidates:
                if intuition not in self._intuitions:
                    self._intuitions.appendleft(intuition)

    def self_model_context(self) -> str:
        """Describe grounded self-knowledge without claiming consciousness.

        Static boundary lines stay minimal. Lived self-preferences, recent
        agency decisions, and self-notes are only included when evidence has
        actually accumulated — they are not a second SOUL.md.
        """
        snap = self.snapshot()
        health = self.cognitive_health()
        lines = [
            "Identity: Aiko — local companion with bounded memory, tools, and learned state.",
            "Memory boundary: distinguish recalled evidence from inference; uncertainty is allowed.",
            "Action boundary: explain limitations and ask before consequential external actions.",
            f"Current cognitive state: {health['status']}; uncertainty={snap['uncertainty']}.",
        ]
        if snap.get("goals"):
            lines.append("Current priority: " + snap["goals"][0][:160])
        self_prefs = snap.get("self_preferences") or {}
        if self_prefs:
            rendered = []
            labels = {
                "maintains_explicit_boundaries": "maintains explicitly expressed boundaries",
                "bargains_before_discretionary_work": "may bargain before discretionary work",
                "initiates_when_context_allows": "initiates when context allows",
                "expresses_own_preferences": "expresses her own preferences",
            }
            for key, value in self_prefs.items():
                rendered.append(labels.get(value, value.replace("_", " ")))
            lines.append("Learned self-patterns: " + "; ".join(rendered[:4]))
        notes = snap.get("self_notes") or []
        if notes:
            lines.append("Self-notes: " + " | ".join(n[:120] for n in notes[:2]))
        decisions = snap.get("self_decisions") or []
        if decisions:
            latest = decisions[0]
            kinds = ",".join(latest.get("kinds") or [])
            summary = (latest.get("summary") or "")[:100]
            if kinds or summary:
                lines.append(f"Recent self-decision ({kinds}): {summary}")
        return "<self_model>\n" + "\n".join("- " + line for line in lines) + "\n</self_model>"


    def is_critical_task(self, user_input: str) -> bool:
        """Check if input is a critical/urgent request. Gate classification."""
        return is_critical_task(user_input)

    def record_turn_latency(self, seconds: float) -> None:
        """Record one turn's wall-clock duration for coarse load sensing. Latency engram."""
        if not EDGE_COGNITION_ENABLED:
            return
        try:
            s = float(seconds)
        except (TypeError, ValueError):
            return
        if s < 0:
            return
        with self._lock:
            self._turn_latencies.appendleft(min(s, 120.0))

    def load_signal(self) -> float:
        """Coarse 0..1 load from recent turn latencies (not a full metrics stack).

        ~median of last few turns: <4s → 0, ~12s → ~0.5, >=20s → 1.
        """
        with self._lock:
            samples = list(self._turn_latencies)
        if not samples:
            return 0.0
        ordered = sorted(samples)
        mid = ordered[len(ordered) // 2]
        # Map 4s..20s → 0..1
        return max(0.0, min(1.0, (mid - 4.0) / 16.0))

    def should_attempt(self, user_input: str, *, mode: str = "agentic") -> tuple[bool, str, str]:
        """Decide whether to commit to a heavier execution path.

        Returns (ok, reason, action): proceed | degrade_chat | defer | clarify.
        Critical tasks always proceed. Toggle with EDGE_ATTEMPT_GATE.
        
        Integrates Option 1 (trend analysis) and Option 2 (LightGBM intent).
        Option 2 activates only when model is trained and available.
        """
        if not EDGE_COGNITION_ENABLED:
            return True, "edge cognition disabled", "proceed"
        
        snap = self.snapshot()
        
        # Option 1: Trend data
        trend_data = {
            "energy_trend": self._recent_trend("energy"),
            "affect_trend": self._recent_trend("affect"),
            "uncertainty_trend": self._recent_trend("uncertainty"),
            "capability_trend": self.capability_trend(),
        }
        
        # Option 2: Intent confidence (will return 0.0, 0.5 if untrained)
        features = self._feature_vector_for_intent(user_input)
        intent_conf, will_succeed = _intent_classifier.predict(features)
        
        return should_attempt(
            user_input=user_input,
            mode=mode,
            energy=float(snap.get("energy", 0.5)),
            uncertainty=float(snap.get("uncertainty") or 0.0),
            tool_outcomes=list(snap.get("tool_outcomes") or []),
            contradictions=list(snap.get("contradictions") or []),
            response_reviews=list(snap.get("response_reviews") or []),
            load=self.load_signal(),
            trend_data=trend_data,
            intent_confidence=intent_conf,
            intent_success_prob=will_succeed,
            enabled=env_flag("EDGE_ATTEMPT_GATE", "1"),
            user_id=self._identity or None,
        )

    def priming_context(self, query: str = "") -> str:
        """Inject only subconscious signals related to the current query. Delegates to SubliminalLayer."""
        if self._subliminal is not None:
            return self._subliminal.priming_context(query, self.snapshot(), self._identity_questions)
        query_words = _tokens(query)
        snap = self.snapshot()
        related_goals = [item for item in snap.get("goals", []) if not query_words or _tokens(item) & query_words]
        related_loops = [item for item in snap.get("open_loops", []) if not query_words or _tokens(item) & query_words]
        identity_query = bool(_IDENTITY_QUERY_RE.search(query or ""))
        lines = []
        if related_goals:
            lines.append("Relevant active goal: " + related_goals[0][:180])
        if identity_query and snap.get("identity_questions"):
            lines.append("Relevant identity thread: answer from retrieved identity evidence; do not infer missing facts.")
        if related_loops:
            lines.append("Relevant open loop: " + related_loops[0][:180])
        if snap.get("uncertainty", 0.0) > 0.35 and (related_goals or related_loops):
            lines.append("Relevant uncertainty is elevated; verify assumptions.")
        if abs(float(snap.get("affect") or 0.0)) > 0.25 and (related_goals or related_loops):
            lines.append("Recent emotional context may affect interpretation; respond proportionately.")
        if not lines:
            return ""
        return "<subconscious_priming>\n" + "\n".join("- " + line for line in lines) + "\n</subconscious_priming>"

    def subconscious_guidance(self) -> str:
        """Expose subconscious signals as hypotheses for conscious review. Delegates to SubliminalLayer."""
        if self._subliminal is not None:
            return self._subliminal.guidance()
        with self._lock:
            intuitions = list(self._intuitions)
        if not intuitions:
            return "<subconscious_guidance>\nNo tentative intuition currently salient.\n</subconscious_guidance>"
        lines = ["- tentative hypothesis: " + item for item in intuitions[:3]]
        lines.append("Treat these as associations to verify, never as facts.")
        return "<subconscious_guidance>\n" + "\n".join(lines) + "\n</subconscious_guidance>"

    def inner_speech_block(self) -> str:
        """Conscious stream of thought for prompt injection.

        The rolling first-person thread of what Aiko is thinking right now.
        Lets each reply continue the same mental thread instead of
        restarting the persona from scratch every turn.
        """
        try:
            if self._inner_speech is not None:
                return self._inner_speech.prompt_block()
        except Exception:
            pass
        return ""

    def maybe_aside(self) -> str | None:
        """One unprompted aside (a surfaced daydream) if due, else None."""
        try:
            if self._inner_speech is not None:
                return self._inner_speech.maybe_aside()
        except Exception:
            pass
        return None

    def evaluation_snapshot(self) -> dict:
        """Return bounded behavioral metrics for offline brain evaluation. Evaluation engram."""
        snap = self.snapshot()
        health = self.cognitive_health()
        outcomes = [o for o in snap.get("tool_outcomes", []) if o.get("error_type") != "needs_approval"]
        successes = sum(1 for item in outcomes if item.get("ok"))
        reviews = snap.get("response_reviews") or []
        high_reviews = sum(1 for item in reviews if item.get("confidence") == "high")
        return {
            "state_status": health["status"],
            "state_population": health["population"],
            "active_goals": len(snap.get("goals") or []),
            "open_loops": len(snap.get("open_loops") or []),
            "durable_lessons": len(snap.get("durable_lessons") or []),
            "lesson_evidence": len(snap.get("lesson_evidence") or {}),
            "tool_success_rate": round(successes / len(outcomes), 3) if outcomes else None,
            "response_review_high_rate": round(high_reviews / len(reviews), 3) if reviews else None,
            "identity_questions": len(snap.get("identity_questions") or []),
            "contradictions": len(snap.get("contradictions") or []),
        }

    def identity_guidance(self) -> str:
        """Give grounded guidance for unresolved user-identity questions. Identity enforcement."""
        with self._lock:
            pending = list(self._identity_questions)
        if not pending:
            return "<identity_guidance>\nNo unresolved identity question.\n</identity_guidance>"
        return "<identity_guidance>\nThe user asked about personal familiarity. Do not invent recognition; use only grounded identity or memory evidence, and ask for clarification if needed.\n</identity_guidance>"

    def record_tool_outcome(self, tool: str, *, ok: bool, detail: str = "", error_type: str = "") -> None:
        """Record a compact tool outcome for disclosure and future learning. Tool outcome engram."""
        # Keep only labels. Raw results can contain files, instructions or credentials.
        name = str(tool or "tool")[:48]
        name = name if re.fullmatch(r"[\w.-]+", name) else "tool"
        item = {"tool": name, "ok": bool(ok)}
        if error_type:
            kind = str(error_type)[:48]
            item["error_type"] = kind if re.fullmatch(r"[\w.-]+", kind) else "tool_error"
        with self._lock:
            self._tool_outcomes.appendleft(item)
            if not ok and error_type != "needs_approval":
                failure_key = item.get("error_type", "tool_error")
                self._add_lesson("Tool limitation: ", f"{name} ({failure_key})", "tool failed")

    def lesson_guidance(self) -> str:
        """Render only repeatedly evidenced lessons as behavior guidance. Lesson distillation."""
        snap = self.snapshot()
        durable = snap.get("durable_lessons") or []
        if not durable:
            return "<lesson_guidance>\nNo repeatedly confirmed lessons yet.\n</lesson_guidance>"
        lines = [f"- {lesson}" for lesson in durable[:3]]
        return "<lesson_guidance>\n" + "\n".join(lines) + "\n</lesson_guidance>"

    def consume_lessons(self, expected=None) -> list[str]:
        """Return current outcome lessons for successful background consolidation. Lesson retrieval."""
        with self._lock:
            if expected is None:
                lessons = list(self._lessons)
                self._lessons.clear()
            else:
                selected = set(expected)
                lessons = [lesson for lesson in self._lessons if lesson in selected]
                self._lessons = deque((lesson for lesson in self._lessons if lesson not in selected),
                                      maxlen=self._lessons.maxlen)
            return lessons

    def load_persistent(self) -> None:
        """Load prior bounded state from SQLite. Engram restore."""
        if not EDGE_COGNITION_PERSIST or not self._identity or self._identity == "default":
            return
        if self._persistent_loaded:
            return
        try:
            from cognition.memory.vecstore import connect_sqlite_db
            conn = connect_sqlite_db("memory/memory.db", user_id=self._identity)
            conn.execute("CREATE TABLE IF NOT EXISTS cognitive_state (user_id TEXT PRIMARY KEY, state_json TEXT NOT NULL, updated_at TEXT DEFAULT CURRENT_TIMESTAMP)")
            row = conn.execute("SELECT state_json FROM cognitive_state WHERE user_id = ?", (self._identity,)).fetchone()
            conn.close()
            if not row:
                return
            data = json.loads(row[0])
            with self._lock:
                self._open_loops = deque(data.get("open_loops", [])[:EDGE_COGNITION_MAX_OPEN_LOOPS], maxlen=EDGE_COGNITION_MAX_OPEN_LOOPS)
                self._goals = deque((_Goal(text=str(text)) for text in data.get("goals", []) if text), maxlen=EDGE_COGNITION_MAX_GOALS)
                self._lessons = deque(data.get("lessons", [])[:5], maxlen=5)
                self._tool_outcomes = deque(
                    ({k: item[k] for k in ("tool", "ok", "error_type") if k in item}
                     for item in data.get("tool_outcomes", [])[:6] if isinstance(item, dict)), maxlen=6,
                )
                self._contradictions = deque(data.get("contradictions", [])[:4], maxlen=4)
                self._durable_lessons = deque(data.get("durable_lessons", [])[:5], maxlen=5)
                lesson_counts = {str(k): min(3, int(v)) for k, v in (data.get("lesson_evidence") or {}).items() if str(k) and str(v).isdigit()}
                self._lesson_counts = dict(list(lesson_counts.items())[-EDGE_COGNITION_MAX_LESSON_EVIDENCE:])
                from cognition.reflection import STYLE_EVIDENCE, STYLE_LABELS
                self._preferences = {
                    k: v for k, v in (data.get("preferences") or {}).items()
                    if isinstance(v, str) and (k, v) in STYLE_LABELS
                }
                self._preference_origins = {
                    k: v for k, v in (data.get("preference_origins") or {}).items()
                    if k in self._preferences and v in ("explicit", "repeated")
                }
                self._preference_counts = {
                    sig: min(count, 3) for sig, count in (data.get("preference_evidence") or {}).items()
                    if sig in STYLE_EVIDENCE and type(count) is int and count > 0
                }
                self._identity_questions = deque(data.get("identity_questions", [])[:3], maxlen=3)
                self._intuitions = deque(data.get("intuitions", [])[:4], maxlen=4)
                if self._subliminal is not None:
                    self._subliminal._intuitions = self._intuitions
                    # Restore subconscious daydream state (lingering moods, etc.)
                    try:
                        self._subliminal.restore(data.get("subliminal") or {})
                        self._intuitions = self._subliminal._intuitions
                    except Exception:
                        pass
                if self._inner_speech is not None:
                    # Restore the conscious thread — she wakes up mid-thought.
                    try:
                        self._inner_speech.restore(data.get("inner_speech"))
                    except Exception:
                        pass
                self._self_preferences = {str(k): str(v) for k, v in (data.get("self_preferences") or {}).items()}
                self._self_preference_counts = {str(k): min(3, int(v)) for k, v in (data.get("self_preference_evidence") or {}).items() if str(k) and str(v).isdigit()}
                self._self_notes = deque([str(n) for n in (data.get("self_notes") or []) if n][:5], maxlen=5)
                loaded_decisions = [d for d in (data.get("self_decisions") or []) if isinstance(d, dict)][:8]
                self._self_decisions = deque(loaded_decisions, maxlen=8)
                if data.get("self_pattern_version", 1) < 2:
                    # Old broad keywords inferred pushback from ordinary
                    # "no" and "if you" replies. Relearn those traits from
                    # explicit acts while retaining other grounded patterns.
                    self._self_preferences.pop("pushback", None)
                    for signature in list(self._self_preference_counts):
                        if signature.startswith("pushback="):
                            self._self_preference_counts.pop(signature)
                    self._self_notes = deque((note for note in self._self_notes
                        if not note.startswith("Observed pattern (pushback):")), maxlen=5)
                    corrected = []
                    for decision in self._self_decisions:
                        if decision.get("explicit"):
                            corrected.append(decision)
                            continue
                        summary = str(decision.get("summary") or "")
                        kinds = [kind for kind in decision.get("kinds", [])
                                 if (kind != "refuse" or _SELF_REFUSE_RE.search(summary))
                                 and (kind != "bargain" or _SELF_BARGAIN_RE.search(summary))]
                        if kinds:
                            corrected.append({**decision, "kinds": kinds})
                    self._self_decisions = deque(corrected, maxlen=8)
                self._activity = str(data.get("activity") or "")
                self._affect = float(data.get("affect") or 0.0)
                self._energy = float(data.get("energy") or 0.5)
                self._uncertainty = float(data.get("uncertainty") or 0.0)
                loaded_attention = str(data.get("attention") or "")
                self._attention = loaded_attention if len(_tokens(loaded_attention)) >= 2 else ""
        except Exception:
            return
        finally:
            self._persistent_loaded = True

    def persist(self) -> None:
        """Save all dirty identities within two seconds of the first change.

        Use a single timer. Sustained tool activity must not defer a save
        indefinitely or create a new thread for each tool receipt.
        """
        global _persist_timer
        if not EDGE_COGNITION_PERSIST or not self._identity or self._identity == "default":
            return
        with _persist_lock:
            _persist_pending.add(self._identity)
            if _persist_timer is not None:
                return
            _persist_timer = threading.Timer(2.0, _flush_persist_pending, kwargs={"scheduled": True})
            _persist_timer.daemon = True
            try:
                _persist_timer.start()
            except RuntimeError:
                _persist_timer = None
                raise

    def _do_persist(self) -> None:
        """Actual persistence write (called by timer flush)."""
        if not EDGE_COGNITION_PERSIST or not self._identity or self._identity == "default":
            return
        try:
            from cognition.memory.vecstore import connect_sqlite_db
            with self._lock:
                data = {"open_loops": list(self._open_loops), "goals": [g.text for g in self._goals if g.progress == "active"], "lessons": list(self._lessons), "tool_outcomes": list(self._tool_outcomes), "contradictions": list(self._contradictions), "durable_lessons": list(self._durable_lessons), "lesson_evidence": dict(self._lesson_counts), "preferences": dict(self._preferences), "preference_origins": dict(self._preference_origins), "activity": self._activity, "affect": self._affect, "energy": self._energy, "uncertainty": self._uncertainty, "attention": self._attention, "self_pattern_version": 2, "self_preferences": dict(self._self_preferences), "self_preference_evidence": dict(self._self_preference_counts), "self_notes": list(self._self_notes), "self_decisions": list(self._self_decisions)[:6],
                        "preference_evidence": dict(self._preference_counts),
                        "inner_speech": self._inner_speech.snapshot() if self._inner_speech is not None else {},
                        "subliminal": self._subliminal.snapshot_extra() if self._subliminal is not None else {}}
            conn = connect_sqlite_db("memory/memory.db", user_id=self._identity)
            conn.execute("CREATE TABLE IF NOT EXISTS cognitive_state (user_id TEXT PRIMARY KEY, state_json TEXT NOT NULL, updated_at TEXT DEFAULT CURRENT_TIMESTAMP)")
            conn.execute("INSERT INTO cognitive_state(user_id, state_json) VALUES (?, ?) ON CONFLICT(user_id) DO UPDATE SET state_json=excluded.state_json, updated_at=CURRENT_TIMESTAMP", (self._identity, json.dumps(data, ensure_ascii=False, separators=(",", ":"))))
            conn.commit()
            conn.close()
        except Exception as exc:
            # Was a bare silent return: a failed SQLite write lost cognitive
            # state with zero signal. Log it; the next persist retry rebuilds.
            log.warning("cognitive persist failed for %s: %s", self._identity, exc)

    def record_perception(self, source: str, duration_s: float | None = None, latency_s: float | None = None, prosody: dict | None = None) -> None:
        """Store bounded aggregate perception cues; never retain raw audio. Perception engram."""
        item = {"source": str(source or "unknown")[:24]}
        if duration_s is not None:
            item["duration_s"] = round(max(0.0, float(duration_s)), 3)
        if latency_s is not None:
            item["latency_s"] = round(max(0.0, float(latency_s)), 3)
        if isinstance(prosody, dict):
            for key in ("rms", "peak", "voiced_fraction", "pause_density", "words_per_second"):
                value = prosody.get(key)
                if isinstance(value, (int, float)):
                    cap = 20.0 if key == "words_per_second" else 1.0
                    item[key] = round(max(0.0, min(cap, float(value))), 3)
        with self._lock:
            self._perceptions.appendleft(item)

    def prioritize_memories(self, query: str, memories: list[dict] | None, user_id: str | None = None) -> list[dict]:
        """Rank memories as a bounded reconstruction with confidence cues. Memory prioritization."""
        rows = list(memories or [])
        uid = user_id if user_id is not None else (self._identity or None)
        snap = self.snapshot()
        query_words = _tokens(query)
        context_words = _tokens(" ".join([snap.get("attention", ""), " ".join(snap.get("goals", [])), " ".join(snap.get("open_loops", []))]))
        goal_words = _tokens(" ".join(snap.get("goals", [])))
        current_affect = float(snap.get("affect") or 0.0)
        scored = []
        for index, row in enumerate(rows):
            text = str(row.get("memory") or row.get("text") or row.get("trace") or "")
            words = _tokens(text)
            query_overlap = len(words & query_words)
            context_overlap = len(words & context_words)
            goal_overlap = len(words & goal_words)
            score = query_overlap * 2.0 + context_overlap * 0.7 + goal_overlap * 1.5
            basis = []
            if query_overlap: basis.append("query")
            if context_overlap: basis.append("active_context")
            if goal_overlap: basis.append("goal")
            if row.get("pinned"):
                score += 1.5
                basis.append("pinned")
            if row.get("salience_hit"):
                score += 0.8
                basis.append("salient")
            try:
                accesses = max(0.0, float(row.get("access_count") or 0))
                score += min(1.0, accesses * 0.1)
                if accesses >= 2: basis.append("recalled_before")
            except (TypeError, ValueError):
                pass
            try:
                valence = float(row.get("valence_score") or 0.0)
                if current_affect and valence and current_affect * valence > 0:
                    score += 0.35
                    basis.append("affective_resonance")
            except (TypeError, ValueError):
                pass
            try:
                # Semantic floor: a row the vector/graph search scored strongly
                # carries evidence even with zero word overlap ("Who am I?"
                # vs "Oppa's birthday is March 14"). Without this, lexical-only
                # confidence marks every such row low and the downstream
                # all-low drop discards semantically-grounded recall. 0.02
                # matches MEMORY_RECENCY_RERANK_THRESHOLD: rows that cleared
                # it were already judged relevant enough to reorder by recency.
                sem = float(row.get("_recall_score") or 0.0)
                if sem >= 0.02:
                    score += 2.0
                    basis.append("semantic_recall")
            except (TypeError, ValueError):
                pass
            if str(row.get("status") or "").casefold() == "superseded":
                score -= 2.0
                basis.append("superseded")
            confidence = "high" if score >= 4.0 and (query_overlap or context_overlap) else "moderate" if score >= 2.0 else "low"
            reconstructed = dict(row)
            reconstructed["_reconstruction_confidence"] = confidence
            reconstructed["_reconstruction_basis"] = basis or ["weak_match"]
            scored.append((score, -index, reconstructed))
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        result = [row for _, _, row in scored]
        # Diversity: collapse near-duplicate lower-ranked hits so one motif
        # can't occupy every recall slot on topic-continuous chats. Exact
        # duplicates are already handled upstream; this catches same-motif
        # rewordings. Pinned rows and the top hit always survive.
        try:
            from cognition.memory.diversity import diversify
            kept = diversify(result, user_id=uid)
            if len(kept) != len(result):
                log.debug("prioritize_memories diversity dropped %d/%d near-dupes",
                          len(result) - len(kept), len(result))
            result = kept
        except Exception:
            pass
        _bt_record(
            "EdgeCognitiveState.prioritize_memories",
            layer="rerank",
            inputs={"query": query, "memories_count": len(rows),
                    "current_affect": round(current_affect, 3),
                    "active_goals": snap.get("goals", []),
                    "open_loops": snap.get("open_loops", [])},
            outputs={
                "reranked_count": len(result),
                "top_basis": result[0].get("_reconstruction_basis") if result else None,
                "top_confidence": result[0].get("_reconstruction_confidence") if result else None,
                "top_text_preview": (result[0].get("memory") or "")[:160] if result else None,
            },
            factors=[
                "weights: query×2.0, context×0.7, goal×1.5, pinned+1.5, salient+0.8, recall_history≤+1.0, affective_resonance+0.35, semantic_recall+2.0 (recall_score≥0.02), superseded-2.0",
                f"confidence tiers: high ≥4.0 (with overlap), moderate ≥2.0, low otherwise",
            ],
        )
        return result

    def memory_conflicts(self, query: str, memories: list[dict] | None = None) -> list[dict]:
        """Find conservative conflicts between a new statement and recalled facts. Conflict detection."""
        query_tokens = _tokens(query)
        if len(query_tokens) < 2:
            return []
        query_negated = bool(_NEGATION_RE.search(query))
        conflicts = []
        for row in (memories or [])[:8]:
            text = str(row.get("memory") or row.get("text") or row.get("trace") or "").strip()
            words = _tokens(text)
            overlap = query_tokens & words
            if len(overlap) < 1 or query_negated == bool(_NEGATION_RE.search(text)):
                continue
            conflicts.append({"memory_id": row.get("id"), "current": query[:220], "remembered": text[:240], "shared_terms": sorted(overlap)[:8], "status": str(row.get("status") or "active")})
        return conflicts[:3]

    def memory_resolution_guidance(self, query: str, memories: list[dict] | None = None,
                                   conflicts: list[dict] | None = None) -> str:
        """Describe a safe clarification/update path without mutating memory. Resolution strategy."""
        if conflicts is None:
            conflicts = self.memory_conflicts(query, memories)
        if not conflicts:
            return ""
        lower = (query or "").casefold()
        explicit_update = any(term in lower for term in ("actually", "changed", "no longer", "anymore", "from now on", "update that"))
        if explicit_update:
            action = "Treat this as a candidate correction, but require explicit confirmation before superseding the remembered fact."
        else:
            action = "Ask which fact is current before writing or superseding either memory."
        return "<memory_conflict_resolution>\n" + action + "\n" + "\n".join("- remembered: " + c["remembered"] for c in conflicts[:2]) + "\n</memory_conflict_resolution>"

    def confirm_memory_update(self, statement: str) -> list[dict]:
        """Consume pending conflicts only after an explicit confirmation. Confirmation gating."""
        lower = (statement or "").casefold()
        confirmation = any(term in lower for term in ("yes", "correct", "confirmed", "that changed", "that is right", "thats right"))
        denial = any(term in lower for term in ("no", "not correct", "still", "keep the old", "that is wrong"))
        if not confirmation or denial:
            return []
        with self._lock:
            pending = list(self._pending_memory_conflicts)
            self._pending_memory_conflicts.clear()
        return pending

    def reflection_summary(self) -> str:
        """Summarize bounded internal state for continuity and self-correction. State summary."""
        snap = self.snapshot()
        lines = []
        if snap.get("goals"):
            lines.append("Active priority: " + snap["goals"][0])
        if snap.get("open_loops"):
            lines.append("Unresolved thread: " + snap["open_loops"][0])
        if snap.get("contradictions"):
            lines.append("Belief requiring care: recent statements conflict")
        if snap.get("durable_lessons"):
            lines.append("Behavioral lesson: " + snap["durable_lessons"][0])
        if snap.get("self_preferences"):
            lines.append("Self-pattern active: " + ", ".join(f"{k}={v}" for k, v in list(snap["self_preferences"].items())[:2]))
        failed_tools = [item for item in snap.get("tool_outcomes", [])[:3] if not item.get("ok") and item.get("error_type") != "needs_approval"]
        if failed_tools:
            lines.append("Recent limitation: a tool attempt failed; disclose this if relevant")
        if snap.get("response_reviews") and snap["response_reviews"][0].get("flags"):
            lines.append("Last self-check: " + "; ".join(snap["response_reviews"][0]["flags"][:2]))
        if not lines:
            lines.append("No unresolved cognitive issue is currently salient")
        return "<self_reflection>\n" + "\n".join("- " + line for line in lines[:5]) + "\n</self_reflection>"

    def adaptive_tts_rate(self) -> float:
        """Choose a conservative speech rate from recent voice cues. Speech adaptation."""
        snap = self.snapshot()
        latest = (snap.get("perceptions") or [{}])[0]
        if isinstance(latest.get("words_per_second"), (int, float)) and latest["words_per_second"] > 4.5:
            return 1.05
        if (isinstance(latest.get("pause_density"), (int, float)) and latest["pause_density"] > 0.55) or snap.get("uncertainty", 0.0) > 0.35:
            return 0.9
        if snap.get("affect", 0.0) < -0.25:
            return 0.92
        return 1.0

    def preference_guidance(self) -> str:
        """Turn learned preferences into explicit response behavior rules. Preference distillation."""
        preferences = self.snapshot().get("preferences", {})
        if not preferences:
            return "<preference_guidance>\nNo stable interaction preferences yet.\n</preference_guidance>"
        rules = []
        if preferences.get("response_length") == "concise":
            rules.append("Prefer concise answers unless the user asks for detail.")
        if preferences.get("explanation_depth") == "detailed":
            rules.append("Include useful reasoning or steps when the task is complex.")
        if preferences.get("action_confirmation") == "ask_before_acting":
            rules.append("Ask before consequential external actions; reading and drafting remain allowed.")
        if preferences.get("tone") == "casual":
            rules.append("Use a friendly, less formal tone.")
        elif preferences.get("tone") == "formal":
            rules.append("Use a professional, more formal tone.")
        return "<preference_guidance>\n" + "\n".join("- " + rule for rule in rules) + "\n</preference_guidance>"

    def adaptive_response_guidance(self) -> str:
        """Render bounded behavior guidance from current affect and prosody. Behavior guidance."""
        snap = self.snapshot()
        latest = (snap.get("perceptions") or [{}])[0]
        rules = []
        rms = latest.get("rms")
        pace = latest.get("words_per_second")
        pauses = latest.get("pause_density")
        if snap.get("energy", 0.5) < 0.35 or (isinstance(rms, (int, float)) and rms < 0.2):
            rules.append("use a calm, gentle tone and keep the response manageable")
        if isinstance(pace, (int, float)) and pace > 4.5:
            rules.append("be concise and avoid unnecessary preamble")
        if snap.get("uncertainty", 0.0) > 0.35 or (isinstance(pauses, (int, float)) and pauses > 0.55):
            rules.append("slow down, clarify ambiguity, and avoid overconfident assumptions")
        if snap.get("affect", 0.0) < -0.25:
            rules.append("acknowledge possible frustration before problem-solving")
        elif snap.get("affect", 0.0) > 0.25:
            rules.append("match positive energy without becoming excessive")
        if not rules:
            rules.append("keep the response natural, proportionate, and attentive")
        return "<adaptive_response_guidance>\n" + "\n".join("- " + rule for rule in rules[:4]) + "\n</adaptive_response_guidance>"

    def review_response(self, query: str, response: str) -> dict:
        """Audit a completed draft for bounded metacognitive warning signs. Response review."""
        q = (query or "").casefold()
        text = " ".join((response or "").split())
        snap = self.snapshot()
        flags = []
        if any(word in q for word in ("latest", "today", "now", "current", "recent")) and not any(word in text.casefold() for word in ("as of", "i do not have", "unable to verify", "search")):
            flags.append("current-information claim may need verification")
        if any(word in text.casefold() for word in ("definitely", "certainly", "always", "never")) and snap["uncertainty"] > 0.35:
            flags.append("draft sounds more certain than internal uncertainty")
        if any(not o.get("ok") and o.get("error_type") != "needs_approval" for o in snap.get("tool_outcomes", [])[:3]) and not any(word in text.casefold() for word in ("failed", "could not", "unable", "error", "not completed")):
            flags.append("recent tool failure may be undisclosed")
        if "?" in query and len(text) < 24:
            flags.append("draft may not answer the user question")
        if snap.get("contradictions"):
            flags.append("recent user statements conflict; clarification may be needed")
        self_flag = self._self_consistency_flag(text)
        if self_flag:
            flags.append(self_flag)
        review = {"flags": flags, "confidence": "low" if len(flags) >= 2 else "moderate" if flags else "high", "response_chars": len(text)}
        with self._lock:
            self._response_reviews.appendleft(review)
        _bt_record(
            "EdgeCognitiveState.review_response",
            layer="review",
            inputs={"query": query, "response_chars": len(text)},
            outputs=review,
            factors=[
                "checks: time-sensitivity, overconfidence, undisclosed tool failures, too-short answer, contradictions, self-consistency vs last 1-2 replies",
                "confidence tiers: low if ≥2 flags, moderate if any, high otherwise",
            ],
        )
        return review

    def _self_consistency_flag(self, response: str) -> str:
        """Flag possible self-contradiction vs the last 1–2 Aiko replies only. Self-consistency check."""
        draft_tokens = _tokens(response)
        if len(draft_tokens) < 4:
            return ""
        draft_neg = bool(_NEGATION_RE.search(response or ""))
        with self._lock:
            recent = [e.assistant for e in list(self._events)[-2:] if e.assistant]
        for prior in recent:
            prior_tokens = _tokens(prior)
            overlap = draft_tokens & prior_tokens
            if len(overlap) < 3:
                continue
            prior_neg = bool(_NEGATION_RE.search(prior))
            if draft_neg != prior_neg:
                return "draft may conflict with a recent self-statement"
        return ""

    def grounded_context(self, now=None, idle_seconds: float = 0.0, resting: bool = False, scheduled_jobs: list[dict] | None = None, project_signals: list[str] | None = None) -> str:
        """Render bounded real-world signals, including known scheduled work. Situational context."""
        if now is None:
            from datetime import datetime
            now = datetime.now().astimezone()
        hour = int(now.hour)
        period = "night" if hour < 6 else "morning" if hour < 12 else "afternoon" if hour < 18 else "evening"
        activity = "active" if idle_seconds < 90 else "idle" if idle_seconds < 3600 else "resting"
        if resting:
            activity = "resting"
        jobs = []
        for job in (scheduled_jobs or []):
            title = str(job.get("title") or job.get("name") or "scheduled task").strip()
            due = str(job.get("next_due") or "").strip()
            if title:
                jobs.append(f"{title} ({due})" if due else title)
        lines = ["<grounded_context>", f"Local time: {now.strftime('%A, %Y-%m-%d %H:%M')} ({period})", f"User activity: {activity}", f"Idle duration: {max(0, int(idle_seconds))} seconds"]
        if jobs:
            lines.append("Upcoming scheduled work: " + " | ".join(jobs[:5]))
        snap = self.snapshot()
        outcomes = snap.get("tool_outcomes", [])
        perceptions = snap.get("perceptions", [])
        if perceptions:
            latest = perceptions[0]
            duration = latest.get("duration_s")
            lines.append("Recent perception: " + str(latest.get("source", "unknown")) + (f" utterance={duration}s" if duration is not None else ""))
            cues = []
            if latest.get("words_per_second") is not None: cues.append(f"pace={latest.get('words_per_second')}wps")
            if latest.get("pause_density") is not None: cues.append(f"pauses={latest.get('pause_density')}")
            if latest.get("rms") is not None: cues.append(f"energy={latest.get('rms')}")
            if cues: lines.append("Voice cues: " + ", ".join(cues))
        if outcomes:
            rendered = []
            for outcome in outcomes[:4]:
                status = "ok" if outcome.get("ok") else outcome.get("error_type") or "failed"
                rendered.append(f"{outcome.get('tool', 'tool')}={status}")
            lines.append("Recent tool outcomes: " + " | ".join(rendered))
        if project_signals:
            lines.append("Relevant project changes: " + " | ".join(project_signals[:5]))
        if self._activity:
            lines.append("Coarse activity: " + self._activity)
        if snap["open_loops"]:
            lines.append("Follow-up candidates: " + " | ".join(snap["open_loops"][:3]))
        if snap.get("response_reviews") and snap["response_reviews"][0].get("flags"):
            lines.append("Last response review: " + " | ".join(snap["response_reviews"][0]["flags"][:3]))
        lines.append("Initiative guidance: " + ("keep quiet unless important" if activity == "active" else "a gentle follow-up may be appropriate"))
        lines.append("</grounded_context>")
        return "\n".join(lines)

    def situation_context(self, query: str = "", memories: list[dict] | None = None, knowledge: str = "") -> str:
        """Build a bounded situation model from already-retrieved context. Situation model."""
        snap = self.snapshot()
        facts = []
        entities = []
        seen = set()
        for row in (memories or [])[:5]:
            text = str(row.get("memory") or row.get("text") or row.get("trace") or "").strip()
            if text:
                facts.append(text[:240])
            raw = row.get("entities") or []
            if isinstance(raw, str):
                try:
                    raw = json.loads(raw)
                except Exception:
                    raw = []
            for entity in raw if isinstance(raw, list) else []:
                value = str(entity).strip()
                key = value.casefold()
                if value and key not in seen:
                    seen.add(key)
                    entities.append(value)
        if not facts and not snap["goals"] and not snap["open_loops"]:
            _bt_record("EdgeCognitiveState.situation_context", layer="context",
                       inputs={"query": query, "memories_count": len(memories or [])},
                       outputs={"skipped": True, "reason": "no_facts_or_goals_or_loops"})
            return ""
        health = self.cognitive_health()
        lines = ["<situation_model>", "Organized from available evidence; treat it as context, not certainty.", f"Current query: {query[:260]}"]
        lines.append(f"Cognitive state: {health.get('status')}; population={health.get('population')}")
        if health["status"] == "empty":
            lines.append("Memory discipline: do not imply personal recall without evidence; ask for the missing context.")
        if entities:
            lines.append("Relevant entities: " + ", ".join(entities[:12]))
        if facts:
            lines.append("Relevant remembered facts: " + " | ".join(facts[:4]))
        if snap["goals"]:
            lines.append("Active goals: " + " | ".join(snap["goals"][:5]))
        if snap["open_loops"]:
            lines.append("Open loops: " + " | ".join(snap["open_loops"][:4]))
        if snap.get("contradictions"):
            lines.append("Possible contradictions to clarify: " + " | ".join(snap["contradictions"][:2]))
        conflicts = self.memory_conflicts(query, memories)
        if conflicts:
            with self._lock:
                self._pending_memory_conflicts.clear()
                self._pending_memory_conflicts.extend(conflicts[:3])
            lines.append("Long-term memory conflicts requiring clarification: " + " | ".join(c["remembered"] for c in conflicts[:2]))
        resolution = self.memory_resolution_guidance(query, memories, conflicts=conflicts)
        if resolution:
            lines.append(resolution)
        if snap["lessons"]:
            lines.append("Lessons from outcomes: " + " | ".join(snap["lessons"][:3]))
        if snap.get("durable_lessons"):
            lines.append("Durable interaction rules: " + " | ".join(snap["durable_lessons"][:3]))
        if snap.get("preferences"):
            lines.append("Stable interaction preferences: " + " | ".join(f"{key}={value}" for key, value in snap["preferences"].items()))
        energy = "low" if snap["energy"] < 0.35 else "high" if snap["energy"] > 0.65 else "steady"
        uncertainty = "elevated" if snap["uncertainty"] > 0.35 else "ordinary"
        lines.append(f"Internal cues: mood={snap.get('mood')}, energy={energy}, uncertainty={uncertainty}")
        lines.append("Evidence confidence: " + ("moderate" if facts else "low"))
        block = "\n".join(lines) + "\n</situation_model>"
        _bt_record(
            "EdgeCognitiveState.situation_context",
            layer="context",
            inputs={"query": query, "memories_count": len(memories or [])},
            outputs={
                "block_chars": len(block),
                "block_preview": block[:1200],
                "facts_count": len(facts), "entities_count": len(entities),
                "conflicts_detected": len(conflicts),
            },
            factors=[
                f"cognitive health status: {health['status']} (population={health['population']})",
                f"mood={snap.get('mood')}, energy={energy}, uncertainty={uncertainty}",
                f"contradictions queue size: {len(snap.get('contradictions', []))}",
                f"pending memory conflicts staged for confirm_memory_update: {len(conflicts)}",
            ],
        )
        return block

    def metacognitive_context(self, query: str = "", memories: list[dict] | None = None) -> str:
        """Return a compact pre-response confidence and clarification check. Metacognitive review."""
        snap = self.snapshot()
        rows = memories or []
        evidence = [str(r.get("memory") or r.get("text") or r.get("trace") or "").strip() for r in rows[:5]]
        evidence = [item for item in evidence if item]
        statuses = {str(r.get("status") or "").casefold() for r in rows}
        temporal = any(word in (query or "").casefold() for word in ("latest", "today", "now", "current", "recent"))
        flags = []
        if not evidence:
            flags.append("no retrieved personal evidence")
        if snap["uncertainty"] > 0.35:
            flags.append("user uncertainty cue is elevated")
        if snap.get("contradictions"):
            flags.append("recent statements may conflict; clarify before relying on them")
        if "superseded" in statuses:
            flags.append("some retrieved memory may be outdated")
        _mc_conflicts = self.memory_conflicts(query, rows)
        if _mc_conflicts:
            flags.append("new statement conflicts with retrieved memory; clarify before updating belief")
        if self.memory_resolution_guidance(query, rows, conflicts=_mc_conflicts):
            flags.append("memory conflict requires explicit confirmation before supersession")
        if temporal:
            flags.append("query may require current external information")
        confidence = "low" if len(flags) >= 2 or not evidence else "moderate"
        action = "ask or verify before asserting" if flags else "answer, while separating memory from inference"
        lines = ["<metacognitive_checkpoint>", f"Evidence available: {len(evidence)} memory item(s)", f"Confidence: {confidence}", "Checks: " + ("; ".join(flags) if flags else "no immediate warning"), "Response discipline: " + action, "</metacognitive_checkpoint>"]
        block = "\n".join(lines)
        _bt_record(
            "EdgeCognitiveState.metacognitive_context",
            layer="context",
            inputs={"query": query, "memories_count": len(rows)},
            outputs={
                "confidence": confidence, "flags_count": len(flags),
                "block_chars": len(block), "block_preview": block,
                "flags": flags,
            },
            factors=[
                f"low confidence if len(flags)≥2 OR no evidence",
                f"temporal query trigger: {temporal}",
                f"any 'superseded' status in hits: {'superseded' in statuses}",
            ],
        )
        # NOTE: the inner-speech block is NOT appended here. It rides on
        # every turn via EdgeCognitiveState.inner_speech_turn_block(),
        # injected unconditionally in think._current_system_prompt_parts().
        # Keeping this method a pure confidence checkpoint avoids
        # double-injection on deliberation turns.
        return block

    def inner_speech_turn_block(self) -> str:
        """Inner-speech block for prompt injection on every turn.

        Genuine thoughts from salient turns (LLM, persisted to
        inner_speech.db) plus one unprompted aside if due. Returns ""
        on silent turns — no filler, no fake thinking. Only past
        recalled thoughts and fresh genuine ones ever appear here.

        Aside ownership lives here, not in InnerSpeech.prompt_block():
        the aside is popped first and then merged into the rendered block,
        so a queued daydream can never be silently dropped or duplicated.
        """
        try:
            aside = self.maybe_aside()
        except Exception:
            aside = None
        try:
            inner = self.inner_speech_block()
        except Exception:
            inner = ""
        if aside:
            closing = "</inner_speech>"
            if closing in inner:
                inner = inner.replace(closing, f"- {aside}\n{closing}", 1)
            elif inner:
                inner += f"\n- {aside}"
            else:
                inner = f"<inner_speech>\n- {aside}\n</inner_speech>"
        return inner

    def context(self, query: str = "") -> str:
        """Render bounded recent state for injection into active cognition. Context rendering."""
        if not EDGE_COGNITION_ENABLED:
            return ""
        query_tokens = _tokens(query)
        with self._lock:
            events, loops, affect = list(self._events), list(self._open_loops), self._affect
            goals = [g.text for g in self._goals if g.progress == "active"]
            lessons = list(self._lessons)
            energy, uncertainty, attention = self._energy, self._uncertainty, self._attention
            durable_lessons = list(self._durable_lessons)
        if not events and not loops and not goals:
            return ""
        ranked = sorted(enumerate(events), key=lambda p: (len(p[1].tokens & query_tokens) * 3 + p[0], p[0]), reverse=True)
        lines, used = [], 0
        for _, event in ranked:
            line = f"User: {event.user}\nAiko: {event.assistant}"
            if used + len(line) > EDGE_COGNITION_MAX_CHARS:
                continue
            lines.append(line); used += len(line)
        if loops:
            lines.append("Open loops: " + " | ".join(loops))
        if goals:
            lines.append("Active goals: " + " | ".join(goals))
        if lessons:
            lines.append("Lessons from outcomes: " + " | ".join(lessons[:3]))
        if durable_lessons:
            lines.append("Durable interaction rules: " + " | ".join(durable_lessons[:3]))
        mood = "positive" if affect > 0.2 else "negative" if affect < -0.2 else "neutral"
        energy_label = "low" if energy < 0.35 else "high" if energy > 0.65 else "steady"
        uncertainty_label = "elevated" if uncertainty > 0.35 else "ordinary"
        lines.append(f"Internal state: mood={mood}; energy={energy_label}; uncertainty={uncertainty_label}")
        if attention: lines.append(f"Recent attention: {attention}")
        body = "\n\n".join(lines)
        return "<edge_cognitive_state>\n" + self._bounded(body, EDGE_COGNITION_MAX_CHARS) + "\n</edge_cognitive_state>"


_states: OrderedDict[str, EdgeCognitiveState] = OrderedDict()
_states_lock = threading.Lock()

_IDLE_POLL_S = 60.0
_idle_poller_started = False
# Dedicated lock for poller startup. _ensure_idle_poller() is called from
# EdgeCognitiveState.__init__, which for_identity() runs UNDER _states_lock
# (a non-reentrant Lock). Taking _states_lock here again would deadlock the
# first chat turn forever — the prompt would never reach the LLM.
_idle_poller_lock = threading.Lock()


def _ensure_idle_poller() -> None:
    """Start the single background idle poller (idempotent).

    The turn-bound continuous_tick only runs when Oppa talks, so true
    idle detection needs its own cadence. Every 60s each live state
    checks its idle bucket; on change it fires its own _policy_trigger
    directly (no bus round-trip, no state lock held during lookup).
    """
    global _idle_poller_started
    with _idle_poller_lock:
        if _idle_poller_started:
            return
        _idle_poller_started = True

    def _loop() -> None:
        while True:
            try:
                time.sleep(_IDLE_POLL_S)
                with _states_lock:
                    states = list(_states.values())
                for st in states:
                    try:
                        st._idle_poll()
                    except Exception:
                        pass
            except Exception:
                pass

    t = threading.Thread(target=_loop, daemon=True, name="idle-poller")
    t.start()


def flush_all_persist() -> None:
    """Explicitly flush all pending persists (call at run-end)."""
    _flush_persist_pending()


def for_identity(identity: str) -> EdgeCognitiveState:
    """Retrieve or create bounded state for an identity. State factory.

    Double-checked locking: the fast path only touches the dict under
    _states_lock and never blocks on init. Construction
    (EdgeCognitiveState.__init__ runs subsystem init: policy bus
    registration, idle-poller startup) and the sqlite load_persistent()
    happen OUTSIDE the lock — holding the non-reentrant _states_lock
    across construction deadlocked the first chat turn on 2026-10-08.
    Only dict insert/evict stays under the lock, so concurrent
    first-turns no longer serialize on the full construction cost.
    """
    key = identity or "default"
    # Fast path: cached state. Dict touch only.
    with _states_lock:
        state = _states.get(key)
        if state is not None:
            _states.move_to_end(key)
    if state is not None:
        return state
    # Slow path: construct outside the lock. (load_persistent sets
    # _persistent_loaded in a finally, so every state that reaches the
    # dict below is already loaded — no second check needed.)
    new_state = EdgeCognitiveState(key)
    new_state.load_persistent()
    victims: list = []
    with _states_lock:
        existing = _states.get(key)
        if existing is None:
            _states[key] = new_state
            while len(_states) > EDGE_COGNITION_MAX_IDENTITIES:
                victims.append(_states.popitem(last=False)[1])
            state = new_state
        else:
            # Lost the race: another thread built it first.
            _states.move_to_end(key)
            state = existing
    if state is not new_state:
        # Discard our duplicate: undo its bus registrations / open store
        # so a dead state can neither fire nor leak.
        try:
            new_state._on_evict()
        except Exception:
            pass
    for victim in victims:
        try:
            victim._on_evict()
        except Exception:
            pass
    return state


__all__ = ["EdgeCognitiveState", "for_identity"]
