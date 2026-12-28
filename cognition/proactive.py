"""Proactive idle check-ins: Aiko notices when you've gone quiet.

A small daemon thread that, after a jittered idle delay, sends one gentle
line through the active WebUI session — offer company, offer help, then go
quiet. Hard guards: never during an active turn, cooldown between check-ins,
a rolling hourly cap, quiet hours (local time), and a "rest note" after long
silence, after which she stays silent until the next touch().

Wording: one tiny LLM completion from a prompt hint when a client is
injected; fixed warm fallback messages otherwise. This is the "proactive,
initiative-taking companion" behavior — inspired by warm one-line presence,
never needy, never interrupting.
"""
from __future__ import annotations

import os
import random
import threading
import time
from datetime import datetime

from system.log import get_logger

log = get_logger(__name__)

_DAY_ALIASES = {"mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4, "sat": 5, "sun": 6}


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


def _parse_windows(raw: str) -> list[tuple[set[int], int, int]]:
    """'mon-fri 06:00-19:00, sat-sun 06:00-11:00' -> [(days, start_min, end_min)]"""
    windows = []
    for part in (raw or "").split(","):
        part = part.strip()
        if not part:
            continue
        if " " in part:
            days_part, hours_part = part.rsplit(" ", 1)
        else:
            # bare "22:00-06:00" applies to every day of the week
            days_part, hours_part = "mon-sun", part
        try:
            start_s, end_s = hours_part.split("-")
            start_h, start_m = start_s.split(":")
            end_h, end_m = end_s.split(":")
            start_min = int(start_h) * 60 + int(start_m)
            end_min = int(end_h) * 60 + int(end_m)
        except ValueError:
            continue
        days: set[int] = set()
        for chunk in days_part.split(","):
            chunk = chunk.strip().lower()
            if "-" in chunk:
                a, b = chunk.split("-", 1)
                ia, ib = _DAY_ALIASES.get(a[:3]), _DAY_ALIASES.get(b[:3])
                if ia is None or ib is None:
                    continue
                days.update(range(ia, ib + 1)) if ia <= ib else days.update(range(ia, 7)) | set(range(0, ib + 1))
            elif chunk in _DAY_ALIASES:
                days.add(_DAY_ALIASES[chunk])
        if days:
            windows.append((days, start_min, end_min))
    return windows


def _minutes_since_midnight(now: datetime) -> int:
    return now.hour * 60 + now.minute


def in_quiet_window(now: datetime, windows: list[tuple[set[int], int, int]]) -> bool:
    """Quiet windows support overnight spans (e.g. 22:00-06:00)."""
    minute = _minutes_since_midnight(now)
    for days, start, end in windows:
        if now.weekday() not in days:
            continue
        if start <= end:
            if start <= minute < end:
                return True
        elif minute >= start or minute < end:
            return True
    return False


def in_focus_window(now: datetime, windows: list[tuple[set[int], int, int]]) -> bool:
    minute = _minutes_since_midnight(now)
    for days, start, end in windows:
        if now.weekday() in days and start <= minute < end:
            return True
    return False


def decide(
    *,
    idle_seconds: float,
    first_delay: float,
    cooldown_seconds: float,
    rest_after_seconds: float,
    seconds_since_last_check: float,
    resting: bool,
    max_per_hour: int,
    checks_last_hour: int,
    now: datetime,
    quiet_windows: list[tuple[set[int], int, int]],
    focus_windows: list[tuple[set[int], int, int]],
) -> str | None:
    """Pure decision: None | 'check' | 'rest'. Same state in, same decision out."""
    if resting and idle_seconds < rest_after_seconds:
        return None
    if idle_seconds < first_delay:
        return None
    if in_quiet_window(now, quiet_windows):
        return None
    if checks_last_hour >= max_per_hour:
        return None
    if seconds_since_last_check < cooldown_seconds:
        return None
    if focus_windows and not in_focus_window(now, focus_windows):
        return None
    if rest_after_seconds > 0 and idle_seconds >= rest_after_seconds:
        return "rest"
    return "check"


class ProactiveRunner:
    """Wired into the WebUI session; see interface/webui/webui.py."""

    def __init__(
        self,
        *,
        idle_seconds_fn,
        busy_fn,
        deliver_fn,
        generate_fn=None,
        display_name_fn=None,
        clock=None,
        mono_clock=None,
        poll_seconds: float = 20.0,
    ) -> None:
        self._idle_seconds_fn = idle_seconds_fn
        self._busy_fn = busy_fn
        self._deliver_fn = deliver_fn
        self._generate_fn = generate_fn
        self._display_name_fn = display_name_fn
        self._clock = clock or (lambda: datetime.now().astimezone())
        self._mono = mono_clock or time.monotonic
        self._poll_seconds = max(5.0, poll_seconds)

        self._enabled = _env_bool("PROACTIVE_ENABLED", True)
        self._first_idle_min = _env_float("PROACTIVE_FIRST_IDLE_MIN_SECONDS", 420.0)
        self._first_idle_max = _env_float("PROACTIVE_FIRST_IDLE_MAX_SECONDS", 900.0)
        self._cooldown = _env_float("PROACTIVE_COOLDOWN_SECONDS", 1800.0)
        self._max_per_hour = _env_int("PROACTIVE_MAX_PER_HOUR", 2)
        self._rest_after = _env_float("PROACTIVE_REST_AFTER_SECONDS", 3600.0)
        self._use_llm = _env_bool("PROACTIVE_USE_LLM", True)
        self._speak = _env_bool("PROACTIVE_SPEAK", True)
        self._quiet = _parse_windows(os.getenv("PROACTIVE_QUIET_WINDOWS", "00:00-06:00"))
        self._focus = _parse_windows(os.getenv("PROACTIVE_FOCUS_WINDOWS", ""))
        self._messages = [
            m.strip() for m in os.getenv(
                "PROACTIVE_MESSAGES",
                "You've been quiet for a bit. Still with me?,"
                "Checking in. Do you want focus time or should I keep you company?,"
                "Just noticing the silence — I'm here if you need me.",
            ).split(",") if m.strip()
        ]
        self._hints = [
            h.strip() for h in os.getenv(
                "PROACTIVE_PROMPT_HINTS",
                "The user has not spoken to you for a while. Say one short gentle check-in. Offer company without being needy.",
                # single-hint default; multi-hints comma-joined by operators
            ).split("||") if h.strip()
        ]
        self._rest_message = os.getenv(
            "PROACTIVE_REST_MESSAGE",
            "You've been away for a while so I'll go quiet and rest. Ping me when you need me.",
        ).strip()
        self._rest_hint = os.getenv(
            "PROACTIVE_REST_PROMPT_HINT",
            "The user has been away for about an hour. Say one short warm line that you are going quiet and resting until they return.",
        ).strip()

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        # A fresh runner behaves as if the last check-in was long ago.
        self._last_check_at = -self._cooldown - 1.0
        self._check_times: list[float] = []
        self._resting = False
        self._message_index = 0
        self._first_delay = self._jittered_first_delay()

    # ── lifecycle ────────────────────────────────────────────────────────
    def start(self) -> None:
        if not self._enabled:
            log.info("[proactive] disabled by PROACTIVE_ENABLED")
            return
        with self._lock:
            if self._thread and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._loop, daemon=True, name="aiko-proactive")
            self._thread.start()
            log.info("[proactive] started (first check in ~%.0fs)", self._first_delay)

    def stop(self) -> None:
        self._stop_event.set()

    def touch(self) -> None:
        """User activity: reset the idle clock and wake from resting."""
        with self._lock:
            self._resting = False
            self._first_delay = self._jittered_first_delay()
            self._last_activity = time.monotonic()

    def _jittered_first_delay(self) -> float:
        lo = max(30.0, min(self._first_idle_min, self._first_idle_max))
        hi = max(lo + 1.0, self._first_idle_max)
        return random.uniform(lo, hi)

    # ── loop ─────────────────────────────────────────────────────────────
    def _loop(self) -> None:
        started_at = self._mono()
        while not self._stop_event.wait(self._poll_seconds):
            try:
                self._tick(started_at)
            except Exception:
                log.exception("[proactive] tick failed")

    def _tick(self, started_at: float) -> None:
        if self._busy_fn():
            return
        idle = self._idle_seconds_fn()
        if idle is None:
            return
        now = self._clock()
        mono = self._mono()
        with self._lock:
            since_check = mono - self._last_check_at
            recent = [t for t in self._check_times if mono - t < 3600]
            action = decide(
                idle_seconds=idle,
                first_delay=self._first_delay if (mono - started_at) < self._first_delay + 60 else self._cooldown,
                cooldown_seconds=self._cooldown,
                rest_after_seconds=self._rest_after,
                seconds_since_last_check=since_check,
                resting=self._resting,
                max_per_hour=self._max_per_hour,
                checks_last_hour=len(recent),
                now=now,
                quiet_windows=self._quiet,
                focus_windows=self._focus,
            )
            if action is None:
                return
            self._last_check_at = mono
            self._check_times = (recent + [mono])[-12:]
            if action == "rest":
                self._resting = True
        self._emit(action, idle)

    # ── wording ──────────────────────────────────────────────────────────
    def _fallback(self, action: str) -> str:
        if action == "rest":
            return self._rest_message
        messages = self._messages or ["Still with me?"]
        message = messages[self._message_index % len(messages)]
        self._message_index += 1
        return message

    def _wording(self, action: str, idle_seconds: float) -> str:
        hint = self._rest_hint if action == "rest" else (
            self._hints[self._message_index % len(self._hints)] if self._hints else ""
        )
        if action != "rest":
            self._message_index += 1
        if self._use_llm and self._generate_fn is not None and hint:
            try:
                minutes = int(idle_seconds // 60)
                text = self._generate_fn(f"{hint} (They have been quiet for about {minutes} minutes. One short line, warm and easy to ignore.)")
                if text:
                    return text.strip()[:300]
            except Exception:
                log.exception("[proactive] LLM wording failed; using fallback")
        return self._fallback(action)

    def _emit(self, action: str, idle_seconds: float) -> None:
        text = self._wording(action, idle_seconds)
        try:
            self._deliver_fn(text, speak=self._speak and action == "check")
        except Exception:
            log.exception("[proactive] deliver failed")


_runner: ProactiveRunner | None = None
_runner_lock = threading.Lock()


def configure(**kwargs) -> ProactiveRunner:
    """Install the process-wide runner (called once by the WebUI)."""
    global _runner
    with _runner_lock:
        _runner = ProactiveRunner(**kwargs)
        return _runner


def get_runner() -> ProactiveRunner | None:
    return _runner


def touch() -> None:
    """Activity hook — safe to call from anywhere, any time."""
    runner = _runner
    if runner is not None:
        runner.touch()
