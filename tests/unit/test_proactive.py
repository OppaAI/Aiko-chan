"""Unit tests for proactive idle check-ins (cognition/proactive.py)."""
from __future__ import annotations

from datetime import datetime, timezone

from cognition.proactive import ProactiveRunner, decide, in_quiet_window, _parse_windows

WED_1400 = datetime(2026, 12, 30, 14, 0, tzinfo=timezone.utc)


def _quiet_only():
    return _parse_windows("00:00-06:00")


def test_decide_requires_first_delay():
    assert decide(
        idle_seconds=300, first_delay=420, cooldown_seconds=1800,
        rest_after_seconds=3600, seconds_since_last_check=9999,
        resting=False, max_per_hour=2, checks_last_hour=0,
        now=WED_1400, quiet_windows=_quiet_only(), focus_windows=[],
    ) is None
    assert decide(
        idle_seconds=600, first_delay=420, cooldown_seconds=1800,
        rest_after_seconds=3600, seconds_since_last_check=9999,
        resting=False, max_per_hour=2, checks_last_hour=0,
        now=WED_1400, quiet_windows=_quiet_only(), focus_windows=[],
    ) == "check"


def test_decide_cooldown_and_rate_cap():
    base = dict(
        idle_seconds=600, first_delay=420, cooldown_seconds=1800, rest_after_seconds=3600,
        resting=False, now=WED_1400, quiet_windows=_quiet_only(), focus_windows=[],
    )
    assert decide(seconds_since_last_check=100, max_per_hour=2, checks_last_hour=0, **base) is None
    assert decide(seconds_since_last_check=9999, max_per_hour=2, checks_last_hour=2, **base) is None
    assert decide(seconds_since_last_check=9999, max_per_hour=2, checks_last_hour=1, **base) == "check"


def test_decide_quiet_window():
    base = dict(
        idle_seconds=600, first_delay=420, cooldown_seconds=1800,
        rest_after_seconds=3600, seconds_since_last_check=9999,
        resting=False, max_per_hour=2, checks_last_hour=0, focus_windows=[],
    )
    three_am = datetime(2026, 12, 30, 3, 0, tzinfo=timezone.utc)
    assert decide(now=three_am, quiet_windows=_quiet_only(), **base) is None
    # overnight span: 23:00 Wednesday is inside 22:00-06:00
    late = datetime(2026, 12, 30, 23, 0, tzinfo=timezone.utc)
    assert decide(now=late, quiet_windows=_parse_windows("22:00-06:00"), **base) is None


def test_decide_focus_window_gate():
    base = dict(
        idle_seconds=600, first_delay=420, cooldown_seconds=1800,
        rest_after_seconds=3600, seconds_since_last_check=9999,
        resting=False, max_per_hour=2, checks_last_hour=0, quiet_windows=_quiet_only(),
    )
    focus = _parse_windows("mon-fri 09:00-17:00")
    assert decide(now=WED_1400, focus_windows=focus, **base) == "check"
    night = datetime(2026, 12, 30, 20, 0, tzinfo=timezone.utc)
    assert decide(now=night, focus_windows=focus, **base) is None
    saturday = datetime(2026, 12, 26, 14, 0, tzinfo=timezone.utc)
    assert decide(now=saturday, focus_windows=focus, **base) is None


def test_decide_rest_after_long_silence():
    base = dict(
        first_delay=420, cooldown_seconds=1800, seconds_since_last_check=9999,
        resting=False, max_per_hour=2, checks_last_hour=0,
        now=WED_1400, quiet_windows=_quiet_only(), focus_windows=[],
    )
    assert decide(idle_seconds=4000, rest_after_seconds=3600, **base) == "rest"
    assert decide(idle_seconds=1000, rest_after_seconds=3600, **base) == "check"


def test_runner_emits_check_and_touch_wakes():
    delivered = []
    runner = ProactiveRunner(
        idle_seconds_fn=lambda: 700.0,
        busy_fn=lambda: False,
        deliver_fn=lambda text, speak=True: delivered.append(text),
        generate_fn=None,
        clock=lambda: WED_1400,
        mono_clock=lambda: 0.0,
        poll_seconds=5.0,
    )
    runner._first_delay = 100.0
    runner._tick(0.0)
    assert len(delivered) == 1
    # resting path after long silence
    delivered.clear()
    runner2 = ProactiveRunner(
        idle_seconds_fn=lambda: 4000.0,
        busy_fn=lambda: False,
        deliver_fn=lambda text, speak=True: delivered.append(text),
        clock=lambda: WED_1400,
        mono_clock=lambda: 0.0,
        poll_seconds=5.0,
    )
    runner2._first_delay = 100.0
    runner2._tick(0.0)
    assert len(delivered) == 1
    assert runner2._resting is True
    # touch resets resting
    runner2.touch()
    assert runner2._resting is False


def test_runner_skips_when_busy():
    delivered = []
    runner = ProactiveRunner(
        idle_seconds_fn=lambda: 700.0,
        busy_fn=lambda: True,
        deliver_fn=lambda text, speak=True: delivered.append(text),
        clock=lambda: WED_1400,
        poll_seconds=5.0,
    )
    runner._first_delay = 100.0
    runner._tick(0.0)
    assert delivered == []


def test_llm_wording_used_with_fallback():
    runner = ProactiveRunner(
        idle_seconds_fn=lambda: 0, busy_fn=lambda: False,
        deliver_fn=lambda text, speak=True: None,
        generate_fn=lambda hint: "Warm custom line.",
        clock=lambda: WED_1400,
    )
    assert runner._wording("check", 600) == "Warm custom line."

    runner2 = ProactiveRunner(
        idle_seconds_fn=lambda: 0, busy_fn=lambda: False,
        deliver_fn=lambda text, speak=True: None,
        generate_fn=None,
        clock=lambda: WED_1400,
    )
    text = runner2._wording("check", 600)
    assert text in runner2._messages


def test_parse_windows_ranges_and_aliases():
    windows = _parse_windows("mon-fri 09:00-17:00, sat-sun 06:00-11:00")
    assert len(windows) == 2
    days, start, end = windows[0]
    assert days == {0, 1, 2, 3, 4}
    assert (start, end) == (540, 1020)
    overnight = _parse_windows("22:00-06:00")
    assert overnight[0][1] == 22 * 60 and overnight[0][2] == 6 * 60


def test_in_quiet_window_overnight():
    windows = _parse_windows("22:00-06:00")
    assert in_quiet_window(datetime(2026, 12, 30, 23, 30), windows) is True
    assert in_quiet_window(datetime(2026, 12, 31, 2, 0), windows) is True
    assert in_quiet_window(datetime(2026, 12, 30, 12, 0), windows) is False
