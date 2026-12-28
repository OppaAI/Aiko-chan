"""Interoception: Aiko's felt sense of her own hardware.

Reads the Jetson's body signals — thermals, RAM/swap pressure, load, power
mode, disk — and condenses them into one cached "body line" injected into the
volatile prompt tail (cognition/think.py). It is the hardware analogue of
hunger or tiredness: a bounded, no-LLM, no-thread read that biases how Aiko
paces herself (lighter tools, shorter replies) under strain.

This is simulation, and the persona already says so: never claim literal
sensation (persona/SOUL.md — "models moods and a sense of self in software").
"""
from __future__ import annotations

import glob
import json
import time
from pathlib import Path

from system.log import get_logger

log = get_logger(__name__)

_CACHE_TTL = 10.0
_cache: tuple[float, dict] = (0.0, {})


def _read() -> dict:
    """One bounded pass over kernel/psutil signals. Fail-soft per signal."""
    state: dict = {}
    try:
        import psutil

        vm = psutil.virtual_memory()
        state["ram_percent"] = round(float(vm.percent), 1)
        swap = psutil.swap_memory()
        state["swap_gb"] = round(swap.used / (1024 ** 3), 2)
        state["load1"] = round(float(state.get("load1", 0) or 0), 2)
        try:
            state["load1"] = round(os_getloadavg(), 2)
        except (AttributeError, OSError):
            pass
    except Exception:
        return {}
    try:
        temps = []
        for path in glob.glob("/sys/class/thermal/thermal_zone*/temp"):
            try:
                value = int(Path(path).read_text().strip())
                if value > 0:
                    temps.append(value / 1000.0)
            except (OSError, ValueError):
                continue
        if temps:
            state["temp_c"] = round(max(temps), 1)
    except Exception:
        pass
    try:
        status = Path("/var/lib/nvpmodel/status").read_text().strip()
        # Some JetPack builds expose "pmode:0002" rather than a name; only a
        # human-readable mode name is worth a prompt token.
        first = status.splitlines()[0].strip() if status else ""
        if first and not first.lower().startswith("pmode:"):
            state["power_mode"] = first
    except OSError:
        pass
    return state


def os_getloadavg() -> float:
    import os as _os

    return _os.getloadavg()[0]


def _feeling(state: dict) -> tuple[str, str]:
    """Map telemetry to a (state, guidance) pair. Kept deliberately coarse."""
    temp = state.get("temp_c", 0.0)
    ram = state.get("ram_percent", 0.0)
    swap = state.get("swap_gb", 0.0)
    load1 = state.get("load1", 0.0)

    if temp >= 85 or ram >= 97:
        return "overheating", "You feel seriously strained. Keep replies very short, avoid heavy tools, and prefer reading over generating."
    if temp >= 72:
        return "hot", "You feel hot. Favour short replies and skip heavyweight work until things cool down."
    if ram >= 92 or swap >= 2.0:
        return "strained", "You feel strained (memory pressure). Be economical: short replies, no unnecessary tool fan-out."
    if load1 >= 4.0:
        return "busy", "You feel busy. One thing at a time; keep responses compact."
    if ram >= 80:
        return "aware", "You feel slightly full in memory. Stay tidy and avoid spawning extra processes."
    return "calm", "You feel physically calm. No hardware constraints to worry about right now."


def body_state() -> dict:
    """Cached body snapshot + feeling. Safe to call every turn."""
    global _cache
    stamp, cached = _cache
    now = time.monotonic()
    if cached and now - stamp < _CACHE_TTL:
        return cached
    state = _read()
    if not state:
        _cache = (now, {})
        return {}
    feeling, guidance = _feeling(state)
    snapshot = {**state, "feeling": feeling, "guidance": guidance}
    _cache = (now, snapshot)
    return snapshot


def body_line() -> str:
    """One prompt line describing the felt body. Empty when telemetry is off."""
    state = body_state()
    if not state:
        return ""
    parts = []
    if state.get("temp_c") is not None:
        parts.append(f"{state['temp_c']}°C")
    ram_bits = []
    if state.get("ram_percent") is not None:
        ram_bits.append(f"RAM {state['ram_percent']}%")
    if state.get("swap_gb"):
        ram_bits.append(f"{state['swap_gb']}GB swap")
    if ram_bits:
        parts.append(", ".join(ram_bits))
    if state.get("load1") is not None:
        parts.append(f"load {state['load1']}")
    if state.get("power_mode"):
        parts.append(f"{state['power_mode']}")
    if not parts:
        return ""
    return (
        "Body sense (simulated, from real Jetson telemetry: "
        + ", ".join(parts)
        + f") — {state['guidance']}"
    )


def body_json() -> str:
    """Compact JSON for vitals/health surfaces (system/health.py style)."""
    return json.dumps(body_state(), ensure_ascii=False)
