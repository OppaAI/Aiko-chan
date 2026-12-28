"""Computer-use toolkit for Aiko on the Jetson desktop.

Observation is read-only (status, screenshot); actuation (click, type, key)
always requires interactive approval (needs_approval=True), matching the
protection boundaries in config/tools.yaml. Headless boots — SSH sessions,
server restarts — have no graphical session: every tool then returns a clear,
non-fatal error instead of guessing.

Supported sessions:
  X11      — xdotool for actuation, scrot or ImageMagick import for captures
  Wayland  — grim for captures, wtype for typing; clicks need ydotool (uinput),
             reported as unavailable when it is missing
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from system.log import get_logger
from agentic.registry import tool

log = get_logger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCREENSHOT_DIR = REPO_ROOT / "data" / "screenshots"
_CMD_TIMEOUT = 15.0


def json_block(tool_name: str, payload: dict) -> str:
    return json.dumps({"tool": tool_name, **payload}, ensure_ascii=False, default=str)


def _which(name: str) -> str | None:
    """Helper lookup seam (tests monkeypatch this instead of shutil)."""
    return shutil.which(name)


def _run(cmd: list[str], *, env: dict | None = None, timeout: float = _CMD_TIMEOUT) -> tuple[int, str, str]:
    """Execute a helper command. Module-level seam: tests monkeypatch this."""
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, check=False, env=env,
        )
        return result.returncode, result.stdout or "", result.stderr or ""
    except FileNotFoundError:
        return 127, "", f"{cmd[0]} not installed"
    except subprocess.TimeoutExpired:
        return 124, "", f"{cmd[0]} timed out"
    except Exception as exc:
        return 1, "", str(exc)[:200]


def _detect_session() -> dict:
    """Find the graphical session of this user, if any.

    Aiko usually runs without DISPLAY set (started before login), so probe
    the well-known sockets instead of trusting the environment alone.
    """
    uid = os.getuid()
    runtime_dir = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{uid}"

    wayland = os.environ.get("WAYLAND_DISPLAY")
    if not wayland:
        try:
            candidates = sorted(Path(runtime_dir).glob("wayland-*"))
            wayland = candidates[0].name if candidates else ""
        except OSError:
            wayland = ""
    if wayland:
        return {"kind": "wayland", "display": wayland, "runtime_dir": runtime_dir}

    display = os.environ.get("DISPLAY")
    if not display:
        try:
            sockets = sorted(Path("/tmp/.X11-unix").glob("X*"))
            display = f":{sockets[0].name[1:]}" if sockets else ""
        except OSError:
            display = ""
    if display:
        return {"kind": "x11", "display": display, "runtime_dir": runtime_dir}

    return {
        "kind": None,
        "display": "",
        "reason": "no graphical session: no WAYLAND_DISPLAY/wayland socket and no X11 display",
    }


def _session_env(session: dict) -> dict | None:
    if session.get("kind") == "x11":
        env = dict(os.environ)
        env["DISPLAY"] = session["display"]
        return env
    if session.get("kind") == "wayland":
        env = dict(os.environ)
        env.setdefault("XDG_RUNTIME_DIR", session.get("runtime_dir", ""))
        env["WAYLAND_DISPLAY"] = session["display"]
        return env
    return None


def _headless_error() -> str:
    session = _detect_session()
    return json_block(
        "computer_use",
        {
            "ok": False,
            "error": session.get("reason", "no graphical session available"),
            "hint": "computer use needs a desktop login on the Jetson (X11 or Wayland).",
        },
    )


@tool(
    "computer_status",
    "Report the graphical session (X11/Wayland/headless) and which computer-use helpers are installed.",
    props={},
    domain="computer",
    scope="local",
)
def computer_status() -> str:
    session = _detect_session()
    helpers = {
        name: bool(_which(name))
        for name in ("xdotool", "scrot", "import", "grim", "wtype", "ydotool")
    }
    return json_block(
        "computer_status",
        {"ok": True, "session": session, "helpers": helpers},
    )


@tool(
    "computer_screenshot",
    "Capture the Jetson desktop to data/screenshots/ and return the file path (read-only).",
    props={},
    domain="computer",
    scope="local",
)
def computer_screenshot() -> str:
    session = _detect_session()
    if session["kind"] is None:
        return _headless_error()
    env = _session_env(session)
    try:
        SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return json_block("computer_screenshot", {"ok": False, "error": f"cannot create screenshot dir: {exc}"})
    path = SCREENSHOT_DIR / f"desktop-{time.strftime('%Y%m%d-%H%M%S')}.png"

    if session["kind"] == "wayland":
        if not _which("grim"):
            return json_block("computer_screenshot", {"ok": False, "error": "grim not installed (Wayland capture)", "hint": "sudo apt install grim"})
        rc, out, err = _run(["grim", str(path)], env=env)
    else:
        if _which("scrot"):
            rc, out, err = _run(["scrot", "-o", str(path)], env=env)
        elif _which("import"):
            rc, out, err = _run(["import", "-window", "root", str(path)], env=env)
        else:
            return json_block("computer_screenshot", {"ok": False, "error": "neither scrot nor import installed (X11 capture)", "hint": "sudo apt install scrot"})
    if rc != 0:
        return json_block("computer_screenshot", {"ok": False, "error": (err or out or f"exit {rc}")[:300]})
    size = path.stat().st_size if path.exists() else 0
    return json_block(
        "computer_screenshot",
        {"ok": True, "path": str(path), "bytes": size, "session": session["kind"]},
    )


@tool(
    "computer_click",
    "Move the mouse to (x,y) and click. Requires interactive approval. X11 only for now.",
    props={
        "x": {"type": "integer", "description": "pixel x"},
        "y": {"type": "integer", "description": "pixel y"},
        "button": {"type": "string", "description": "left (default), right, or middle"},
    },
    required=["x", "y"],
    domain="computer",
    scope="local",
    needs_approval=True,
)
def computer_click(x: int = 0, y: int = 0, button: str = "left") -> str:
    session = _detect_session()
    if session["kind"] is None:
        return _headless_error()
    button_map = {"left": 1, "middle": 2, "right": 3}
    btn = button_map.get(str(button).strip().lower(), 1)
    env = _session_env(session)
    if session["kind"] == "x11":
        if not _which("xdotool"):
            return json_block("computer_click", {"ok": False, "error": "xdotool not installed", "hint": "sudo apt install xdotool"})
        rc, out, err = _run(["xdotool", "mousemove", str(int(x)), str(int(y)), "click", str(btn)], env=env)
    else:
        if not _which("ydotool"):
            return json_block(
                "computer_click",
                {"ok": False, "error": "Wayland clicks need ydotool (uinput daemon)", "hint": "sudo apt install ydotool && sudo systemctl enable --now ydotoold"},
            )
        code = {1: 0x00, 2: 0x01, 3: 0x02}[btn]
        rc, out, err = _run(["ydotool", "click", f"0x{code | 0x40:02X}"], env=env)
    if rc != 0:
        return json_block("computer_click", {"ok": False, "error": (err or out or f"exit {rc}")[:300]})
    return json_block("computer_click", {"ok": True, "x": int(x), "y": int(y), "button": button})


@tool(
    "computer_type",
    "Type text into the focused window. Requires interactive approval.",
    props={"text": {"type": "string", "description": "text to type"}},
    required=["text"],
    domain="computer",
    scope="local",
    needs_approval=True,
)
def computer_type(text: str = "") -> str:
    session = _detect_session()
    if session["kind"] is None:
        return _headless_error()
    if not text:
        return json_block("computer_type", {"ok": False, "error": "empty text"})
    env = _session_env(session)
    if session["kind"] == "x11":
        if not _which("xdotool"):
            return json_block("computer_type", {"ok": False, "error": "xdotool not installed", "hint": "sudo apt install xdotool"})
        rc, out, err = _run(["xdotool", "type", "--delay", "25", "--", str(text)[:2000]], env=env)
    else:
        if not _which("wtype"):
            return json_block("computer_type", {"ok": False, "error": "wtype not installed (Wayland typing)", "hint": "sudo apt install wtype"})
        rc, out, err = _run(["wtype", "--", str(text)[:2000]], env=env)
    if rc != 0:
        return json_block("computer_type", {"ok": False, "error": (err or out or f"exit {rc}")[:300]})
    return json_block("computer_type", {"ok": True, "chars": len(text)})


@tool(
    "computer_key",
    "Press a key or combo (e.g. Return, alt+F4, ctrl+c). Requires interactive approval.",
    props={"key": {"type": "string", "description": "key name, xdotool syntax on X11"}},
    required=["key"],
    domain="computer",
    scope="local",
    needs_approval=True,
)
def computer_key(key: str = "") -> str:
    session = _detect_session()
    if session["kind"] is None:
        return _headless_error()
    if not key:
        return json_block("computer_key", {"ok": False, "error": "empty key"})
    env = _session_env(session)
    if session["kind"] == "x11":
        if not _which("xdotool"):
            return json_block("computer_key", {"ok": False, "error": "xdotool not installed", "hint": "sudo apt install xdotool"})
        rc, out, err = _run(["xdotool", "key", str(key)[:40]], env=env)
    else:
        if not _which("wtype"):
            return json_block("computer_key", {"ok": False, "error": "wtype not installed (Wayland keys)", "hint": "sudo apt install wtype"})
        rc, out, err = _run(["wtype", "-k", str(key)[:40]], env=env)
    if rc != 0:
        return json_block("computer_key", {"ok": False, "error": (err or out or f"exit {rc}")[:300]})
    return json_block("computer_key", {"ok": True, "key": key})
