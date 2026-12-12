#!/usr/bin/env python3
"""MCP bridge to Aiko's WebUI /ws session.

Exposes one tool, aiko_chat(message), which forwards a message to Aiko's
normal harness and returns her final text. The bridge keeps one Aiko session
alive so her short-term context/memory carries between Hermes turns.
"""
import asyncio
import json
import os
import sys
import time
import ssl
import urllib.request
from pathlib import Path

AIKO_DIR = Path("/home/oppa-ai/Aiko-chan")
sys.path.insert(0, str(AIKO_DIR))

SECRET_FILE = Path("/home/oppa-ai/.aiko/aiko_web_secret")
if SECRET_FILE.exists():
    os.environ["SECRET_KEY"] = SECRET_FILE.read_text(encoding="utf-8").strip()

from interface.webui import auth  # noqa: E402
from mcp.server.mcpserver import MCPServer  # noqa: E402
import websockets  # noqa: E402

WS_URL = "wss://127.0.0.1:8787/ws"
SSL_CONTEXT = ssl._create_unverified_context()
RUNTIME_USER = "OppaAI"
GITHUB_USER_ID = "205369547"
IDLE_TIMEOUT = 5.0
TOTAL_TIMEOUT = 120.0


TOOL_SESSION_FILE = Path("/home/oppa-ai/.aiko/aiko_tool_session")


def _cookie_for_session() -> str:
    sid = None
    if TOOL_SESSION_FILE.exists():
        candidate = TOOL_SESSION_FILE.read_text(encoding="utf-8").strip()
        entry = auth.sessions.get(candidate)
        if entry and entry.get("user_id") == RUNTIME_USER:
            sid = candidate
    if sid is None:
        raise RuntimeError(
            "No fixed OppaAI tool session available; log in/restart Aiko so the session is loaded"
        )
    cookie = auth.signer.dumps(sid)
    # Make sure the bridge session can use /ws (normally already accepted).
    req = urllib.request.Request(
        "http://127.0.0.1:8787/api/auth/accept-terms",
        data=b'{"accepted": true}',
        headers={"Content-Type": "application/json", "Cookie": f"session_id={cookie}"},
        method="POST",
    )
    try:
        urllib.request.urlopen(req, timeout=5).read()
    except Exception:
        pass
    return cookie


class Aiko:
    def __init__(self) -> None:
        self.ws = None
        self.lock = asyncio.Lock()

    async def _connect(self) -> None:
        cookie = _cookie_for_session()
        print(f"[bridge] connecting to {WS_URL}", flush=True)
        self.ws = await websockets.connect(
            WS_URL,
            additional_headers={"Cookie": f"session_id={cookie}"},
            ssl=SSL_CONTEXT,
            open_timeout=10,
            ping_interval=20,
            ping_timeout=20,
            max_size=None,
        )
        # Consume initial boot/status frames; the next user_input starts the turn.
        deadline = time.time() + 3
        while time.time() < deadline:
            try:
                raw = await asyncio.wait_for(self.ws.recv(), timeout=0.5)
            except asyncio.TimeoutError:
                continue
            except Exception:
                raise
            if isinstance(raw, (bytes, bytearray)):
                continue
            try:
                msg = json.loads(raw)
            except Exception:
                continue
            if msg.get("type") in {"phase", "status_finish", "step", "vitals"}:
                continue
            # If anything else arrives, leave it; the next read loop will see it.

    async def _drop(self) -> None:
        if self.ws is not None:
            try:
                await self.ws.close()
            except Exception:
                pass
            self.ws = None

    async def ask(self, message: str) -> str:
        async with self.lock:
            if self.ws is None:
                await self._connect()
            else:
                try:
                    await self.ws.ping()
                except Exception:
                    await self._drop()
                    await self._connect()

            print(f"[bridge] ask start: {message[:80]!r}", flush=True)
            await self.ws.send(json.dumps({"type": "user_input", "text": message}))
            chunks: list[str] = []
            last = time.time()
            started = last
            saw_commit = False

            while time.time() - started < TOTAL_TIMEOUT:
                if saw_commit and (time.time() - last) >= IDLE_TIMEOUT:
                    break
                try:
                    raw = await asyncio.wait_for(self.ws.recv(), timeout=1.0)
                except asyncio.TimeoutError:
                    if saw_commit and (time.time() - last) >= IDLE_TIMEOUT:
                        break
                    continue
                except Exception:
                    await self._drop()
                    raise

                if isinstance(raw, (bytes, bytearray)):
                    continue
                try:
                    msg = json.loads(raw)
                except Exception:
                    continue

                kind = msg.get("type")
                if kind == "token":
                    text = msg.get("text")
                    if text:
                        chunks.append(str(text))
                        last = time.time()
                elif kind == "commit":
                    saw_commit = True
                    last = time.time()
                    print(f"[bridge] commit at {len(''.join(chunks))} chars", flush=True)
                elif kind == "chat":
                    sender = str(msg.get("sender", ""))
                    text = str(msg.get("text", ""))
                    if sender in {"aiko", "ai"} and not chunks:
                        chunks.append(text)
                elif kind in {"error", "busy"}:
                    # Keep going; a busy notice may be followed by the real turn.
                    pass

            print(f"[bridge] done: {len(''.join(chunks))} chars", flush=True)
            if not chunks:
                raise RuntimeError("Aiko returned no text (no tokens/final chat message)")
            return "".join(chunks).strip()


bridge = Aiko()
server = MCPServer("Aiko Bridge")


@server.tool(name="aiko_chat", description="Ask Aiko using her full WebUI harness and memory. Returns her reply.")
async def aiko_chat(message: str) -> str:
    try:
        return await bridge.ask(message)
    except Exception:
        import traceback
        traceback.print_exc()
        raise


if __name__ == "__main__":
    asyncio.run(server.run_streamable_http_async(host="0.0.0.0", port=8791, streamable_http_path="/mcp"))