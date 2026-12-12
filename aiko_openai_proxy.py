#!/usr/bin/env python3
"""OpenAI-compatible streaming proxy for Aiko.

Hermes sends /v1/chat/completions here. The proxy uses Aiko's real WebUI
WebSocket harness with its own dedicated OppaAI session and streams Aiko's
token events as SSE. It does not use the MCP bridge, so direct chat has its
own session/history and does not queue behind the aiko_chat tool.
"""
import asyncio
import json
import os
import ssl
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse
import websockets

AIKO_DIR = Path("/home/oppa-ai/Aiko-chan")
sys.path.insert(0, str(AIKO_DIR))

SECRET_FILE = Path("/home/oppa-ai/.aiko/aiko_web_secret")
if SECRET_FILE.exists():
    os.environ["SECRET_KEY"] = SECRET_FILE.read_text(encoding="utf-8").strip()

from interface.webui import auth  # noqa: E402

WS_URL = "wss://127.0.0.1:8787/ws"
SSL_CONTEXT = ssl._create_unverified_context()
MODEL = "aiko"
RUNTIME_USER = "OppaAI"
GITHUB_USER_ID = "205369547"
SESSION_FILE = Path("/home/oppa-ai/.aiko/aiko_proxy_session")
IDLE_GRACE = 2.0
TOTAL_TIMEOUT = 180.0
LOCK = asyncio.Lock()

app = FastAPI(title="Aiko OpenAI Proxy")


def _accept_terms(cookie: str) -> None:
    req = urllib.request.Request(
        "https://127.0.0.1:8787/api/auth/accept-terms",
        data=b'{"accepted": true}',
        headers={"Content-Type": "application/json", "Cookie": f"session_id={cookie}"},
        method="POST",
    )
    try:
        urllib.request.urlopen(req, timeout=5, context=SSL_CONTEXT).read()
    except Exception:
        pass


def _ensure_session() -> str:
    sid = None
    if SESSION_FILE.exists():
        candidate = SESSION_FILE.read_text(encoding="utf-8").strip()
        entry = auth.sessions.get(candidate)
        if entry and entry.get("user_id") == RUNTIME_USER and entry.get("accepted_terms"):
            sid = candidate
    if sid is None:
        raise RuntimeError(
            "No fixed OppaAI direct-chat session available; log in/restart Aiko so the session is loaded"
        )
    return sid


def _cookie() -> str:
    return auth.signer.dumps(_ensure_session())


async def _stream_tokens(message: str) -> AsyncIterator[str]:
    ws = await websockets.connect(
        WS_URL,
        additional_headers={"Cookie": f"session_id={_cookie()}"},
        ssl=SSL_CONTEXT,
        open_timeout=10,
        ping_interval=20,
        ping_timeout=20,
        max_size=None,
    )
    chunks: list[str] = []
    commit_at: float | None = None
    started = time.time()
    try:
        await ws.send(json.dumps({"type": "user_input", "text": message}))
        while time.time() - started < TOTAL_TIMEOUT:
            if commit_at is not None and (time.time() - commit_at) >= IDLE_GRACE:
                break
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=1.0)
            except asyncio.TimeoutError:
                continue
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
                    commit_at = None
                    yield str(text)
            elif kind == "commit":
                commit_at = time.time()
            elif kind == "chat":
                sender = str(msg.get("sender", ""))
                text = str(msg.get("text", ""))
                if sender in {"aiko", "ai"} and not chunks:
                    chunks.append(text)
                    yield text
    finally:
        try:
            await ws.close()
        except Exception:
            pass

    if not chunks:
        raise RuntimeError("Aiko returned no text")


def _chunk(cid: str, created: int, delta: dict, finish: str | None = None) -> str:
    return "data: " + json.dumps({
        "id": cid,
        "object": "chat.completion.chunk",
        "created": created,
        "model": MODEL,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }) + "\n\n"


async def _sse(message: str) -> AsyncIterator[str]:
    if LOCK.locked():
        yield "data: " + json.dumps({"error": {"message": "Aiko is busy", "type": "rate_limit_error"}}) + "\n\n"
        yield "data: [DONE]\n\n"
        return
    await LOCK.acquire()
    cid = f"chatcmpl-{int(time.time())}"
    created = int(time.time())
    try:
        yield _chunk(cid, created, {"role": "assistant", "content": ""})
        async for text in _stream_tokens(message):
            yield _chunk(cid, created, {"role": "assistant", "content": text})
        yield _chunk(cid, created, {}, "stop")
        yield "data: [DONE]\n\n"
    except Exception as exc:
        yield "data: " + json.dumps({"error": {"message": f"Aiko proxy error: {exc}", "type": "server_error"}}) + "\n\n"
        yield "data: [DONE]\n\n"
    finally:
        LOCK.release()


def _response(text: str) -> dict:
    return {
        "id": f"chatcmpl-{int(time.time())}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": MODEL,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": text},
            "finish_reason": "stop",
        }],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


def _text_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif hasattr(item, "text"):
                parts.append(str(item.text))
            elif isinstance(item, dict) and ("text" in item or item.get("type") == "text"):
                parts.append(str(item.get("text", "")))
        return " ".join(p for p in parts if p)
    return str(content)


@app.get("/health")
async def health():
    return {"status": "ok", "model": MODEL}


@app.get("/v1/models")
async def models():
    return {
        "object": "list",
        "data": [{
            "id": MODEL,
            "object": "model",
            "created": int(time.time()),
            "owned_by": "aiko",
        }],
    }


@app.post("/v1/chat/completions")
async def chat_completions(req: dict):
    messages = req.get("messages") or []
    user_messages = [m for m in messages if isinstance(m, dict) and m.get("role") == "user"]
    if not user_messages:
        return JSONResponse(
            {"error": {"message": "No user message in request", "type": "invalid_request_error"}},
            status_code=400,
        )

    text = _text_content(user_messages[-1].get("content")).strip()
    print(f"PROXY msgs={len(messages)} roles={[m.get('role') for m in messages]} last_user={text[:600]!r}", flush=True)
    if not text:
        return JSONResponse(
            {"error": {"message": "Empty user message", "type": "invalid_request_error"}},
            status_code=400,
        )

    if req.get("stream"):
        if LOCK.locked():
            return JSONResponse(
                {"error": {"message": "Aiko is busy", "type": "rate_limit_error"}},
                status_code=429,
            )
        return StreamingResponse(
            _sse(text),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    if LOCK.locked():
        return JSONResponse(
            {"error": {"message": "Aiko is busy", "type": "rate_limit_error"}},
            status_code=429,
        )
    await LOCK.acquire()
    try:
        chunks: list[str] = []
        async for piece in _stream_tokens(text):
            chunks.append(piece)
        return JSONResponse(_response("".join(chunks)))
    except Exception as exc:
        return JSONResponse(
            {"error": {"message": f"Aiko proxy error: {exc}", "type": "server_error"}},
            status_code=502,
        )
    finally:
        LOCK.release()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8792)