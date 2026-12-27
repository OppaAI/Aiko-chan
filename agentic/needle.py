"""Optional adapter for a local Needle 3 structured tool-calling server.

Needle is deliberately a *worker*, not an authority: callers must validate and
execute its proposed calls through Aiko's existing registry and approval gates.
"""
from __future__ import annotations

import json
import logging as _logging
import math
import atexit
import queue
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen


log = _logging.getLogger("aiko.needle")

_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_NEEDLE_WEIGHTS = str(_ROOT / "models" / "needle3.cact")
DEFAULT_NEEDLE_WORKER = str(Path(__file__).with_name("needle_worker.py"))
_LOCAL_NEEDLE_CLIENTS: dict[tuple, "LocalNeedleClient"] = {}
_CLIENT_LOCK = threading.Lock()


class NeedleError(RuntimeError):
    """Needle returned an unusable response or its local service was unavailable."""


class NeedleLowConfidence(NeedleError):
    """Needle's calibrated confidence is below the configured action threshold."""


@dataclass(frozen=True)
class NeedleCall:
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class NeedleResponse:
    kind: str
    calls: tuple[NeedleCall, ...]
    confidence: float | None
    reasoning: str
    content: str


def needle_tools(openai_tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert Aiko's OpenAI function schemas into Needle's schema contract."""
    converted: list[dict[str, Any]] = []
    for entry in openai_tools:
        function = entry.get("function", {}) if isinstance(entry, dict) else {}
        name = function.get("name")
        if not isinstance(name, str) or not name:
            continue
        parameters = function.get("parameters")
        converted.append({
            "name": name,
            "description": str(function.get("description") or ""),
            "parameters": parameters if isinstance(parameters, dict) else {"type": "object", "properties": {}},
        })
    return converted


class NeedleClient:
    """Small synchronous client for Needle 3's local ``POST /complete`` server.

    Served via ``needle playground --weights <name.cact> --port <port>``.
    The playground contract takes tools per request (``query`` + ``tools``);
    ``input`` is also sent for backward compatibility with Needle 2 servers.
    """

    def __init__(self, base_url: str, *, timeout: float = 15.0, confidence_threshold: float = 0.85):
        self.url = f"{base_url.rstrip('/')}/complete"
        self.timeout = timeout
        self.confidence_threshold = confidence_threshold

    def complete(self, prompt: str, tools: list[dict[str, Any]]) -> NeedleResponse:
        # Needle 3's playground server takes the tool catalogue per request.
        # ``input`` is kept so a lingering Needle 2 server still understands us.
        needle_schemas = needle_tools(tools)
        payload = json.dumps({"input": prompt, "query": prompt, "tools": needle_schemas}).encode("utf-8")
        request = Request(self.url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urlopen(request, timeout=self.timeout) as response:
                raw = json.loads(response.read().decode("utf-8"))
        except (OSError, URLError, ValueError) as exc:
            raise NeedleError(f"Needle request failed: {exc}") from exc
        allowed_names = {tool["name"] for tool in needle_schemas}
        return self._parse(raw, allowed_names)

    def _parse(self, raw: Any, allowed_names: set[str]) -> NeedleResponse:
        if not isinstance(raw, dict):
            raise NeedleError("Needle response was not a JSON object")
        if raw.get("success") is False:
            raise NeedleError(str(raw.get("error") or raw.get("error_code") or "Needle reported failure"))

        confidence_value = raw.get("confidence")
        if confidence_value is not None and type(confidence_value) not in (int, float):
            raise NeedleError("Needle confidence must be numeric")
        try:
            confidence = float(confidence_value) if isinstance(confidence_value, (int, float)) else None
        except OverflowError as exc:
            raise NeedleError("Needle confidence must be finite") from exc
        if confidence is not None and not math.isfinite(confidence):
            raise NeedleError("Needle confidence must be finite")
        if confidence is not None and not 0 <= confidence <= 1:
            raise NeedleError("Needle confidence outside [0, 1]")
        if confidence is None:
            # Needle 3 reports confidence as None for tuned (.cact) weights —
            # the confidence head is not updated by fine-tuning, so gating is
            # skipped and the caller accepts the proposal on validation alone.
            log.debug("Needle confidence is None (tuned weights); skipping threshold gate")
        elif confidence < self.confidence_threshold:
            raise NeedleLowConfidence(
                f"Needle confidence {confidence:.2f} is below threshold {self.confidence_threshold:.2f}"
            )

        calls: list[NeedleCall] = []
        proposed = raw.get("function_calls")
        if proposed is not None and not isinstance(proposed, list):
            raise NeedleError("Needle function calls must be a list")
        for item in proposed or []:
            if not isinstance(item, dict) or not isinstance(item.get("name"), str):
                raise NeedleError("Needle returned an invalid function call")
            if item["name"] not in allowed_names:
                raise NeedleError(f"Needle selected a tool outside Aiko's allowed subset: {item['name']}")
            arguments = item.get("arguments", {})
            if not isinstance(arguments, dict):
                raise NeedleError(f"Needle arguments for {item['name']} were not an object")
            calls.append(NeedleCall(item["name"], arguments))

        kind = str(raw.get("type") or "call")
        content = next(
            (str(raw[key]) for key in ("response", "content", "answer", "text") if isinstance(raw.get(key), str)),
            "",
        )
        return NeedleResponse(
            kind=kind,
            calls=tuple(calls),
            confidence=confidence,
            reasoning=str(raw.get("reasoning") or ""),
            content=content,
        )


class LocalNeedleClient(NeedleClient):
    """Needle client backed by persistent worker subprocesses.

    One worker process per (base_url, weights, script) key. Each worker owns a
    Needle engine, so its calls are serialized inside that process; different
    workers run in parallel. The worker uses Needle.complete() only, which
    proposes calls -- it never executes them.
    """

    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = 15.0,
        confidence_threshold: float = 0.85,
        weights: str | None = None,
        worker_script: str | None = None,
    ) -> None:
        super().__init__(base_url, timeout=timeout, confidence_threshold=confidence_threshold)
        self.weights = str(_ROOT / Path(weights or DEFAULT_NEEDLE_WEIGHTS).expanduser())
        self.worker_script = worker_script or DEFAULT_NEEDLE_WORKER
        self._proc: subprocess.Popen[str] | None = None
        self._queue: queue.Queue[str] = queue.Queue()
        self._stderr_lines: list[str] = []
        self._lock = threading.Lock()

    def _ensure_worker(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        self._stop_process()
        self._proc = subprocess.Popen(
            [sys.executable, self.worker_script, "--weights", self.weights],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._queue = queue.Queue()
        self._stderr_lines = []
        # Reader threads must only touch the streams and queue they
        # started with. A late EOF must never poison a new process.
        threading.Thread(target=self._read_stdout, args=(self._proc.stdout, self._queue), daemon=True).start()
        threading.Thread(target=self._read_stderr, args=(self._proc.stderr, self._stderr_lines), daemon=True).start()

    @staticmethod
    def _read_stdout(stream, responses) -> None:
        try:
            with stream:
                for line in stream:
                    responses.put(line)
        finally:
            responses.put("")  # Wake waiters on EOF, even after a native crash.

    @staticmethod
    def _read_stderr(stream, errors) -> None:
        with stream:
            for line in stream:
                errors.append(line.rstrip()[:500])
                if len(errors) > 100:
                    del errors[0]

    def _stop_process(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except Exception:
            pass
        try:
            proc.terminate()
            proc.wait(timeout=2)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=2)
            except Exception:
                pass

    def close(self) -> None:
        with self._lock:
            self._stop_process()

    def _read_response(self) -> Any:
        try:
            line = self._queue.get(timeout=self.timeout)
        except queue.Empty as exc:
            self._stop_process()
            raise NeedleError(f"Needle worker timed out after {self.timeout:g}s") from exc
        if not line.strip():
            self._stop_process()
            raise NeedleError("Needle worker closed the connection")
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            self._stop_process()
            raise NeedleError(f"invalid Needle worker response: {exc}") from exc
        if not isinstance(msg, dict) or ("response" not in msg and msg.get("ok")):
            self._stop_process()
            raise NeedleError("Unexpected Needle worker reply")
        if msg.get("ok") is not True:
            raise NeedleError(str(msg.get("error") or "Needle worker failed"))
        return msg["response"]

    def complete(self, prompt: str, tools: list[dict[str, Any]]) -> NeedleResponse:
        with self._lock:
            try:
                self._ensure_worker()
            except OSError as exc:
                raise NeedleError(f"Needle worker failed to start: {exc}") from exc
            schemas = needle_tools(tools)
            payload = json.dumps(
                {"prompt": prompt, "schemas": schemas},
                ensure_ascii=False, separators=(",", ":"),
            ) + "\n"
            try:
                assert self._proc is not None and self._proc.stdin is not None
                self._proc.stdin.write(payload)
                self._proc.stdin.flush()
            except (BrokenPipeError, OSError) as exc:
                self._stop_process()
                raise NeedleError(f"Needle worker unavailable: {exc}") from exc
            raw = self._read_response()
            allowed_names = {tool["name"] for tool in schemas}
            return self._parse(raw, allowed_names)


def get_local_client(
    base_url: str,
    *,
    timeout: float = 15.0,
    confidence_threshold: float = 0.85,
    weights: str | None = None,
    worker_script: str | None = None,
) -> LocalNeedleClient:
    key = (
        base_url,
        weights or DEFAULT_NEEDLE_WEIGHTS,
        worker_script or DEFAULT_NEEDLE_WORKER,
        timeout, confidence_threshold,
    )
    with _CLIENT_LOCK:
        client = _LOCAL_NEEDLE_CLIENTS.get(key)
        if client is None:
            client = LocalNeedleClient(
                base_url,
                timeout=timeout,
                confidence_threshold=confidence_threshold,
                weights=weights,
                worker_script=worker_script,
            )
            _LOCAL_NEEDLE_CLIENTS[key] = client
        return client


def close_local_clients() -> None:
    with _CLIENT_LOCK:
        clients = list(_LOCAL_NEEDLE_CLIENTS.values())
        _LOCAL_NEEDLE_CLIENTS.clear()
    for client in clients:
        try:
            client.close()
        except Exception:
            pass


atexit.register(close_local_clients)
