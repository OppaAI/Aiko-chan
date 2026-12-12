#!/bin/bash
# Aiko-chan app launcher. Backend services are managed by systemd
# (llm-router, miotts, laya-conscience); this script only waits for them
# and starts Aiko. No Needle playground servers here: Aiko spawns its
# local workers itself.
#
# Usage:
#   ./launch.sh                 # auto-create/attach tmux session "aiko" and run
#   ./launch.sh --no-tmux       # run in the current terminal
#   nohup ./launch.sh --no-tmux > logs/main.log 2>&1 &
set -u

export PATH="$HOME/.local/bin:$PATH"
SCRIPT="$(readlink -f "${BASH_SOURCE[0]}")"
BASE="$(cd "$(dirname "$SCRIPT")" && pwd)"

# Stable session key for Aiko's WebUI/bridge; regenerate only if missing.
if [ -z "${SECRET_KEY:-}" ] && [ -f "$HOME/.aiko/aiko_web_secret" ]; then
  export SECRET_KEY="$(cat "$HOME/.aiko/aiko_web_secret")"
fi

# Run inside a persistent tmux session unless already in tmux or explicitly disabled.
if [ -z "${TMUX:-}" ] && [ "${1:-}" != "--no-tmux" ] && [ -t 0 ] && command -v tmux >/dev/null 2>&1; then
  exec tmux new-session -A -s aiko -c "$BASE" "$SCRIPT --no-tmux"
fi
if [ "${1:-}" = "--no-tmux" ]; then
  shift
fi

cd "$BASE" || exit 1

log() { printf '[launch %s] %s\n' "$(date '+%H:%M:%S')" "$*"; }

wait_port() {
  local port=$1 limit=${2:-120} i=0
  while [ "$i" -lt "$limit" ]; do
    if ss -ltn "sport = :$port" 2>/dev/null | grep -q LISTEN; then return 0; fi
    sleep 1; i=$((i + 1))
  done
  log "TIMEOUT: port $port not listening after ${limit}s"
  return 1
}

wait_http() {
  local url=$1 limit=${2:-60} i=0
  while [ "$i" -lt "$limit" ]; do
    if curl -sf --max-time 2 "$url" >/dev/null 2>&1; then return 0; fi
    sleep 1; i=$((i + 1))
  done
  log "TIMEOUT: HTTP $url not ready after ${limit}s"
  return 1
}

# The systemd units are enabled; if they somehow aren't up, say so clearly.
wait_port 9934 180 || { log "ERROR: LLM router is not up. Check: systemctl status llm-router.service"; exit 1; }
wait_port 18089 60 || log "warning: MioTTS is not up; TTS may be unavailable"
wait_http http://127.0.0.1:18089/health 60 || log "warning: MioTTS /health not ready"
wait_port 8093 60 || log "warning: Laya is not up; Aiko will use the lexical fallback"

# Start the Hermes bridge/proxy. They are independent of Aiko's launcher;
# the proxy holds the OppaAI session and exposes :8792 for Hermes, while the
# bridge exposes the aiko_chat MCP tool on :8791.
start_hermes_services() {
  if command -v tmux >/dev/null 2>&1; then
    tmux kill-session -t aiko-openai 2>/dev/null || true
    tmux new-session -d -s aiko-openai "cd '$BASE' && .venv/bin/python aiko_openai_proxy.py 2>&1 | tee -a /tmp/aiko_openai_proxy.log"
    tmux kill-session -t aiko-bridge 2>/dev/null || true
    tmux new-session -d -s aiko-bridge "cd '$BASE' && .venv/bin/python aiko_bridge.py 2>&1 | tee -a /tmp/aiko_bridge.log"
  else
    pkill -f "$BASE/aiko_openai_proxy.py" 2>/dev/null || true
    pkill -f "$BASE/aiko_bridge.py" 2>/dev/null || true
    nohup "$BASE/.venv/bin/python" "$BASE/aiko_openai_proxy.py" >> /tmp/aiko_openai_proxy.log 2>&1 &
    nohup "$BASE/.venv/bin/python" "$BASE/aiko_bridge.py" >> /tmp/aiko_bridge.log 2>&1 &
  fi
}

# Stop the Hermes bridge/proxy when this launcher exits (e.g. Ctrl-C in the
# aiko tmux pane), so they never outlive the WebUI they connect to.
cleanup_hermes_services() {
  if command -v tmux >/dev/null 2>&1; then
    tmux kill-session -t aiko-openai 2>/dev/null || true
    tmux kill-session -t aiko-bridge 2>/dev/null || true
  fi
  pkill -f "$BASE/aiko_openai_proxy.py" 2>/dev/null || true
  pkill -f "$BASE/aiko_bridge.py" 2>/dev/null || true
}
trap cleanup_hermes_services EXIT

start_hermes_services
wait_port 8792 30 || log "warning: Hermes proxy :8792 not listening yet"
wait_port 8791 30 || log "warning: Hermes bridge :8791 not listening yet"
log "started Hermes proxy/bridge (tmux: aiko-openai, aiko-bridge)"
log "starting Aiko: uv run main.py"
uv run main.py
status=$?
log "Aiko exited with status $status"
exit $status