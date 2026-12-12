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
wait_port 8080 180 || { log "ERROR: LLM router is not up. Check: systemctl status llm-router.service"; exit 1; }
wait_port 18089 60 || log "warning: MioTTS is not up; TTS may be unavailable"
wait_http http://127.0.0.1:18089/health 60 || log "warning: MioTTS /health not ready"
wait_port 8093 60 || log "warning: Laya is not up; Aiko will use the lexical fallback"

log "starting Aiko: uv run main.py"
exec uv run main.py