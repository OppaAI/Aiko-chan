#!/usr/bin/env bash
# Aiko-chan Jetson hardening — one-shot sudo script.
#
# Closes the exposure found in the 2026-12-27 security review:
#   1. SSH password authentication was still enabled (key-only policy instead).
#   2. llm-router.service (llama.cpp :9934, no auth) bound 0.0.0.0 — open to
#      the whole LAN. Aiko only ever talks to it over loopback.
#   3. No firewall: anything on the LAN could reach every listener.
#   4. (Advisory only) /var/run/docker.sock is root-equivalent; the code
#      sandbox needs it. Keep memberships minimal; consider rootless docker
#      or a socket proxy if Aiko ever runs untrusted third-party skills.
#
# The WebUI bind itself (WEBUI_BIND_HOST=127.0.0.1,tailscale in
# config/interface.yaml) is handled in-repo and needs only an Aiko restart.
#
# Usage:
#   sudo bash scripts/harden-jetson.sh                 # sshd + ufw
#   sudo bash scripts/harden-jetson.sh --restart-router  # also bounce :9934 now
#   sudo bash scripts/harden-jetson.sh --dry-run       # print actions only
set -Eeuo pipefail

APPLY_ROUTER=0
DRY_RUN=0
for arg in "$@"; do
  case "$arg" in
    --restart-router) APPLY_ROUTER=1 ;;
    --dry-run) DRY_RUN=1 ;;
    *) echo "unknown flag: $arg" >&2; exit 2 ;;
  esac
done

if [[ ${EUID} -ne 0 ]]; then
  echo "Run with sudo: sudo bash scripts/harden-jetson.sh" >&2
  exit 1
fi

run() {
  echo "+ $*"
  [[ ${DRY_RUN} -eq 1 ]] || "$@"
}

echo "== 1. SSH: key-only auth =="
SSHD_DIR=/etc/ssh/sshd_config.d
CONF=${SSHD_DIR}/60-aiko-hardening.conf
run mkdir -p "${SSHD_DIR}"
if [[ ${DRY_RUN} -eq 1 ]]; then
  echo "+ write ${CONF}: PasswordAuthentication no / KbdInteractiveAuthentication no / PermitRootLogin no"
else
  cat > "${CONF}" <<'EOF'
# Aiko-chan hardening (scripts/harden-jetson.sh): public-key auth only.
PasswordAuthentication no
KbdInteractiveAuthentication no
PermitRootLogin no
EOF
  chmod 644 "${CONF}"
fi
if command -v sshd >/dev/null 2>&1; then
  run sshd -t
fi
run systemctl reload ssh || run systemctl reload sshd || true
echo "   (Keep this SSH session open until you have verified a second login.)"

echo "== 2. ufw: deny LAN inbound, allow SSH + Tailscale =="
if ! command -v ufw >/dev/null 2>&1; then
  run apt-get update -q
  run apt-get install -y -q ufw
fi
run ufw default deny incoming
run ufw default allow outgoing
run ufw allow OpenSSH
run ufw allow in on tailscale0
run ufw --force enable
run ufw status verbose

echo "== 3. llm-router: loopback only =="
UNIT=/etc/systemd/system/llm-router.service
if [[ -f ${UNIT} ]] && grep -q -- '--host 0\.0\.0\.0' "${UNIT}"; then
  run cp -n "${UNIT}" "${UNIT}.bak-prehardening"
  run sed -i 's/--host 0\.0\.0\.0/--host 127.0.0.1/' "${UNIT}"
  run systemctl daemon-reload
  if [[ ${APPLY_ROUTER} -eq 1 ]]; then
    echo "   restarting llm-router now (in-flight LLM calls will drop once)"
    run systemctl restart llm-router.service
  else
    echo "   unit file updated; apply with:  sudo systemctl restart llm-router.service"
    echo "   (or rerun this script with --restart-router)"
  fi
else
  echo "   ${UNIT} already loopback-only or missing — nothing to do."
fi

echo "== 4. Advisory: docker.sock =="
echo "   /var/run/docker.sock is root-equivalent and used by the code sandbox."
echo "   Acceptable while only Aiko's own sandbox uses it; revisit if third-party"
echo "   skills are ever installed (rootless docker or a socket proxy then)."

echo
echo "Done. Restart Aiko next so the WebUI picks up WEBUI_BIND_HOST."
