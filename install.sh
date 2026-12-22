#!/usr/bin/env bash
# DeskWatch one-command installer for macOS and Linux.
#
# Turns the five manual steps (install uv, sync, setup, calibrate, start) into
# one. Everything up to calibration is automated; calibration needs you to draw
# your zones, so it is the one interactive step left at the end.
#
#     ./install.sh                # install + verify, then tell you what's next
#     ./install.sh --autostart    # also start at login (launchd / systemd)
#     ./install.sh --calibrate    # also launch calibration when done
#     ./install.sh --calibrate --autostart    # both, in that order
#
# It is safe to re-run: every step is idempotent. If DeskWatch is already
# running, --calibrate stops it first (calibration needs the camera to itself).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO"

OS="$(uname -s)"
AUTOSTART=0
CALIBRATE=0
for arg in "$@"; do
  case "$arg" in
    --autostart) AUTOSTART=1 ;;
    --calibrate) CALIBRATE=1 ;;
    -h|--help) grep '^#' "$0" | grep -v '^#!' | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

say() { printf '\n\033[1m==> %s\033[0m\n' "$1"; }

# 1. uv --------------------------------------------------------------------
if ! command -v uv >/dev/null 2>&1; then
  say "Installing uv (the Python package manager)"
  if command -v brew >/dev/null 2>&1 && [[ "$OS" == "Darwin" ]]; then
    brew install uv
  else
    curl -LsSf https://astral.sh/uv/install.sh | sh
    # shellcheck disable=SC1090
    [[ -f "$HOME/.local/bin/env" ]] && source "$HOME/.local/bin/env"
    export PATH="$HOME/.local/bin:$PATH"
  fi
fi
command -v uv >/dev/null 2>&1 || { echo "uv is still not on PATH; open a new shell and re-run." >&2; exit 1; }
echo "uv: $(command -v uv)"

# 2. dependencies (network: ~1-2 GB incl. torch, once) ---------------------
say "Installing dependencies (uv sync) — this downloads ~1-2 GB the first time"
uv sync

# 3. models (network: ~12 MB, pinned + SHA256-verified) --------------------
say "Downloading the AI models (uv run deskwatch setup)"
uv run --no-sync deskwatch setup

# 4. verify ----------------------------------------------------------------
say "Verifying the install (deskwatch doctor)"
uv run --no-sync deskwatch doctor --no-camera || true

# 5. optional: calibrate now ----------------------------------------------
# Before autostart on purpose: calibration needs the camera to itself, and the
# autostart step starts tracking straight away.
CALIBRATED=0
if [[ "$CALIBRATE" == "1" ]]; then
  say "Launching calibration — draw your zones in the browser"
  # Re-running this script while DeskWatch runs is allowed, and it would be
  # holding the camera: stop it first. Does nothing if it is not running.
  uv run --no-sync deskwatch stop || true
  if uv run --no-sync deskwatch calibrate; then
    CALIBRATED=1
  else
    echo "Calibration did not finish. You can run it later (see below)."
  fi
fi

# 6. optional: start at login — and right now ------------------------------
STARTED=0
if [[ "$AUTOSTART" == "1" ]]; then
  say "Setting up start-at-login"
  case "$OS" in
    Darwin) ./scripts/install_agent.sh; STARTED=1 ;;
    Linux)  ./scripts/install_agent_linux.sh; STARTED=1 ;;
    *) echo "no autostart installer for $OS; start it manually with 'uv run deskwatch start'." ;;
  esac
fi

printf '\n\033[32m✓ DeskWatch is installed.\033[0m\n'
if [[ "$STARTED" == "1" ]]; then
  cat <<EOF

It is running now and starts at every login.
  uv run deskwatch status   # what it sees right now
  uv run deskwatch stop     # stop it until the next login
EOF
  if [[ "$CALIBRATED" == "0" ]]; then
    cat <<EOF

Draw your zones once (calibration needs the camera to itself):
  uv run deskwatch stop
  uv run deskwatch calibrate
  uv run deskwatch start
EOF
  fi
else
  printf '\nNext:\n'
  if [[ "$CALIBRATED" == "0" ]]; then
    echo "  uv run deskwatch calibrate    # pick a camera, draw your zones (do this once)"
  fi
  echo "  uv run deskwatch start --open # run it, and open the dashboard"
fi
printf '\nDashboard: http://127.0.0.1:8752\n'
