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
#
# It is safe to re-run: every step is idempotent.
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

# 5. optional: start at login ---------------------------------------------
if [[ "$AUTOSTART" == "1" ]]; then
  say "Setting up start-at-login"
  case "$OS" in
    Darwin) ./scripts/install_agent.sh ;;
    Linux)  ./scripts/install_agent_linux.sh ;;
    *) echo "no autostart installer for $OS; start it manually with 'uv run deskwatch start'." ;;
  esac
fi

# 6. optional: calibrate now ----------------------------------------------
if [[ "$CALIBRATE" == "1" ]]; then
  say "Launching calibration — draw your zones in the browser"
  uv run --no-sync deskwatch calibrate
fi

cat <<EOF

$(printf '\033[32m✓ DeskWatch is installed.\033[0m')

Next:
  uv run deskwatch calibrate    # pick a camera, draw your zones (do this once)
  uv run deskwatch start --open # run it, and open the dashboard

Dashboard: http://127.0.0.1:8752
EOF
