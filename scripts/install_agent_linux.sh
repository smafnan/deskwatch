#!/usr/bin/env bash
# Install DeskWatch as a systemd user service that starts at login and
# restarts on failure. Linux equivalent of install_agent.sh (macOS/launchd).
#
#     ./scripts/install_agent_linux.sh
#
set -euo pipefail

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "This installer is for Linux (systemd)." >&2
  echo "On macOS use scripts/install_agent.sh; on Windows scripts/install_agent.ps1." >&2
  exit 1
fi

if ! command -v systemctl >/dev/null; then
  echo "systemd not found. Start DeskWatch from your session autostart instead:" >&2
  echo "  uv run --no-sync deskwatch start" >&2
  exit 1
fi

UNIT_DIR="$HOME/.config/systemd/user"
UNIT="$UNIT_DIR/deskwatch.service"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UV="$(command -v uv || true)"

if [[ -z "$UV" ]]; then
  echo "uv is not on PATH. Install it first: https://docs.astral.sh/uv/" >&2
  exit 1
fi

if [[ ! -f "$REPO/pyproject.toml" ]]; then
  echo "Run this from the DeskWatch repo." >&2
  exit 1
fi

mkdir -p "$UNIT_DIR"

# --no-sync: never resolve or install packages at login. DeskWatch promises
# zero network at runtime, and that promise includes its launcher.
cat > "$UNIT" <<UNIT_EOF
[Unit]
Description=DeskWatch: local, privacy-first activity tracker
After=default.target

[Service]
ExecStart=${UV} run --no-sync --directory ${REPO} deskwatch start
WorkingDirectory=${REPO}
Restart=on-failure
RestartSec=30

[Install]
WantedBy=default.target
UNIT_EOF

systemctl --user daemon-reload
systemctl --user enable --now deskwatch.service

echo "Installed deskwatch.service (systemd user unit)."
echo "  unit:   $UNIT"
echo "  status: systemctl --user status deskwatch"
echo "  logs:   journalctl --user -u deskwatch -f"
echo
echo "DeskWatch now starts at login. Dashboard: http://127.0.0.1:8752"
echo "Stop it for now with: uv run deskwatch stop   (it starts again at next login)"
echo "Remove with: ./scripts/uninstall_agent_linux.sh"
