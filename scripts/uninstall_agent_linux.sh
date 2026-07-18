#!/usr/bin/env bash
# Remove the DeskWatch systemd user service. Leaves your data and history alone.
set -euo pipefail

UNIT="$HOME/.config/systemd/user/deskwatch.service"

if [[ -f "$UNIT" ]]; then
  systemctl --user disable --now deskwatch.service 2>/dev/null || true
  rm -f "$UNIT"
  systemctl --user daemon-reload
  echo "Removed deskwatch.service."
else
  echo "deskwatch.service is not installed."
fi

echo "Your data in \${XDG_DATA_HOME:-~/.local/share}/DeskWatch was not touched."
