#!/usr/bin/env bash
# Remove the DeskWatch launchd agent. Leaves your data and history alone.
set -euo pipefail

LABEL="com.deskwatch.agent"
PLIST="$HOME/Library/LaunchAgents/${LABEL}.plist"

if [[ -f "$PLIST" ]]; then
  launchctl unload "$PLIST" 2>/dev/null || true
  rm -f "$PLIST"
  echo "Removed ${LABEL}."
else
  echo "${LABEL} is not installed."
fi

echo "Your data in ~/Library/Application Support/DeskWatch was not touched."
