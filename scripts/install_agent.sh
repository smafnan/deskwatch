#!/usr/bin/env bash
# Install DeskWatch as a launchd agent that starts at login and restarts on failure.
#
# This is the macOS equivalent of the Windows Task Scheduler job in the original
# spec. Run it once, from the repo root:
#
#     ./scripts/install_agent.sh
#
set -euo pipefail

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "This installer is for macOS (launchd)." >&2
  echo "On Linux use scripts/install_agent_linux.sh; on Windows scripts/install_agent.ps1." >&2
  exit 1
fi

LABEL="com.deskwatch.agent"
PLIST="$HOME/Library/LaunchAgents/${LABEL}.plist"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UV="$(command -v uv || true)"

if [[ -z "$UV" ]]; then
  echo "uv is not on PATH. Install it first: brew install uv" >&2
  exit 1
fi

if [[ ! -f "$REPO/pyproject.toml" ]]; then
  echo "Run this from the DeskWatch repo." >&2
  exit 1
fi

mkdir -p "$HOME/Library/LaunchAgents"
LOGDIR="$HOME/Library/Application Support/DeskWatch/logs"
mkdir -p "$LOGDIR"

cat > "$PLIST" <<PLIST_EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
  "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>${LABEL}</string>

  <!-- no-sync: never resolve or install packages at login. DeskWatch promises
       zero network at runtime, and that promise includes its launcher. -->
  <key>ProgramArguments</key>
  <array>
    <string>${UV}</string>
    <string>run</string>
    <string>--no-sync</string>
    <string>--directory</string>
    <string>${REPO}</string>
    <string>deskwatch</string>
    <string>start</string>
  </array>

  <key>WorkingDirectory</key>
  <string>${REPO}</string>

  <key>RunAtLoad</key>
  <true/>

  <!-- Restart if it ever crashes or is killed. The supervisor already restarts
       its children; this covers the supervisor itself. SuccessfulExit=false
       means a clean exit is left alone: without it, "deskwatch stop" would be
       undone by launchd thirty seconds later, and there would be no way to
       free the camera for "deskwatch calibrate" short of uninstalling. -->
  <key>KeepAlive</key>
  <dict>
    <key>SuccessfulExit</key>
    <false/>
  </dict>
  <key>ThrottleInterval</key>
  <integer>30</integer>

  <key>StandardOutPath</key>
  <string>${LOGDIR}/launchd.out.log</string>
  <key>StandardErrorPath</key>
  <string>${LOGDIR}/launchd.err.log</string>
</dict>
</plist>
PLIST_EOF

launchctl unload "$PLIST" 2>/dev/null || true
launchctl load "$PLIST"

echo "Installed ${LABEL}"
echo "  plist: $PLIST"
echo "  logs:  $LOGDIR"
echo
echo "DeskWatch now starts at login. Dashboard: http://127.0.0.1:8752"
echo
echo "The first launch will ask for camera access. If you do not see a prompt, grant it"
echo "manually: System Settings -> Privacy & Security -> Camera."
echo "For the Ctrl+Alt+P hotkey, also grant Accessibility to the same process."
echo
echo "Stop it for now with: uv run deskwatch stop   (it starts again at next login)"
echo "Remove with: ./scripts/uninstall_agent.sh"
