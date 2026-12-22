# Install DeskWatch as a Windows Scheduled Task that starts at logon.
# Windows equivalent of install_agent.sh (macOS) / install_agent_linux.sh.
#
#     powershell -ExecutionPolicy Bypass -File scripts\install_agent.ps1
#
# Remove with:
#     powershell -ExecutionPolicy Bypass -File scripts\uninstall_agent.ps1

$ErrorActionPreference = "Stop"

$Repo = Split-Path -Parent $PSScriptRoot
if (-not (Test-Path (Join-Path $Repo "pyproject.toml"))) {
    Write-Error "Run this from the DeskWatch repo."
}

# pythonw from the project's own environment, not `uv run`:
#   * A console program started at logon gets a console window, and that window
#     then sits on the desktop for as long as DeskWatch runs. pythonw has none.
#   * Nothing is resolved or installed at logon. DeskWatch promises zero network
#     at runtime, and that promise includes its launcher.
$Pythonw = Join-Path $Repo ".venv\Scripts\pythonw.exe"
if (-not (Test-Path $Pythonw)) {
    Write-Error "No environment at $Pythonw. Run install.ps1 (or 'uv sync') first."
}

$Action = New-ScheduledTaskAction -Execute $Pythonw `
    -Argument "-m deskwatch start" `
    -WorkingDirectory $Repo
$Trigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
$Settings = New-ScheduledTaskSettingsSet `
    -RestartCount 5 -RestartInterval (New-TimeSpan -Minutes 1) `
    -ExecutionTimeLimit (New-TimeSpan -Seconds 0) `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries

Register-ScheduledTask -TaskName "DeskWatch" -Action $Action -Trigger $Trigger `
    -Settings $Settings -Force | Out-Null

# Start it now as well, like the macOS and Linux installers do, so there is no
# need to log off and on again. If DeskWatch is already running, the new
# instance notices and exits by itself.
Start-ScheduledTask -TaskName "DeskWatch"

Write-Host "Installed the DeskWatch scheduled task and started it."
Write-Host "DeskWatch now starts at logon. Dashboard: http://127.0.0.1:8752"
Write-Host ""
Write-Host "It runs without a window. To see or control it:"
Write-Host "  uv run deskwatch status"
Write-Host "  uv run deskwatch stop      (it starts again at the next logon)"
Write-Host ""
Write-Host "Windows will ask for camera access on first run:"
Write-Host "  Settings > Privacy & security > Camera > let desktop apps access your camera."
Write-Host "Remove with: powershell -ExecutionPolicy Bypass -File scripts\uninstall_agent.ps1"
