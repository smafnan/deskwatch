# Install DeskWatch as a Windows Scheduled Task that starts at logon.
# Windows equivalent of install_agent.sh (macOS) / install_agent_linux.sh.
#
#     powershell -ExecutionPolicy Bypass -File scripts\install_agent.ps1
#
# Remove with:
#     Unregister-ScheduledTask -TaskName DeskWatch -Confirm:$false

$ErrorActionPreference = "Stop"

$Repo = Split-Path -Parent $PSScriptRoot
$Uv = (Get-Command uv -ErrorAction SilentlyContinue).Source
if (-not $Uv) {
    Write-Error "uv is not on PATH. Install it first: https://docs.astral.sh/uv/"
}
if (-not (Test-Path (Join-Path $Repo "pyproject.toml"))) {
    Write-Error "Run this from the DeskWatch repo."
}

# --no-sync: never resolve or install packages at logon. DeskWatch promises
# zero network at runtime, and that promise includes its launcher.
$Action = New-ScheduledTaskAction -Execute $Uv `
    -Argument "run --no-sync --directory `"$Repo`" deskwatch start" `
    -WorkingDirectory $Repo
$Trigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
$Settings = New-ScheduledTaskSettingsSet `
    -RestartCount 5 -RestartInterval (New-TimeSpan -Minutes 1) `
    -ExecutionTimeLimit (New-TimeSpan -Seconds 0) `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries

Register-ScheduledTask -TaskName "DeskWatch" -Action $Action -Trigger $Trigger `
    -Settings $Settings -Force | Out-Null

Write-Host "Installed the DeskWatch scheduled task."
Write-Host "DeskWatch now starts at logon. Dashboard: http://127.0.0.1:8752"
Write-Host "Windows will ask for camera access on first run:"
Write-Host "  Settings > Privacy & security > Camera > let desktop apps access your camera."
Write-Host "Remove with: Unregister-ScheduledTask -TaskName DeskWatch -Confirm:`$false"
