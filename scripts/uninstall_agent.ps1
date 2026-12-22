# Remove the DeskWatch scheduled task. Leaves your data and history alone.
#
#     powershell -ExecutionPolicy Bypass -File scripts\uninstall_agent.ps1

$ErrorActionPreference = "Stop"

$Repo = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Repo ".venv\Scripts\python.exe"

# Stop it properly first. Ending the task from Task Scheduler is a hard kill:
# the segment in progress would be left for crash recovery to close.
if (Test-Path $Python) {
    & $Python -m deskwatch stop
}

if (Get-ScheduledTask -TaskName "DeskWatch" -ErrorAction SilentlyContinue) {
    Unregister-ScheduledTask -TaskName "DeskWatch" -Confirm:$false
    Write-Host "Removed the DeskWatch scheduled task."
} else {
    Write-Host "The DeskWatch scheduled task is not installed."
}

Write-Host "Your data in $env:LOCALAPPDATA\DeskWatch was not touched."
