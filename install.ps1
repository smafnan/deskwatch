# DeskWatch one-command installer for Windows.
#
# Turns the manual steps (install uv, sync, setup, calibrate, start) into one.
#
#     powershell -ExecutionPolicy Bypass -File install.ps1
#     powershell -ExecutionPolicy Bypass -File install.ps1 -Autostart
#     powershell -ExecutionPolicy Bypass -File install.ps1 -Calibrate
#
# Safe to re-run: every step is idempotent.
param(
    [switch]$Autostart,
    [switch]$Calibrate
)
$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Repo

function Say($msg) { Write-Host "`n==> $msg" -ForegroundColor Cyan }

# 1. uv
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Say "Installing uv (the Python package manager)"
    powershell -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
    $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
}
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Error "uv is still not on PATH; open a new terminal and re-run."
}
Write-Host "uv: $((Get-Command uv).Source)"

# 2. dependencies (network: ~1-2 GB incl. torch, once)
Say "Installing dependencies (uv sync) - this downloads ~1-2 GB the first time"
uv sync

# 3. models (network: ~12 MB, pinned + SHA256-verified)
Say "Downloading the AI models (deskwatch setup)"
uv run --no-sync deskwatch setup

# 4. verify
Say "Verifying the install (deskwatch doctor)"
uv run --no-sync deskwatch doctor --no-camera

# 5. optional: start at login
if ($Autostart) {
    Say "Setting up start-at-logon (Scheduled Task)"
    powershell -ExecutionPolicy Bypass -File scripts\install_agent.ps1
}

# 6. optional: calibrate now
if ($Calibrate) {
    Say "Launching calibration - draw your zones in the browser"
    uv run --no-sync deskwatch calibrate
}

Write-Host "`n" -NoNewline
Write-Host "OK - DeskWatch is installed." -ForegroundColor Green
Write-Host @"

Next:
  uv run deskwatch calibrate     # pick a camera, draw your zones (do this once)
  uv run deskwatch start --open  # run it, and open the dashboard

Dashboard: http://127.0.0.1:8752
"@
