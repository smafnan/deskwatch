# DeskWatch one-command installer for Windows.
#
# Turns the manual steps (install uv, sync, setup, calibrate, start) into one.
#
#     powershell -ExecutionPolicy Bypass -File install.ps1
#     powershell -ExecutionPolicy Bypass -File install.ps1 -Autostart
#     powershell -ExecutionPolicy Bypass -File install.ps1 -Calibrate
#     powershell -ExecutionPolicy Bypass -File install.ps1 -Calibrate -Autostart
#
# Safe to re-run: every step is idempotent. If DeskWatch is already running,
# -Calibrate stops it first (calibration needs the camera to itself).
param(
    [switch]$Autostart,
    [switch]$Calibrate
)
$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Repo

function Say($msg) { Write-Host "`n==> $msg" -ForegroundColor Cyan }

# A program that exits non-zero does not stop a PowerShell script by itself,
# so without this a failed download would still end in "DeskWatch is installed".
function Check($what) {
    if ($LASTEXITCODE -ne 0) {
        Write-Host "`n$what failed (exit code $LASTEXITCODE). Fix the problem above and run this script again." -ForegroundColor Red
        exit 1
    }
}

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
Check "Installing dependencies (uv sync)"

# 3. models (network: ~26 MB, pinned + SHA256-verified)
Say "Downloading the AI models (deskwatch setup)"
uv run --no-sync deskwatch setup
Check "Downloading the models (deskwatch setup)"

# 4. verify
Say "Verifying the install (deskwatch doctor)"
uv run --no-sync deskwatch doctor --no-camera

# 5. optional: calibrate now. This comes BEFORE autostart on purpose:
#    calibration needs the camera to itself, and the autostart step starts
#    tracking straight away.
$Calibrated = $false
if ($Calibrate) {
    Say "Launching calibration - draw your zones in the browser"
    # Re-running this script while DeskWatch runs is allowed, and it would be
    # holding the camera: stop it first. Does nothing if it is not running.
    uv run --no-sync deskwatch stop
    uv run --no-sync deskwatch calibrate
    if ($LASTEXITCODE -eq 0) {
        $Calibrated = $true
    } else {
        Write-Host "Calibration did not finish. You can run it later (see below)." -ForegroundColor Yellow
    }
}

# 6. optional: start at logon - and right now
$Started = $false
if ($Autostart) {
    Say "Setting up start-at-logon (Scheduled Task)"
    powershell -ExecutionPolicy Bypass -File scripts\install_agent.ps1
    Check "Setting up start-at-logon"
    $Started = $true
}

Write-Host "`n" -NoNewline
Write-Host "OK - DeskWatch is installed." -ForegroundColor Green
if ($Started) {
    Write-Host @"

It is running now, without a window, and starts at every logon.
  uv run deskwatch status        # what it sees right now
  uv run deskwatch stop          # stop it until the next logon
"@
    if (-not $Calibrated) {
        Write-Host @"

Draw your zones once (calibration needs the camera to itself):
  uv run deskwatch stop
  uv run deskwatch calibrate
  uv run deskwatch start
"@
    }
} else {
    Write-Host "`nNext:"
    if (-not $Calibrated) {
        Write-Host "  uv run deskwatch calibrate     # pick a camera, draw your zones (do this once)"
    }
    Write-Host "  uv run deskwatch start --open  # run it, and open the dashboard"
}
Write-Host "`nDashboard: http://127.0.0.1:8752"
