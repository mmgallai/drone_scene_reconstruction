@echo off
REM ─────────────────────────────────────────────────────────────────────────────
REM  drone_recon — Windows launcher (Docker Desktop + WSL2)
REM
REM  Prerequisites:
REM    1. Docker Desktop (WSL2 backend) — https://www.docker.com/products/docker-desktop/
REM    2. NVIDIA Container Toolkit (if GPU):
REM         Docker Desktop Settings -> Resources -> WSL Integration -> enable distro
REM         NVIDIA GPU support is automatic with recent Docker Desktop + WSL2
REM    3. Display (choose ONE):
REM       A. WSLg  — built into Windows 11 / recent Windows 10. DISPLAY is set
REM                  automatically. No extra software needed.
REM       B. VcXsrv — for older Windows. Install from:
REM                   https://sourceforge.net/projects/vcxsrv/
REM                   Launch XLaunch: Multiple windows, Display 0,
REM                   disable access control (check "No Access Control").
REM
REM  Before first run:
REM    1. Edit SAM3_WEIGHTS_PATH below to the actual path of your sam3.pt file.
REM    2. Optionally change OUTPUT_DIR.
REM
REM  Usage:
REM    docker\run_windows.bat
REM ─────────────────────────────────────────────────────────────────────────────

REM ── Configuration — edit these paths ─────────────────────────────────────────
SET SAM3_WEIGHTS_PATH=C:\Users\%USERNAME%\models\sam3.pt
SET OUTPUT_DIR=%USERPROFILE%\recon_output

REM ── Display setup ─────────────────────────────────────────────────────────────
REM WSLg (Windows 11): DISPLAY is handled automatically — leave as-is.
REM VcXsrv (older Windows): uncomment the next line.
REM SET DISPLAY=host.docker.internal:0

REM ── Validation ───────────────────────────────────────────────────────────────
IF NOT EXIST "%SAM3_WEIGHTS_PATH%" (
    echo.
    echo ERROR: SAM3 weights not found at: %SAM3_WEIGHTS_PATH%
    echo Edit run_windows.bat and set SAM3_WEIGHTS_PATH to the actual path of sam3.pt
    echo.
    pause
    exit /b 1
)

IF NOT EXIST "%OUTPUT_DIR%" mkdir "%OUTPUT_DIR%"

REM ── Use bridge networking (host mode is not supported on Windows) ──────────────
SET NETWORK_MODE=bridge

echo ──────────────────────────────────────────────
echo  drone_recon Docker launcher (Windows)
echo   SAM3 weights : %SAM3_WEIGHTS_PATH%
echo   Output dir   : %OUTPUT_DIR%
echo   Network mode : %NETWORK_MODE%
echo ──────────────────────────────────────────────
echo.

REM Convert Windows path to Docker-compatible format for volume mount
REM Docker Desktop on Windows handles backslash paths natively.

docker compose ^
    -f "%~dp0docker-compose.yml" ^
    --env-file "%~dp0.env" ^
    up --build

pause
