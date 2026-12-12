@echo off
setlocal
cd /d "%~dp0"

set "CKPT=D:\MidiMaster_Data\checkpoints\medium_folk_bolero\best"
if not exist "%CKPT%\model.safetensors" (
    set "CKPT=D:\MidiMaster_Data\checkpoints\medium_step10000\best"
)

if not defined MIDIMASTER_DEVICE set "MIDIMASTER_DEVICE=auto"

set "PY=%~dp0.venv\Scripts\python.exe"
if /I "%MIDIMASTER_DEVICE%"=="dml" if exist "D:\MidiMaster_Env_DML\Scripts\python.exe" set "PY=D:\MidiMaster_Env_DML\Scripts\python.exe"
if not exist "%PY%" (
    echo [ERROR] Sidecar Python not found: %PY%
    echo Install the project environment with: python -m venv .venv
    pause
    exit /b 1
)

set "MIDIMASTER_CHECKPOINT=%CKPT%"
echo [MidiMaster] Starting Sidecar
echo [MidiMaster] Checkpoint: %MIDIMASTER_CHECKPOINT%
echo [MidiMaster] Device: %MIDIMASTER_DEVICE% ^| Python: %PY%
start "MidiMaster Sidecar" /min "%PY%" -m sidecar

echo [MidiMaster] Waiting for Sidecar on http://127.0.0.1:8765/health ...
"%PY%" scripts\wait_for_sidecar.py --timeout 60
if errorlevel 1 (
    echo [WARN] Sidecar did not become ready. The Standalone will open offline.
)

set "APP=D:\MidiMaster_Build\MidiMasterVST3_artefacts\Release\Standalone\MidiMaster.exe"
if not exist "%APP%" (
    echo [ERROR] Standalone app not found at: %APP%
    pause
    exit /b 1
)

echo [MidiMaster] Launching Standalone App...
"%APP%"

echo [MidiMaster] Standalone closed. Stopping Sidecar...
taskkill /FI "WINDOWTITLE eq MidiMaster Sidecar*" /T /F >nul 2>&1
endlocal
