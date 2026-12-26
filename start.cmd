@echo off
setlocal
cd /d "%~dp0"

set "PORT=%~1"
if "%PORT%"=="" set "PORT=8000"

if exist ".venv\Scripts\python.exe" (
    set "PY=.venv\Scripts\python.exe"
) else if exist ".venv-clean\Scripts\python.exe" (
    set "PY=.venv-clean\Scripts\python.exe"
) else (
    echo Khong tim thay .venv hoac .venv-clean. Hay chay setup.cmd truoc.
    exit /b 1
)

set "PYTHONUTF8=1"
set "HF_HOME=%CD%\models_cache\huggingface"
set "HF_HUB_OFFLINE=1"
if "%STUDIO_RUNTIME_DIR%"=="" set "STUDIO_RUNTIME_DIR=%CD%\.demo_runtime\manual"

echo Starting Studio at http://127.0.0.1:%PORT%
"%PY%" -m uvicorn studio.app:app --host 127.0.0.1 --port %PORT%
