@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv || exit /b 1
)

".venv\Scripts\python.exe" -m pip install --upgrade pip || exit /b 1
".venv\Scripts\python.exe" -c "import torch" >nul 2>nul
if errorlevel 1 (
    ".venv\Scripts\python.exe" -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu || exit /b 1
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt || exit /b 1
".venv\Scripts\python.exe" -m pip check || exit /b 1

set "PYTHONUTF8=1"
set "HF_HOME=%CD%\models_cache\huggingface"
set "HF_HUB_OFFLINE="
".venv\Scripts\python.exe" -m scripts.download_models %* || exit /b 1
