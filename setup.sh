#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if command -v python3.12 >/dev/null 2>&1; then
  PYTHON_BIN="python3.12"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="python3"
else
  echo "Khong tim thay python3. Hay cai Python 3.12 truoc." >&2
  exit 1
fi

PY_VER="$("$PYTHON_BIN" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
if [ "$PY_VER" != "3.12" ]; then
  echo "[WARN] Dang dung Python $PY_VER. Du an duoc kiem thu voi Python 3.12 (tranh 3.13/3.14 hoac <=3.9)."
fi

if [ ! -x ".venv/bin/python" ]; then
  "$PYTHON_BIN" -m venv .venv
fi

.venv/bin/python -m pip install --upgrade pip
if ! .venv/bin/python -c "import torch" >/dev/null 2>&1; then
  if [ "$(uname -s)" = "Darwin" ]; then
    .venv/bin/python -m pip install torch==2.7.1 torchvision==0.22.1
  else
    .venv/bin/python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
  fi
fi
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check

export PYTHONUTF8=1
export HF_HOME="$PWD/models_cache/huggingface"
unset HF_HUB_OFFLINE || true
.venv/bin/python -m scripts.download_models "$@"
