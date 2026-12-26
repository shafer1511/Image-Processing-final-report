#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

PORT="${1:-8000}"
if [ -x ".venv/bin/python" ]; then
  PY=".venv/bin/python"
elif [ -x ".venv-clean/bin/python" ]; then
  PY=".venv-clean/bin/python"
else
  echo "Khong tim thay .venv hoac .venv-clean. Hay chay 'bash setup.sh' truoc." >&2
  exit 1
fi

export PYTHONUTF8=1
export HF_HOME="$PWD/models_cache/huggingface"
export HF_HUB_OFFLINE=1
export STUDIO_RUNTIME_DIR="${STUDIO_RUNTIME_DIR:-$PWD/.demo_runtime/manual}"

echo "Starting Studio at http://127.0.0.1:${PORT}"
exec "$PY" -m uvicorn studio.app:app --host 127.0.0.1 --port "$PORT"
