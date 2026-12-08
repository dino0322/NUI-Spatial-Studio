#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
source "$PROJECT_ROOT/scripts/python_env.sh"
export HF_HOME="${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}"
export TORCH_HOME="${TORCH_HOME:-$PWD/.cache/torch}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/.cache/matplotlib}"
export PYTORCH_ENABLE_MPS_FALLBACK=1
exec "$NUI_PYTHON" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
