#!/bin/zsh
set -eu
cd "${0:A:h:h}"
PYTHON=/opt/homebrew/anaconda3/envs/cvmax26/bin/python
export HF_HOME="$PWD/.cache/huggingface"
export TORCH_HOME="$PWD/.cache/torch"
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
export XDG_CACHE_HOME="$PWD/.cache"
export PYTORCH_ENABLE_MPS_FALLBACK=1
exec "$PYTHON" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
