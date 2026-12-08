#!/usr/bin/env bash
# Existing cvmax26 only. Run from any working directory.
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"
NUI_PYTHON="${NUI_PYTHON:-/opt/homebrew/anaconda3/envs/cvmax26/bin/python}"
if [[ ! -x "$NUI_PYTHON" ]]; then
  echo "cvmax26 Python을 찾을 수 없습니다: $NUI_PYTHON" >&2
  exit 1
fi
export PYTHONUNBUFFERED=1
export PYTORCH_ENABLE_MPS_FALLBACK=1
export TOKENIZERS_PARALLELISM=false
export MPLCONFIGDIR="$PROJECT_ROOT/.cache/matplotlib"
# HF defaults to $XDG_CACHE_HOME/huggingface. Capture the original location
# BEFORE redirecting other caches, preserving explicit HF overrides as well.
export HF_HOME="${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}"
export XDG_CACHE_HOME="$PROJECT_ROOT/.cache"
export TORCH_HOME="$PROJECT_ROOT/.cache/torch"
# HF_TOKEN_PATH and HF_TOKEN, if explicitly set, remain untouched.
mode="${1:-help}"
if [[ $# -gt 0 ]]; then shift; fi
case "$mode" in
  help|-h|--help)
    cat <<'USAGE'
사용법: ./train.sh <명령> [Python 학습 옵션]
  check                    cvmax26 및 MPS/CUDA 확인
  auth-check               다운로드와 동일한 환경에서 HF 로그인 확인
  download                 기존 HF 로그인으로 누락 모델/데이터 다운로드
  prepare                  공개 데이터 자동 선별 및 split 생성
  smoke                    10-step 학습 검증 (기본 512px)
  full                     승인 데이터로 1500-step 본 학습
  resume                   본 학습의 latest checkpoint부터 재개
  synthetic                독립 SDXL Teacher로 합성 후보 생성

예:
  ./train.sh check
  ./train.sh download
  ./train.sh prepare
  ./train.sh smoke
  ./train.sh full --steps 1500
  ./train.sh resume --steps 1500
  ./train.sh smoke --resolution 384

학습은 GPU를 기본으로 요구합니다. CPU는 --allow-cpu로 명시합니다.
full/resume은 data/approved/train 및 승인 manifest가 필요합니다.
로그: runs/logs/ . Ctrl+C로 중단한 뒤 resume으로 재개할 수 있습니다.
USAGE
    exit 0 ;;
  check) exec "$NUI_PYTHON" scripts/verify_environment.py "$@" ;;
  auth-check)
    exec "$NUI_PYTHON" -c 'from huggingface_hub import HfApi; print("HF account:", HfApi().whoami()["name"])' ;;
  download)
    "$NUI_PYTHON" -c 'from huggingface_hub import HfApi; print("HF account:", HfApi().whoami()["name"])'
    exec "$NUI_PYTHON" scripts/download_assets.py --authenticated "$@" ;;
  prepare) exec "$NUI_PYTHON" training/prepare_dataset.py "$@" ;;
  smoke) args=(training/train_lora.py --smoke "$@") ;;
  full) args=(training/train_lora.py "$@") ;;
  resume) args=(training/train_lora.py --resume-from-checkpoint latest "$@") ;;
  synthetic) args=(training/generate_synthetic.py "$@") ;;
  *) echo "알 수 없는 명령: $mode (./train.sh --help)" >&2; exit 2 ;;
esac
mkdir -p runs/logs
log="runs/logs/${mode}-$(date +%Y%m%d-%H%M%S)-$$.log"
echo "Python: $NUI_PYTHON"
echo "로그: $PROJECT_ROOT/$log"
"$NUI_PYTHON" "${args[@]}" 2>&1 | tee "$log"
