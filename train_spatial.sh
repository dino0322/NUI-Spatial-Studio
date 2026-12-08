#!/usr/bin/env bash
# Spatial geometry pilot. Deliberately separate from style-LoRA train.sh.
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"
NUI_PYTHON="${NUI_PYTHON:-/opt/homebrew/anaconda3/envs/cvmax26/bin/python}"
mode="${1:-help}"
if [[ $# -gt 0 ]]; then shift; fi
case "$mode" in
  help|-h|--help)
    cat <<'USAGE'
사용법: ./train_spatial.sh <명령>
  check       다중 시점 manifest, 파일, 기하·분할·상대 pose 검사
  plan        데이터 검사 후 공간 보완 학습 설계/준비 상태 출력
  tools       보정 도구를 프로젝트 .cache에 설치 (cvmax26 자체 변경 없음)
  prepare     받은 ETH3D/Hypersim 보정·정합성 검사 및 pilot 분할 재생성
  smoke       경량 RGB-D 모델 5-step 학습/검증
  full        공간 보완 pilot 1000-step 학습
  resume      latest.pt 재개 (--steps는 누적 목표)
  eval        best/latest checkpoint 검증 (--split val|test)

실험용 경량 RGB-D 잔차 모델입니다. 앱 생성 모델에 자동 적용하지 않습니다.
학습 옵션: --steps N --resolution 192 --save-every 100 --eval-every 100
재개/평가 옵션: --checkpoint PATH --output PATH --eval-limit N (0=전체)
기존 ./train.sh full은 스타일 학습이며 이 데이터로 공간을 학습하지 않습니다.
원본 데이터 다운로드는 수행하지 않습니다. prepare는 수 분 걸릴 수 있습니다.
로그: runs/logs/spatial-*.log
USAGE
    exit 0 ;;
  check|plan|tools|prepare|smoke|full|resume|eval) ;;
  *) echo "알 수 없는 명령: $mode" >&2; exit 2 ;;
esac
case "$mode" in smoke|full|resume|eval) ;; *) if [[ $# -ne 0 ]]; then echo "추가 인자 미지원: $mode" >&2; exit 2; fi ;; esac
NUI_SPATIAL_ARGS=("$@")
if [[ ! -x "$NUI_PYTHON" ]]; then echo "Python을 찾을 수 없습니다: $NUI_PYTHON" >&2; exit 1; fi
export PYTHONUNBUFFERED=1
export PYTORCH_ENABLE_MPS_FALLBACK=1
export TOKENIZERS_PARALLELISM=false
NUI_GEOMETRY_TOOLS="${NUI_GEOMETRY_TOOLS:-$PROJECT_ROOT/.cache/spatial-tools}"
# Existing pilot tools were installed outside conda; allow those until persistent tools are installed.
if [[ ! -d "$NUI_GEOMETRY_TOOLS/pycolmap" && -d /tmp/nui-geometry-tools/pycolmap ]]; then
  NUI_GEOMETRY_TOOLS=/tmp/nui-geometry-tools
fi
export PYTHONPATH="$NUI_GEOMETRY_TOOLS${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p runs/logs
log="runs/logs/spatial-${mode}-$(date +%Y%m%d-%H%M%S)-$$.log"
run_mode() {
  case "$mode" in
    check|plan) "$NUI_PYTHON" training/spatial_preflight.py "$mode" ;;
    tools)
      "$NUI_PYTHON" -m pip install --target "$PROJECT_ROOT/.cache/spatial-tools" --no-deps pycolmap==4.2.1 h5py==3.16.0
      ;;
    prepare)
      "$NUI_PYTHON" -c 'import pycolmap, h5py, numpy, cv2, scipy, PIL' || { echo './train_spatial.sh tools 를 먼저 실행하세요.' >&2; return 1; }
      "$NUI_PYTHON" scripts/prepare_multiview_geometry.py
      "$NUI_PYTHON" scripts/check_multiview_geometry.py
      "$NUI_PYTHON" scripts/prepare_hypersim.py
      "$NUI_PYTHON" scripts/export_multiview_pilot.py
      "$NUI_PYTHON" training/spatial_preflight.py check
      ;;
    smoke|full|resume|eval)
      "$NUI_PYTHON" training/train_spatial.py "$mode" "${NUI_SPATIAL_ARGS[@]}"
      ;;
  esac
}
run_mode 2>&1 | tee "$log"
