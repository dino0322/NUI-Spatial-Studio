#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"
NUI_PYTHON="${NUI_PYTHON:-/opt/homebrew/anaconda3/envs/cvmax26/bin/python}"
mode="${1:-help}"; if [[ $# -gt 0 ]]; then shift; fi
DATA="$PROJECT_ROOT/data/multiview/pilot-v2"
OUTPUT="$PROJECT_ROOT/checkpoints/spatial-completion-v2"
INIT="${NUI_SPATIAL_INIT:-$PROJECT_ROOT/checkpoints/spatial-completion/best.pt}"
case "$mode" in
 help|-h|--help)
 cat <<'USAGE'
추가 데이터 학습: ./train_spatial_extra.sh <명령> [옵션]
 prepare  기존 train470 + 신규823 = train1293, 기존 val324/test303 유지
 check    v2 데이터 검사
 smoke    기존 best.pt 가중치로 v2 5-step 시험 (별도 smoke 폴더)
 full     기존 best.pt 가중치로 v2 새 학습 (기본1000step, lr0.00003)
 resume   v2 latest.pt에서 재개 (--steps는 v2 누적 목표)
 eval     v2 best.pt로 검증 (--split test는 최종 평가용)
예: ./train_spatial_extra.sh full --steps 1000 --resolution 192
로그/체크포인트는 v2로 분리. 기존 앱 적용 모델을 자동 교체하지 않습니다.
USAGE
 exit 0 ;;
 prepare|check)
 "$NUI_PYTHON" scripts/export_multiview_expanded.py
 exec "$NUI_PYTHON" training/spatial_preflight.py check --data-dir "$DATA" "$@" ;;
 smoke|full)
 "$NUI_PYTHON" scripts/export_multiview_expanded.py
 [[ "$mode" != smoke ]] || OUTPUT="$PROJECT_ROOT/checkpoints/spatial-smoke-v2"
 exec ./train_spatial.sh "$mode" --data-dir "$DATA" --output "$OUTPUT" --init-from "$INIT" --lr 0.00003 "$@" ;;
 resume) exec ./train_spatial.sh resume --data-dir "$DATA" --output "$OUTPUT" "$@" ;;
 eval) exec ./train_spatial.sh eval --data-dir "$DATA" --output "$OUTPUT" --checkpoint "$OUTPUT/best.pt" "$@" ;;
 *) echo "알 수 없는 명령: $mode" >&2; exit 2 ;;
esac
