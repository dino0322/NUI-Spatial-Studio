# 공간 보완 RGB-D pilot 학습

`train_spatial.sh`에 실제 데이터 어댑터와 경량 조건부 RGB-D 잔차 모델을 연결했다. check/plan에서 `trainer_ready: true`와 빈 blockers가 출력된다. 이는 아래 실험용 모델의 학습 준비 상태다. SD1.5/SHARP 본체를 fine-tune하거나 앱의 생성 모델을 자동으로 교체하는 기능은 아니다.

## 실행

프로젝트 루트, 기존 cvmax26 환경에서:

```sh
./train_spatial.sh check
./train_spatial.sh smoke
./train_spatial.sh full --steps 1000 --resolution 192
./train_spatial.sh resume --steps 2000
./train_spatial.sh eval --checkpoint checkpoints/spatial-completion/best.pt
```

smoke는 기본 128px 5step, val 4쌍을 검사한다. full은 기본 192px 1000step, 100step마다 모든 val 324쌍을 평가한다. `--eval-limit 16`으로 진단용 평가 표본을 줄일 수 있으나 최종 비교는 기본값인 전체 평가로 한다. `--steps`는 추가 스텝이 아닌 누적 목표다. resume은 checkpoint의 해상도를 자동 복원한다. 기존 체크포인트가 있으면 full로 덮어쓰지 않으며 resume 또는 다른 `--output`을 사용한다.

최종 모델 선택 이후 테스트를 명시적으로 실행할 수 있다. 학습 중 테스트 split은 사용하지 않는다.

```sh
./train_spatial.sh eval --checkpoint checkpoints/spatial-completion/best.pt --split test
```

MPS/CUDA를 기본 요구한다. 진단 목적 CPU 실행은 `--allow-cpu`로 명시한다. 처음 읽는 쌍은 재투영 캐시 생성 비용이 들고 이후 `.cache/spatial-pairs`를 재사용한다.

## 데이터와 모델

- source RGB-D를 상대 pose로 target view에 투영하고 Z-buffer로 가까운 표면을 선택한다.
- projected RGB, normalized depth, known mask, source RGB, 상대 회전/이동을 네트워크 입력으로 사용한다.
- target RGB/depth는 손실/평가에만 사용하며 입력에는 사용하지 않는다.
- source가 투영되지 않은 영역을 가까운 관측 픽셀로 채운 결과가 기준선이다. 소형 U-Net은 그 기준선에 대한 RGB/깊이 잔차를 학습한다. 관측된 픽셀은 그대로 보존한다.
- RGB L1과 유효 깊이의 log-depth 손실을 빈 영역에 적용한다. 빈 영역에는 실제 가림 해제 영역뿐 아니라 sparse depth의 샘플링 구멍도 포함되므로 완전한 semantic occlusion label로 간주하면 안 된다.
- 6개 장면 / train470, val324, test303쌍. 실험용으로 작고 합성/실사 도메인 차이가 있다. 신규 장면 생성 성능을 보장하지 않는다.

## 저장·재개·평가

본학습 출력: `checkpoints/spatial-completion/`, smoke 출력: `checkpoints/spatial-smoke/`.

- `latest.pt`: model, optimizer, step, 샘플링 RNG, torch RNG, 해상도, manifest hash 저장. 임시 파일을 쓴 뒤 atomic replace.
- `best.pt`: 검증의 빈 영역 RGB MAE가 가장 낮은 체크포인트. 깊이 지표도 따로 확인해야 한다.
- `metrics.jsonl`, `summary.json`, `run-config.json`, `evaluation-val.json`: 손실과 기준선/모델 비교.
- Ctrl+C 시 latest 저장 후 종료 코드130. resume 시 데이터 manifest·어댑터 버전·해상도 불일치는 거부한다.

평가는 source-only 기준선과 모델의 빈 영역 RGB MAE 및 유효 깊이 AbsRel을 나란히 기록한다. 숫자가 낮을수록 좋다. PSNR/LPIPS, 새 장면의 건물 직선/평면 오차, cycle consistency와 시각 검수는 추가해야 하며 현재 두 지표만으로 production 승인을 하지 않는다.

## 연결 검증 결과

2026-12-07: MPS에서 64px 3step smoke 학습, checkpoint 저장, 4step까지 resume 성공. 별도 evaluate 명령도 확인했다. 투영 identity, Z-buffer 가림 선택, 관측 영역 보존 회귀 검사 3개 통과. 검증 표본은 2쌍으로 제한했으므로 이 결과를 품질 개선 근거로 사용하지 않는다. 테스트 장면과 기존 style-lora 체크포인트는 학습/변경하지 않았다.

실제 앱에서 사용하려면 SD inpainting 결과와 비교해 품질이 확보된 뒤 이 모델의 입력/출력 변환과 추론 연결을 별도로 구현해야 한다. 현재 경량 모델은 통계적 보완을 학습하는 pilot이고, 대규모 diffusion의 디테일 생성 능력을 대체한다는 주장은 하지 않는다.

## 앱 시험 적용 — 2026-12-07 후속

사용자 요청에 따라 `backend/spatial_refinement.py`를 생성 파이프라인에 연결했다. `best.pt`(100step)를 장면 처리 시작에 CPU로 한 번 불러오고, diffusion과 depth 정렬 이후 새로 생성한 영역에만 보정값을 반영한다. 현재 기본 강도는 **50%**다.

학습 모델이 nearest-fill 기준선에 대해 예측한 RGB 잔차와 depth 비율을 diffusion 결과에 전달하는 실험적 결합이다. 학습 때와 완전히 동일한 단독 추론 구성이 아니므로 품질 향상은 별도 앱 이미지 비교가 필요하다. 세부 텍스처를 유지하기 위해 RGB 잔차를 ±0.15, log-depth 비율을 ±0.2로 제한한 후 강도를 곱한다. 50%에서 depth 변화 상한은 약10.5%다. 기존의 source occlusion gate는 보정 후에도 적용된다.

- `NUI_SPATIAL_REFINEMENT=0`: 기존 방식으로 비활성화.
- `NUI_SPATIAL_STRENGTH=0.5`: 보정 강도. 0–1 사이.
- checkpoint가 없거나 유효하지 않으면 기존 방식으로 처리하고 report에 이유 기록.
- `completion/report.json`에 checkpoint SHA256, step, 강도, 시점별 적용 여부를 기록. `inpainted.png`는 기존 diffusion 결과, `refined.png`는 보정 결과.
- 실행 중인 앱 backend는 재시작 후 새 코드를 읽는다. 기존 저장 장면은 자동 재생성하지 않는다.

실제 기존 장면의 복사본 `runs/spatial-application-review`에서 diffusion→깊이 정렬→50% 보정→PLY 생성을 검증했다. 원본 vertex byte 동일, 모든 vertex 유한값 확인. 해당 시점의 보정 처리 약0.08초, 7,452픽셀 보정, 깊이 최대 변화 약0.84%, 새 점8,930개. 이는 단일 시점의 기능 검사이며 품질/평균 성능 보장이 아니다. 관련 회귀 검사8개 통과.

## 추가 데이터 v2 학습

`train_spatial_extra.sh`는 학습470쌍에 신규823쌍을 더한 `pilot-v2`(train1,293 / val324 / test303)를 사용한다. 기존 val/test 파일은 바이트 단위로 그대로 유지한다. 새로운 학습은 기존 v1 best.pt의 **가중치만** 가져오고 optimizer/step은 새로 시작한다. 데이터가 달라진 체크포인트를 resume으로 강제 연결하지 않는다.

```sh
./train_spatial_extra.sh check
./train_spatial_extra.sh smoke
./train_spatial_extra.sh full --steps 1000 --resolution 192
./train_spatial_extra.sh resume --steps 2000
./train_spatial_extra.sh eval
```

기본 학습률0.00003, 100step마다 저장/검증. 초기 가중치도 검증해 best.pt 후보로 보관하므로 추가 학습이 악화시키면 초기 모델이 best로 남을 수 있다. 초기 지표는 `initial-evaluation.json`에서 확인한다. best 선택 기준은 RGB MAE이므로 깊이 지표도 같이 비교해야 한다.

출력은 `checkpoints/spatial-completion-v2`, smoke는 `checkpoints/spatial-smoke-v2`다. v1 체크포인트와 현재 앱이 읽는 best.pt는 덮어쓰지 않는다. 앱 모델 교체는 평가 후 별도로 진행한다. v2 manifest는 재실행 시 동일성을 확인하며 내용이 달라지면 새 버전을 요구한다.

검증: 1step CPU smoke(64px, val1쌍), 저장, 재개/평가 연결 및 회귀 검사. 이 실행은 기능 검증용이며 본학습이나 품질 향상 판정은 아니다.


### Latest strength update

User requested 100% residual strength. Current default is `NUI_SPATIAL_STRENGTH=1.0`; the earlier50% results above describe the previous test. Adaptive completion now has a25-view total cap; see SCENE_COMPLETION.md.
