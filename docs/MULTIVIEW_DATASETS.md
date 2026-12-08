# 공간 보완 학습용 데이터 수집 — 2026-12-07

## 필요한 데이터와 학습 방식

목표는 단일 사진의 스타일 변경이 아니라, 시점을 돌려도 건물·바닥·가려진 부분의 위치와 형태가 일관되는 공간 생성이다. 기존 스타일 LoRA에 사진만 추가하는 학습과 별도 작업이다.

필수 항목:
- 같은 정적 장면을 여러 방향에서 촬영한 RGB와 정확한 내부/외부 카메라 파라미터.
- 깊이 또는 3D 표면, 유효 깊이 마스크, 가림/새로 드러나는 영역 마스크.
- 실내, 도로, 건물 외벽, 자연, 주야간과 날씨의 다양성. 인접 프레임 수를 장면 다양성으로 계산하지 않는다.
- 입력 시점에서 숨겨진 부분이 목표 시점에는 실제로 보이는 학습 쌍. 단순 복제·반사 확장은 정답으로 쓰지 않는다.

기본 학습 쌍은 source RGB + source depth + 상대 pose → target RGB/depth 및 visibility mask. RGB/depth 재투영과 가림 판정을 검증한 뒤 모델 입력을 구성해야 한다. 단일 사진에서 실제 뒷면을 유일하게 알 수는 없으므로 목표는 그럴듯하면서 여러 시점에서 일관되는 결과다.

## 후보와 실제 수집 상태

| 자료 | 용도와 제공 정보 | 상태 / 제약 |
|---|---|---|
| [ETH3D](https://www.eth3d.net/datasets) | 실내/야외 다중 시점 RGB, COLMAP 카메라, 레이저 스캔에서 렌더링한 깊이. 재투영·직선 구조·가림 검사에 적합 | office, terrace, meadow의 원본 JPEG+depth 6개 7z 수집. 아래 자동 검수 결과 참고. |
| [DL3DV 480P](https://huggingface.co/datasets/DL3DV/DL3DV-ALL-480P) | 다양한 실제 장면의 RGB와 pose. 공간 완성 일반화용 주 후보. 기본 RGB+pose를 실측 깊이 정답으로 취급하면 안 됨 | 현재 HF 로그인 토큰은 있지만 실제 ZIP 요청은 GatedRepoError. 정보 공유·조건 동의 및 접근 권한 필요. 미다운로드. 전체 저장소 표시는 약 811GB로, 장면별 ZIP 선별 권장. |
| [ScanNet++](https://scannetpp.mlsg.cit.tum.de/scannetpp/) | 1,000개 이상 실내 장면, 레이저 스캔, DSLR, iPhone RGB-D. 벽·방 구조 보완에 적합 | 별도 계정/신청 승인과 이용 조건 필요. 미다운로드. |
| [Hypersim](https://github.com/apple-aiml-research/ml-hypersim) | 합성 실내의 카메라·밀집 라벨. 정확한 깊이/가림 감독 보강 후보 | 공개 이미지 배포 74,619장. 전체 약 1.9TB, 장면별 ZIP 1–20GB. ai_001_001 / ai_001_003 / ai_001_004의 공식 ZIP 3개 수집 및 검사 완료. 원본 3D 자산/triangle mesh는 별도 구매 대상이므로 무료 이미지 배포와 구분. |

ETH3D 데이터는 [CC BY-NC-SA 4.0](https://www.eth3d.net/)이다. 비상업적 연구용으로 분리 보관한다. Hypersim 이미지 데이터는 공식 README 기준 CC BY-SA 3.0이며, ScanNet++는 별도 Terms of Use를 확인해야 한다. 접근 신청이나 개인 정보 제출은 수행하지 않았다.

## ETH3D 형식 주의사항

[공식 문서](https://www.eth3d.net/documentation)에 따르면 depth 파일은 확장자가 JPG지만 JPEG가 아니다. 원본 distorted RGB와 대응하는 행 우선 float32 바이너리이며 무효 픽셀은 infinity다. DSLR 깊이는 원본 해상도에서 조밀하지 않다.

수집한 calibration은 THIN_PRISM_FISHEYE다. 단순 pinhole 식에 그대로 넣으면 기하가 틀어진다. RGB와 depth를 함께 undistort하고 새 내부 파라미터를 생성해야 한다. COLMAP pose는 world-to-camera이며 학습기에 맞게 변환해야 한다.

## 검수와 다음 단계

이번 검수는 압축 해제/CRC, 모든 RGB 디코딩, 카메라 크기 일치, quaternion 정규화, pose/내부 파라미터 유한값, depth 크기/유효값 및 RGB-depth 일대일 대응이다. 이것만으로 학습 품질을 승인하지 않는다.

다음은 왜곡 보정 → 다중 시점 재투영 오차/가림 검사 → 동적 물체·반사·블러 제외 → 유효한 source/target 쌍 생성이다. 검증 기준은 각 검사의 분포와 시각 검수로 정하고, 부적합 쌍을 억지로 늘리지 않는다. 건물의 직선/평면 오차, 홀드아웃 시점 영상 오차, 깊이 일관성을 현재 모델과 비교한다.

분할은 장면 단위이며 같은 장소의 인접 프레임을 train/val/test에 나누지 않는다. ETH3D 3개 장면은 파이프라인 확인용으로 작고, 단독 본학습이나 일반화 성능 주장에 충분하지 않다. 본학습은 다양한 실제 장면을 확보하고 장면 단위 홀드아웃 평가를 구성한 다음 진행한다. 기존 350장 스타일 학습 데이터와 별도 디렉터리로 유지한다.

## 재현 파일

- `scripts/collect_multiview.py`: 공식 ETH3D 6개 아카이브 이어받기, 크기·SHA256 기록.
- `scripts/validate_multiview.py`: 전체 RGB/depth/calibration 무결성 검사 및 미리보기.
- `data/multiview/eth3d/downloads.json`: 다운로드 URL·해시·크기·라이선스.
- `data/multiview/eth3d/frames.jsonl`: 프레임별 상대 경로, 카메라, pose, depth 유효 비율.
- `data/multiview/eth3d/validation.json`: 실제 검수 결과. training_approved=false는 기하 학습 쌍 검수가 아직 남았다는 의미.
- `data/multiview/dl3dv-access.json`: 실제 유효 크기의 ZIP 후보와 접근 검사 결과. 작은 ZIP 순서는 수집 가능성 탐색일 뿐 품질 순위가 아니다.

압축 해제 도구 py7zr는 `/tmp/nui-multiview-tools`에만 설치하여 기존 cvmax26 패키지를 변경하지 않았다. 이후 재실행 시 해당 임시 폴더가 없다면 도구를 별도로 설치해야 한다.

## 수집 완료 결과

총 3개 장면, RGB 64장, 대응 깊이 64개와 카메라 정보를 확보했다. 모든 프레임의 위 무결성 검사를 통과했다.

| 장면 | RGB / 깊이 | 평균 유효 깊이 비율 |
|---|---:|---:|
| office | 26 / 26 | 22.6% |
| terrace | 23 / 23 | 24.3% |
| meadow | 15 / 15 | 14.6% |

아카이브 1.67GB + 해제 파일 6.96GB, 합계 약 8.63GB다. 깊이가 드문 영역은 학습에서 무효 마스크로 제외해야 하며, 전 픽셀에 깊이 정답이 있다고 가정할 수 없다. 9장 contact sheet로 장면/시점 구성을 추가 확인했다.


## 왜곡 보정·다중 시점 검수 완료 (후속)

ETH3D 64장 모두 COLMAP의 THIN_PRISM_FISHEYE 모델 그대로 사용해 RGB와 깊이를 함께 pinhole 1008×672로 보정했다. RGB는 선형 보간, 깊이는 최근접 보간을 적용했고, 무효 깊이 및 깊이 경계를 마스킹했다. 원본 아카이브/파일은 보존했다. COLMAP 픽셀 중심 (0.5,0.5), world-to-camera 변환을 사용한다.

왜곡 투영/역투영 왕복 최대 오차 2.45e-10(정규화 좌표), 기존 SfM 관측점 재투영 중앙값은 원본 해상도 약 0.79–0.82px이다. 후자는 카메라/좌표 구현 확인이며 독립적인 실측 정답 평가는 아니다. 알려진 평면 이동은 통과하고 잘못된 깊이, 완전 가림, 깊이 부재는 탈락하는 회귀 검사도 통과했다.

시점 쌍 기준은 실행 전에 고정했다. 각 방향에서 유효 비교 300점 이상, 표본 대비 겹침 2% 이상, 가려지지 않은 비교점의 깊이 일치율 90% 이상, 상대 깊이 오차 중앙값 1% / 90백분위 2% 이하, 원래 시점으로 왕복한 픽셀 오차 중앙값 1px / 90백분위 2px 이하를 모두 요구했다. 가려진 점은 오차 계산에서 분리하며 두 방향 모두 통과해야 쌍을 채택했다. 표본 기반 기하 검사로 모든 픽셀/새로 드러나는 영역의 외관 정확도를 보장하지 않는다.

| 자료/장면 | 프레임 | 양방향 통과 쌍 |
|---|---:|---:|
| ETH3D office | 26 | 150 |
| ETH3D terrace | 23 | 113 |
| ETH3D meadow | 15 | 46 |
| Hypersim ai_001_001 | 98 | 207 |
| Hypersim ai_001_003 | 100 | 324 |
| Hypersim ai_001_004 | 100 | 257 |
| 합계 | 362 | 1,097 |

ETH3D는 모든 서로 다른 프레임의 방향 있는 조합 1,366개를 검사했다. Hypersim은 같은 카메라 궤적에서 1/5/10/20 프레임 간격으로 정한 2,152개 방향 있는 조합을 검사했다. Hypersim 전체 조합을 검사한 것은 아니다. 불합격 조합은 쌍 manifest에서 제외하고 사유/측정값을 audit에 보존했다.

Hypersim ZIP 3개 약 6.54GB를 공식 Apple 서버에서 승인/로그인 없이 다운로드했다. 모든 ZIP member CRC, 사용 RGB 전체 디코딩, 깊이 크기/유효값, 카메라 회전 직교성·행렬식을 확인했다. Euclidean 거리 깊이는 ray norm으로 나누어 Z 깊이로 변환하고, 카메라 위치에 meters_per_asset_unit을 적용했다. OpenGL 축을 CV 축으로 변환했으며 공식 장면별 내부 파라미터를 사용했다. 현재 어댑터는 표준 pinhole인 이 세 장면을 지원하며 tilt-shift 행렬을 만났을 때 거부한다. 원본 HDR 등 나머지 modality는 ZIP 안에 보존하고 필요한 RGB/depth/camera만 풀었다.

ETH3D의 각 장면에서 통과 쌍 중 p90 왕복 오차가 가장 높은 쌍을 시각화해 재투영 겹침을 확인했다. Hypersim 장면 미리보기에서는 욕실·사무실·거실의 서로 다른 구성이 확인된다. 전체 프레임을 사람이 개별 시각 승인했다는 의미는 아니다.

### 결과 파일과 실행

- `data/multiview/eth3d/geometry/`: 보정 RGB/깊이, frames.json, pair-audit.jsonl, pairs.jsonl, report.json, independent-checks.json, undistortion-contact.jpg, reprojection-review.jpg
- `data/multiview/hypersim/`: 공식 원본 ZIP, downloads.json(출처/크기/SHA256), extracted/, geometry/, contact-sheet.jpg
- `data/multiview/pilot/`: 장면별로 분리한 train 470 / val 324 / test 303쌍과 상대 카메라 변환. 공식 benchmark split이 아닌 내부 파이프라인 실험용 분할이다.

```sh
PYTHONPATH=/tmp/nui-geometry-tools /opt/homebrew/anaconda3/envs/cvmax26/bin/python scripts/prepare_multiview_geometry.py
PYTHONPATH=/tmp/nui-geometry-tools /opt/homebrew/anaconda3/envs/cvmax26/bin/python scripts/check_multiview_geometry.py
PYTHONPATH=/tmp/nui-geometry-tools /opt/homebrew/anaconda3/envs/cvmax26/bin/python scripts/prepare_hypersim.py
/opt/homebrew/anaconda3/envs/cvmax26/bin/python scripts/export_multiview_pilot.py
```

pycolmap 4.2.1과 h5py 3.16.0은 임시 `/tmp/nui-geometry-tools`에 설치했다. cvmax26 기존 의존성은 변경하지 않았다. 임시 폴더가 사라지면 도구 재설치가 필요하다.

### 이 데이터로 바로 재학습할 수 있는가?

기하 학습 파이프라인을 시험할 자료는 마련됐다. 그러나 현재 `training/train_lora.py`는 단일 이미지/텍스트 기반 스타일 LoRA라서 이 manifest를 소비하거나 카메라·깊이·가림 일관성을 학습하지 않는다. `train.sh full`을 다시 돌리는 방식으로 이번 공간 문제를 해결할 수 없다.

다음 구현은 (1) source RGB-D를 target camera로 재투영하고 known/disoccluded/invalid 마스크 생성, (2) 재투영 이미지와 마스크·상대 pose를 조건으로 받는 공간 보완 학습기 구성, (3) 관측 영역 보존과 신규 영역 복원 및 다시점 일관성을 함께 학습, (4) 장면 홀드아웃에서 현재 무학습 보완 파이프라인과 비교하는 순서다. 깊이와 건물 형태 자체를 개선하려면 깊이/기하 모델의 감독과 손실도 필요하다.

현재 6개 장면은 소규모 과적합·파이프라인 실험에는 유용하나 일반화를 주장할 본학습 규모는 아니다. 합성/실사 도메인 차이, 야간·눈·도시 다양성 부족도 남아 있다. 이번 턴에는 재학습을 시작하거나 기존 체크포인트를 덮어쓰지 않았다. `training_approved=false`는 무결성/기하 검수 실패가 아니라 새 학습기·가림 마스크·학습용 시각 검수가 아직 준비되지 않았음을 뜻한다.

## 재학습 쉘 진입점

`./train_spatial.sh check`는 모든 분할의 1,097쌍을 읽어 경로 존재, 기하 통과 표시, 중복/자기 자신 쌍, 회전/상대 pose, 장면 누수와 manifest 개수를 검사한다. `plan`은 검사 결과와 남은 학습기 연결 사항을 출력한다. `prepare`는 받은 자료의 기하 준비 파이프라인을 재실행한다. `tools`는 임시 보정 패키지가 사라진 경우 프로젝트 .cache에 pycolmap/h5py만 설치한다.

`smoke/full/resume`은 아직 학습 명령이 아니다. 준비 상태를 검사한 뒤 공간 학습기가 미구현임을 알리고 종료 코드 3으로 중단한다. 존재하지 않는 trainer 호출이나 기존 스타일 학습으로 대체하지 않는다. 실제 smoke/full 및 체크포인트 재개 옵션은 공간 학습기 구현 시 연결해야 한다. 이번 요청에서는 학습을 실행하지 않았다.

## 학습기 연결 업데이트

위의 미구현/종료코드3 설명은 초기 스크립트 상태다. 이후 경량 RGB-D residual pilot 학습기와 데이터 어댑터, checkpoint/resume/eval을 연결했다. 현재 명령과 모델 범위는 [SPATIAL_TRAINING.md](SPATIAL_TRAINING.md)를 따른다. 기하 데이터의 `training_approved=false`는 여전히 production 품질 승인 상태를 나타내며, pilot 실험은 geometry_passed 쌍으로 실행한다.

## 추가 확보 및 기존 모델 적용 후속

2026-12-07 추가 공개 다운로드 완료: Hypersim ai_002_001(100프레임/324쌍), ai_003_001(200프레임/305쌍), 실사 야외 ETH3D courtyard(38프레임/194쌍). 총 **338프레임, 양방향 기하 검사 통과 823쌍** 추가. 원본 크기/해시/CRC 및 카메라/깊이 검사, ETH3D 왜곡 보정까지 수행했다. 기존과 동일한 수치 기준을 적용했다. Hypersim은 지정 시간 간격 후보, ETH3D는 모든 방향 조합을 검사했다.

`data/multiview/expansion/candidate-pairs.jsonl`에 신규 후보만 기록하고 `collection-report.json`에 수량을 저장했다. 기존 `pilot/train,val,test.jsonl`은 변경하지 않았다. 기존 검증/테스트 장면을 학습에 섞거나 기존 체크포인트를 새로운 manifest로 덮어쓰지 않았다. 다음 학습용 manifest는 별도 버전으로 만들고 기존 홀드아웃을 유지해야 한다. 추가 장면의 기하 검사는 완료됐지만 모든 프레임을 개별 시각 승인한 상태는 아니다.

앱 보정 시험 적용은 SPATIAL_TRAINING.md의 후속 절 참고. 사용자 지정 강도50%, best.pt 100step 사용.
