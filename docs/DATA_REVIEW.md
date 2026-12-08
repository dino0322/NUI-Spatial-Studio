# 전체 추가 데이터 검수 완료

2026-12-06 · full-scene-review-v2 · 사용자 요청에 따른 Codex AI 검수 및 학습용 승인.

| 항목 | 수량 |
|---|---:|
| 추가 다운로드 원본 | 18,200 |
| 최초 중복·해상도·표본 검사 제외 | 1,125 |
| 이번 전수 검수 | 17,075 |
| 1차 시각 검사 제외 | 11,594 |
| 확대 검사 | 5,481 |
| 확대 검사 제외 | 2,794 |
| 최종 장면 변형 중복 제외 | 44 |
| 원본 문자 영역 재확인 제외 | 13 |
| 추가 승인 | 2,630 |
| 시각 검수 대기 | 0 |
| 기존 승인 유지 | 203 |
| 전체 학습용 승인 | 2,833 |
| train | 2,421 |
| val | 280 |
| style_test | 132 |

17,075장을 40장 단위 contact sheet로 전수 선별하고, 남은 5,481장 모두를 이미지당 최대 512×360px로 다시 보았다. 공간 구조가 보이는 컬러 애니메이션/회화풍 실내·건축·거리·자연 장면을 선택했다. 인물·동물·정물 중심, 하늘 중심, 사진/3D 렌더, 단색 스케치, 과도한 판타지, 서명·워터마크·저작권 표시 등은 제외했다. 작은 인물이나 동물이 주변 공간에 비해 작게 나타나는 장면은 허용했다. 장면 속 간판은 외부 표기와 구분했다.

기존 203장과 추가 시각 통과본을 함께 pHash 거리 12 이하로 검색하고, 좌우 반전·중앙 크롭·dHash와 밝기 정규화 상관도 검색도 보완했다. 검색된 쌍과 검수 중 발견한 변형 쌍은 나란히 보며 판단했다. 같은 장면의 크롭·조명·계절 변형은 대표 1장만 남겼고, 같은 출처의 다른 구도는 source_id를 묶어 분할했다. 해시 유사성만으로 다른 장면을 삭제하지 않았다.

최종 후보 2,643장의 상·하단 13%를 macOS Vision OCR로 보완 검사했다. 검출 문자 영역은 원본 크롭과 전체 장면을 함께 보고 판정했다. OCR이 못 읽은 미세한 표기를 모두 배제했다고 보장하는 검사는 아니다.

추가 데이터 탈락 14,445장의 원본과 썸네일을 삭제했다. 이번 전수 검수로 원본 약 19.58GB를 정리했다. 최초 제외 1,125장을 포함하면 다운로드 18,200장 중 15,570장을 제외한 결과다. 탈락 이미지가 함께 들어간 임시 contact sheet도 제거했으며, 삭제 이유·해시·출처·리비전은 텍스트 감사 기록으로 남겼다. 기존 승인 203장의 이미지와 분할은 보존했다.

캡션은 RicemanT 원문 첫 문장 또는 로컬 gemma3:4b가 단일 이미지를 보고 생성한 간결한 설명에 `nui_anime_style` 트리거를 붙였다. 제공 캡션 24장과 생성 캡션 표본을 이미지와 대조했고, 발견한 오류는 caption-overrides.json에 별도로 기록해 반영했다. 이미지 적합성 검수와 자동 캡션 생성은 별도다. 모든 캡션의 세부 의미를 사람이 확인한 데이터라는 뜻은 아니다. 이번 전수 판정의 범위는 추가 두 데이터셋의 17,075장이다.

검증: 승인 2,833장 모두 export SHA-256 일치, 정확히 같은 파일 중복 0건, source_id 분할 교차 0건. cvmax26의 실제 datasets ImageFolder 로딩, 512px RGB 텐서 변환, CLIP 77-token 입력 생성 통과. 77-token 초과 캡션은 {'train': 10, 'val': 1}이며 학습기의 truncation을 사용한다. 본 학습은 시작하지 않았다. 이 도구 세션에서는 MPS가 보이지 않을 수 있으며, 사용자의 일반 터미널에서 기존 smoke 성공을 확인한 이력이 있다.

```bash
./train.sh full
```

기본 1,500 optimizer steps. `train`만 최적화에 사용하고 val/style_test는 보존한다. upstream 검증은 고정 프롬프트 이미지 생성이며 별도 held-out loss 평가는 구현되어 있지 않다. 학습 결과는 checkpoints/style-lora에 저장된다.

- 활성 승인 manifest: data/manifests/{train,val,style_test}.jsonl
- 추가 승인 및 출처: data/candidates/additional/manifest.jsonl
- 학습 export: data/approved/{train,val,style_test}/
- 전수 판정: work/full-visual-review/final-decisions.jsonl
- 삭제 기록: work/full-visual-review/deletion-ledger.jsonl
- 집계: work/full-visual-review/completion-summary.json
- 실행 입력 검사: docs/training-data-preflight.json
- 보존 이미지 갤러리: work/additional-datasets/index.html

prepare는 검수된 manifest가 있으면 덮어쓰기를 중단한다. 과거 candidate-index.json은 삭제된 행도 포함하는 고정 인덱스 감사 자료이며 활성 검수 대기 목록이 아니다.
