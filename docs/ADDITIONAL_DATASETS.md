# 추가 배경 데이터 최종 검수 결과

2026-12-06. 두 데이터셋 다운로드와 전체 시각 검수, 탈락 삭제, 승인 학습 데이터 반영을 완료했다.

| 데이터셋 | 다운로드 원본 | 다운로드 용량 | 제공 형식 | 최종 승인 |
|---|---:|---:|---|---:|
| deepghs/anime-bg | 8,057 | 8.71GB | TAR 5개 | 1,404 |
| RicemanT/Anime-Background-Finetuning-V1.1 | 10,143 | 15.71GB | 이미지·캡션·태그 개별 파일 | 1,226 |

ZIP은 제공되지 않았다. 고정 리비전은 각각 c81334970c1317f923d42c9e2f70663f3ad1ae75 및 d6bd50b339930d724b875ec18c61b2b3a945a3b3이다. 전체 원본 디코딩과 원격 SHA-256 검증을 거쳤다. 원본 TAR과 중복 원본 폴더는 검증된 사본을 만든 뒤 제거했다.

최종 추가 승인 2,630장, 추가 다운로드 기준 총 제외 15,570장, 시각 검수 대기 0장. 최초 정리 이후의 후보 17,075장 전체를 검수했고, 기준을 통과한 이미지만 data/candidates/additional에 남겼다. 원본 바이트 합계 3.70GB. 기존 203장과 합쳐 총 2,833장을 학습용으로 내보냈다.

[상세 검수 기준과 한계](DATA_REVIEW.md), [실제 로딩 검사](training-data-preflight.json)를 참조한다. 자동 생성/제공 캡션을 사용하므로 모든 캡션의 의미를 수작업으로 확정한 데이터는 아니다.

활성 목록은 data/candidates/additional/manifest.jsonl, 최종 집계는 work/full-visual-review/completion-summary.json이다. work/additional-datasets/download-verification.json은 삭제 전 원본 검증 이력이고, candidate-index.json은 검수 인덱스를 보존하는 과거 스냅샷이다. 과거 pending 값이 현재 활성 상태를 뜻하지 않는다. 갤러리는 현재 보존된 승인 manifest를 읽는다.
