제출용 소스코드 스냅샷 (2026-12-08)
압축 해제 기준 경로: NUI-Spatial-Studio/
모델·이미지·실행 산출물·가상환경·node_modules는 포함하지 않습니다.
데이터 경로: data/approved/{train,val,style_test}/ 및 data/multiview/{eth3d,hypersim}/geometry/
분할 목록: data/manifests/ 및 data/multiview/pilot-v2/
공식 데이터 링크: docs/ADDITIONAL_DATASETS.md, docs/MULTIVIEW_DATASETS.md 및 PPT 13쪽.
모델 출처와 리비전: docs/assets.json
설치·실행: README.md, docs/DESKTOP.md, requirements-cvmax26.txt
학습: ./train.sh full / ./train_spatial.sh full / ./train_spatial_extra.sh full
재현하려면 원본 데이터·모델 다운로드와 npm 의존성 설치가 별도로 필요합니다.
기존 manifest의 절대 경로는 현재 머신 기록이며 다른 환경에서는 prepare/export 스크립트로 경로를 재구성하세요.
현재 설정: 기존 SD1.5 inpaint, 공간 v1 best.pt. 공간 생성용 Depth ControlNet은 비활성화.
개발 과정 일부 문서는 시점별 기록이므로 최신 설정은 코드와 docs/SCENE_COMPLETION.md 마지막 절을 따릅니다.
AI(Codex) 보조로 코드 작성·데이터 검수·발표자료 정리를 수행했습니다.
