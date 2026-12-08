## 발표 및 제출 자료

- [발표자료](submission/NUI_Spatial_Studio_발표자료.pptx)
- [5분 발표 대본](submission/발표대본_5분.txt)
- [녹화·제출 안내](submission/녹화_제출안내.txt)

대용량 모델과 원본 데이터는 포함하지 않습니다. 데이터 출처와 경로는 발표자료 및 docs 문서를 참고하세요. 로컬 실행 경로는 각 환경에 맞게 설정해야 합니다.

# NUI Spatial Studio

단일 사진 → 선택적 Style LoRA + Depth ControlNet → Apple SHARP Gaussian PLY → 로컬 웹 뷰어.

## 실행 — 기존 conda 환경

```bash
conda activate cvmax26
cd /Users/son/Documents/Codex/2026-12-06/new-chat/outputs/NUI-Spatial-Studio
zsh scripts/run.sh
```

브라우저: http://127.0.0.1:8000 . 프런트엔드 빌드가 포함되어 있습니다. 수정 후 `cd frontend && npm run build`.

실행 환경은 **cvmax26**입니다. 초기 확인 중 만들어진 `.venv`는 앱 실행에 사용하지 않습니다. 기존 CVFinal 소스에서 가져온 부분과 환경 버전은 `docs/NUI_INTEGRATION.md`에 기록했습니다.

## 모델 및 데이터 준비

```bash
python scripts/download_assets.py
python scripts/download_photos.py
python training/prepare_dataset.py
```

`docs/assets.json`에 다운로드 revision·경로·라이선스·완료 상태가 저장됩니다. 이미지별 원본 출처와 저작자는 `data/manifests/source_photos.jsonl`에 저장됩니다. 기본 prepare는 Storybook 후보를 만들며 Anime CC0를 자동 혼합하지 않습니다. 추가 두 데이터셋은 전수 검수 후 탈락·중복 원본을 삭제했고, 승인 2,630장을 기존 승인 203장과 통합했습니다.

자동 선별은 파일/해상도/장면 caption/pHash를 검사합니다. **시각 검수는 별도이며 accepted=false로 기록됩니다.** 최종 학습에 앞서 원본과 합성 데이터의 품질을 확인해야 합니다. 수량·범주 할당·split 목표는 계획서의 목표입니다. 현재 승인 결과는 [검수 보고서](docs/DATA_REVIEW.md), 실제 로딩 검사는 `docs/training-data-preflight.json`을 확인하세요. `docs/dataset-quality.json`은 과거 prepare 결과입니다.

## 합성 및 학습

프로젝트 루트의 `train.sh`는 기존 **cvmax26** Python을 직접 사용합니다. 별도 conda activate 없이도 실행할 수 있습니다.

```bash
./train.sh check
./train.sh download    # 현재 HF 로그인 사용, 토큰 출력 없음
./train.sh prepare
./train.sh smoke       # 10-step 검증
./train.sh full        # 승인 데이터로 1500-step 학습
./train.sh resume      # latest checkpoint 재개
```

`./train.sh --help`에서 옵션을 확인하세요. 학습 로그는 `runs/logs/`에 저장됩니다. 현재는 시각 검수와 승인 데이터 내보내기가 완료되어 `./train.sh full`로 시작할 수 있습니다(학습 2,421장, 검증 280장, 스타일 평가 132장). `prepare`를 다시 실행할 필요는 없습니다. `--allow-unreviewed`를 명시한 진단 학습은 `unreviewed-lora`에 저장되며 앱의 최종 모델로 사용되지 않습니다.

```bash
python -c "import torch; print(torch.__version__, torch.backends.mps.is_available())"
python training/generate_synthetic.py --limit 300
python training/train_lora.py --smoke
python training/export_approved.py data/manifests/train.jsonl data/manifests/val.jsonl data/manifests/style_test.jsonl data/manifests/synthetic-candidates.jsonl
python training/train_lora.py --steps 1500
python evaluation/run_benchmark.py --limit 50
```

학습 wrapper는 GPU가 없으면 멈추며, CPU 실행은 `--allow-cpu`로 명시합니다. smoke는 10 optimizer steps, 본 학습은 1500 steps입니다. 학습 전 validation/style test를 고정합니다. 합성 결과는 승인 전까지 학습 manifest에 자동 편입하지 않습니다. 학습된 adapter가 없으면 Anime 기능은 비활성화됩니다. 임의의 미학습 adapter를 최종 결과로 표시하지 않습니다.

LoRA 실행 후 adapter gradient·저장/재로딩·고정 validation 평가를 추가로 확인해야 하며, 현재 실행 성공 여부는 `docs/STATUS.md`를 참조하세요. 다중 시점 reprojection/LPIPS는 아직 구현되지 않았고 결과로 보고하지 않습니다.

## 조작 및 보관

- 마우스 드래그/방향키: 시점 이동, 휠: 제한된 dolly, 초기화 버튼: 원점 복귀.
- 손 제스처 켜기: 사용자가 웹캠을 허용하면 브라우저 안에서만 처리. 한 손 핀치 이동은 회전. 양손 엄지·검지를 살짝 벌려 집은 상태에서 손 사이를 벌리면 확대, 모으면 축소한다. 손가락을 크게 펴거나 손 추적이 끊기면 확대·축소가 멈춘다.
- 생성 중 취소는 현재 모델 단계가 끝난 다음 처리. 완료/실패 작업의 삭제 버튼은 해당 로컬 작업 파일을 삭제.
- `runs/`에 입력·결과·로그가 남습니다. 자동 업로드/외부 전송 없음. 서버는 127.0.0.1에만 바인딩.

## 검증

```bash
python -m pytest -q
cd frontend
npm test
npm run build
```

모델 추론 성공과 단위 테스트 성공은 별개입니다. API 단위 테스트는 테스트 fixture를 사용하며 실제 SHARP 결과로 취급하지 않습니다.

## 출처와 이용 조건

- [Apple SHARP](https://github.com/apple-aiml-research/ml-sharp): 모델은 연구 목적 라이선스. 원본 LICENSE/ LICENSE_MODEL은 third_party에 보존.
- [Storybook](https://huggingface.co/datasets/neonforestmist/GPT_Storybook_Anime_Style_Images): Apache-2.0 표기.
- [Anime CC0](https://huggingface.co/datasets/alfredplpl/anime-with-caption-cc0): CC0-1.0 표기.
- SD1.5 / ControlNet / SDXL의 모델 카드는 각 체크포인트 폴더에 보존.
- Commons 사진은 파일별 라이선스·저작자·출처를 manifest에 보존.

설계 문서: `docs/DEVELOPMENT_PLAN.md`. 단일 사진에서 보이지 않는 실제 구조나 완전한 360° 복원은 보장하지 않습니다.

웹캠 위 사진 카드와 핀치 입자 인터랙션은 [NUI 연동 문서](docs/NUI_INTEGRATION.md)를 참고하세요. 기본 3D 필드는 실제 SHARP 좌표를 샘플링한 미리보기이고, 전체 PLY 렌더는 Gaussian 보기에서 사용할 수 있습니다.
