# NUI Spatial Studio

사진 한 장으로 3D Gaussian 공간을 만들고, 웹캠 손동작으로 회전·확대·축소하는 로컬 앱입니다. Apple SHARP, Diffusers, 브라우저 MediaPipe를 사용합니다. 보이지 않는 부분의 생성은 추정이며 실제 구조나 완전한 360° 복원을 보장하지 않습니다.

## 실행 환경

- Python **3.10 또는 3.11**, Node.js **22.12 이상**, npm, Git
- 검증 기준: Apple Silicon macOS / MPS. CUDA와 CPU 선택 코드는 있으나 다른 운영체제의 전체 추론은 검증하지 않았습니다. CPU 추론은 느릴 수 있습니다.
- 모델 다운로드용 인터넷과 충분한 저장 공간이 필요합니다. 모델은 여러 GB이며 Teacher·학습 데이터까지 받으면 더 커집니다.
- 특정 conda 환경 이름이나 개인 컴퓨터 경로에 의존하지 않습니다.

## 1. 설치

```bash
git clone https://github.com/dino0322/NUI-Spatial-Studio.git
cd NUI-Spatial-Studio
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
npm ci --prefix frontend
npm ci --prefix desktop
```

Python 3.11을 사용하면 첫 명령을 `python3.11 -m venv .venv`로 바꾸세요. conda를 선호하면 venv 생성·pip 설치 대신 다음을 사용합니다.

```bash
conda env create -f environment.yml
conda activate nui-spatial
```

이후 npm 설치 단계는 동일합니다. `requirements.txt`는 앱·학습에 필요한 Python 의존성이고, `requirements-data.txt`는 다중 시점 데이터 보정·압축 해제용 추가 도구입니다. 손 인식은 JavaScript MediaPipe를 사용하므로 Python mediapipe 설치는 필요하지 않습니다. SHARP 소스는 `third_party/ml-sharp/src`에서 읽습니다. 해당 라이브러리의 별도 requirements를 설치하면 이 프로젝트의 PyTorch 버전과 충돌할 수 있으므로 루트 requirements를 사용하세요.

## 2. 모델 준비 및 빌드

```bash
python scripts/setup_runtime.py
npm run build --prefix frontend
python scripts/verify_environment.py
```

준비 스크립트는 SHARP, SD1.5, Depth Anything, Depth ControlNet, CLIP과 손 인식 모델/WASM을 해당 프로젝트 경로에 준비합니다. 학습 데이터와 SDXL Teacher는 내려받지 않습니다. 다운로드 후 프런트엔드를 빌드해야 손 인식 파일이 결과물에 포함됩니다.

Hugging Face 인증이 필요한 경우 같은 환경에서 `hf auth login` 후 `python scripts/setup_runtime.py --authenticated`를 사용하세요. 토큰을 소스나 명령 인자로 기록하지 마세요. 다운로드에는 각 모델의 이용 조건이 적용됩니다.

## 3. 실행

데스크톱 앱:

```bash
npm start --prefix desktop
```

또는 로컬 브라우저:

```bash
bash scripts/run.sh
```

브라우저에서 http://127.0.0.1:8000 에 접속합니다. 카메라 사용을 허용하면 손동작으로 조작할 수 있습니다. 기본은 **원본** 스타일입니다. 학습된 스타일 LoRA와 공간 보완 체크포인트는 저장소에 포함하지 않으며, 신규 설치에서 기존 학습 결과가 자동으로 재현되는 것은 아닙니다.

실행·학습 스크립트는 `NUI_PYTHON` 지정 → 활성화된 venv/conda → 프로젝트 `.venv` → PATH의 Python 순으로 선택합니다. 다른 환경을 쓰려면 `export NUI_PYTHON="$(python -c 'import sys; print(sys.executable)')"`로 지정하세요.

macOS Apple Silicon에서 `npm run package --prefix desktop`으로 로컬 앱을 패키징할 수 있습니다. Python·모델을 번들에 포함하는 독립 설치 파일은 아닙니다. 프로젝트나 환경 경로를 옮겼다면 다시 패키징하세요. Windows는 bash 스크립트 대신 활성화한 Python으로 `python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000`을 실행할 수 있으나 전체 지원을 검증하지 않았습니다.

## 조작

- 사진 업로드 → 장면 준비 → 사진을 집어 공간에 놓기. 카메라 없이 마우스나 Space도 사용할 수 있습니다.
- 한 손 핀치 이동: 회전.
- 양손 엄지·검지를 살짝 벌려 집은 상태에서 손 사이를 벌리면 확대, 모으면 축소.
- 손가락을 크게 펴거나 추적이 끊기면 확대·축소를 멈춥니다.
- 웹캠 처리는 브라우저 내부에서 수행합니다. 입력·생성 결과는 로컬 `runs/`에 저장됩니다.

## 데이터 구축 및 재학습

**새로 clone한 저장소에는 데이터·승인 manifest·모델 체크포인트가 없습니다.** docs의 수량과 성능은 개발 당시 기록이며 현재 설치의 준비 상태를 뜻하지 않습니다.

```bash
bash train.sh check
hf auth login
bash train.sh download
python scripts/download_photos.py
bash train.sh prepare
```

`train.sh download`는 학습용 모델·SDXL Teacher·스타일 데이터까지 다운로드하므로 앱 실행만 할 때는 필요하지 않습니다. 후보 데이터는 품질·라이선스·중복·split을 검수하고 승인해야 합니다. 준비된 후보를 자동 승인하지 않습니다. 검수와 export 절차는 [데이터 검수 기록](docs/DATA_REVIEW.md) 및 `training/export_approved.py --help`를 참고하세요.

승인 데이터 준비 후:

```bash
bash train.sh smoke
bash train.sh full
bash train.sh resume
```

스타일 LoRA는 `checkpoints/style-lora/`에 저장됩니다. 합성 데이터는 `bash train.sh synthetic`으로 만들고 별도 검수합니다. GPU를 기본 요구하며 CPU 실험은 `--allow-cpu`로 명시합니다.

공간 보완 학습은 스타일 학습과 별개입니다. [다중 시점 데이터 출처](docs/MULTIVIEW_DATASETS.md), [공간 학습 절차](docs/SPATIAL_TRAINING.md)를 확인한 후:

```bash
python -m pip install -r requirements-data.txt
bash train_spatial.sh prepare
bash train_spatial.sh check
bash train_spatial.sh smoke
bash train_spatial.sh full
```

`prepare` 전에 원본 데이터가 문서에 지정된 경로에 있어야 합니다. 데이터 다운로드·라이선스와 승인 상태는 사용자가 확인해야 합니다. 학습 성공만으로 생성 품질 향상을 보장하지 않으며, held-out 평가와 시각 검수가 필요합니다.

## 검증

```bash
python -m pytest -q
npm test --prefix frontend
npm test --prefix desktop
npm run build --prefix frontend
```

모델·데이터가 필요한 검사는 준비 상태에 따라 실행이 제한됩니다. 단위 테스트 통과와 실제 모델 추론 성공은 별개입니다.

## 출처와 이용 조건

- [Apple SHARP](https://github.com/apple-aiml-research/ml-sharp): 코드 및 모델 조건은 `third_party/ml-sharp/LICENSE*` 확인.
- [Diffusers](https://github.com/huggingface/diffusers), [MediaPipe](https://github.com/google-ai-edge/mediapipe).
- [SD1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5), [Depth ControlNet](https://huggingface.co/lllyasviel/control_v11f1p_sd15_depth), [Depth Anything V2](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf).
- [Storybook 데이터](https://huggingface.co/datasets/neonforestmist/GPT_Storybook_Anime_Style_Images). 추가 데이터 출처·검수 기록은 docs 참고.

외부 코드의 라이선스 파일을 보존합니다. 저장소 공개가 외부 모델·데이터의 이용 조건을 대체하지 않습니다.

## 발표 자료

- [발표자료](submission/NUI_Spatial_Studio_발표자료.pptx)
- [5분 발표 대본](submission/발표대본_5분.txt)
- [녹화·제출 안내](submission/녹화_제출안내.txt)
- [개발 계획](docs/DEVELOPMENT_PLAN.md)
