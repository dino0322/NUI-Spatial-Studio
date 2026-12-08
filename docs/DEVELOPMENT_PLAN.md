# NUI Spatial Studio — 개발 명세서

> Animation Style-Aware Single-Image 3D Scene Reconstruction with Natural User Interface  
> 버전: v1.0 · 작성일: 2026-12-06 · 상태: 구현 전 설계

## 2026-12-07 사용자 인터랙션 변경

웹캠 전체 배경 위에 사진 업로드 카드와 3D 필드를 배치한다. 장면 준비 완료 시 체크 애니메이션을 보여주고, 사진 위 핀치로 사진 색 입자를 손끝에 모은 뒤 핀치를 펴면 옆의 3D 필드로 전개한다. 황금빛 장식 입자 효과는 사용하지 않는다. 현재 구현·검증 범위와 원래 NUI 매핑 대비 변경점은 [NUI_INTEGRATION.md](NUI_INTEGRATION.md)를 따른다. 실제 공간 AR 앵커는 별도 범위다.

## 1. 프로젝트 개요

사용자가 사진 한 장을 업로드하면 원본 또는 학습된 애니메이션 스타일의 3D Gaussian 장면을 생성하고, 기존 NUI의 손동작 인터페이스를 활용하여 제한된 범위에서 시점을 이동하며 감상할 수 있는 시스템을 개발한다.

### 1.1 연구 질문

직접 학습한 Style LoRA와 사전 학습된 Depth ControlNet을 결합하면, 일반적인 Img2Img 대비 원본 사진의 공간 배치를 더 잘 유지하면서 목표 애니메이션 스타일의 장면을 생성할 수 있는가?

### 1.2 범위

- 입력: 단일 RGB 사진(JPEG/PNG).
- 출력: 스타일 이미지, 3D Gaussian PLY, 브라우저 기반 인터랙티브 뷰어.
- 학습: Stable Diffusion 1.5 U-Net의 Style LoRA 한 개.
- 동결: SD 기본 가중치, VAE, Text Encoder, Depth ControlNet, Depth Anything V2, Apple SHARP.
- 기존 NUI의 카메라 및 제스처 처리 기능 재사용. 기존 저장소 구조는 구현 착수 시 확인한다.
- 제외: SHARP 재학습, 완전한 360도 공간 복원, VR 헤드셋 필수 사용, 여러 스타일별 LoRA 학습, 별도의 대규모 ablation.
- 단일 사진으로 관측되지 않은 공간의 실제 구조를 복원했다고 주장하지 않는다. 결과는 제한된 novel view synthesis이다.

## 2. 시스템 아키텍처

```mermaid
flowchart TD
    I[Original RGB photo] --> D[Depth Anything V2 Small]
    I --> S[SD 1.5 Img2Img + Style LoRA]
    D --> C[Depth ControlNet]
    C --> S
    S --> R[Stylized RGB]
    R --> G[Apple SHARP]
    I --> O[Apple SHARP: original mode]
    G --> P[Gaussian PLY]
    O --> P
    P --> V[Three.js Gaussian viewer]
    H[Existing NUI / MediaPipe] --> V
```

원본 모드에서는 스타일 변환 없이 SHARP를 실행한다. 애니메이션 모드에서는 원본 사진의 깊이 조건을 이용하여 스타일 변환한 다음 SHARP를 실행한다. 시점 이동 중에 Diffusion을 반복 실행하지 않는다. 장면마다 하나의 Gaussian 표현을 고정하여 렌더링한다.

이 방식은 프레임마다 독립적으로 스타일 변환하는 방식의 깜빡임을 피할 수 있지만, SHARP가 스타일 이미지에서도 올바른 공간 구조를 추정한다는 보장은 없다. 이 문제를 초기 기술 검증 대상으로 둔다.

## 3. 기술 스택

| 구성 | 기술 | 역할 |
|---|---|---|
| Depth | Depth Anything V2 Small | 상대 깊이 추정 |
| Diffusion | Stable Diffusion 1.5 | Img2Img 스타일 생성 |
| Adapter | PEFT LoRA | 목표 스타일 학습 |
| Conditioning | SD1.5 Depth ControlNet | 공간 구조 조건 |
| 3D | Apple SHARP | 단일 이미지 Gaussian 예측 |
| Training | PyTorch, Diffusers, Accelerate, PEFT | 학습 및 추론 |
| Backend | FastAPI | 이미지 업로드 및 생성 작업 API |
| Frontend | 기존 NUI 우선, 필요 시 React/TypeScript | 사용자 인터페이스 |
| Renderer | Three.js + GaussianSplats3D 또는 호환 뷰어 | PLY 렌더링 |
| Gesture | 기존 NUI / MediaPipe | 시점 제어 |
| Device | MPS / CUDA | Mac 개발, 데스크톱 학습 대안 |

모델 및 라이브러리 버전은 최초 smoke test 성공 시 lockfile에 기록한다. CUDA 전용 확장 모듈을 MPS 환경의 필수 의존성으로 설치하지 않는다.

## 4. 모델 설계

### 4.1 깊이 추정

- 원본 RGB의 EXIF 회전 및 색상 모드를 정규화한다.
- Depth Anything V2 Small을 eval/no_grad 상태로 실행한다.
- 원본과 동일한 공간 변환을 적용하여 RGB와 depth의 픽셀 정합성을 유지한다.
- ControlNet의 기대 깊이 표현, 정규화 방향(near/far), 채널 수를 확인한다. 상대 깊이를 실제 거리(m)로 해석하지 않는다.
- 원본 비율을 유지하고 필요한 경우 padding/crop 정보를 기록한다.

### 4.2 Style LoRA

기본 U-Net 가중치 W를 동결하고 저랭크 업데이트를 학습한다.

`W_eff = W + (alpha / r) * B @ A`

- 초기 target modules: `to_q`, `to_k`, `to_v`, `to_out.0`.
- U-Net LoRA 외 모든 모델 파라미터는 동결한다.
- 일반적인 text-to-image LoRA SFT를 사용한다. 스타일 이미지와 caption으로 latent noise prediction MSE를 최소화한다.
- 원본 사진과 스타일 이미지 쌍은 기본 LoRA의 직접 입력 조건이 아니다. 구조 조건은 추론 시 ControlNet으로 적용한다.
- 학습된 LoRA 가중치 하나를 B1과 P0에서 동일하게 사용한다.

### 4.3 구조 보존 스타일 추론

초기값: Img2Img strength 0.45, ControlNet scale 0.85, LoRA scale 0.8, inference steps 30, guidance scale 7.0, seed 42. 모두 검증 전 설정이다.

```python
# 설계 예시: 설치 버전의 pipeline API에 맞게 구현
pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
    BASE_MODEL_ID, controlnet=controlnet, torch_dtype=dtype
)
pipe.load_lora_weights(adapter_dir)
pipe.set_adapters("default", adapter_weights=0.8)
result = pipe(
    prompt=style_prompt,
    image=rgb,
    control_image=depth_rgb,
    strength=0.45,
    controlnet_conditioning_scale=0.85,
    num_inference_steps=30,
    guidance_scale=7.0,
    generator=generator,
).images[0]
```

실제 LoRA adapter 이름과 random generator 장치는 사용하는 Diffusers 버전에서 확인한다. 원본에 없는 사물의 추가, 인물 얼굴 변형, 텍스트 변형을 오류 유형으로 기록한다.

### 4.4 SHARP 및 웹 렌더링

- 원본 또는 스타일 RGB를 SHARP에 입력하여 PLY를 생성한다.
- SHARP의 카메라 좌표계, intrinsics, focal length 가정, Gaussian 속성, 색상 및 opacity 표현을 뷰어와 맞춘다.
- PLY가 단순 point cloud가 아닌 Gaussian 속성을 포함하는지 확인한다. 뷰어가 SHARP PLY 형식을 직접 읽지 못하면 변환기 구현을 선행한다.
- Mac에서는 SHARP의 MPS 예측을 사용하고 CUDA 전용 공식 렌더링 경로는 사용하지 않는다.
- 처음에는 카메라 yaw/pitch ±10~15도 및 소폭 이동만 허용한다. 장면에 따라 범위를 축소한다.
- 생성 모델은 순차적으로 로딩/해제한다. 모든 모델을 MPS 메모리에 동시에 올리지 않는다.

## 5. 데이터셋

### 5.1 공개 스타일 데이터

| 출처 | 후보 규모(공개 페이지 기준, 재확인 필요) | 용도 |
|---|---:|---|
| GPT Storybook Anime Style Images | 2,048 | 배경/공간 스타일 |
| Anime with Caption CC0 | 15,000 | 추가 스타일 후보 |

데이터셋의 현재 접근성, 파일 형식, 라이선스 및 생성물 이용 조건은 다운로드 전에 확인한다. 전체 데이터를 그대로 학습하지 않고 하나의 일관된 셀 애니메이션/동화풍 배경 스타일을 선별한다. 서로 다른 스타일을 무분별하게 혼합하지 않는다.

공개 데이터 선별 목표:

| 유형 | 목표 |
|---|---:|
| 실내 공간 | 250 |
| 도시 및 거리 | 250 |
| 자연 풍경 | 200 |
| 건축물 | 150 |
| 카페 및 생활 공간 | 100 |
| 인물 포함 공간 | 50 |
| 합계 | 1,000 |

Train 800 / Validation 100 / Style Test 100을 목표로 한다. 중복이나 품질 문제로 실제 수량은 달라질 수 있다.

### 5.2 AI 자체 생성 데이터

공개 데이터와 별도 세트로 관리한다. 사용 권한이 있는 실사 사진을 원천으로 확보하고, 학습할 Student와 독립적인 사전 학습 Teacher 이미지 편집 모델로 애니메이션 스타일을 생성한다. Teacher 후보는 별도 SDXL 기반 스타일 편집/깊이 조건 파이프라인이다. 정확한 checkpoint와 실행 장치는 초기 검증 후 확정한다.

1. 실사 원천 이미지 300장 확보 및 중복 제거.
2. 사진 단위 split을 먼저 결정한다.
3. 원본의 depth 추정, caption 생성 또는 검수.
4. Teacher로 depth-conditioned 스타일 이미지 생성.
5. 원본과 생성 이미지의 배치, 경계, 깊이 순서, 스타일 일관성을 검사한다.
6. 실패 샘플은 재생성하거나 제외한다. 승인된 샘플만 manifest에 등록한다.
7. 원본 RGB, depth, stylized RGB, caption, prompt, seed, Teacher 모델 ID/버전 및 라이선스를 보존한다.

자체 데이터 300장은 초기 목표이며 Train 240 / Validation 30 / Style Test 30으로 분리한다. 실제 3D 파이프라인 평가용 실사 사진 50장은 별도의 독립 세트로 확보한다. 필요하면 실내/실외를 균형 있게 구성한다.

| 세트 | Train | Val | Style Test | 합계 |
|---|---:|---:|---:|---:|
| 공개 스타일 | 800 | 100 | 100 | 1,000 |
| 자체 AI 생성 | 240 | 30 | 30 | 300 |
| 합계 | 1,040 | 130 | 130 | 1,300 |

독립 실사 평가 50장은 위 1,300장과 별도이다. 원천 사진 및 그 파생 이미지는 split을 넘지 않는다. 평가 이미지는 학습, Teacher 샘플 선정, 하이퍼파라미터 선택에 쓰지 않는다.

### 5.3 디렉터리와 manifest

```text
data/
  raw/public_style/{storybook,anime_cc0}/
  raw/source_photos/
  synthetic/v1/{rgb,depth,stylized,metadata}/
  processed/{train,val,style_test}/
  evaluation/photos/
  manifests/{train,val,style_test,evaluation}.jsonl
```

Manifest 예시:

```json
{"id":"syn_0001","source_id":"photo_0001","split":"train","image":"synthetic/v1/stylized/0001.png","source_rgb":"synthetic/v1/rgb/0001.png","depth":"synthetic/v1/depth/0001.png","caption":"nui_anime_style, a quiet room with a large window and wooden floor","teacher_model":"resolved_at_generation","seed":42,"accepted":true}
```

Diffusers ImageFolder 학습 디렉터리는 승인된 이미지와 `metadata.jsonl`의 `file_name`, `text` 필드로 구성한다. 파일 손상 검사, 해상도 검사, perceptual hash 기반 중복 제거, 라이선스 기록, 스타일/공간 품질 검수를 수행한다. Validation은 별도 고정 manifest를 사용한다.

## 6. 학습 설정 및 MPS 검증

대상 하드웨어: MacBook Pro M4 Pro 24GB, 대체 CUDA 환경 RTX 5060 Ti 16GB. MPS는 공식 코드의 지원 경로를 활용하되 이 하드웨어에서 전체 학습을 직접 실행하여 확인한 상태는 아니다.

| 기능 | MPS 계획 | 검증 상태 |
|---|---|---|
| Depth Anything V2 | MPS 추론 | 공식 장치 선택 경로, 로컬 검증 필요 |
| Apple SHARP | MPS 예측 | 공식 지원 경로, 로컬 검증 필요 |
| SHARP 공식 영상 렌더러 | 사용하지 않음 | CUDA 경로 대신 웹 뷰어 |
| SD1.5 + ControlNet | MPS 추론 | 모델별 smoke test 필요 |
| SD1.5 LoRA | MPS FP32 우선 | 조건부 가능, 실제 backward 검증 필요 |
| SDXL LoRA | 보류 | 메모리 부담 |
| 브라우저 렌더링 | WebGL 기반 | PLY 호환성과 프레임률 검증 필요 |

### 6.1 초기 하이퍼파라미터

| 항목 | MPS | CUDA |
|---|---|---|
| Resolution | 512 | 512 |
| Micro batch | 1 | 2 |
| Gradient accumulation | 8 | 4 |
| Effective batch | 8 | 8 |
| Precision | FP32 / mixed_precision=no | FP16 |
| Rank | 8 | 8 |
| Alpha | 기록 후 고정 | 동일 |
| Learning rate | 1e-4 | 1e-4 |
| Optimizer | AdamW | AdamW |
| Gradient checkpointing | true | true |
| Max optimizer steps | 1,500 | 1,500 |
| Seed | 42 | 42 |

1,040장과 effective batch 8 기준 1,500 optimizer steps는 약 11.5 epoch 상당이다(샘플링과 마지막 배치 처리에 따라 달라짐). 과적합 여부를 validation 및 고정 생성 샘플로 확인하고 best checkpoint를 선택한다. 전체 학습 시간은 실측 전 확정하지 않는다.

### 6.2 환경 준비

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install torch torchvision
# 공식 diffusers 저장소의 검증된 revision 사용
git clone https://github.com/huggingface/diffusers.git
cd diffusers
pip install -e .
pip install -r examples/text_to_image/requirements.txt
```

```python
import torch
print(torch.__version__)
print(torch.backends.mps.is_available())
if torch.backends.mps.is_available():
    print(torch.mps.recommended_max_memory() / 1024**3)
```

### 6.3 MPS LoRA smoke test

```bash
# 미지원 연산 진단용 CPU fallback; 실제 성능은 별도 측정
export PYTORCH_ENABLE_MPS_FALLBACK=1
accelerate launch --num_processes=1 --mixed_precision=no \
  examples/text_to_image/train_text_to_image_lora.py \
  --pretrained_model_name_or_path=stable-diffusion-v1-5/stable-diffusion-v1-5 \
  --train_data_dir=/absolute/path/to/smoke_data \
  --resolution=512 --train_batch_size=1 \
  --gradient_accumulation_steps=4 --gradient_checkpointing \
  --learning_rate=1e-4 --rank=8 --max_train_steps=10 \
  --checkpointing_steps=10 --output_dir=checkpoints/mps_smoke \
  --seed=42
```

공식 스크립트 옵션은 설치 revision의 `--help`로 재확인한다. smoke_data는 이미지와 metadata.jsonl을 포함해야 한다. 본 학습에는 6.1의 설정을 사용한다. 고정 validation manifest를 읽고 별도로 평가하는 wrapper가 필요할 수 있다.

통과 조건: MPS 장치 확인, forward/backward 정상 실행, 유한한 loss, LoRA gradient 및 파라미터 갱신 확인, adapter 저장 및 재로딩, 생성 이미지 정상 출력. 10 step 이후 50~100 step 안정성 테스트를 추가한다. MPS 메모리 및 시스템 메모리 압박, swap, step time을 기록한다. 지속적인 CPU fallback이나 OOM 발생 시 해상도 384로 진단하거나 CUDA 학습으로 전환한다. 메모리 안전 제한을 무리하게 해제하지 않는다.

### 6.4 SHARP smoke test

```bash
git clone https://github.com/apple-aiml-research/ml-sharp.git
cd ml-sharp
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
sharp predict -i ./input_images -o ./outputs --device mps
```

실제 CLI 옵션과 Python 요구사항은 checkout한 README 및 `sharp predict --help`를 따른다. 실사와 애니메이션 이미지 각각 1~3장으로 테스트하고 PLY 파일, 좌표계, 웹 렌더링, 시점 이동 시의 결손을 확인한다. Mac에서는 `--render` 옵션을 사용하지 않는다.

## 7. 실험 설계

| ID | 스타일 변환 | Depth ControlNet | 3D 재구성 |
|---|---|---|---|
| B0 | SD1.5 Img2Img | 없음 | SHARP |
| B1 | SD1.5 + 학습 Style LoRA | 없음 | SHARP |
| P0 | B1과 동일 LoRA | 적용 | SHARP |

- B0 vs B1: 스타일 LoRA 적용 효과.
- B1 vs P0: 깊이 조건의 추가 효과.
- B0 vs P0: 전체 파이프라인 비교.
- 별도의 ControlNet 학습, 스타일별 학습, 합성 데이터 ablation은 제외한다.
- 동일한 입력 사진 50장, 동일한 출력 해상도, prompt, seed, scheduler, strength, steps, camera path를 사용한다. ControlNet 유무와 LoRA 유무만 의도적으로 변경한다.
- 원본 사진을 직접 SHARP로 재구성한 결과는 기하 비교 참고 자료로 저장하되 별도의 학습 실험군으로 취급하지 않는다.
- 학습 모델은 하나뿐이다. 공개 데이터와 합성 데이터 각각의 독립적인 기여는 이 설계로 검증할 수 없으므로 주장하지 않는다.

## 8. 평가

| 평가 | 지표 | 해석 및 주의 |
|---|---|---|
| 목표 스타일 | CLIP image-text similarity | 고정 스타일 prompt, 스타일의 대리 지표 |
| 콘텐츠 | DINO feature cosine similarity | 의미적 유사성; 기하 정확도와 동일하지 않음 |
| 깊이 보존 | Spearman correlation | 원본/스타일 상대 깊이 순위 비교 |
| 깊이 보존 | scale/shift aligned depth error | 동일 유효 영역과 독립 깊이 모델 사용 권장 |
| 시점 일관성 | 대응 영역 reprojection error / LPIPS | 카메라 및 가시성 마스크 필요 |
| 사용자 평가 | 스타일, 구조 보존, 몰입감 선호 | 블라인드 비교, 평가 인원 및 조건 기록 |
| 효율 | 생성 시간, PLY 크기, viewer FPS, peak memory | 장치/해상도/샘플 수 고정 |
| 안정성 | 생성 성공률, PLY 로딩률 | 실패 사례도 분모에 포함 |

독립적인 깊이 평가 모델 후보는 Depth Pro 등이다. 입력 조건에 사용한 Depth Anything V2만 평가기로 쓰면 편향 가능성이 있다. Reprojection/LPIPS는 실제 대응 좌표와 가시성 마스크를 구현할 수 있는 경우에만 보고하고, 구현하지 못하면 제한을 명시한다. 동일 Gaussian 장면을 다시 렌더링하는 것만으로 실제 3D 정확성이 검증되는 것은 아니다.

가능한 경우 사진별 paired difference의 평균/중앙값 및 bootstrap confidence interval을 보고한다. Test를 기반으로 설정을 반복 조정하지 않는다. 각 실험의 원본, 스타일 이미지, PLY, 카메라 경로별 렌더, metric JSON/CSV를 저장한다.

## 9. NUI 및 사용자 인터페이스

| 제스처 | 동작 |
|---|---|
| 한 손 pinch + drag | 시점 좌우/상하 이동 |
| 양손 pinch 거리 변화 | 제한 범위 내 zoom/dolly |
| Open palm | 이동 모드 활성화(기존 NUI 매핑에 맞춰 조정) |
| Fist 또는 추적 소실 | 이동 정지 |
| Reset 버튼 | 최초 시점 복원 |

기존 NUI의 제스처 정의와 충돌 여부를 확인하고 기존 동작을 최대한 보존한다. 손 좌표 smoothing, dead zone, pinch hysteresis, 속도 제한, 추적 소실 시 즉시 정지를 구현한다. 웹캠 처리는 가능한 한 클라이언트 로컬에서 실행한다. 마우스/키보드 제어도 대체 수단으로 제공한다.

화면 구성: 업로드 및 원본 preview, Original/Anime 스타일 선택, 생성 진행 상태, 3D viewer, 카메라 reset, 제스처 상태, PLY 다운로드. 초기 버전은 애니메이션 스타일 하나만 학습한다. 추가 스타일은 확장 기능이다.

## 10. Backend API 계약(제안)

| Method | Path | 역할 |
|---|---|---|
| POST | /api/scenes | multipart 이미지, mode 및 설정을 받아 job 생성 |
| GET | /api/scenes/{job_id} | 상태/진행 단계/실패 사유/결과 URL |
| GET | /api/scenes/{job_id}/image | 생성 RGB |
| GET | /api/scenes/{job_id}/ply | Gaussian PLY |
| DELETE | /api/scenes/{job_id} | 작업 취소 또는 결과 정리 |
| GET | /api/health | 모델 준비 및 장치 상태 |

상태: queued → depth → stylizing → reconstructing → ready, 또는 failed/cancelled. Original 모드는 depth/stylizing 생략 가능. 단일 GPU worker 및 작업 큐를 사용하고, 취소는 안전한 단계 경계에서 처리한다. 입력 크기/형식을 검증하고 랜덤 작업 ID를 사용한다. 업로드 경로를 사용자 입력으로 직접 구성하지 않는다. 기본 로컬 실행, 불필요한 외부 전송 금지, 업로드 및 결과 삭제 정책 제공.

## 11. 저장소 구조

```text
NUI-Spatial-Studio/
  backend/
    main.py
    schemas.py
    jobs.py
    models/{depth_estimator,style_transfer,sharp_reconstructor}.py
    pipelines/spatial_pipeline.py
  frontend/
    src/{viewer,gestures,components,pages}/
    package.json
  training/
    prepare_dataset.py
    generate_synthetic.py
    train_lora.py
    configs/{mps,cuda}.yaml
  evaluation/
    evaluate_style.py
    evaluate_depth.py
    evaluate_multiview.py
    run_benchmark.py
  tests/
  data/                 # gitignore
  checkpoints/          # gitignore
  outputs/              # gitignore
  docs/DEVELOPMENT_PLAN.md
  README.md
```

새 저장소 생성보다 기존 NUI 저장소의 모듈 구조에 맞춰 통합하는 것을 우선한다. 대용량 데이터 및 모델 체크포인트는 Git에 직접 커밋하지 않는다.

## 12. 구현 순서 및 완료 조건

| 단계 | 작업 | 완료 기준 |
|---|---|---|
| M0 | 기존 NUI 코드 확인, 환경 고정 | 재사용 인터페이스와 의존성 문서화 |
| M1 | SHARP MPS + PLY viewer | 실사/스타일 사진에서 PLY 생성 및 시점 이동 |
| M2 | SD1.5 / Depth ControlNet / LoRA smoke test | 추론 및 10-step 학습, 저장/재로딩 성공 또는 CUDA 전환 |
| M3 | 데이터 다운로드, AI 합성, 검수 | split/manifest 및 품질 보고서 생성 |
| M4 | LoRA 본 학습 | 체크포인트, loss, validation 예시 저장 |
| M5 | 통합 파이프라인 | 업로드 → 스타일 → PLY → viewer 자동 연결 |
| M6 | NUI 연동 | 손 제스처 및 마우스 제어, 추적 소실 안전 정지 |
| M7 | B0/B1/P0 평가 | 동일 테스트 사진에서 결과와 지표 저장 |
| M8 | 제출 | README, 모델 카드, 데모 영상, 발표 자료 |

기술적 우선순위는 M1과 M2다. SHARP가 스타일 이미지에서 불안정하면 원본의 깊이를 고정한 2.5D layered scene 또는 원본 Gaussian에 대한 별도 색상 매핑을 대안으로 검토한다. 대안으로 변경할 경우 실험 프로토콜과 제목의 3D 주장 범위를 수정한다. MPS 학습 실패 시 CUDA에서 LoRA만 학습하고 Mac에서 추론한다.

## 13. 5분 발표

| 시간 | 내용 |
|---|---|
| 0:00–0:40 | 연구 동기, 기존 NUI 확장 |
| 0:40–1:20 | Depth/Style LoRA/SHARP 구조 |
| 1:20–2:10 | 공개 및 AI 자체 생성 데이터, 직접 학습 |
| 2:10–3:00 | B0/B1/P0 정량·정성 비교 |
| 3:00–4:30 | 사진 업로드 및 제스처 기반 공간 탐색 시연 |
| 4:30–5:00 | 한계, 결과 요약, GitHub/model card |

## 14. 공식 참고 자료

- Apple SHARP: https://github.com/apple-aiml-research/ml-sharp
- SHARP 프로젝트: https://apple.github.io/ml-sharp/
- Depth Anything V2: https://github.com/DepthAnything/Depth-Anything-V2
- SD 1.5: https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5
- ControlNet depth: https://huggingface.co/lllyasviel/control_v11f1p_sd15_depth
- Diffusers LoRA: https://github.com/huggingface/diffusers/tree/main/examples/text_to_image
- Diffusers MPS: https://huggingface.co/docs/diffusers/optimization/mps
- GaussianSplats3D: https://github.com/mkkellogg/GaussianSplats3D
- Storybook dataset: https://huggingface.co/datasets/neonforestmist/GPT_Storybook_Anime_Style_Images
- Anime CC0 dataset: https://huggingface.co/datasets/alfredplpl/anime-with-caption-cc0

## 15. 설계 가정 및 미검증 항목

본 문서는 직전 대화에서 선정한 설계를 구현 명세로 구체화한 것이다. 실제 모델 다운로드, MPS 실행, 데이터 품질 검사, 기존 NUI 소스 수정 및 성능 실험은 수행하지 않았다. 공개 데이터 수량과 라이선스는 앞서 조사한 후보 정보이며 재확인이 필요하다. 합성 데이터 split, Teacher 후보, API 계약, 초기 카메라 제한 및 평가 프로토콜은 구현을 위해 추가한 제안값이다. SHARP의 애니메이션 이미지 일반화, PLY 호환성, MPS FP32 메모리 안정성은 필수 검증 사항이다. 스타일 학습만으로 새로운 3D 재구성 알고리즘을 제안했다고 주장하지 않는다.
