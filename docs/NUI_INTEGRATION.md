# CVFinal integration

Source: `/Users/son/projects/CVFinal` (user path `usr/son/projects/CVFinal` resolved to the existing macOS path).

`legacy/gesture_input.py` and `legacy/rule_based_skeletal_nui_engine.py` are verbatim copies. Source files remain unchanged.

The original app is Python/OpenCV, not a browser frontend. Browser-local MediaPipe Hands therefore adapts the landmark interface rather than importing the Python webcam loop. `frontend/src/gestures.js` reuses palm-width normalization (landmarks 5–17), the 0.45 pinch threshold, thumb/index midpoint (4/8) and smoothing 0.22. Added release threshold 0.55, dead zone, velocity cap, two-hand dolly, bounds and reset on tracking loss. Existing CLICK/swipe mappings are not assigned to scene controls to avoid unintended movement. Open palm/fist remain stationary; pinch explicitly activates movement.

Selected environment: existing `cvmax26`. Python 3.10.20, torch 2.2.2, torchvision 0.17.2, numpy 1.26.4 and mediapipe 0.10.14 retained. Diffusers 0.30.3 / transformers 4.44.2 / PEFT 0.12.0 selected for the existing torch version. `docs/cvmax26-before.*` records the pre-install environment.

`pip check` reports the pre-existing MediaPipe 0.10.14 wheel as unsupported on the current platform. Its import and the legacy NUI import pass; actual webcam execution remains unverified. It was not replaced because it is part of the user's existing CVFinal setup.

SHARP source: revision `aed6527499ef91cba3b54c18d49a870f25947190`.
Diffusers training source: v0.30.3, revision `c9ff360966327ace3faad3807dc871a4e5447501`.

The SHARP wrapper reproduces upstream 1536×1536 preprocessing, focal disparity and unprojection, but imports model modules directly to avoid eager CUDA renderer imports. Postprocessing runs on CPU. Raw SHARP PLY is preserved as `sharp.ply`; vertex-only `scene.ply` contains the standard 3DGS properties. Exported colors are already sRGB; no second gamma conversion. Browser camera uses OpenCV x-right/y-down/z-forward and PLY focal length.

## 2026-12-07: 웹캠 위 사진 → 핀치 입자 → 3D 필드

사용자 정정에 따라 황금 잎 장식 효과를 제거했다. 제공 자료는 JPEG 정지 이미지였으며 참고 동영상의 움직임을 확인한 것은 아니다.

- 웹캠 영상이 화면 전체 배경이고 사진 업로드 카드와 3D 필드가 영상 위에 배치된다. 웹캠 영상은 서버로 전송하지 않는다. 카메라 버튼을 눌러 브라우저 권한을 허용해야 한다.
- 사진 업로드 후 공간 준비를 누른다. 백엔드 준비와 입자 데이터 로딩이 완료된 뒤 스캔 프레임 → 체크 애니메이션을 표시한다. 단순 파일 선택만으로 완료를 표시하지 않는다.
- 사진 위에서 핀치를 120ms 유지하면 사진 색 입자들이 엄지·검지 중점으로 모인다. 실제 열린 손 상태가 120ms 유지되면 옆 필드로 펼쳐진다. 손 추적 소실/프레임 정지/손 교체는 release가 아니라 취소다. 주먹은 동작을 정지한다.
- 카메라의 좌우 반전과 object-fit:cover 크롭을 반영한 손끝 좌표를 사용한다.
- 입자는 장면 이미지의 색과 실제 SHARP Gaussian 중심 좌표를 사용한다. /particles API는 유효한 중심을 고정 시드로 최대 18,000개 샘플링한다. 사진별 PLY는 그대로 유지한다.
- 기본 필드는 가벼운 3D 포인트 미리보기이며 전체 Gaussian 렌더와 같지 않다. Gaussian 보기 버튼에서 원본 PLY 전체를 로딩한다. 마우스 드래그/휠로 제한된 회전·확대, 사진으로 되돌리기를 제공한다.
- 카메라가 없을 때 사진을 마우스로 누르고 이동한 뒤 놓거나, Space를 누른 뒤 떼거나, 입자 모으기/3D 필드 펼치기 버튼을 사용한다.
- 이는 웹캠 영상 위 화면 합성이다. 방에 고정된 AR 앵커, 카메라 자세 추정, 손/실물 가림 마스크는 구현하지 않았다.

MediaPipe 공식 Gesture Recognizer float16 v1 번들을 사용한다. 손 위치·핀치는 랜드마크와 유지시간/히스테리시스로 제어하며, Closed_Fist 분류를 정지에 사용한다. 임의의 새 손 데이터셋 학습은 하지 않았다. 커스텀 손모양이 추가로 필요할 때 실제 웹캠의 사람·조명·거리·각도별 수집 및 미등록 동작을 포함해 별도의 분류기를 검증한다.

모델 출처: https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task
공식 문서: https://developers.google.com/edge/mediapipe/solutions/vision/gesture_recognizer

검증: 프런트엔드 테스트 8건, 입자 데이터/API 테스트 3건, production build 통과. 저장된 실제 conda-smoke 장면에서 사진 수집·펼침의 UI 상태 및 3D 필드 시각 확인. 실제 손으로 웹캠 제스처를 수행한 정확도/FPS 검증은 아직 하지 않았다. 카메라 시작 요청은 이번 브라우저 확인에서 완료되지 않아 실제 영상 표시 성공을 주장하지 않는다.

Teacher 합성 300장: SDXL base 및 SDXL Depth ControlNet 파일과 생성 스크립트가 존재하지만 승인 합성본 300장은 미완료다. 원천 사진 검수, 소량 파일럿, 스타일·구조 검수, 재시작 시 결과 보존 및 승인 manifest 처리 보완 후 확대한다. 독립 평가 50장은 제외한다. 현재 공개 데이터 학습과 별도 실행으로 관리하며 학습 중 GPU에 Teacher를 동시에 올리지 않는다.

Gesture Recognizer SHA-256: `97952348cf6a6a4915c2ea1496b4b37ebabc50cbbf80571435643c455f2b0482`.

### 사용자 화면 간소화

사진 선택 즉시 자동 생성한다. 기본 화면에는 사진 불러오기/바꾸기와 웹캠 켜기/끄기만 두고 하단에는 현재 행동 안내를 표시한다. 시드와 장치 정보, 수동 생성/입자 수집 버튼은 제거했다. 생성 중 취소, 실패 시 다시 시도, 필드 전개 후 처음으로 버튼을 상황별로 표시한다. 삭제/3D 파일 저장/선명한 화면 보기는 추가 작업(•••) 메뉴에 넣었다. 애니메이션 모델이 준비된 경우에만 사진 카드의 스타일 선택을 노출한다. 마우스로 사진을 집었다 놓기와 Space 대체 조작은 유지한다.
