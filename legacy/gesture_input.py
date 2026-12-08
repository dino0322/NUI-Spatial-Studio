import time
from collections import Counter, deque
from dataclasses import dataclass
from typing import Optional

import cv2
import mediapipe.python.solutions.hands as hands
import numpy as np


# MediaPipe가 제공하는 손 관절 연결 정보를 UI 렌더러에서 재사용하기 위한 상수임
HAND_CONNECTIONS = tuple(hands.HAND_CONNECTIONS)


@dataclass
class HandState:
    # 한 프레임에서 추출한 손 상태를 앱 전체에 전달하기 위한 데이터 묶음임
    raw_gesture: str = "NONE"
    points: Optional[np.ndarray] = None
    frame_size: tuple[int, int] = (640, 480)
    hand_center: Optional[np.ndarray] = None
    index_tip: Optional[np.ndarray] = None
    thumb_tip: Optional[np.ndarray] = None
    pinch_midpoint: Optional[np.ndarray] = None
    pinch_distance: float = 0.0
    relative_depth: float = 0.0
    depth_delta: float = 0.0
    depth_direction: str = "STABLE"
    depth_calibrated: bool = False

    @property
    def has_hand(self):
        # 손 랜드마크가 실제로 감지되었는지 확인하는 속성임
        return self.points is not None

    @property
    def is_grabbing(self):
        # 사진을 잡거나 버튼을 누르는 상태로 볼 수 있는 제스처인지 확인하는 속성임
        return self.raw_gesture in {"PINCH", "CLICK"}


@dataclass
class RelativeDepthState:
    # 단일 RGB 웹캠에서 추정한 손의 상대 거리 상태를 전달하는 데이터 묶음임
    relative_depth: float = 0.0
    depth_delta: float = 0.0
    direction: str = "STABLE"
    calibrated: bool = False


class RelativeDepthEngine:
    # 손바닥의 화면상 크기 변화를 이용해 카메라와의 상대 거리를 추정하는 엔진임
    def __init__(self, calibration_frames=30, smoothing=0.22, motion_threshold=0.012):
        # 초기 기준 거리 계산에 사용할 안정 프레임 수임
        self.calibration_frames = calibration_frames
        # 손 떨림을 줄이기 위해 새 측정값에 적용할 보간 비율임
        self.smoothing = smoothing
        # 앞뒤 이동으로 판단할 최소 정규화 변화량임
        self.motion_threshold = motion_threshold
        # 자동 보정 전에 수집하는 손바닥 크기 표본 버퍼임
        self._calibration_samples = deque(maxlen=calibration_frames)
        # 사용자의 중립 손 거리에서 측정한 손바닥 크기 기준값임
        self.reference_scale = None
        # 화면 크기 차이를 없앤 현재 손바닥 크기임
        self.current_scale = 0.0
        # 지수 평활화한 상대 깊이값임
        self.smoothed_depth = 0.0
        # 직전 프레임의 평활 깊이값임
        self.previous_depth = 0.0

    def reset_calibration(self):
        # 사용자가 새 중립 거리에서 기준값을 다시 잡을 수 있도록 초기화하는 함수임
        self._calibration_samples.clear()
        self.reference_scale = None
        self.current_scale = 0.0
        self.smoothed_depth = 0.0
        self.previous_depth = 0.0

    def update(self, normalized_landmarks):
        # 현재 손 랜드마크에서 상대 깊이와 프레임 간 변화량을 계산하는 함수임
        if normalized_landmarks is None:
            self.previous_depth = self.smoothed_depth
            return RelativeDepthState(
                relative_depth=self.smoothed_depth,
                calibrated=self.reference_scale is not None,
            )

        # 손바닥 좌우 너비는 손가락 굽힘의 영향을 비교적 적게 받는 거리 기준임
        palm_width = float(np.linalg.norm(normalized_landmarks[5, :2] - normalized_landmarks[17, :2]))
        # 손목과 중지 MCP 거리도 함께 사용해 손의 약간의 기울기를 완화하는 보조 기준임
        palm_height = float(np.linalg.norm(normalized_landmarks[0, :2] - normalized_landmarks[9, :2]))
        self.current_scale = max(1e-6, (palm_width + palm_height) / 2.0)

        if self.reference_scale is None:
            # 시작 직후의 손 위치를 사용자의 중립 거리로 자동 보정하는 부분임
            self._calibration_samples.append(self.current_scale)
            if len(self._calibration_samples) < self.calibration_frames:
                return RelativeDepthState()
            self.reference_scale = float(np.median(self._calibration_samples))
            self.previous_depth = 0.0
            self.smoothed_depth = 0.0
            return RelativeDepthState(calibrated=True)

        # 투영 크기의 로그 비율은 카메라에 가까워질수록 양수로 커지는 상대 깊이값임
        raw_depth = float(np.log(self.current_scale / self.reference_scale))
        self.previous_depth = self.smoothed_depth
        self.smoothed_depth = (
            self.smoothed_depth * (1.0 - self.smoothing) + raw_depth * self.smoothing
        )
        depth_delta = self.smoothed_depth - self.previous_depth

        if depth_delta > self.motion_threshold:
            direction = "FORWARD"
        elif depth_delta < -self.motion_threshold:
            direction = "BACKWARD"
        else:
            direction = "STABLE"

        return RelativeDepthState(
            relative_depth=self.smoothed_depth,
            depth_delta=depth_delta,
            direction=direction,
            calibrated=True,
        )


class WebcamNUI:
    # 웹캠 프레임에서 손 랜드마크와 규칙 기반 제스처를 만드는 모듈임
    def __init__(self, buffer_size=15):
        # 최근 손 좌표를 저장해 스와이프처럼 시간 흐름이 필요한 제스처를 판정하는 버퍼임
        self.buffer = deque(maxlen=buffer_size)
        self.mp_hands = hands
        # 실시간 한 손 추적을 위한 MediaPipe Hands 설정임
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=1,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6,
        )
        self.prev_pinch = False
        self.pinch_start_time = 0.0
        self.pinch_start_center = None
        self.click_emit_remaining = 0
        self.click_max_duration = 0.35
        self.click_max_movement = 0.55
        self.click_emit_frames = 6
        # 손바닥 크기 변화로 상대 거리 이동을 계산하는 단안 깊이 추정 엔진임
        self.depth_engine = RelativeDepthEngine()

    def reset_depth_calibration(self):
        # 외부 앱이 깊이 기준 거리를 다시 보정할 수 있도록 연결하는 함수임
        self.depth_engine.reset_calibration()

    def process_frame(self, frame):
        # MediaPipe는 RGB 입력을 사용하므로 OpenCV BGR 프레임을 변환하는 부분임
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.hands.process(rgb)

        # 손이 보이지 않으면 이전 제스처 상태를 비워 오작동을 막는 부분임
        if not result.multi_hand_landmarks:
            self.buffer.clear()
            self.prev_pinch = False
            self.pinch_start_center = None
            self.click_emit_remaining = 0
            depth_state = self.depth_engine.update(None)
            return HandState(
                relative_depth=depth_state.relative_depth,
                depth_delta=depth_state.depth_delta,
                depth_direction=depth_state.direction,
                depth_calibrated=depth_state.calibrated,
            )

        hand_landmarks = result.multi_hand_landmarks[0]
        h, w, _ = frame.shape
        # 정규화된 랜드마크를 현재 프레임 픽셀 좌표로 변환하는 부분임
        normalized_landmarks = np.array(
            [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark],
            dtype=np.float32,
        )
        points = normalized_landmarks[:, :2] * np.array([w, h], dtype=np.float32)
        self.buffer.append(points)
        depth_state = self.depth_engine.update(normalized_landmarks)

        # 현재 버퍼 상태를 기반으로 원시 제스처를 판정하는 부분임
        raw_gesture = self.classify()
        thumb_tip = points[4]
        index_tip = points[8]
        return HandState(
            raw_gesture=raw_gesture,
            points=points,
            frame_size=(w, h),
            hand_center=np.mean(points, axis=0),
            index_tip=index_tip,
            thumb_tip=thumb_tip,
            pinch_midpoint=(thumb_tip + index_tip) / 2.0,
            pinch_distance=float(np.linalg.norm(thumb_tip - index_tip)),
            relative_depth=depth_state.relative_depth,
            depth_delta=depth_state.depth_delta,
            depth_direction=depth_state.direction,
            depth_calibrated=depth_state.calibrated,
        )

    def classify(self):
        # 최소 프레임이 쌓이기 전에는 동작 제스처를 안정적으로 판단하지 않는 부분임
        if len(self.buffer) < 5:
            return "NONE"

        last = self.buffer[-1]
        thumb_tip = last[4]
        index_tip = last[8]
        middle_tip = last[12]
        ring_tip = last[16]
        pinky_tip = last[20]
        wrist = last[0]

        hand_scale = np.linalg.norm(last[5] - last[17])
        if hand_scale < 1e-6:
            hand_scale = 1.0

        # 엄지와 검지 끝 사이 거리를 손 크기로 정규화해 핀치를 판정하는 부분임
        pinch_dist = np.linalg.norm(thumb_tip - index_tip) / hand_scale
        is_pinch = pinch_dist < 0.45

        if is_pinch:
            # 핀치가 처음 시작된 순간의 시간과 손 중심을 저장하는 부분임
            if not self.prev_pinch:
                self.prev_pinch = True
                self.pinch_start_time = time.time()
                self.pinch_start_center = np.mean(last, axis=0)
                self.click_emit_remaining = 0
            return "PINCH"

        if self.prev_pinch:
            # 짧고 이동이 적은 핀치 해제를 클릭으로 바꾸는 부분임
            self.prev_pinch = False
            center = np.mean(last, axis=0)
            duration = time.time() - self.pinch_start_time
            movement = 0.0
            if self.pinch_start_center is not None:
                movement = np.linalg.norm(center - self.pinch_start_center) / hand_scale
            self.pinch_start_center = None
            if duration <= self.click_max_duration and movement <= self.click_max_movement:
                self.click_emit_remaining = self.click_emit_frames - 1
                return "CLICK"

        # 클릭 이벤트를 몇 프레임 유지해 안정화 버퍼가 잡을 수 있게 하는 부분임
        if self.click_emit_remaining > 0:
            self.click_emit_remaining -= 1
            return "CLICK"

        # 손가락들이 손바닥 쪽으로 접혔는지 확인해 주먹을 판정하는 부분임
        palm_center = np.mean(last[[0, 5, 9, 13, 17]], axis=0)
        fingers = [
            (8, 6, 5),
            (12, 10, 9),
            (16, 14, 13),
            (20, 18, 17),
        ]
        folded = 0
        for tip_idx, pip_idx, mcp_idx in fingers:
            if self._is_finger_folded(last, tip_idx, pip_idx, mcp_idx, wrist, palm_center, hand_scale):
                folded += 1

        if folded >= 4:
            return "FIST"

        # 최근 손 중심 이동량으로 좌우 스와이프를 판정하는 부분임
        centers = np.array([np.mean(f, axis=0) for f in self.buffer])
        dx = centers[-1, 0] - centers[0, 0]
        dy = centers[-1, 1] - centers[0, 1]
        norm_dx = dx / hand_scale
        norm_dy = dy / hand_scale
        abs_dx = abs(norm_dx)
        abs_dy = abs(norm_dy)

        swipe_threshold = 1.0
        dominance_ratio = 1.3

        if abs_dx > swipe_threshold and abs_dx > abs_dy * dominance_ratio:
            return "SWIPE_RIGHT" if norm_dx > 0 else "SWIPE_LEFT"

        return "NONE"

    @staticmethod
    def _is_finger_folded(points, tip_idx, pip_idx, mcp_idx, wrist, palm_center, hand_scale):
        # 손가락 끝이 손목/손바닥 쪽으로 충분히 들어왔는지 계산하는 보조 함수임
        tip = points[tip_idx]
        pip = points[pip_idx]
        mcp = points[mcp_idx]

        tip_wrist = np.linalg.norm(tip - wrist)
        pip_wrist = np.linalg.norm(pip - wrist)
        mcp_wrist = np.linalg.norm(mcp - wrist)
        tip_palm = np.linalg.norm(tip - palm_center) / hand_scale

        folded_toward_wrist = tip_wrist < pip_wrist * 1.12
        tucked_near_palm = tip_palm < 0.9 and tip_wrist < mcp_wrist * 1.45
        return folded_toward_wrist or tucked_near_palm


class GestureStabilizer:
    # 원시 제스처를 버퍼와 쿨다운으로 안정 이벤트로 바꾸는 클래스임
    def __init__(
        self,
        history_size=8,
        min_count=5,
        cooldown_sec=0.4,
        none_required=True,
        gesture_cooldowns=None,
    ):
        # 최근 제스처 기록을 저장하고 다수결로 안정성을 확인하는 버퍼임
        self.history = deque(maxlen=history_size)
        self.min_count = min_count
        self.cooldown_sec = cooldown_sec
        self.active_cooldown_sec = cooldown_sec
        self.gesture_cooldowns = gesture_cooldowns or {
            "SWIPE_LEFT": 0.7,
            "SWIPE_RIGHT": 0.7,
        }
        self.none_required = none_required
        self.last_trigger_time = 0.0
        self.waiting_for_none = False
        self.last_event = "NONE"

    def update(self, raw_gesture):
        # 매 프레임 들어온 원시 제스처를 안정화 상태 머신에 넣는 부분임
        now = time.time()
        self.history.append(raw_gesture)

        # 쿨다운 중에는 새 이벤트를 발생시키지 않는 부분임
        if now - self.last_trigger_time < self.active_cooldown_sec:
            return self.last_event, False, "COOLDOWN"

        # 이전 이벤트 후 손이 NONE으로 돌아올 때까지 기다리는 부분임
        if self.waiting_for_none:
            if raw_gesture == "NONE":
                self.waiting_for_none = False
                self.history.clear()
                return "NONE", False, "READY"
            return self.last_event, False, "WAIT_NONE"

        # 버퍼가 충분히 차기 전에는 판정을 미루는 부분임
        if len(self.history) < self.history.maxlen:
            return "NONE", False, "COLLECTING"

        # 최근 프레임에서 가장 많이 나온 제스처를 대표 후보로 고르는 부분임
        counter = Counter(self.history)
        gesture, count = counter.most_common(1)[0]

        if gesture == "NONE":
            return "NONE", False, "IDLE"

        if count >= self.min_count:
            # 안정 조건을 만족한 제스처만 실제 이벤트로 발생시키는 부분임
            self.last_trigger_time = now
            self.last_event = gesture
            self.active_cooldown_sec = self.gesture_cooldowns.get(gesture, self.cooldown_sec)
            if self.none_required:
                self.waiting_for_none = True
            self.history.clear()
            return gesture, True, "TRIGGERED"

        return "NONE", False, "UNSTABLE"
