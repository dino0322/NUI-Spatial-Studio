"""
Rule-based Skeletal NUI Gesture Engine
=====================================

입력:
    MultiModHandGestRec skeletal XML sequence
    또는 나중에 실시간 Leap/MediaPipe skeleton frame으로 교체 가능

인식 제스처:
    NONE
    PINCH
    FIST
    SWIPE_LEFT
    SWIPE_RIGHT
    SCROLL_UP
    SCROLL_DOWN
    CLICK

핵심 원칙:
    - FIST/PINCH는 XML의 GrabStrength / PinchStrength를 우선 사용
    - SWIPE/SCROLL은 손 중심 Center의 이동량으로 판단
    - CLICK은 index pose + 짧은 수직 이동으로 판단
    - threshold는 출력 로그를 보면서 튜닝

사용 예시:
    python rule_nui_engine.py \
        --mode test_folder \
        --folder data/skeletal/00/test_gesture/20_left/00

    python rule_nui_engine.py \
        --mode eval_dataset \
        --skeletal_root data/skeletal
"""

from __future__ import annotations

import argparse
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


GESTURE_LABEL_MAP: Dict[str, str] = {
    "19_down": "SCROLL_DOWN",
    "20_left": "SWIPE_LEFT",
    "21_right": "SWIPE_RIGHT",
    "22_up": "SCROLL_UP",
    "04_fist_moved": "FIST",
    "07_ok": "PINCH",
    "06_index": "CLICK",
}

FINGER_NAMES = ["Thumb", "Index", "Middle", "Ring", "Pinky"]


@dataclass
class HandFrame:
    # XML 한 프레임에서 읽은 손 정보를 담는 데이터 구조임
    frame_id: int
    center: np.ndarray          # 2차원 손 중심 좌표임
    velocity: np.ndarray        # 2차원 손 속도 벡터임
    pinch: float
    grab: float
    finger_extended: Dict[str, bool]
    index_tip: Optional[np.ndarray] = None


@dataclass
class RuleConfig:
    # 정적 제스처 판정에 쓰는 임계값임
    pinch_threshold: float = 0.65
    grab_threshold: float = 0.70

    # 데이터셋 좌표 스케일에 맞춘 이동 제스처 임계값임
    # 처음 실험하기 쉬운 보수적 기준값임
    swipe_threshold: float = 60.0
    scroll_threshold: float = 60.0

    # 한 방향 이동이 다른 방향보다 충분히 우세해야 한다는 기준임
    dominance_ratio: float = 1.35

    # 긴 이동이 아닌 짧은 index pose를 CLICK으로 보기 위한 기준임
    click_max_total_movement: float = 80.0
    click_min_vertical_movement: float = 20.0

    # 한 제스처 판정에 필요한 최소 프레임 수임
    min_frames: int = 5


# XML 파싱 관련 함수들임


def natural_frame_key(path: Path) -> int:
    # 파일명에서 숫자를 뽑아 프레임 순서를 자연스럽게 정렬하는 함수임
    digits = "".join(ch for ch in path.stem if ch.isdigit())
    return int(digits) if digits else 0



def read_opencv_matrix(node: Optional[ET.Element]) -> Optional[np.ndarray]:
    # OpenCV XML matrix 형식의 data 노드를 numpy 배열로 읽는 함수임
    if node is None:
        return None
    data_node = node.find("data")
    if data_node is None or data_node.text is None:
        return None
    try:
        values = [float(x) for x in data_node.text.strip().split()]
    except ValueError:
        return None
    if not values:
        return None
    return np.array(values, dtype=np.float32)



def read_scalar(node: Optional[ET.Element], default: float = 0.0) -> float:
    # XML 노드의 단일 숫자 값을 안전하게 읽는 함수임
    if node is None or node.text is None:
        return default
    try:
        return float(node.text.strip())
    except ValueError:
        return default



def find_hand_node(root: ET.Element) -> Optional[ET.Element]:
    # 데이터셋 XML 구조 차이를 고려해 손 노드를 여러 경로에서 찾는 함수임
    paths = [
        ".//RigthImage/Hands/Right",
        ".//RightImage/Hands/Right",
        ".//Images/RigthImage/Hands/Right",
        ".//Images/RightImage/Hands/Right",
        ".//Hands/Right",
        ".//Right",
    ]
    for p in paths:
        node = root.find(p)
        if node is not None:
            return node
    return None



def parse_frame(xml_path: str | Path) -> Optional[HandFrame]:
    # XML 파일 하나를 HandFrame으로 변환하는 함수임
    xml_path = Path(xml_path)
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except Exception:
        return None

    frame_id_node = root.find(".//ID")
    frame_id = int(float(frame_id_node.text.strip())) if frame_id_node is not None and frame_id_node.text else natural_frame_key(xml_path)

    # 오른손 데이터를 우선 찾아 제스처 평가에 사용하는 부분임
    hand = find_hand_node(root)
    if hand is None:
        return None

    # 손 중심 좌표를 읽고 2차원 좌표만 사용하는 부분임
    center3 = read_opencv_matrix(hand.find("Center"))
    if center3 is None or center3.size < 2:
        return None
    center = center3[:2].astype(np.float32)

    velocity3 = read_opencv_matrix(hand.find("Velocity"))
    if velocity3 is None or velocity3.size < 2:
        velocity = np.zeros(2, dtype=np.float32)
    else:
        velocity = velocity3[:2].astype(np.float32)

    # XML에 저장된 pinch/grab 강도를 정적 제스처 판정에 사용하는 부분임
    pinch = read_scalar(hand.find("PinchStrength"), default=0.0)
    grab = read_scalar(hand.find("GrabStrength"), default=0.0)

    # 손가락별 펴짐 여부와 검지 끝 좌표를 읽는 부분임
    finger_extended = {}
    index_tip = None
    fingers_node = hand.find("Fingers")
    if fingers_node is not None:
        for fname in FINGER_NAMES:
            fnode = fingers_node.find(fname)
            if fnode is None:
                finger_extended[fname] = False
                continue
            ext = read_scalar(fnode.find("isExtended"), default=0.0)
            finger_extended[fname] = bool(ext >= 0.5)

            if fname == "Index":
                tip3 = read_opencv_matrix(fnode.find("TipPosition"))
                if tip3 is not None and tip3.size >= 2:
                    index_tip = tip3[:2].astype(np.float32)

    return HandFrame(
        frame_id=frame_id,
        center=center,
        velocity=velocity,
        pinch=pinch,
        grab=grab,
        finger_extended=finger_extended,
        index_tip=index_tip,
    )



def load_sequence_folder(folder: str | Path) -> List[HandFrame]:
    # 한 제스처 시퀀스 폴더의 XML들을 시간 순서대로 읽는 함수임
    folder = Path(folder)
    xml_files = sorted(folder.glob("*.xml"), key=natural_frame_key)
    frames = []
    for p in xml_files:
        f = parse_frame(p)
        if f is not None:
            frames.append(f)
    return frames


# 규칙 기반 제스처 분류기임


class RuleGestureClassifier:
    # XML 시퀀스를 하나의 제스처 라벨로 분류하는 클래스임
    def __init__(self, config: RuleConfig = RuleConfig()):
        self.cfg = config

    def classify(self, frames: List[HandFrame]) -> str:
        # 프레임 시퀀스 전체를 보고 대표 제스처를 판정하는 함수임
        if len(frames) < self.cfg.min_frames:
            return "NONE"

        last = frames[-1]

        # 1단계는 신뢰도 높은 정적 명령을 먼저 확인하는 부분임
        if last.grab >= self.cfg.grab_threshold:
            return "FIST"

        if last.pinch >= self.cfg.pinch_threshold:
            return "PINCH"

        centers = np.stack([f.center for f in frames], axis=0)
        start = centers[0]
        end = centers[-1]
        delta = end - start
        dx, dy = float(delta[0]), float(delta[1])
        adx, ady = abs(dx), abs(dy)

        # 2단계는 손 중심 이동 궤적으로 동작 제스처를 판정하는 부분임
        if adx > self.cfg.swipe_threshold and adx > ady * self.cfg.dominance_ratio:
            return "SWIPE_RIGHT" if dx > 0 else "SWIPE_LEFT"

        if ady > self.cfg.scroll_threshold and ady > adx * self.cfg.dominance_ratio:
            # 이미지/Leap 좌표계에서는 y가 커지면 아래 방향인 경우가 많다는 처리임
            return "SCROLL_DOWN" if dy > 0 else "SCROLL_UP"

        # 3단계는 CLICK 후보를 휴리스틱으로 확인하는 부분임
        # 데이터셋의 06_index가 주로 검지만 편 자세라 index-only를 클릭 후보로 보는 기준임
        if self._is_index_only(last):
            # 전체 이동량이 작으면 짧은 탭성 동작으로 보고 CLICK으로 분류하는 부분임
            total_move = float(np.linalg.norm(delta))
            if total_move <= self.cfg.click_max_total_movement:
                return "CLICK"

        return "NONE"

    @staticmethod
    def _is_index_only(frame: HandFrame) -> bool:
        # 검지만 펴져 있고 나머지 손가락은 접힌 상태인지 확인하는 함수임
        ext = frame.finger_extended
        return (
            ext.get("Index", False)
            and not ext.get("Middle", False)
            and not ext.get("Ring", False)
            and not ext.get("Pinky", False)
        )


# 데이터셋 평가 관련 함수들임


def collect_eval_folders(skeletal_root: str | Path) -> List[Tuple[Path, str]]:
    # skeletal 데이터셋에서 평가 가능한 제스처 폴더들을 수집하는 함수임
    root = Path(skeletal_root)
    samples = []
    for subject_dir in sorted([p for p in root.iterdir() if p.is_dir()]):
        gesture_root = subject_dir / "test_gesture"
        if not gesture_root.exists():
            continue
        for raw_label, target in GESTURE_LABEL_MAP.items():
            label_dir = gesture_root / raw_label
            if not label_dir.exists():
                continue
            for rep_dir in sorted([p for p in label_dir.iterdir() if p.is_dir()]):
                samples.append((rep_dir, target))
    return samples



def eval_dataset(skeletal_root: str | Path, config: RuleConfig) -> None:
    # 수집한 데이터셋 전체에 대해 정확도와 confusion 정보를 출력하는 함수임
    clf = RuleGestureClassifier(config)
    samples = collect_eval_folders(skeletal_root)

    total = 0
    correct = 0
    confusion = defaultdict(Counter)

    for folder, true_label in samples:
        frames = load_sequence_folder(folder)
        pred = clf.classify(frames)
        total += 1
        correct += int(pred == true_label)
        confusion[true_label][pred] += 1

    print(f"Samples: {total}")
    print(f"Accuracy: {correct / max(total, 1):.4f}")
    print("\nConfusion:")
    labels = sorted(set(list(GESTURE_LABEL_MAP.values()) + ["NONE"]))
    for true_label in labels:
        row = confusion[true_label]
        if not row:
            continue
        print(f"{true_label:12s} -> ", dict(row))



def test_folder(folder: str | Path, config: RuleConfig) -> None:
    # 특정 폴더 하나를 테스트해 예측 결과와 이동량을 출력하는 함수임
    frames = load_sequence_folder(folder)
    clf = RuleGestureClassifier(config)
    pred = clf.classify(frames)

    print(f"Folder: {folder}")
    print(f"Frames: {len(frames)}")
    print(f"Predicted: {pred}")

    if frames:
        centers = np.stack([f.center for f in frames], axis=0)
        delta = centers[-1] - centers[0]
        print(f"Start center: {centers[0]}")
        print(f"End center:   {centers[-1]}")
        print(f"Delta:        {delta}")
        print(f"Last pinch:   {frames[-1].pinch:.3f}")
        print(f"Last grab:    {frames[-1].grab:.3f}")
        print(f"Last fingers: {frames[-1].finger_extended}")


# 명령행 실행 관련 함수들임


def parse_args():
    # 오프라인 평가 스크립트에서 사용할 명령행 인자를 정의하는 함수임
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["test_folder", "eval_dataset"])
    p.add_argument("--folder", type=str, default=None)
    p.add_argument("--skeletal_root", type=str, default="data/skeletal")

    p.add_argument("--pinch_threshold", type=float, default=0.65)
    p.add_argument("--grab_threshold", type=float, default=0.70)
    p.add_argument("--swipe_threshold", type=float, default=60.0)
    p.add_argument("--scroll_threshold", type=float, default=60.0)
    p.add_argument("--dominance_ratio", type=float, default=1.35)
    p.add_argument("--click_max_total_movement", type=float, default=80.0)
    return p.parse_args()



def main() -> None:
    # 명령행 인자에 따라 단일 폴더 테스트 또는 전체 데이터셋 평가를 실행하는 함수임
    args = parse_args()
    cfg = RuleConfig(
        pinch_threshold=args.pinch_threshold,
        grab_threshold=args.grab_threshold,
        swipe_threshold=args.swipe_threshold,
        scroll_threshold=args.scroll_threshold,
        dominance_ratio=args.dominance_ratio,
        click_max_total_movement=args.click_max_total_movement,
    )

    if args.mode == "test_folder":
        if args.folder is None:
            raise ValueError("--folder is required for test_folder mode")
        test_folder(args.folder, cfg)

    elif args.mode == "eval_dataset":
        eval_dataset(args.skeletal_root, cfg)


if __name__ == "__main__":
    main()
