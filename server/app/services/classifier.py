from dataclasses import dataclass

CHEST_TIGHTNESS_TEXT = "가슴이 답답해요"

POSE_STRIDE_2D = 3
LEFT_WRIST_INDEX = 7
RIGHT_WRIST_INDEX = 4
NECK_INDEX = 1
MID_HIP_INDEX = 8
MIN_VISIBILITY = 0.2


@dataclass
class Classification:
    text: str
    confidence: float
    label: str


def _point(values: list, index: int):
    offset = index * POSE_STRIDE_2D
    if len(values) < offset + POSE_STRIDE_2D:
        return None

    x, y, visibility = values[offset:offset + POSE_STRIDE_2D]
    if visibility < MIN_VISIBILITY:
        return None

    return {"x": x, "y": y, "visibility": visibility}


def _distance_to_chest_score(frame: dict) -> float:
    people = frame.get("people", {})
    pose = people.get("pose_keypoints_2d", [])

    neck = _point(pose, NECK_INDEX)
    mid_hip = _point(pose, MID_HIP_INDEX)
    left_wrist = _point(pose, LEFT_WRIST_INDEX)
    right_wrist = _point(pose, RIGHT_WRIST_INDEX)

    if not neck or not mid_hip:
        return 0.0

    chest_x = (neck["x"] + mid_hip["x"]) / 2
    chest_y = (neck["y"] + mid_hip["y"]) / 2
    torso_height = max(abs(mid_hip["y"] - neck["y"]), 1)
    scores = []

    for wrist in (left_wrist, right_wrist):
        if not wrist:
            continue

        dx = abs(wrist["x"] - chest_x) / torso_height
        dy = abs(wrist["y"] - chest_y) / torso_height
        distance = (dx * dx + dy * dy) ** 0.5
        scores.append(max(0.0, 1.0 - distance))

    if not scores:
        return 0.0

    return max(scores)


class KeypointClassifier:
    def classify(self, frames: list) -> Classification | None:
        if not frames:
            return None

        scores = [_distance_to_chest_score(frame) for frame in frames]
        active_scores = [score for score in scores if score > 0]

        if not active_scores:
            return None

        confidence = sum(active_scores) / len(active_scores)
        coverage = len(active_scores) / len(frames)
        confidence = min(0.99, confidence * 0.75 + coverage * 0.25)

        if confidence < 0.55:
            return None

        return Classification(
            text=CHEST_TIGHTNESS_TEXT,
            confidence=round(confidence, 3),
            label="chest-tightness",
        )


classifier = KeypointClassifier()
