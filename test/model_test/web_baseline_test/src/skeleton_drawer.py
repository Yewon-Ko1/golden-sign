from __future__ import annotations

import math
from typing import Any

import cv2

from .schema_inspector import KeypointSchema, get_people_object
from .upper_body_pose import (
    BODY25_LOWER_INDEX_SET,
    BODY25_UPPER_CONNECTIONS,
    POSE_CONF_THRESHOLD,
    UPPER_BODY_ONLY,
)


POSE_CONNECTIONS = BODY25_UPPER_CONNECTIONS

HAND_CONNECTIONS = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (0, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (0, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
]


def draw_converted_json(frame_bgr, frame_json: dict[str, Any], schema: KeypointSchema):
    people = get_people_object(frame_json)
    _draw_points(
        frame_bgr,
        _points(people.get(schema.pose_key, [])),
        POSE_CONNECTIONS,
        (40, 220, 255),
        is_pose=True,
    )
    _draw_points(frame_bgr, _points(people.get(schema.left_hand_key, [])), HAND_CONNECTIONS, (80, 255, 120))
    _draw_points(frame_bgr, _points(people.get(schema.right_hand_key, [])), HAND_CONNECTIONS, (255, 120, 80))
    face_points = _points(people.get(schema.face_key, []))
    for x, y, conf in face_points:
        if conf > POSE_CONF_THRESHOLD:
            cv2.circle(frame_bgr, (int(x), int(y)), 1, (220, 180, 255), -1)
    return frame_bgr


def draw_status(frame_bgr, lines: list[str]):
    y = 26
    for line in lines:
        cv2.putText(
            frame_bgr,
            line,
            (12, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame_bgr,
            line,
            (12, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        y += 24
    return frame_bgr


def _points(values: list[float]) -> list[tuple[float, float, float]]:
    result = []
    for i in range(0, len(values) - 2, 3):
        result.append((float(values[i]), float(values[i + 1]), float(values[i + 2])))
    return result


def _draw_points(frame_bgr, points, connections, color, is_pose: bool = False):
    for a, b in connections:
        if a >= len(points) or b >= len(points):
            continue
        ax, ay, ac = points[a]
        bx, by, bc = points[b]
        if _visible_point(a, ax, ay, ac, is_pose) and _visible_point(b, bx, by, bc, is_pose):
            cv2.line(frame_bgr, (int(ax), int(ay)), (int(bx), int(by)), color, 2)
    for index, (x, y, conf) in enumerate(points):
        if _visible_point(index, x, y, conf, is_pose):
            cv2.circle(frame_bgr, (int(x), int(y)), 3, color, -1)


def _visible_point(index: int, x: float, y: float, conf: float, is_pose: bool) -> bool:
    if is_pose and UPPER_BODY_ONLY and index in BODY25_LOWER_INDEX_SET:
        return False
    if not (math.isfinite(x) and math.isfinite(y)):
        return False
    return conf > POSE_CONF_THRESHOLD
