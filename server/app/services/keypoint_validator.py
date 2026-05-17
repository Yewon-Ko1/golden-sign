EXPECTED_LENGTHS = {
    "face_keypoints_2d": 210,
    "pose_keypoints_2d": 75,
    "hand_left_keypoints_2d": 63,
    "hand_right_keypoints_2d": 63,
    "face_keypoints_3d": 280,
    "pose_keypoints_3d": 100,
    "hand_left_keypoints_3d": 84,
    "hand_right_keypoints_3d": 84,
}


def validate_keypoint_frame(frame: dict) -> dict:
    if "people" not in frame:
        return {
            "status": "error",
            "field": "people",
            "message": "missing people field",
        }

    people = frame["people"]

    for field, expected_length in EXPECTED_LENGTHS.items():
        if field not in people:
            return {
                "status": "error",
                "field": field,
                "message": "missing field",
            }

        value = people[field]

        if not isinstance(value, list):
            return {
                "status": "error",
                "field": field,
                "message": "field must be a list",
            }

        actual_length = len(value)

        if actual_length != expected_length:
            return {
                "status": "error",
                "field": field,
                "expected": expected_length,
                "actual": actual_length,
            }

    return {
        "status": "ok",
        "message": "valid keypoint frame",
    }