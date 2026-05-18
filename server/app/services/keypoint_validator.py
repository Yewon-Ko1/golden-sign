from app.services.keypoint_schema import EXPECTED_LENGTHS


def validate_keypoint_frame(frame: dict) -> dict:
    if "people" not in frame:
        return {
            "status": "error",
            "field": "people",
            "message": "missing people field",
        }

    people = frame["people"]

    if not isinstance(people, dict):
        return {
            "status": "error",
            "field": "people",
            "message": "people field must be an object",
        }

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
        "message": "valid NIA/OpenPose keypoint frame",
    }
