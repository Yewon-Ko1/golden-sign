from app.services.keypoint_schema import FRAME_FEATURE_LENGTH, KEYPOINT_FIELDS


def flatten_nia_frame(frame: dict) -> list[float]:
    """Convert one NIA/OpenPose keypoint JSON frame into a stable model vector."""
    people = frame["people"]
    values = []

    for field in KEYPOINT_FIELDS:
        values.extend(float(value) for value in people[field])

    return values


def build_model_window(frames: list[dict]) -> list[list[float]]:
    """Convert buffered NIA/OpenPose frames into [time, feature] model input."""
    return [flatten_nia_frame(frame) for frame in frames]


def describe_model_input(frames: list[dict]) -> dict:
    window = build_model_window(frames)
    return {
        "shape": [len(window), FRAME_FEATURE_LENGTH],
        "fieldOrder": KEYPOINT_FIELDS,
    }
