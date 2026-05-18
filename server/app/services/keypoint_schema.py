KEYPOINT_FIELDS = [
    "face_keypoints_2d",
    "pose_keypoints_2d",
    "hand_left_keypoints_2d",
    "hand_right_keypoints_2d",
    "face_keypoints_3d",
    "pose_keypoints_3d",
    "hand_left_keypoints_3d",
    "hand_right_keypoints_3d",
]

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

FRAME_FEATURE_LENGTH = sum(EXPECTED_LENGTHS[field] for field in KEYPOINT_FIELDS)
