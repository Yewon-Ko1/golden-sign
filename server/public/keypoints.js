function zeros(length) {
  return Array(length).fill(0);
}

function flattenLandmarks2D(landmarks, count, width, height) {
  const result = [];

  if (!landmarks) {
    return zeros(count * 3);
  }

  for (let i = 0; i < count; i += 1) {
    const lm = landmarks[i];

    if (!lm) {
      result.push(0, 0, 0);
      continue;
    }

    result.push(lm.x * width);
    result.push(lm.y * height);
    result.push(lm.visibility ?? 1);
  }

  return result;
}

function flattenLandmarks3D(landmarks, count) {
  const result = [];

  if (!landmarks) {
    return zeros(count * 4);
  }

  for (let i = 0; i < count; i += 1) {
    const lm = landmarks[i];

    if (!lm) {
      result.push(0, 0, 0, 0);
      continue;
    }

    result.push(lm.x);
    result.push(lm.y);
    result.push(lm.z ?? 0);
    result.push(lm.visibility ?? 1);
  }

  return result;
}

function averageLandmark(a, b) {
  if (!a || !b) {
    return null;
  }

  return {
    x: (a.x + b.x) / 2,
    y: (a.y + b.y) / 2,
    z: ((a.z ?? 0) + (b.z ?? 0)) / 2,
    visibility: Math.min(a.visibility ?? 1, b.visibility ?? 1),
  };
}

function buildPose25FromMediaPipe33(poseLandmarks) {
  if (!poseLandmarks) {
    return null;
  }

  const neck = averageLandmark(poseLandmarks[11], poseLandmarks[12]);
  const midHip = averageLandmark(poseLandmarks[23], poseLandmarks[24]);

  return [
    poseLandmarks[0],
    neck,
    poseLandmarks[12],
    poseLandmarks[14],
    poseLandmarks[16],
    poseLandmarks[11],
    poseLandmarks[13],
    poseLandmarks[15],
    midHip,
    poseLandmarks[24],
    poseLandmarks[26],
    poseLandmarks[28],
    poseLandmarks[23],
    poseLandmarks[25],
    poseLandmarks[27],
    poseLandmarks[5],
    poseLandmarks[2],
    poseLandmarks[8],
    poseLandmarks[7],
    poseLandmarks[31],
    poseLandmarks[31],
    poseLandmarks[29],
    poseLandmarks[32],
    poseLandmarks[32],
    poseLandmarks[30],
  ];
}

function buildFace70FromMediaPipe468(_faceLandmarks) {
  return null;
}

export function makeKeypointPayload(results, canvas) {
  const pose25 = buildPose25FromMediaPipe33(results.poseLandmarks);
  const face70 = buildFace70FromMediaPipe468(results.faceLandmarks);

  return {
    version: 1.3,
    people: {
      person_id: -1,
      face_keypoints_2d: flattenLandmarks2D(face70, 70, canvas.width, canvas.height),
      pose_keypoints_2d: flattenLandmarks2D(pose25, 25, canvas.width, canvas.height),
      hand_left_keypoints_2d: flattenLandmarks2D(results.leftHandLandmarks, 21, canvas.width, canvas.height),
      hand_right_keypoints_2d: flattenLandmarks2D(results.rightHandLandmarks, 21, canvas.width, canvas.height),
      face_keypoints_3d: flattenLandmarks3D(face70, 70),
      pose_keypoints_3d: flattenLandmarks3D(pose25, 25),
      hand_left_keypoints_3d: flattenLandmarks3D(results.leftHandLandmarks, 21),
      hand_right_keypoints_3d: flattenLandmarks3D(results.rightHandLandmarks, 21),
    },
    camparam: {
      Intrinsics: { data: "" },
      CameraMatrix: { data: "" },
      Distortion: { rows: "5", data: "" },
    },
  };
}
