const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");
const statusEl = document.getElementById("status");

let socket = null;
let frameIndex = 0;
let lastSentTime = 0;

const WS_URL = "ws://127.0.0.1:8000/ws/keypoints";
const SESSION_ID = "golden-sign-camera-test-001";

function connectWebSocket() {
  socket = new WebSocket(WS_URL);

  socket.onopen = () => {
    console.log("WebSocket connected");
  };

  socket.onmessage = (event) => {
    const data = JSON.parse(event.data);
    console.log("server:", data);

    if (data.type === "inference:final") {
      statusEl.textContent = `서버 결과: ${data.text}`;
    }
  };

  socket.onerror = (error) => {
    console.error("WebSocket error:", error);
  };

  socket.onclose = () => {
    console.log("WebSocket closed");
  };
}

function zeros(length) {
  return Array(length).fill(0);
}

function flattenLandmarks2D(landmarks, count, width, height) {
  const result = [];

  if (!landmarks) {
    return zeros(count * 3);
  }

  for (let i = 0; i < count; i++) {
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

  for (let i = 0; i < count; i++) {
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
  if (!a || !b) return null;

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

  // OpenPose BODY_25 비슷한 순서로 임시 매핑
  return [
    poseLandmarks[0],   // 0 Nose
    neck,               // 1 Neck
    poseLandmarks[12],  // 2 RShoulder
    poseLandmarks[14],  // 3 RElbow
    poseLandmarks[16],  // 4 RWrist
    poseLandmarks[11],  // 5 LShoulder
    poseLandmarks[13],  // 6 LElbow
    poseLandmarks[15],  // 7 LWrist
    midHip,             // 8 MidHip
    poseLandmarks[24],  // 9 RHip
    poseLandmarks[26],  // 10 RKnee
    poseLandmarks[28],  // 11 RAnkle
    poseLandmarks[23],  // 12 LHip
    poseLandmarks[25],  // 13 LKnee
    poseLandmarks[27],  // 14 LAnkle
    poseLandmarks[5],   // 15 REye
    poseLandmarks[2],   // 16 LEye
    poseLandmarks[8],   // 17 REar
    poseLandmarks[7],   // 18 LEar
    poseLandmarks[31],  // 19 LBigToe
    poseLandmarks[31],  // 20 LSmallToe 임시
    poseLandmarks[29],  // 21 LHeel
    poseLandmarks[32],  // 22 RBigToe
    poseLandmarks[32],  // 23 RSmallToe 임시
    poseLandmarks[30],  // 24 RHeel
  ];
}

function buildFace70FromMediaPipe468(faceLandmarks) {
  // 1차 MVP에서는 얼굴 좌표 의미가 맞지 않을 수 있으므로 0으로 채움
  // 나중에 FACE70_FROM_MEDIAPIPE468 매핑을 정의해야 함
  return null;
}

function makeKeypointPayload(results) {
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
    camparam: {},
  };
}

function sendFrameToServer(results) {
  if (!socket || socket.readyState !== WebSocket.OPEN) {
    return;
  }

  const now = Date.now();

  // 약 5FPS 전송
  if (now - lastSentTime < 200) {
    return;
  }

  lastSentTime = now;

  const payload = makeKeypointPayload(results);

  const message = {
    type: "landmark:frame",
    sessionId: SESSION_ID,
    frameIndex,
    timestampMs: now,
    payload,
  };

  socket.send(JSON.stringify(message));
  frameIndex += 1;
}

async function start() {
  connectWebSocket();

  const stream = await navigator.mediaDevices.getUserMedia({
    video: {
      width: 640,
      height: 480,
      facingMode: "user",
    },
    audio: false,
  });

  video.srcObject = stream;
  await video.play();

  const holistic = new Holistic({
    locateFile: (file) => {
      return `https://cdn.jsdelivr.net/npm/@mediapipe/holistic/${file}`;
    },
  });

  holistic.setOptions({
    modelComplexity: 1,
    smoothLandmarks: true,
    enableSegmentation: false,
    refineFaceLandmarks: false,
    minDetectionConfidence: 0.7,
    minTrackingConfidence: 0.5,
  });

  holistic.onResults(onResults);

  const camera = new Camera(video, {
    onFrame: async () => {
      await holistic.send({ image: video });
    },
    width: 640,
    height: 480,
  });

  camera.start();

  statusEl.textContent = "MediaPipe Holistic + WebSocket 시작";
}

function onResults(results) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(results.image, 0, 0, canvas.width, canvas.height);

  if (results.poseLandmarks) {
    drawConnectors(ctx, results.poseLandmarks, POSE_CONNECTIONS);
    drawLandmarks(ctx, results.poseLandmarks);
  }

  if (results.leftHandLandmarks) {
    drawConnectors(ctx, results.leftHandLandmarks, HAND_CONNECTIONS);
    drawLandmarks(ctx, results.leftHandLandmarks);
  }

  if (results.rightHandLandmarks) {
    drawConnectors(ctx, results.rightHandLandmarks, HAND_CONNECTIONS);
    drawLandmarks(ctx, results.rightHandLandmarks);
  }

  const hasLeft = !!results.leftHandLandmarks;
  const hasRight = !!results.rightHandLandmarks;
  const hasPose = !!results.poseLandmarks;
  const hasFace = !!results.faceLandmarks;

  statusEl.textContent =
    `Holistic 감지 상태: pose=${hasPose}, face=${hasFace}, left=${hasLeft}, right=${hasRight}`;

  sendFrameToServer(results);
}

start().catch((err) => {
  console.error(err);
  statusEl.textContent = err.message;
});