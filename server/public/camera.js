import {
  CAMERA_HEIGHT,
  CAMERA_WIDTH,
  FRAME_SEND_INTERVAL_MS,
  SESSION_ID,
  WS_URL,
} from "./config.js";
import { drawResults, startHolisticCamera } from "./holistic-camera.js";
import { makeKeypointPayload } from "./keypoints.js?v=20260523-1";
import { KeypointSocket } from "./ws-client.js?v=20260523-1";

const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");
const statusEl = document.getElementById("status");
const resultEl = document.getElementById("result");

const keypointSocket = new KeypointSocket({
  url: WS_URL,
  sessionId: SESSION_ID,
  sendIntervalMs: FRAME_SEND_INTERVAL_MS,
  onFinalResult: (data) => {
    const confidence =
      typeof data.confidence === "number" ? ` (${Math.round(data.confidence * 100)}%)` : "";
    resultEl.textContent = `Server result: ${data.text}${confidence}`;
  },
});

function updateTrackingStatus(results) {
  const hasPose = Boolean(results.poseLandmarks);
  const hasFace = Boolean(results.faceLandmarks);
  const hasLeft = Boolean(results.leftHandLandmarks);
  const hasRight = Boolean(results.rightHandLandmarks);

  statusEl.textContent =
    `Holistic tracking: pose=${hasPose}, face=${hasFace}, left=${hasLeft}, right=${hasRight}`;
}

function onResults(results) {
  drawResults(ctx, canvas, results);
  updateTrackingStatus(results);

  const payload = makeKeypointPayload(results, canvas);
  keypointSocket.sendFrame(payload);
}

async function start() {
  keypointSocket.connect();

  await startHolisticCamera({
    video,
    width: CAMERA_WIDTH,
    height: CAMERA_HEIGHT,
    onResults,
  });

  statusEl.textContent = "MediaPipe Holistic + WebSocket started";
}

start().catch((err) => {
  console.error(err);
  statusEl.textContent = err.message;
});
