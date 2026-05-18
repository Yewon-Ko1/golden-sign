export async function startHolisticCamera({ video, width, height, onResults }) {
  const stream = await navigator.mediaDevices.getUserMedia({
    video: {
      width,
      height,
      facingMode: "user",
    },
    audio: false,
  });

  video.srcObject = stream;
  await video.play();

  const holistic = new window.Holistic({
    locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/holistic/${file}`,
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

  const camera = new window.Camera(video, {
    onFrame: async () => {
      await holistic.send({ image: video });
    },
    width,
    height,
  });

  camera.start();

  return { camera, holistic, stream };
}

export function drawResults(ctx, canvas, results) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(results.image, 0, 0, canvas.width, canvas.height);

  if (results.poseLandmarks) {
    window.drawConnectors(ctx, results.poseLandmarks, window.POSE_CONNECTIONS);
    window.drawLandmarks(ctx, results.poseLandmarks);
  }

  if (results.leftHandLandmarks) {
    window.drawConnectors(ctx, results.leftHandLandmarks, window.HAND_CONNECTIONS);
    window.drawLandmarks(ctx, results.leftHandLandmarks);
  }

  if (results.rightHandLandmarks) {
    window.drawConnectors(ctx, results.rightHandLandmarks, window.HAND_CONNECTIONS);
    window.drawLandmarks(ctx, results.rightHandLandmarks);
  }
}
