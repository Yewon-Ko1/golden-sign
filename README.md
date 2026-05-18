# Golden Sign

Golden Sign is a prototype sign-language pipeline for camera-based landmark capture, backend classification, and MentraOS speech output.

## Current Pipeline

```text
browser camera
  -> MediaPipe Holistic
  -> FastAPI WebSocket /ws/keypoints
  -> 30-frame keypoint buffer
  -> NIA/OpenPose model-input adapter
  -> keypoint classifier
  -> Mentra AppServer POST /golden-sign/speak
  -> session.audio.speak(...)
```

## Repository Layout

```text
server/
  app/
    main.py                         FastAPI app and WebSocket endpoint
    services/
      classifier.py                 first-pass keypoint classifier
      frame_buffer.py               30-frame session buffer
      inference.py                  classifier + TTS orchestration
      keypoint_schema.py            NIA/OpenPose keypoint field order and lengths
      keypoint_validator.py         NIA/OpenPose payload validation
      model_input.py                [frames, 959] model-input adapter
      tts_client.py                 Mentra AppServer client with duplicate suppression
  public/
    camera.html                     browser camera test page
    camera.js                       browser entry point
    config.js                       browser runtime constants
    holistic-camera.js              MediaPipe camera setup and drawing
    keypoints.js                    MediaPipe -> NIA/OpenPose-style payload conversion
    ws-client.js                    WebSocket transport

mentra-miniapp/
  src/server.ts                     Mentra AppServer + Golden Sign speech route
```

## Backend Setup

From `server/`:

```bash
python -m venv .venv
. .venv/Scripts/activate
pip install fastapi uvicorn requests websockets
copy .env.example .env
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Open the camera test page at:

```text
http://127.0.0.1:8000/public/camera.html
```

## Mentra App Setup

This bridge is configured for the Mentra app package:

```text
com.goldensign.no-glasses-voice-test
```

App page:

```text
https://apps.mentraglass.com/package/com.goldensign.no-glasses-voice-test
```

From `mentra-miniapp/`:

```bash
npm install
copy .env.example .env
npm run dev
```

Fill `mentra-miniapp/.env` with the API key for that package:

```text
PORT=3000
PACKAGE_NAME=com.goldensign.no-glasses-voice-test
MENTRAOS_API_KEY=your_api_key_here
TTS_DEDUPE_MS=5000
TTS_VOLUME=1
```

The SDK exposes `/webhook` for MentraOS Cloud session start/stop events. Your Mentra app configuration must point its webhook URL to this server. For local development, expose port `3000` with a public HTTPS tunnel and set the app webhook to:

```text
https://your-public-tunnel.example/webhook
```

Status endpoint:

```text
http://127.0.0.1:3000/golden-sign/status
```

Speech endpoint used by FastAPI:

```http
POST /golden-sign/speak
Content-Type: application/json

{
  "sessionId": "golden-sign-camera-test-001",
  "text": "가슴이 답답해요"
}
```

When the Mentra app has an active session, the bridge forwards the text to:

```ts
session.audio.speak(text)
```

If there is no active Mentra session yet, the route returns `409 no-active-mentra-session`.

## Model Input Format

The server accepts the NIA/OpenPose-style JSON frame format:

```text
version
people.face_keypoints_2d
people.pose_keypoints_2d
people.hand_left_keypoints_2d
people.hand_right_keypoints_2d
people.face_keypoints_3d
people.pose_keypoints_3d
people.hand_left_keypoints_3d
people.hand_right_keypoints_3d
camparam
```

One frame becomes 959 numeric features. A 30-frame inference window becomes:

```text
[30, 959]
```

## Duplicate TTS Protection

Duplicate speech is suppressed in two places:

- `server/app/services/tts_client.py` suppresses repeated text for the same camera/WebSocket session within `TTS_DEDUPE_SECONDS`.
- `mentra-miniapp/src/server.ts` suppresses repeated text for the same camera session and text within `TTS_DEDUPE_MS`.

## Classifier Status

The fixed dummy inference has been replaced with a deterministic keypoint classifier in `server/app/services/classifier.py`. It currently detects the first target phrase, `가슴이 답답해요`, by checking whether either wrist stays near the chest area across the buffered frame window.

The next classifier step is to replace `KeypointClassifier.classify()` with a trained model loader once labeled samples and model artifacts are available.

## Development Checklist

- [x] Split `camera.js` into browser modules.
- [x] Prevent duplicate TTS requests.
- [x] Add README.
- [x] Add `.env.example` files.
- [x] Prepare Mentra SDK configuration and integration point.
- [x] Connect bridge to Mentra AppServer for `com.goldensign.no-glasses-voice-test`.
- [x] Replace fixed dummy inference with a classifier service.
- [x] Add NIA/OpenPose model-input adapter.
- [ ] Train or import a production sign-language model.
- [ ] Add automated tests for classifier decisions and TTS suppression.
