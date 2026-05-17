from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from app.services.keypoint_validator import validate_keypoint_frame
from app.services.frame_buffer import frame_buffer
from app.services.dummy_inference import run_dummy_inference
from fastapi.staticfiles import StaticFiles

app = FastAPI(title="Golden Sign Server")

app.mount("/public", StaticFiles(directory="public"), name="public")

@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/api/keypoints/validate")
def validate_keypoints(frame: dict):
    return validate_keypoint_frame(frame)


@app.websocket("/ws/keypoints")
async def websocket_keypoints(websocket: WebSocket):
    await websocket.accept()

    try:
        while True:
            message = await websocket.receive_json()

            session_id = message.get("sessionId", "default-session")
            payload = message.get("payload", message)

            validation_result = validate_keypoint_frame(payload)

            if validation_result["status"] != "ok":
                await websocket.send_json({
                    "type": "validation:error",
                    **validation_result,
                })
                continue

            current_count = frame_buffer.add_frame(session_id, payload)

            await websocket.send_json({
                "type": "frame:received",
                "sessionId": session_id,
                "frameCount": current_count,
            })

            if frame_buffer.should_infer(session_id):
                frames = frame_buffer.get_frames(session_id)
                result = run_dummy_inference(frames)
                await websocket.send_json(result)
                frame_buffer.mark_inferred(session_id)

    except WebSocketDisconnect:
        print("WebSocket disconnected")