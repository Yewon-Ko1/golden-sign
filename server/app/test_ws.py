import asyncio
import json
import websockets


def make_valid_payload():
    return {
        "version": 1.3,
        "people": {
            "person_id": -1,
            "face_keypoints_2d": [0] * 210,
            "pose_keypoints_2d": [0] * 75,
            "hand_left_keypoints_2d": [0] * 63,
            "hand_right_keypoints_2d": [0] * 63,
            "face_keypoints_3d": [0] * 280,
            "pose_keypoints_3d": [0] * 100,
            "hand_left_keypoints_3d": [0] * 84,
            "hand_right_keypoints_3d": [0] * 84,
        },
        "camparam": {},
    }


async def main():
    uri = "ws://127.0.0.1:8000/ws/keypoints"

    async with websockets.connect(uri) as websocket:
        for i in range(30):
            message = {
                "type": "landmark:frame",
                "sessionId": "golden-sign-test-001",
                "frameIndex": i,
                "timestampMs": 1710000000000 + i,
                "payload": make_valid_payload(),
            }

            await websocket.send(json.dumps(message))
            response = await websocket.recv()
            print("response:", response)

            try:
                extra_response = await asyncio.wait_for(websocket.recv(), timeout=0.1)
                print("extra:", extra_response)
            except asyncio.TimeoutError:
                pass


asyncio.run(main())