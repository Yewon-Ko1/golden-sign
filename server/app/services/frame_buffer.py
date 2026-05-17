from collections import defaultdict, deque

FRAME_WINDOW_SIZE = 30


class FrameBuffer:
    def __init__(self):
        self.buffers = defaultdict(lambda: deque(maxlen=FRAME_WINDOW_SIZE))
        self.total_counts = defaultdict(int)
        self.last_inferred_counts = defaultdict(int)

    def add_frame(self, session_id: str, frame: dict) -> int:
        self.buffers[session_id].append(frame)
        self.total_counts[session_id] += 1
        return self.total_counts[session_id]

    def should_infer(self, session_id: str) -> bool:
        total_count = self.total_counts[session_id]
        last_inferred_count = self.last_inferred_counts[session_id]

        if total_count < FRAME_WINDOW_SIZE:
            return False

        return total_count - last_inferred_count >= FRAME_WINDOW_SIZE

    def mark_inferred(self, session_id: str):
        self.last_inferred_counts[session_id] = self.total_counts[session_id]

    def get_frames(self, session_id: str) -> list:
        return list(self.buffers[session_id])


frame_buffer = FrameBuffer()