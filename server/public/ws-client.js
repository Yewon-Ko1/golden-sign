export class KeypointSocket {
  constructor({ url, sessionId, sendIntervalMs, onFinalResult }) {
    this.url = url;
    this.sessionId = sessionId;
    this.sendIntervalMs = sendIntervalMs;
    this.onFinalResult = onFinalResult;
    this.socket = null;
    this.frameIndex = 0;
    this.lastSentTime = 0;
  }

  connect() {
    this.socket = new WebSocket(this.url);

    this.socket.onopen = () => {
      console.log("WebSocket connected");
    };

    this.socket.onmessage = (event) => {
      const data = JSON.parse(event.data);
      console.log("server:", data);

      if (data.type === "inference:final") {
        const resultEl = document.getElementById("result");
        if (resultEl) {
          const confidence =
            typeof data.confidence === "number" ? ` (${Math.round(data.confidence * 100)}%)` : "";
          resultEl.textContent = `Server result: ${data.text}${confidence}`;
        }

        this.onFinalResult?.(data);
      }

      if (data.type === "inference:none") {
        const resultEl = document.getElementById("result");
        if (resultEl) {
          const handRatio =
            typeof data.handDetectionRatio === "number"
              ? ` hand=${Math.round(data.handDetectionRatio * 100)}%`
              : "";
          resultEl.textContent = `Server result: 인식 안 됨${handRatio}`;
        }
      }
    };

    this.socket.onerror = (error) => {
      console.error("WebSocket error:", error);
    };

    this.socket.onclose = () => {
      console.log("WebSocket closed");
    };
  }

  sendFrame(payload) {
    if (!this.socket || this.socket.readyState !== WebSocket.OPEN) {
      return;
    }

    const now = Date.now();

    if (now - this.lastSentTime < this.sendIntervalMs) {
      return;
    }

    this.lastSentTime = now;

    this.socket.send(JSON.stringify({
      type: "landmark:frame",
      sessionId: this.sessionId,
      frameIndex: this.frameIndex,
      timestampMs: now,
      payload,
    }));

    this.frameIndex += 1;
  }
}
