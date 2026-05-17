import "dotenv/config";
import express from "express";
import cors from "cors";

const PORT = Number(process.env.PORT ?? 3000);

const httpApp = express();

httpApp.use(cors());
httpApp.use(express.json());

httpApp.get("/health", (_req, res) => {
  res.json({
    status: "ok",
    service: "golden-sign-mentra-bridge",
  });
});

httpApp.post("/golden-sign/speak", async (req, res) => {
  const text = req.body?.text ?? "가슴이 답답해요";

  console.log("[TTS 요청 받음]", text);

  res.json({
    status: "ok",
    spokenText: text,
    note: "Mentra SDK is not connected yet. This is a bridge test.",
  });
});

httpApp.listen(PORT, () => {
  console.log(`Golden Sign bridge server running at http://127.0.0.1:${PORT}`);
});