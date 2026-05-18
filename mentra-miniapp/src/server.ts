import "dotenv/config";
import cors from "cors";
import type { Request, Response } from "express";
import { AppServer, AppSession } from "@mentra/sdk";

const PORT = Number(process.env.PORT ?? 3000);
const PACKAGE_NAME = process.env.PACKAGE_NAME ?? "com.goldensign.no-glasses-voice-test";
const DRY_RUN_TTS = process.env.DRY_RUN_TTS === "true";
const MENTRAOS_API_KEY = process.env.MENTRAOS_API_KEY ?? process.env.MENTRA_API_KEY ?? (DRY_RUN_TTS ? "dry-run-api-key" : undefined);
const TTS_DEDUPE_MS = Number(process.env.TTS_DEDUPE_MS ?? 5000);
const TTS_VOLUME = Number(process.env.TTS_VOLUME ?? 1.0);

type SpeakRequest = {
  sessionId?: string;
  targetSessionId?: string;
  mentraSessionId?: string;
  text?: string;
};

type ActiveSession = {
  session: AppSession;
  sessionId: string;
  userId: string;
  startedAt: number;
};

class GoldenSignMentraApp extends AppServer {
  private readonly goldenSessions = new Map<string, ActiveSession>();
  private readonly lastSpeakBySource = new Map<string, { text: string; spokenAt: number }>();
  private latestSessionId: string | null = null;

  protected override async onSession(
    session: AppSession,
    sessionId: string,
    userId: string,
  ): Promise<void> {
    this.goldenSessions.set(sessionId, {
      session,
      sessionId,
      userId,
      startedAt: Date.now(),
    });
    this.latestSessionId = sessionId;

    session.layouts.showTextWall("Golden Sign voice bridge connected");
    this.logger.info({ sessionId, userId }, "Golden Sign Mentra session connected");
  }

  protected override async onStop(
    sessionId: string,
    userId: string,
    reason: string,
  ): Promise<void> {
    this.goldenSessions.delete(sessionId);

    if (this.latestSessionId === sessionId) {
      this.latestSessionId = this.goldenSessions.keys().next().value ?? null;
    }

    this.logger.info({ sessionId, userId, reason }, "Golden Sign Mentra session stopped");
    await super.onStop(sessionId, userId, reason);
  }

  registerRoutes(): void {
    const app = this.getExpressApp();

    app.use(cors());

    app.get("/golden-sign/status", (_req: Request, res: Response) => {
      res.json({
        status: "ok",
        service: "golden-sign-mentra-app",
        packageName: PACKAGE_NAME,
        mentraConfigured: Boolean(MENTRAOS_API_KEY) && !DRY_RUN_TTS,
        dryRunTts: DRY_RUN_TTS,
        goldenSessions: Array.from(this.goldenSessions.values()).map((entry) => ({
          sessionId: entry.sessionId,
          userId: entry.userId,
          startedAt: entry.startedAt,
        })),
        latestSessionId: this.latestSessionId,
      });
    });

    app.post("/golden-sign/speak", async (req: Request, res: Response) => {
      const body = req.body as SpeakRequest;
      const text = body.text ?? "\uAC00\uC2B4\uC774 \uB2F5\uB2F5\uD574\uC694";
      const sourceSessionId = body.sessionId ?? "default-camera-session";
      const dedupeKey = `${sourceSessionId}:${text}`;
      const now = Date.now();
      const lastSpeak = this.lastSpeakBySource.get(dedupeKey);

      if (lastSpeak && now - lastSpeak.spokenAt < TTS_DEDUPE_MS) {
        this.logger.info({ sourceSessionId, text }, "TTS duplicate suppressed");
        res.json({
          status: "ok",
          spokenText: text,
          deduped: true,
          mentraSessionId: body.targetSessionId ?? body.mentraSessionId ?? this.latestSessionId,
        });
        return;
      }

      const requestedSessionId = body.targetSessionId ?? body.mentraSessionId;

      if (DRY_RUN_TTS) {
        this.lastSpeakBySource.set(dedupeKey, { text, spokenAt: now });
        this.logger.info({ sourceSessionId, text }, "DRY_RUN_TTS accepted speech request");
        res.json({
          status: "ok",
          spokenText: text,
          deduped: false,
          dryRunTts: true,
          mentraSessionId: requestedSessionId ?? this.latestSessionId,
        });
        return;
      }

      const targetSession = this.resolveTargetSession(requestedSessionId);

      if (!targetSession) {
        res.status(409).json({
          status: "error",
          error: "no-active-mentra-session",
          spokenText: text,
          deduped: false,
          activeSessionCount: this.goldenSessions.size,
          note: "Start the Mentra app first, then retry the Golden Sign pipeline.",
        });
        return;
      }

      this.lastSpeakBySource.set(dedupeKey, { text, spokenAt: now });

      try {
        const result = await targetSession.session.audio.speak(text, {
          volume: TTS_VOLUME,
          stopOtherAudio: true,
        });

        if (!result.success) {
          res.status(502).json({
            status: "error",
            error: result.error ?? "tts-failed",
            spokenText: text,
            deduped: false,
            mentraSessionId: targetSession.sessionId,
          });
          return;
        }

        res.json({
          status: "ok",
          spokenText: text,
          deduped: false,
          mentraSessionId: targetSession.sessionId,
          tts: result,
        });
      } catch (error) {
        const message = error instanceof Error ? error.message : String(error);
        this.logger.error({ error: message }, "Mentra TTS failed");
        res.status(502).json({
          status: "error",
          error: message,
          spokenText: text,
          deduped: false,
          mentraSessionId: targetSession.sessionId,
        });
      }
    });
  }

  private resolveTargetSession(sessionId?: string): ActiveSession | null {
    if (sessionId) {
      return this.goldenSessions.get(sessionId) ?? null;
    }

    if (this.latestSessionId) {
      return this.goldenSessions.get(this.latestSessionId) ?? null;
    }

    return null;
  }
}

if (!MENTRAOS_API_KEY) {
  throw new Error("MENTRAOS_API_KEY is required. Set it in mentra-miniapp/.env, or use DRY_RUN_TTS=true for local pipeline tests.");
}

const server = new GoldenSignMentraApp({
  packageName: PACKAGE_NAME,
  apiKey: MENTRAOS_API_KEY,
  port: PORT,
  publicDir: false,
  healthCheck: true,
  appInstructions: "Golden Sign speaks recognized sign-language phrases aloud.",
});

server.registerRoutes();

await server.start();
console.log(`Golden Sign Mentra app running for ${PACKAGE_NAME} on port ${PORT}`);

