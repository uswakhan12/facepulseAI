import { useCallback, useEffect, useRef, useState } from "react";
import { Users, Video, VideoOff } from "lucide-react";
import { Button } from "@/components/ui/button";
import { toast } from "sonner";

export interface DetectedFace {
  x: number;
  y: number;
  width: number;
  height: number;
  confidence: number;
  name?: string;
  gender?: string;
  blur_score?: number;
  brightness?: number;
  quality?: "high" | "low";
}

const CAPTURE_INTERVAL_MS = 400;
// Keep showing last recognized name for this many Unknown frames (reduces flicker)
const RECOGNITION_STICK_FRAMES = 3;
// Keep showing last gender for this many empty frames (avoids Male/Female flip-flop)
const GENDER_STICK_FRAMES = 3;
const CAPTURE_WIDTH = 640;
const CAPTURE_HEIGHT = 480;

const API_BASE = import.meta.env.VITE_API_URL || "";

interface WebcamViewProps {
  recognizeMode?: boolean;
  demographicsEnabled?: boolean;
}

const WebcamView = ({ recognizeMode = false, demographicsEnabled = false }: WebcamViewProps) => {
  const videoRef = useRef<HTMLVideoElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const intervalRef = useRef<number | null>(null);
  const sendingRef = useRef(false);
  const activeRef = useRef(false);

  const [isActive, setIsActive] = useState(false);
  const [faces, setFaces] = useState<DetectedFace[]>([]);
  const [qualitySummary, setQualitySummary] = useState<string>("");
  const [error, setError] = useState<string | null>(null);
  const [videoSize, setVideoSize] = useState({ w: CAPTURE_WIDTH, h: CAPTURE_HEIGHT });
  const lastNamesRef = useRef<Map<number, { name: string; unknownCount: number }>>(new Map());
  const lastGendersRef = useRef<Map<number, { gender: string; emptyCount: number }>>(new Map());

  const stopWebcam = useCallback(() => {
    activeRef.current = false;
    if (intervalRef.current) {
      clearInterval(intervalRef.current);
      intervalRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    setFaces([]);
    setQualitySummary("");
    setIsActive(false);
    lastNamesRef.current.clear();
    lastGendersRef.current.clear();
  }, []);

  const startWebcam = useCallback(async () => {
    setError(null);
    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error("Webcam not supported in this browser");
      }
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: CAPTURE_WIDTH },
          height: { ideal: CAPTURE_HEIGHT },
          facingMode: "user",
        },
      });
      streamRef.current = stream;
      const video = videoRef.current;
      if (video) {
        video.srcObject = stream;
        video.onloadedmetadata = () => setVideoSize({ w: video.videoWidth, h: video.videoHeight });
      }

      activeRef.current = true;
      setIsActive(true);
      toast.success("Webcam started");

      intervalRef.current = window.setInterval(() => {
        const video = videoRef.current;
        if (!video || video.readyState < 2 || sendingRef.current) return;

        const vw = video.videoWidth;
        const vh = video.videoHeight;
        if (vw <= 0 || vh <= 0) return;

        const canvas = document.createElement("canvas");
        canvas.width = vw;
        canvas.height = vh;
        const ctx = canvas.getContext("2d");
        if (!ctx) return;
        ctx.drawImage(video, 0, 0, vw, vh);

        canvas.toBlob(
          async (blob) => {
            if (!blob || !activeRef.current) return;
            sendingRef.current = true;
            try {
              const formData = new FormData();
              formData.append("file", blob, "frame.jpg");
              const endpoint = recognizeMode ? "/api/face/recognize_faces" : "/api/face/detect_faces";
              const url = `${API_BASE}${endpoint}${recognizeMode && demographicsEnabled ? "?demographics=true" : ""}`;
              const res = await fetch(url, {
                method: "POST",
                body: formData,
              });
              if (!res.ok) return;
              const data = await res.json();
              const facesData = recognizeMode ? data.faces : (data.face_coordinates || []).map(
                (c: { x: number; y: number; width: number; height: number; blur_score?: number; brightness?: number; confidence?: number; quality?: string }) => ({ ...c, name: null })
              );
              setQualitySummary(data.quality_summary ?? "");
              if (!activeRef.current) return;
              const smoothed = facesData.map(
                (f: { x: number; y: number; width: number; height: number; name?: string | null; gender?: string; blur_score?: number; brightness?: number; confidence?: number; quality?: "high" | "low" }, i: number) => {
                  let name: string | undefined = f.name ?? undefined;
                  let gender: string | undefined = f.gender;
                  if (recognizeMode && facesData.length > 0) {
                    const key = i;
                    const prev = lastNamesRef.current.get(key);
                    const apiName = f.name ?? null;
                    if (apiName) {
                      lastNamesRef.current.set(key, { name: apiName, unknownCount: 0 });
                      name = apiName;
                    } else if (prev) {
                      const nextCount = prev.unknownCount + 1;
                      if (nextCount <= RECOGNITION_STICK_FRAMES) {
                        lastNamesRef.current.set(key, { name: prev.name, unknownCount: nextCount });
                        name = prev.name;
                      } else {
                        lastNamesRef.current.delete(key);
                      }
                    } else {
                      lastNamesRef.current.delete(key);
                    }
                  }
                  if (demographicsEnabled) {
                    const key = i;
                    const gPrev = lastGendersRef.current.get(key);
                    const apiGender = f.gender ?? undefined;
                    if (apiGender) {
                      lastGendersRef.current.set(key, { gender: apiGender, emptyCount: 0 });
                      gender = apiGender;
                    } else if (gPrev && gPrev.emptyCount < GENDER_STICK_FRAMES) {
                      lastGendersRef.current.set(key, { gender: gPrev.gender, emptyCount: gPrev.emptyCount + 1 });
                      gender = gPrev.gender;
                    } else if (gPrev) {
                      lastGendersRef.current.delete(key);
                    }
                  }
                  return {
                    x: f.x,
                    y: f.y,
                    width: f.width,
                    height: f.height,
                    confidence: f.confidence ?? 1,
                    name,
                    gender,
                    blur_score: f.blur_score,
                    brightness: f.brightness,
                    quality: f.quality,
                  };
                }
              );
              setFaces(smoothed);
            } catch {
              // ignore single frame errors
            } finally {
              sendingRef.current = false;
            }
          },
          "image/jpeg",
          0.7
        );
      }, CAPTURE_INTERVAL_MS);
    } catch (err) {
      const msg =
        err instanceof Error
          ? err.name === "NotAllowedError"
            ? "Camera permission denied. Allow access in browser settings."
            : err.name === "NotFoundError"
              ? "No camera found."
              : err.name === "NotReadableError"
                ? "Camera is in use by another app."
                : err.message
          : "Could not access webcam";
      setError(msg);
      toast.error(msg);
    }
  }, [stopWebcam, recognizeMode, demographicsEnabled]);

  useEffect(() => {
    return () => stopWebcam();
  }, [stopWebcam]);

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between bg-card border border-border rounded-lg px-4 py-3">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
          <div className="flex items-center gap-2">
            <Users className="w-5 h-5 text-primary" />
            <span className="font-display font-bold text-2xl text-primary">{faces.length}</span>
            <span className="text-muted-foreground text-sm">
              {faces.length === 1 ? "face" : "faces"} detected
            </span>
          </div>
          {qualitySummary && (
            <span className="text-sm text-muted-foreground border-l border-border pl-3">
              {qualitySummary}
            </span>
          )}
        </div>
        <Button
          variant={isActive ? "destructive" : "default"}
          size="sm"
          onClick={isActive ? stopWebcam : startWebcam}
          className="gap-1.5"
        >
          {isActive ? (
            <>
              <VideoOff className="w-3.5 h-3.5" />
              <span className="hidden sm:inline">Stop</span>
            </>
          ) : (
            <>
              <Video className="w-3.5 h-3.5" />
              <span className="hidden sm:inline">Start Webcam</span>
            </>
          )}
        </Button>
      </div>

      <div
        ref={containerRef}
        className="relative rounded-lg overflow-hidden bg-card border border-border inline-block w-full max-w-3xl aspect-video bg-black"
      >
        <video
          ref={videoRef}
          autoPlay
          playsInline
          muted
          className="block w-full h-full object-cover"
          style={{ transform: "scaleX(-1)" }}
        />
        {!isActive && (
          <div className="absolute inset-0 flex flex-col items-center justify-center text-muted-foreground gap-2">
            <Video className="w-12 h-12 opacity-50" />
            <p className="text-sm">Click Start Webcam to begin</p>
          </div>
        )}
        {error && (
          <div className="absolute inset-0 flex items-center justify-center bg-background/80">
            <p className="text-destructive text-sm text-center px-4">{error}</p>
          </div>
        )}
        {isActive &&
          faces.map((face, i) => {
            const xMirrored = videoSize.w - face.x - face.width;
            const leftPct = (xMirrored / videoSize.w) * 100;
            const topPct = (face.y / videoSize.h) * 100;
            const widthPct = (face.width / videoSize.w) * 100;
            const heightPct = (face.height / videoSize.h) * 100;
            const isKnown = !!face.name;
            return (
              <div
                key={i}
                className={`absolute border-2 rounded-sm pointer-events-none ${
                  isKnown ? "border-primary animate-pulse-glow" : "border-accent"
                }`}
                style={{
                  left: `${leftPct}%`,
                  top: `${topPct}%`,
                  width: `${widthPct}%`,
                  height: `${heightPct}%`,
                }}
              >
                {(face.quality || face.gender) && (
                  <div className="absolute -top-5 left-1/2 -translate-x-1/2 flex items-center gap-1.5 text-[10px] text-muted-foreground whitespace-nowrap">
                    {face.quality && (
                      <span className={`flex items-center gap-0.5 ${face.quality === "high" ? "text-green-600" : "text-amber-600"}`}>
                        <span className={`w-1.5 h-1.5 rounded-full shrink-0 ${face.quality === "high" ? "bg-green-500" : "bg-amber-500"}`} />
                        {face.quality}
                      </span>
                    )}
                    {face.gender && face.quality && <span>·</span>}
                    {face.gender && <span>{face.gender}</span>}
                  </div>
                )}
                <div
                  className={`absolute -bottom-6 left-1/2 -translate-x-1/2 whitespace-nowrap px-2 py-0.5 rounded text-xs font-medium ${
                    isKnown ? "bg-primary/90 text-primary-foreground" : "bg-accent/90 text-accent-foreground"
                  }`}
                >
                  {face.name ? face.name.charAt(0).toUpperCase() + face.name.slice(1) : "Unknown"}
                </div>
              </div>
            );
          })}
      </div>
    </div>
  );
};

export default WebcamView;
