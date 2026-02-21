import { useState, useCallback, useEffect, useRef } from "react";
import HeroSection from "@/components/HeroSection";
import UploadZone from "@/components/UploadZone";
import DetectionCanvas, { DetectedFace } from "@/components/DetectionCanvas";
import WebcamView from "@/components/WebcamView";
import RegisterPerson from "@/components/RegisterPerson";
import LoadingSpinner from "@/components/LoadingSpinner";
import { Scan, Github, Upload, Camera, Users } from "lucide-react";
import { toast } from "sonner";

const API_BASE = import.meta.env.VITE_API_URL || "";

interface FaceCoord {
  x: number;
  y: number;
  width: number;
  height: number;
  blur_score?: number;
  brightness?: number;
  confidence?: number;
  quality?: "high" | "low";
}

interface DetectFacesResponse {
  filename: string;
  face_count: number;
  face_coordinates: FaceCoord[];
  quality_summary?: string;
}

interface RecognizeFacesResponse {
  filename: string;
  face_count: number;
  faces: Array<FaceCoord & { name: string | null; gender?: string }>;
  quality_summary?: string;
}

async function detectFaces(file: File): Promise<{ faces: DetectedFace[]; faceCount: number; qualitySummary?: string }> {
  const formData = new FormData();
  formData.append("file", file);

  const res = await fetch(`${API_BASE}/api/face/detect_faces`, {
    method: "POST",
    body: formData,
  });

  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || "Face detection failed");
  }

  const data: DetectFacesResponse = await res.json();
  const faces: DetectedFace[] = data.face_coordinates.map((c) => ({
    ...c,
    confidence: c.confidence ?? 1,
  }));
  return { faces, faceCount: data.face_count, qualitySummary: data.quality_summary };
}

async function recognizeFaces(
  file: File,
  demographics = false
): Promise<{ faces: DetectedFace[]; faceCount: number; qualitySummary?: string }> {
  const formData = new FormData();
  formData.append("file", file);

  const url = `${API_BASE}/api/face/recognize_faces${demographics ? "?demographics=true" : ""}`;
  const res = await fetch(url, {
    method: "POST",
    body: formData,
  });

  if (!res.ok) {
    if (res.status === 503) {
      throw new Error("Face recognition unavailable. Install face_recognition (requires CMake).");
    }
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || "Face recognition failed");
  }

  const data: RecognizeFacesResponse = await res.json();
  const faces: DetectedFace[] = data.faces.map((f) => ({
    ...f,
    confidence: f.confidence ?? 1,
    name: f.name ?? undefined,
  }));
  return { faces, faceCount: data.face_count, qualitySummary: data.quality_summary };
}

type Mode = "upload" | "webcam";

const Index = () => {
  const [mode, setMode] = useState<Mode>("upload");
  const [recognizeMode, setRecognizeMode] = useState(false);
  const [demographicsEnabled, setDemographicsEnabled] = useState(false);
  const [imageUrl, setImageUrl] = useState<string | null>(null);
  const [faces, setFaces] = useState<DetectedFace[]>([]);
  const [qualitySummary, setQualitySummary] = useState<string>("");
  const [isProcessing, setIsProcessing] = useState(false);
  const [registeredNames, setRegisteredNames] = useState<string[]>([]);

  const fetchRegistered = useCallback(async () => {
    try {
      const res = await fetch(`${API_BASE}/api/face/registered`);
      if (res.ok) {
        const data = await res.json();
        setRegisteredNames(data.names || []);
      }
    } catch {
      // ignore
    }
  }, []);

  useEffect(() => {
    fetchRegistered();
  }, [fetchRegistered]);

  // Auto-enable recognition once when we first discover registered faces
  const hasAutoEnabled = useRef(false);
  useEffect(() => {
    if (registeredNames.length > 0 && !hasAutoEnabled.current) {
      hasAutoEnabled.current = true;
      setRecognizeMode(true);
    }
  }, [registeredNames.length]);

  const handleImageUpload = useCallback(
    async (file: File, dataUrl: string) => {
      setImageUrl(dataUrl);
      setFaces([]);
      setIsProcessing(true);
      toast.info(recognizeMode ? "Recognizing faces..." : "Scanning image for faces...");

      try {
        const api = recognizeMode ? (f: File) => recognizeFaces(f, demographicsEnabled) : detectFaces;
        const { faces: detected, faceCount, qualitySummary: qs } = await api(file);
        setFaces(detected);
        setQualitySummary(qs ?? "");
        if (recognizeMode && detected.some((f) => f.name)) {
          const names = [...new Set(detected.filter((f) => f.name).map((f) => f.name))];
          toast.success(`Found ${faceCount} face(s): ${names.join(", ") || "Unknown"}`);
        } else {
          toast.success(`Found ${faceCount} ${faceCount === 1 ? "face" : "faces"}!`);
        }
      } catch (err) {
        toast.error(err instanceof Error ? err.message : "Failed");
        setImageUrl(null);
      } finally {
        setIsProcessing(false);
      }
    },
    [recognizeMode, demographicsEnabled]
  );

  const handleReset = useCallback(() => {
    setImageUrl(null);
    setFaces([]);
    setQualitySummary("");
    setIsProcessing(false);
  }, []);

  const showUpload = mode === "upload" && !imageUrl;

  return (
    <div className="min-h-screen bg-background">
      <header className="border-b border-border bg-card/50 backdrop-blur-sm sticky top-0 z-50">
        <div className="container max-w-5xl mx-auto flex items-center justify-between h-14 px-4">
          <div className="flex items-center gap-2">
            <div className="w-8 h-8 rounded-lg gradient-primary flex items-center justify-center">
              <Scan className="w-4 h-4 text-primary-foreground" />
            </div>
            <span className="font-display font-bold text-lg text-foreground">
              FacePulse<span className="text-gradient-primary">AI</span>
            </span>
          </div>
          <a
            href="https://github.com"
            target="_blank"
            rel="noopener noreferrer"
            className="text-muted-foreground hover:text-foreground transition-colors"
          >
            <Github className="w-5 h-5" />
          </a>
        </div>
      </header>

      <main className="container max-w-5xl mx-auto px-4 pb-20">
        <HeroSection />

        {/* Register Person */}
        <section className="max-w-3xl mx-auto mb-6">
          <RegisterPerson onRegistered={fetchRegistered} />
        </section>

        {/* Recognize toggle */}
        <section className="max-w-3xl mx-auto mb-6">
          <div className="flex items-center justify-between bg-card border border-border rounded-lg px-4 py-3">
            <div className="flex items-center gap-3">
              <Users className="w-5 h-5 text-primary" />
              <span className="text-sm font-medium text-foreground">Recognize faces</span>
              <span className="text-xs text-muted-foreground">
                Show names instead of &quot;Unknown&quot; for registered people
              </span>
            </div>
            <button
              type="button"
              onClick={() => setRecognizeMode(!recognizeMode)}
              className={`relative w-11 h-6 rounded-full transition-colors ${
                recognizeMode ? "bg-primary" : "bg-muted"
              }`}
            >
              <span
                className={`absolute top-1 w-4 h-4 rounded-full bg-white transition-transform ${
                  recognizeMode ? "left-6" : "left-1"
                }`}
              />
            </button>
          </div>
          {registeredNames.length > 0 && (
            <p className="text-xs text-muted-foreground mt-2">
              Registered: {registeredNames.join(", ")}
            </p>
          )}
        </section>

        {/* Demographics toggle */}
        <section className="max-w-3xl mx-auto mb-6">
          <div className="flex items-center justify-between bg-card border border-border rounded-lg px-4 py-3">
            <div className="flex items-center gap-3">
              <span className="text-lg" aria-hidden>👤</span>
              <span className="text-sm font-medium text-foreground">Face demographics</span>
              <span className="text-xs text-muted-foreground">
                Show gender estimate
              </span>
            </div>
            <button
              type="button"
              onClick={() => setDemographicsEnabled(!demographicsEnabled)}
              className={`relative w-11 h-6 rounded-full transition-colors ${
                demographicsEnabled ? "bg-primary" : "bg-muted"
              }`}
            >
              <span
                className={`absolute top-1 w-4 h-4 rounded-full bg-white transition-transform ${
                  demographicsEnabled ? "left-6" : "left-1"
                }`}
              />
            </button>
          </div>
        </section>

        {/* Mode toggle */}
        <section className="max-w-3xl mx-auto mb-6">
          <div className="flex gap-2 p-1 bg-secondary/50 rounded-lg w-fit mx-auto">
            <button
              type="button"
              onClick={() => setMode("upload")}
              className={`flex items-center gap-2 px-4 py-2 rounded-md text-sm font-medium transition-colors ${
                mode === "upload" ? "bg-primary text-primary-foreground" : "text-muted-foreground hover:text-foreground"
              }`}
            >
              <Upload className="w-4 h-4" />
              Upload Image
            </button>
            <button
              type="button"
              onClick={() => setMode("webcam")}
              className={`flex items-center gap-2 px-4 py-2 rounded-md text-sm font-medium transition-colors ${
                mode === "webcam" ? "bg-primary text-primary-foreground" : "text-muted-foreground hover:text-foreground"
              }`}
            >
              <Camera className="w-4 h-4" />
              Webcam
            </button>
          </div>
        </section>

        <section className="max-w-3xl mx-auto">
          {mode === "webcam" ? (
            <WebcamView recognizeMode={recognizeMode} demographicsEnabled={demographicsEnabled} />
          ) : showUpload ? (
            <UploadZone onImageUpload={handleImageUpload} isProcessing={isProcessing} />
          ) : isProcessing ? (
            <LoadingSpinner />
          ) : (
            <DetectionCanvas
              imageUrl={imageUrl!}
              faces={faces}
              isProcessing={isProcessing}
              onReset={handleReset}
              qualitySummary={qualitySummary}
            />
          )}
        </section>

        {(showUpload || mode === "webcam") && (
          <section className="max-w-3xl mx-auto mt-16 grid grid-cols-1 sm:grid-cols-3 gap-4">
            {[
              { title: "Register Faces", desc: "Add faces with names for recognition", icon: "👤" },
              { title: "Detect or Recognize", desc: "Find faces and show names when matched", icon: "🔍" },
              { title: "Download Results", desc: "Save annotated images with one click", icon: "💾" },
            ].map((f) => (
              <div
                key={f.title}
                className="bg-card border border-border rounded-lg p-5 text-center hover:border-primary/30 transition-colors"
              >
                <div className="text-2xl mb-3">{f.icon}</div>
                <h3 className="font-display font-semibold text-foreground text-sm mb-1">
                  {f.title}
                </h3>
                <p className="text-xs text-muted-foreground">{f.desc}</p>
              </div>
            ))}
          </section>
        )}
      </main>

      <footer className="border-t border-border py-6 text-center text-xs text-muted-foreground">
        Built with FacePulseAI • Face detection and recognition
      </footer>
    </div>
  );
};

export default Index;
