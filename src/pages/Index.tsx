import { useState, useCallback } from "react";
import HeroSection from "@/components/HeroSection";
import UploadZone from "@/components/UploadZone";
import DetectionCanvas, { DetectedFace } from "@/components/DetectionCanvas";
import LoadingSpinner from "@/components/LoadingSpinner";
import { Scan, Github } from "lucide-react";
import { toast } from "sonner";

// Mock face detection — simulates what a real backend would return
const mockDetectFaces = (imageUrl: string): Promise<DetectedFace[]> => {
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => {
      const w = img.width;
      const h = img.height;
      // Generate 1–4 random "detected" faces
      const count = Math.floor(Math.random() * 4) + 1;
      const names = ["Alice", "Bob", "Charlie", undefined, undefined, "Diana"];
      const faces: DetectedFace[] = [];
      for (let i = 0; i < count; i++) {
        const faceW = w * (0.12 + Math.random() * 0.1);
        const faceH = faceW * (1.1 + Math.random() * 0.3);
        faces.push({
          x: Math.random() * (w - faceW - 20) + 10,
          y: Math.random() * (h - faceH - 40) + 20,
          width: faceW,
          height: faceH,
          name: names[Math.floor(Math.random() * names.length)],
          confidence: 0.7 + Math.random() * 0.29,
        });
      }
      resolve(faces);
    };
    img.src = imageUrl;
    setTimeout(() => {}, 100); // ensure image loads
  });
};

const Index = () => {
  const [imageUrl, setImageUrl] = useState<string | null>(null);
  const [faces, setFaces] = useState<DetectedFace[]>([]);
  const [isProcessing, setIsProcessing] = useState(false);

  const handleImageUpload = useCallback(async (_file: File, dataUrl: string) => {
    setImageUrl(dataUrl);
    setFaces([]);
    setIsProcessing(true);
    toast.info("Scanning image for faces...");

    // Simulate API delay
    await new Promise((r) => setTimeout(r, 2000));
    const detected = await mockDetectFaces(dataUrl);
    
    setFaces(detected);
    setIsProcessing(false);
    toast.success(`Found ${detected.length} ${detected.length === 1 ? "face" : "faces"}!`);
  }, []);

  const handleReset = useCallback(() => {
    setImageUrl(null);
    setFaces([]);
    setIsProcessing(false);
  }, []);

  return (
    <div className="min-h-screen bg-background">
      {/* Header */}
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

        <section className="max-w-3xl mx-auto">
          {!imageUrl ? (
            <UploadZone onImageUpload={handleImageUpload} isProcessing={isProcessing} />
          ) : isProcessing ? (
            <LoadingSpinner />
          ) : (
            <DetectionCanvas
              imageUrl={imageUrl}
              faces={faces}
              isProcessing={isProcessing}
              onReset={handleReset}
            />
          )}
        </section>

        {/* Feature cards */}
        {!imageUrl && (
          <section className="max-w-3xl mx-auto mt-16 grid grid-cols-1 sm:grid-cols-3 gap-4">
            {[
              { title: "Upload & Detect", desc: "JPG/PNG images processed instantly", icon: "📸" },
              { title: "Smart Recognition", desc: "Identify known faces with name tags", icon: "🧠" },
              { title: "Download Results", desc: "Save annotated images with one click", icon: "💾" },
            ].map((f) => (
              <div key={f.title} className="bg-card border border-border rounded-lg p-5 text-center hover:border-primary/30 transition-colors">
                <div className="text-2xl mb-3">{f.icon}</div>
                <h3 className="font-display font-semibold text-foreground text-sm mb-1">{f.title}</h3>
                <p className="text-xs text-muted-foreground">{f.desc}</p>
              </div>
            ))}
          </section>
        )}
      </main>

      {/* Footer */}
      <footer className="border-t border-border py-6 text-center text-xs text-muted-foreground">
        Built with FacePulseAI • Real-time face detection powered by AI
      </footer>
    </div>
  );
};

export default Index;
