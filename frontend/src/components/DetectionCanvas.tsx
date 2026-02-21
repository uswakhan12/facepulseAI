import { useEffect, useRef, useState } from "react";
import { Scan, Users, Download, RotateCcw } from "lucide-react";
import { Button } from "@/components/ui/button";

export interface DetectedFace {
  x: number;
  y: number;
  width: number;
  height: number;
  name?: string;
  confidence: number;
  gender?: string;
  blur_score?: number;
  brightness?: number;
  quality?: "high" | "low";
}

interface DetectionCanvasProps {
  imageUrl: string;
  faces: DetectedFace[];
  isProcessing: boolean;
  onReset: () => void;
  qualitySummary?: string;
}

const DetectionCanvas = ({ imageUrl, faces, isProcessing, onReset, qualitySummary }: DetectionCanvasProps) => {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  const [dimensions, setDimensions] = useState({ width: 0, height: 0 });
  const [scale, setScale] = useState(1);

  useEffect(() => {
    const img = new Image();
    img.onload = () => {
      const container = containerRef.current;
      if (!container) return;
      const maxWidth = container.clientWidth;
      const maxHeight = 600;
      const s = Math.min(maxWidth / img.width, maxHeight / img.height, 1);
      const w = img.width * s;
      const h = img.height * s;
      setDimensions({ width: w, height: h });
      setScale(s);

      const canvas = canvasRef.current;
      if (!canvas) return;
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.drawImage(img, 0, 0, w, h);
    };
    img.src = imageUrl;
  }, [imageUrl]);

  const handleDownload = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    
    // Draw faces on canvas for download
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    
    const img = new Image();
    img.onload = () => {
      ctx.drawImage(img, 0, 0, dimensions.width, dimensions.height);
      faces.forEach((face) => {
        const isKnown = !!face.name;
        ctx.strokeStyle = isKnown ? "hsl(175, 80%, 50%)" : "hsl(260, 60%, 60%)";
        ctx.lineWidth = 2;
        ctx.strokeRect(face.x * scale, face.y * scale, face.width * scale, face.height * scale);
        
        if (face.name) {
          ctx.fillStyle = "hsl(175, 80%, 50%)";
          ctx.font = `bold ${12}px Inter`;
          ctx.fillText(face.name, face.x * scale, face.y * scale - 6);
        }
      });
      
      const link = document.createElement("a");
      link.download = "facepulse-result.png";
      link.href = canvas.toDataURL();
      link.click();
    };
    img.src = imageUrl;
  };

  return (
    <div className="space-y-4">
      {/* Results bar */}
      <div className="flex items-center justify-between bg-card border border-border rounded-lg px-4 py-3">
        <div className="flex items-center gap-3">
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
          {faces.some(f => f.name) && (
            <div className="hidden sm:flex items-center gap-1 text-xs text-muted-foreground border-l border-border pl-3 ml-1">
              <Scan className="w-3 h-3 text-primary" />
              {faces.filter(f => f.name).length} recognized
            </div>
          )}
        </div>
        <div className="flex gap-2">
          <Button variant="outline" size="sm" onClick={handleDownload} className="gap-1.5">
            <Download className="w-3.5 h-3.5" />
            <span className="hidden sm:inline">Save</span>
          </Button>
          <Button variant="outline" size="sm" onClick={onReset} className="gap-1.5">
            <RotateCcw className="w-3.5 h-3.5" />
            <span className="hidden sm:inline">New</span>
          </Button>
        </div>
      </div>

      {/* Image with face overlays */}
      <div ref={containerRef} className="relative rounded-lg overflow-hidden bg-card border border-border inline-block w-full">
        <canvas ref={canvasRef} className="block max-w-full" />
        
        {/* Scanning animation */}
        {isProcessing && (
          <div className="absolute inset-0 pointer-events-none">
            <div 
              className="absolute left-0 right-0 h-0.5 gradient-primary opacity-80"
              style={{ animation: "scan-line 2s linear infinite" }}
            />
            <div className="absolute inset-0 bg-primary/5" />
          </div>
        )}

        {/* Face boxes overlay */}
        {!isProcessing && faces.map((face, i) => {
          const isKnown = !!face.name;
          return (
            <div
              key={i}
              className={`absolute border-2 rounded-sm ${
                isKnown ? "border-primary animate-pulse-glow" : "border-accent animate-pulse-glow-unknown"
              }`}
              style={{
                left: face.x * scale,
                top: face.y * scale,
                width: face.width * scale,
                height: face.height * scale,
              }}
            >
              {/* Name label */}
              <div className={`absolute -bottom-7 left-1/2 -translate-x-1/2 whitespace-nowrap px-2 py-0.5 rounded text-xs font-medium ${
                isKnown 
                  ? "bg-primary/90 text-primary-foreground" 
                  : "bg-accent/90 text-accent-foreground"
              }`}>
                {face.name ? face.name.charAt(0).toUpperCase() + face.name.slice(1) : "Unknown"}
              </div>
              
              {/* Quality + optional gender above box */}
              {(face.quality || face.gender) && (
                <div
                  className="absolute -top-5 left-1/2 -translate-x-1/2 flex items-center gap-1.5 text-[10px] text-muted-foreground whitespace-nowrap"
                  title={
                    face.blur_score != null
                      ? `Blur: ${face.blur_score} | Brightness: ${face.brightness ?? "?"} | Conf: ${Math.round((face.confidence ?? 0) * 100)}%`
                      : undefined
                  }
                >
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
              
              {/* Fallback: confidence when no quality */}
              {!face.quality && !face.gender && (
                <div className="absolute -top-5 left-1/2 -translate-x-1/2 text-[10px] text-muted-foreground whitespace-nowrap">
                  {Math.round(face.confidence * 100)}%
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
};

export default DetectionCanvas;
