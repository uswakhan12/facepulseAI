import { Upload, Camera, Scan } from "lucide-react";

const HeroSection = () => {
  return (
    <section className="relative py-16 md:py-24 text-center overflow-hidden">
      {/* Subtle grid background */}
      <div className="absolute inset-0 opacity-5" style={{
        backgroundImage: 'linear-gradient(hsl(175 80% 50% / 0.3) 1px, transparent 1px), linear-gradient(90deg, hsl(175 80% 50% / 0.3) 1px, transparent 1px)',
        backgroundSize: '60px 60px'
      }} />
      
      <div className="relative z-10 max-w-3xl mx-auto px-4">
        <div className="inline-flex items-center gap-2 px-4 py-2 rounded-full bg-secondary border border-border mb-6 text-sm text-muted-foreground">
          <Scan className="w-4 h-4 text-primary" />
          AI-Powered Face Detection
        </div>
        
        <h1 className="font-display text-4xl md:text-6xl font-bold tracking-tight mb-4">
          <span className="text-foreground">Detect Faces with </span>
          <span className="text-gradient-primary">Precision</span>
        </h1>
        
        <p className="text-lg md:text-xl text-muted-foreground max-w-xl mx-auto mb-8">
          Upload a photo of your friends and see how many smiles we can count! 
          Real-time detection with animated highlights.
        </p>
        
        <div className="flex flex-wrap justify-center gap-4">
          <div className="flex items-center gap-2 text-sm text-muted-foreground">
            <Upload className="w-4 h-4 text-primary" />
            Image Upload
          </div>
          <div className="flex items-center gap-2 text-sm text-muted-foreground">
            <Camera className="w-4 h-4 text-primary" />
            Webcam Mode
          </div>
          <div className="flex items-center gap-2 text-sm text-muted-foreground">
            <Scan className="w-4 h-4 text-primary" />
            Instant Results
          </div>
        </div>
      </div>
    </section>
  );
};

export default HeroSection;
