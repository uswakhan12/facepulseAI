import { Scan } from "lucide-react";

const LoadingSpinner = () => {
  return (
    <div className="flex flex-col items-center gap-4 py-12">
      <div className="relative">
        <div className="w-16 h-16 rounded-full border-2 border-border border-t-primary animate-spin" />
        <Scan className="w-6 h-6 text-primary absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 animate-pulse" />
      </div>
      <div className="text-center">
        <p className="font-display font-semibold text-foreground">Scanning faces...</p>
        <p className="text-sm text-muted-foreground">Analyzing your image with AI</p>
      </div>
    </div>
  );
};

export default LoadingSpinner;
