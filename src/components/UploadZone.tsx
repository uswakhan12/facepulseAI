import { useCallback, useState } from "react";
import { Upload, Image as ImageIcon } from "lucide-react";

interface UploadZoneProps {
  onImageUpload: (file: File, dataUrl: string) => void;
  isProcessing: boolean;
}

const UploadZone = ({ onImageUpload, isProcessing }: UploadZoneProps) => {
  const [isDragging, setIsDragging] = useState(false);

  const handleFile = useCallback((file: File) => {
    if (!file.type.match(/^image\/(jpeg|png|jpg)$/)) return;
    const reader = new FileReader();
    reader.onload = (e) => {
      onImageUpload(file, e.target?.result as string);
    };
    reader.readAsDataURL(file);
  }, [onImageUpload]);

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files[0];
    if (file) handleFile(file);
  }, [handleFile]);

  const handleChange = useCallback((e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) handleFile(file);
  }, [handleFile]);

  return (
    <div
      onDragOver={(e) => { e.preventDefault(); setIsDragging(true); }}
      onDragLeave={() => setIsDragging(false)}
      onDrop={handleDrop}
      className={`
        relative border-2 border-dashed rounded-lg p-12 text-center cursor-pointer
        transition-all duration-300
        ${isDragging 
          ? "border-primary bg-primary/5 glow-primary" 
          : "border-border hover:border-primary/50 hover:bg-secondary/50"
        }
        ${isProcessing ? "pointer-events-none opacity-50" : ""}
      `}
    >
      <input
        type="file"
        accept=".jpg,.jpeg,.png"
        onChange={handleChange}
        className="absolute inset-0 w-full h-full opacity-0 cursor-pointer"
        disabled={isProcessing}
      />
      
      <div className="flex flex-col items-center gap-4">
        <div className={`
          w-16 h-16 rounded-full flex items-center justify-center
          ${isDragging ? "gradient-primary" : "bg-secondary"}
          transition-all duration-300
        `}>
          {isDragging ? (
            <ImageIcon className="w-7 h-7 text-primary-foreground" />
          ) : (
            <Upload className="w-7 h-7 text-primary" />
          )}
        </div>
        
        <div>
          <p className="font-display font-semibold text-foreground text-lg">
            {isDragging ? "Drop your image here" : "Upload Image"}
          </p>
          <p className="text-sm text-muted-foreground mt-1">
            Drag & drop or click to browse • JPG, JPEG, PNG
          </p>
        </div>
      </div>
    </div>
  );
};

export default UploadZone;
