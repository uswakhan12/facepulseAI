import { useCallback, useState } from "react";
import { UserPlus, Upload } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { toast } from "sonner";

const API_BASE = import.meta.env.VITE_API_URL || "";

interface RegisterPersonProps {
  onRegistered?: () => void;
}

const RegisterPerson = ({ onRegistered }: RegisterPersonProps) => {
  const [file, setFile] = useState<File | null>(null);
  const [name, setName] = useState("");
  const [isSubmitting, setIsSubmitting] = useState(false);

  const handleFileChange = useCallback((e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    if (f && f.type.match(/^image\/(jpeg|png|jpg)$/)) {
      setFile(f);
    } else if (f) {
      toast.error("Please use JPG, JPEG, or PNG");
    }
  }, []);

  const handleSubmit = useCallback(
    async (e: React.FormEvent) => {
      e.preventDefault();
      if (!file || !name.trim()) {
        toast.error("Select an image and enter a name");
        return;
      }
      setIsSubmitting(true);
      try {
        const formData = new FormData();
        formData.append("file", file);
        formData.append("name", name.trim());
        const res = await fetch(`${API_BASE}/api/face/register`, {
          method: "POST",
          body: formData,
        });
        if (!res.ok) {
          const err = await res.json().catch(() => ({ detail: res.statusText }));
          throw new Error(err.detail);
        }
        const data = await res.json();
        toast.success(`Registered as "${data.name}"`);
        setFile(null);
        setName("");
        onRegistered?.();
      } catch (err) {
        toast.error(err instanceof Error ? err.message : "Registration failed");
      } finally {
        setIsSubmitting(false);
      }
    },
    [file, name, onRegistered]
  );

  return (
    <div className="bg-card border border-border rounded-lg p-6">
      <div className="flex items-center gap-2 mb-4">
        <UserPlus className="w-5 h-5 text-primary" />
        <h3 className="font-display font-semibold text-foreground">Register Person</h3>
      </div>
      <p className="text-sm text-muted-foreground mb-4">
        Add a face with a name. Use a clear photo with one person facing the camera. Then enable
        &quot;Recognize&quot; to identify this person in new images.
      </p>
      <form onSubmit={handleSubmit} className="space-y-4">
        <div>
          <Label htmlFor="register-name">Name</Label>
          <Input
            id="register-name"
            type="text"
            placeholder="e.g. Uswa"
            value={name}
            onChange={(e) => setName(e.target.value)}
            className="mt-1"
          />
        </div>
        <div>
          <Label htmlFor="register-file">Photo</Label>
          <div className="mt-1 flex items-center gap-2">
            <Input
              id="register-file"
              type="file"
              accept=".jpg,.jpeg,.png"
              onChange={handleFileChange}
              className="flex-1"
            />
            {file && (
              <span className="text-xs text-muted-foreground truncate max-w-32">{file.name}</span>
            )}
          </div>
        </div>
        <Button type="submit" disabled={isSubmitting} className="gap-2">
          <Upload className="w-4 h-4" />
          {isSubmitting ? "Saving..." : "Register Face"}
        </Button>
      </form>
    </div>
  );
};

export default RegisterPerson;
