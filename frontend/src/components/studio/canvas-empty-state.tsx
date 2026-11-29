"use client";

import { ClipboardPaste, ImagePlus, Upload } from "lucide-react";
import { cn } from "@/lib/utils";

interface CanvasEmptyStateProps {
  isDraggingFile: boolean;
  onChooseImage: () => void;
}

const SUPPORTED_FORMATS = ["PNG", "JPG", "WebP", "GIF", "BMP", "TIFF"] as const;

export function CanvasEmptyState({
  isDraggingFile,
  onChooseImage,
}: CanvasEmptyStateProps) {
  return (
    <button
      type="button"
      onClick={onChooseImage}
      className={cn(
        "group flex w-full max-w-md cursor-pointer flex-col items-center gap-4 rounded-2xl border-2 border-dashed bg-studio-panel/90 p-7 text-center shadow-sm transition-all sm:p-9",
        "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
        isDraggingFile
          ? "scale-[1.01] border-primary bg-studio-panel shadow-md"
          : "border-studio-border hover:border-primary/60",
      )}
    >
      <span
        className={cn(
          "flex size-14 items-center justify-center rounded-2xl bg-primary/10 text-primary transition-transform",
          isDraggingFile ? "scale-105" : "group-hover:scale-105",
        )}
      >
        <ImagePlus className="size-7" aria-hidden="true" />
      </span>

      <div className="space-y-1.5">
        <p className="text-base font-semibold tracking-tight text-studio-foreground">
          {isDraggingFile
            ? "Release to load image"
            : "Drop an image on the canvas"}
        </p>
        <p className="text-sm leading-relaxed text-studio-muted">
          Click to browse or paste straight from your clipboard.
        </p>
      </div>

      <div className="flex flex-wrap items-center justify-center gap-1.5">
        {SUPPORTED_FORMATS.map((fmt) => (
          <span
            key={fmt}
            className="rounded-md border border-studio-border/80 bg-studio-surface/80 px-2 py-0.5 font-mono text-[11px] text-studio-muted"
          >
            {fmt}
          </span>
        ))}
      </div>

      <div className="flex flex-wrap items-center justify-center gap-3 pt-1 text-xs text-studio-muted">
        <span className="inline-flex items-center gap-1.5 font-medium text-primary">
          <Upload className="size-3.5" aria-hidden="true" />
          Choose image
        </span>
        <span aria-hidden="true" className="text-studio-border">
          •
        </span>
        <span className="inline-flex items-center gap-1.5">
          <ClipboardPaste className="size-3.5" aria-hidden="true" />
          <span>
            Press{" "}
            <kbd className="rounded border border-studio-border bg-studio-surface px-1.5 py-0.5 font-mono text-[11px] text-studio-foreground">
              Ctrl+V
            </kbd>
          </span>
        </span>
      </div>
    </button>
  );
}
