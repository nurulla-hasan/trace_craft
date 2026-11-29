"use client";

import {
  Columns2,
  Image as ImageIcon,
  ScanSearch,
  Shapes,
  Waypoints,
} from "lucide-react";
import { cn } from "@/lib/utils";
import type { CanvasViewMode } from "./types";

interface CanvasViewBarProps {
  hasSvg: boolean;
  viewMode: CanvasViewMode;
  loupeEnabled: boolean;
  loupeAutoActive: boolean;
  zoom: number;
  imageSize: { width: number; height: number } | null;
  onViewModeChange: (mode: CanvasViewMode) => void;
  onToggleLoupe: () => void;
}

const VIEW_MODES: ReadonlyArray<{
  id: CanvasViewMode;
  label: string;
  shortcut: string;
  icon: typeof Shapes;
}> = [
  { id: "vector", label: "Vector", shortcut: "1", icon: Shapes },
  { id: "split", label: "Split", shortcut: "2", icon: Columns2 },
  { id: "original", label: "Original", shortcut: "3", icon: ImageIcon },
  { id: "outline", label: "Outline", shortcut: "4", icon: Waypoints },
];

export function CanvasViewBar({
  hasSvg,
  viewMode,
  loupeEnabled,
  loupeAutoActive,
  zoom,
  imageSize,
  onViewModeChange,
  onToggleLoupe,
}: CanvasViewBarProps) {
  if (!hasSvg) {
    return (
      <div className="pointer-events-none absolute inset-x-3 top-3 z-20 flex justify-center sm:top-4">
        <div className="flex items-center gap-2 rounded-full border border-studio-border bg-studio-panel/95 px-3.5 py-1.5 text-xs font-medium text-studio-foreground shadow-sm backdrop-blur-md">
          <ImageIcon className="size-3.5 text-studio-muted" aria-hidden="true" />
          <span>Original Image</span>
          {imageSize && (
            <span className="font-mono text-[11px] text-studio-muted">
              {imageSize.width} × {imageSize.height}
            </span>
          )}
        </div>
      </div>
    );
  }

  const isLoupeOn = loupeEnabled || loupeAutoActive;

  return (
    <div className="pointer-events-none absolute inset-x-3 top-3 z-20 flex justify-center sm:top-4">
      <div
        onPointerDown={(event) => event.stopPropagation()}
        onDoubleClick={(event) => event.stopPropagation()}
        className="pointer-events-auto flex max-w-full items-center gap-1 rounded-2xl border border-studio-border bg-studio-panel/95 p-1 shadow-lg backdrop-blur-md"
      >
        <div
          role="radiogroup"
          aria-label="Canvas view mode"
          className="flex items-center gap-0.5"
        >
          {VIEW_MODES.map(({ id, label, shortcut, icon: Icon }) => {
            const active = viewMode === id;
            const titleText = `${label} (${shortcut})`;
            return (
              <button
                key={id}
                type="button"
                role="radio"
                aria-checked={active}
                title={titleText}
                aria-label={`${label} view (${shortcut})`}
                onClick={() => onViewModeChange(id)}
                className={cn(
                  "inline-flex h-8 cursor-pointer items-center justify-center gap-1.5 rounded-xl px-2.5 text-xs font-medium transition-colors outline-none focus-visible:ring-2 focus-visible:ring-ring",
                  active
                    ? "bg-primary text-primary-foreground shadow-xs"
                    : "text-studio-muted hover:bg-muted hover:text-studio-foreground",
                )}
              >
                <Icon className="size-3.5 shrink-0" aria-hidden="true" />
                <span className="hidden sm:inline">{label}</span>
              </button>
            );
          })}
        </div>

        <span
          aria-hidden="true"
          className="mx-0.5 h-5 w-px shrink-0 bg-studio-border"
        />

        <button
          type="button"
          aria-pressed={isLoupeOn}
          title="Pixel & curve loupe (L)"
          aria-label="Toggle pixel and curve inspection loupe (L)"
          onClick={onToggleLoupe}
          className={cn(
            "inline-flex h-8 cursor-pointer items-center justify-center gap-1.5 rounded-xl px-2.5 text-xs font-medium transition-colors outline-none focus-visible:ring-2 focus-visible:ring-ring",
            isLoupeOn
              ? "bg-trace/15 text-trace ring-1 ring-trace/40 ring-inset"
              : "text-studio-muted hover:bg-muted hover:text-studio-foreground",
          )}
        >
          <ScanSearch className="size-3.5 shrink-0" aria-hidden="true" />
          <span className="hidden md:inline">Loupe</span>
          {loupeAutoActive && !loupeEnabled && (
            <span className="hidden font-mono text-[10px] opacity-80 lg:inline">
              {Math.round(zoom * 100)}%
            </span>
          )}
        </button>
      </div>
    </div>
  );
}
