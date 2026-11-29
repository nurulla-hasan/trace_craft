"use client";

import { useState } from "react";
import { Maximize2, ZoomIn, ZoomOut } from "lucide-react";
import { Button } from "@/components/ui/button";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import { cn } from "@/lib/utils";
import { DockButton } from "./studio-dock-primitives";
import { MAX_ZOOM, MIN_ZOOM, ZOOM_PRESETS } from "./types";

interface StudioZoomDockProps {
  zoom: number;
  onZoomChange: (zoom: number) => void;
  onResetView: () => void;
}

const ZOOM_FACTOR = 1.25;

export function StudioZoomDock({
  zoom,
  onZoomChange,
  onResetView,
}: StudioZoomDockProps) {
  const [presetsOpen, setPresetsOpen] = useState(false);
  const zoomPercent = Math.round(zoom * 100);

  return (
    <div
      className={cn(
        "absolute right-3 bottom-28 z-20 flex items-center gap-1 rounded-2xl border border-studio-border bg-studio-panel/95 p-1 shadow-xl backdrop-blur-md",
        "sm:bottom-20 lg:inset-x-0 lg:bottom-4 lg:mx-auto lg:w-fit",
      )}
    >
      <DockButton
        label="Zoom out (-)"
        onClick={() => onZoomChange(zoom / ZOOM_FACTOR)}
        disabled={zoom <= MIN_ZOOM}
      >
        <ZoomOut />
      </DockButton>

      <Popover open={presetsOpen} onOpenChange={setPresetsOpen}>
        <PopoverTrigger
          render={
            <Button
              type="button"
              variant="ghost"
              size="default"
              title="Zoom presets"
              aria-label={`Zoom level ${zoomPercent}%. Choose zoom preset`}
            />
          }
        >
          <span
            aria-live="polite"
            className="w-12 text-center font-mono text-xs tabular-nums text-studio-foreground select-none"
          >
            {zoomPercent}%
          </span>
        </PopoverTrigger>
        <PopoverContent side="top" align="center" sideOffset={10} className="w-36">
          <div className="flex flex-col gap-0.5">
            {ZOOM_PRESETS.map((preset) => {
              const label = `${Math.round(preset * 100)}%`;
              const isCurrent = Math.abs(zoom - preset) < 0.05;
              return (
                <button
                  key={preset}
                  type="button"
                  onClick={() => {
                    if (preset === 1) {
                      onResetView();
                    } else {
                      onZoomChange(preset);
                    }
                    setPresetsOpen(false);
                  }}
                  className={cn(
                    "flex w-full cursor-pointer items-center justify-between rounded-lg px-2.5 py-1.5 text-xs transition-colors outline-none focus-visible:ring-2 focus-visible:ring-ring",
                    isCurrent
                      ? "bg-primary/15 font-semibold text-primary"
                      : "text-popover-foreground hover:bg-muted",
                  )}
                >
                  <span className="font-mono tabular-nums">{label}</span>
                  {preset === 1 && (
                    <span className="text-[11px] text-muted-foreground">Fit</span>
                  )}
                  {preset === 4 && (
                    <span className="text-[11px] text-muted-foreground">Loupe</span>
                  )}
                </button>
              );
            })}
          </div>
        </PopoverContent>
      </Popover>

      <DockButton
        label="Zoom in (+)"
        onClick={() => onZoomChange(zoom * ZOOM_FACTOR)}
        disabled={zoom >= MAX_ZOOM}
      >
        <ZoomIn />
      </DockButton>

      <span
        aria-hidden="true"
        className="mx-0.5 h-5 w-px shrink-0 bg-studio-border"
      />

      <DockButton label="Fit to screen (0)" onClick={onResetView}>
        <Maximize2 />
      </DockButton>
    </div>
  );
}
