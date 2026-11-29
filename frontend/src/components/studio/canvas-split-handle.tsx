"use client";

import { useRef } from "react";
import { MoveHorizontal } from "lucide-react";

interface CanvasSplitHandleProps {
  splitPercent: number;
  zoom: number;
  onSplitChange: (nextPercent: number) => void;
}

function clampSplit(value: number): number {
  return Math.min(98, Math.max(2, Math.round(value * 10) / 10));
}

export function CanvasSplitHandle({
  splitPercent,
  zoom,
  onSplitChange,
}: CanvasSplitHandleProps) {
  const trackRef = useRef<HTMLDivElement | null>(null);
  const draggingPointerRef = useRef<number | null>(null);
  const invZoom = 1 / Math.max(zoom, 0.25);

  const updateFromClientX = (clientX: number) => {
    const track = trackRef.current;
    if (!track) return;
    const rect = track.getBoundingClientRect();
    if (rect.width <= 0) return;
    const raw = ((clientX - rect.left) / rect.width) * 100;
    onSplitChange(clampSplit(raw));
  };

  const handlePointerDown = (event: React.PointerEvent<HTMLDivElement>) => {
    event.stopPropagation();
    event.preventDefault();
    draggingPointerRef.current = event.pointerId;
    event.currentTarget.setPointerCapture(event.pointerId);
    updateFromClientX(event.clientX);
  };

  const handlePointerMove = (event: React.PointerEvent<HTMLDivElement>) => {
    if (draggingPointerRef.current !== event.pointerId) return;
    event.stopPropagation();
    updateFromClientX(event.clientX);
  };

  const handlePointerEnd = (event: React.PointerEvent<HTMLDivElement>) => {
    if (draggingPointerRef.current !== event.pointerId) return;
    event.stopPropagation();
    draggingPointerRef.current = null;
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
  };

  const handleKeyDown = (event: React.KeyboardEvent<HTMLDivElement>) => {
    const step = event.shiftKey ? 10 : 2;
    if (event.key === "ArrowLeft") {
      event.preventDefault();
      onSplitChange(clampSplit(splitPercent - step));
    } else if (event.key === "ArrowRight") {
      event.preventDefault();
      onSplitChange(clampSplit(splitPercent + step));
    } else if (event.key === "Home") {
      event.preventDefault();
      onSplitChange(2);
    } else if (event.key === "End") {
      event.preventDefault();
      onSplitChange(98);
    }
  };

  return (
    <div ref={trackRef} className="pointer-events-none absolute inset-0 z-10">
      <div
        role="slider"
        tabIndex={0}
        aria-label="Before and after split position"
        aria-valuemin={2}
        aria-valuemax={98}
        aria-valuenow={Math.round(splitPercent)}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerEnd}
        onPointerCancel={handlePointerEnd}
        onKeyDown={handleKeyDown}
        onDoubleClick={(event) => {
          event.stopPropagation();
          onSplitChange(50);
        }}
        style={{
          left: `${splitPercent}%`,
          width: `${28 * invZoom}px`,
        }}
        className="group pointer-events-auto absolute inset-y-0 -translate-x-1/2 cursor-ew-resize outline-none focus-visible:[&_[data-split-knob]]:ring-2 focus-visible:[&_[data-split-knob]]:ring-ring"
      >
        <div
          style={{ width: `${Math.max(0.5, 1.5 * invZoom)}px` }}
          className="mx-auto h-full bg-trace shadow-xs"
        />
        <div
          data-split-knob
          style={{
            transform: `translate(-50%, -50%) scale(${invZoom})`,
          }}
          className="absolute top-1/2 left-1/2 flex size-8 items-center justify-center rounded-full border border-trace bg-studio-panel text-studio-foreground shadow-md transition-colors group-hover:bg-accent"
        >
          <MoveHorizontal className="size-4 text-trace" aria-hidden="true" />
        </div>
      </div>
    </div>
  );
}
