"use client";

import { useEffect, useState } from "react";
import { LoaderCircle } from "lucide-react";

function getStageMessage(elapsedSeconds: number): string {
  if (elapsedSeconds < 3) {
    return "Analyzing artwork & detecting edges…";
  }
  if (elapsedSeconds < 12) {
    return "Refining sub-pixel contours & clean regions…";
  }
  return "Fitting smooth G² Bézier curves…";
}

export function CanvasLoadingOverlay() {
  const [elapsedMs, setElapsedMs] = useState(0);

  useEffect(() => {
    const start = performance.now();
    const timer = window.setInterval(() => {
      setElapsedMs(performance.now() - start);
    }, 100);
    return () => window.clearInterval(timer);
  }, []);

  const elapsedSeconds = elapsedMs / 1000;

  return (
    <div
      role="status"
      aria-live="polite"
      className="absolute inset-0 z-30 flex items-center justify-center bg-background/55 p-4 backdrop-blur-[2px]"
    >
      <div className="flex w-full max-w-xs flex-col items-center gap-3 rounded-2xl border border-studio-border bg-studio-panel/95 px-6 py-5 text-center shadow-xl backdrop-blur-md">
        <div className="flex size-10 items-center justify-center rounded-xl bg-primary/10 text-primary">
          <LoaderCircle className="size-5 animate-spin" aria-hidden="true" />
        </div>

        <div className="space-y-1">
          <p className="text-sm font-semibold text-studio-foreground">
            Tracing your image
          </p>
          <p className="text-xs leading-5 text-studio-muted">
            {getStageMessage(elapsedSeconds)}
          </p>
        </div>

        <span className="rounded-full border border-studio-border bg-studio-surface px-2.5 py-0.5 font-mono text-[11px] tabular-nums text-studio-muted">
          {elapsedSeconds.toFixed(1)}s
        </span>
      </div>
    </div>
  );
}
