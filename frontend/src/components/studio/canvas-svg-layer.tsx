"use client";

import { memo } from "react";
import { cn } from "@/lib/utils";

interface CanvasSvgLayerProps {
  svgContent: string;
  className?: string;
}

export const CanvasSvgLayer = memo(function CanvasSvgLayer({
  svgContent,
  className,
}: CanvasSvgLayerProps) {
  return (
    <div
      className={cn("vector-canvas-svg h-full w-full select-none", className)}
      dangerouslySetInnerHTML={{ __html: svgContent }}
    />
  );
});
