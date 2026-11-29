"use client";

import type { RefObject } from "react";
import { CanvasSvgLayer } from "./canvas-svg-layer";

interface CanvasLoupeProps {
  outerRef: RefObject<HTMLDivElement | null>;
  innerRef: RefObject<HTMLDivElement | null>;
  originalUrl: string;
  svgContent: string;
  radius: number;
}

export function CanvasLoupe({
  outerRef,
  innerRef,
  originalUrl,
  svgContent,
  radius,
}: CanvasLoupeProps) {
  const diameter = radius * 2;

  return (
    <div
      ref={outerRef}
      aria-hidden="true"
      style={{
        width: diameter,
        height: diameter,
        opacity: 0,
        transform: "translate3d(-9999px, -9999px, 0)",
      }}
      className="pointer-events-none absolute top-0 left-0 z-30 overflow-hidden rounded-full border-2 border-trace bg-studio-surface shadow-2xl ring-1 ring-studio-border/80 select-none will-change-transform"
    >
      {/* Aligned 1:1 with the zoomed canvas stage via direct DOM transforms */}
      <div ref={innerRef} className="relative will-change-transform">
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img
          src={originalUrl}
          alt=""
          draggable={false}
          style={{ imageRendering: "pixelated" }}
          className="pointer-events-none absolute inset-0 block h-full w-full object-contain"
        />
        <CanvasSvgLayer
          svgContent={svgContent}
          className="vector-lens-lines pointer-events-none absolute inset-0"
        />
      </div>

      {/* Subtle precision crosshair reticle */}
      <span className="pointer-events-none absolute top-1/2 left-1/2 h-3 w-px -translate-x-1/2 -translate-y-1/2 bg-trace/70" />
      <span className="pointer-events-none absolute top-1/2 left-1/2 h-px w-3 -translate-x-1/2 -translate-y-1/2 bg-trace/70" />
    </div>
  );
}
