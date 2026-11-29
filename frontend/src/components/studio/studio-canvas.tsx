"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Upload } from "lucide-react";
import { cn } from "@/lib/utils";
import { CanvasEmptyState } from "./canvas-empty-state";
import { CanvasLoadingOverlay } from "./canvas-loading-overlay";
import { CanvasLoupe } from "./canvas-loupe";
import { CanvasSplitHandle } from "./canvas-split-handle";
import { CanvasSvgLayer } from "./canvas-svg-layer";
import { CanvasViewBar } from "./canvas-view-bar";
import {
  CANVAS_BG_CLASSES,
  MAX_ZOOM,
  MIN_ZOOM,
  type CanvasBg,
  type CanvasViewMode,
} from "./types";

export interface CanvasPan {
  x: number;
  y: number;
}

interface StudioCanvasProps {
  originalUrl: string | null;
  svgContent: string | null;
  loading: boolean;
  zoom: number;
  pan: CanvasPan;
  canvasBg: CanvasBg;
  onChooseImage: () => void;
  onFileDrop: (file: File) => void;
  onZoomChange: (nextZoom: number) => void;
  onPanChange: (nextPan: CanvasPan) => void;
  onResetView: () => void;
}

const LOUPE_AUTO_ZOOM = 4.0;
const LENS_RADIUS = 108;
const ZOOM_STEP_FACTOR = 1.25;

function isEditableElement(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  const tag = target.tagName;
  return (
    tag === "INPUT" ||
    tag === "TEXTAREA" ||
    tag === "SELECT" ||
    target.isContentEditable
  );
}

export function StudioCanvas({
  originalUrl,
  svgContent,
  loading,
  zoom,
  pan,
  canvasBg,
  onChooseImage,
  onFileDrop,
  onZoomChange,
  onPanChange,
  onResetView,
}: StudioCanvasProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const stageRef = useRef<HTMLDivElement | null>(null);
  const loupeOuterRef = useRef<HTMLDivElement | null>(null);
  const loupeInnerRef = useRef<HTMLDivElement | null>(null);

  const [isDraggingFile, setIsDraggingFile] = useState(false);
  const [isPanning, setIsPanning] = useState(false);
  const [viewMode, setViewMode] = useState<CanvasViewMode>("vector");
  const [splitPercent, setSplitPercent] = useState<number>(50);
  const [loupePinned, setLoupePinned] = useState<boolean>(false);
  const [loupeDismissedAtAuto, setLoupeDismissedAtAuto] = useState<boolean>(false);
  const [containerBox, setContainerBox] = useState<{ width: number; height: number } | null>(
    null,
  );
  const [naturalSize, setNaturalSize] = useState<{
    url: string;
    width: number;
    height: number;
  } | null>(null);

  const zoomRef = useRef(zoom);
  const panRef = useRef(pan);
  const lastPointerRef = useRef<{ clientX: number; clientY: number } | null>(null);
  const panStartRef = useRef<{
    pointerId: number;
    startX: number;
    startY: number;
    originX: number;
    originY: number;
  } | null>(null);
  const panRafRef = useRef<number | null>(null);
  const loupeRafRef = useRef<number | null>(null);
  const syncTimeoutRef = useRef<number | null>(null);
  const dragDepthRef = useRef(0);

  const hasImage = Boolean(originalUrl);
  const hasSvg = Boolean(svgContent);
  const loupeAutoActive = hasSvg && zoom >= LOUPE_AUTO_ZOOM && !loupeDismissedAtAuto;
  const loupeActive =
    hasSvg && hasImage && !loading && !isPanning && (loupePinned || loupeAutoActive);

  const imageSize = useMemo(
    () =>
      naturalSize && naturalSize.url === originalUrl
        ? { width: naturalSize.width, height: naturalSize.height }
        : null,
    [naturalSize, originalUrl],
  );

  // Measure canvas container for pixel-perfect stage sizing across all 4 view modes
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const updateBox = () => {
      const rect = container.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        setContainerBox({ width: rect.width, height: rect.height });
      }
    };
    updateBox();

    const observer = new ResizeObserver(updateBox);
    observer.observe(container);
    return () => observer.disconnect();
  }, []);

  // Cancel any pending RAF frames on unmount
  useEffect(() => {
    return () => {
      if (panRafRef.current) window.cancelAnimationFrame(panRafRef.current);
      if (loupeRafRef.current) window.cancelAnimationFrame(loupeRafRef.current);
      if (syncTimeoutRef.current) window.clearTimeout(syncTimeoutRef.current);
    };
  }, []);

  // Keep stage DOM transform in sync with external zoom/pan updates
  useEffect(() => {
    zoomRef.current = zoom;
    panRef.current = pan;
    if (stageRef.current) {
      stageRef.current.style.transform = `translate3d(${pan.x}px, ${pan.y}px, 0) scale(${zoom})`;
    }
  }, [zoom, pan]);

  // Reset loupe dismissal once user drops below auto-loupe threshold
  const prevZoomRef = useRef(zoom);
  useEffect(() => {
    if (prevZoomRef.current >= LOUPE_AUTO_ZOOM && zoom < LOUPE_AUTO_ZOOM) {
      setLoupeDismissedAtAuto(false);
    }
    prevZoomRef.current = zoom;
  }, [zoom]);

  const artworkRatio = useMemo(() => {
    if (svgContent) {
      const vb = svgContent.match(
        /viewBox=["']([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)["']/,
      );
      if (vb) {
        const w = parseFloat(vb[3]);
        const h = parseFloat(vb[4]);
        if (w > 0 && h > 0) return w / h;
      }
    }
    if (imageSize && imageSize.width > 0 && imageSize.height > 0) {
      return imageSize.width / imageSize.height;
    }
    return 4 / 3;
  }, [svgContent, imageSize]);

  const stageSize = useMemo(() => {
    if (!containerBox) return null;
    const isNarrow = containerBox.width < 640;
    const maxW = Math.max(160, containerBox.width - (isNarrow ? 32 : 128));
    const maxH = Math.max(160, containerBox.height - (isNarrow ? 200 : 152));
    const width = maxW / maxH > artworkRatio ? maxH * artworkRatio : maxW;
    const height = width / artworkRatio;
    return { width: Math.round(width), height: Math.round(height) };
  }, [containerBox, artworkRatio]);

  const syncLoupeDom = useCallback((clientX: number, clientY: number) => {
    const container = containerRef.current;
    const stage = stageRef.current;
    const outer = loupeOuterRef.current;
    const inner = loupeInnerRef.current;
    if (!container || !stage || !outer || !inner) return;

    const cRect = container.getBoundingClientRect();
    const sRect = stage.getBoundingClientRect();
    const lx = clientX - cRect.left;
    const ly = clientY - cRect.top;

    outer.style.opacity = "1";
    outer.style.transform = `translate3d(${lx - LENS_RADIUS}px, ${ly - LENS_RADIUS}px, 0)`;
    inner.style.width = `${sRect.width}px`;
    inner.style.height = `${sRect.height}px`;
    inner.style.transform = `translate3d(${sRect.left - cRect.left - (lx - LENS_RADIUS)}px, ${sRect.top - cRect.top - (ly - LENS_RADIUS)}px, 0)`;
  }, []);

  const hideLoupeDom = useCallback(() => {
    if (loupeOuterRef.current) {
      loupeOuterRef.current.style.opacity = "0";
    }
  }, []);

  const handleToggleLoupe = useCallback(() => {
    if (loupePinned || loupeAutoActive) {
      setLoupePinned(false);
      if (zoomRef.current >= LOUPE_AUTO_ZOOM) {
        setLoupeDismissedAtAuto(true);
      }
      hideLoupeDom();
    } else {
      setLoupeDismissedAtAuto(false);
      setLoupePinned(true);
    }
  }, [loupePinned, loupeAutoActive, hideLoupeDom]);

  // Global clipboard paste (Ctrl+V / Cmd+V) to load an image directly onto the canvas
  useEffect(() => {
    const handlePaste = (event: ClipboardEvent) => {
      if (loading || isEditableElement(event.target)) return;
      const items = event.clipboardData?.items;
      if (!items) return;
      for (const item of items) {
        if (item.type.startsWith("image/")) {
          const pastedFile = item.getAsFile();
          if (pastedFile) {
            event.preventDefault();
            onFileDrop(pastedFile);
            return;
          }
        }
      }
    };
    window.addEventListener("paste", handlePaste);
    return () => window.removeEventListener("paste", handlePaste);
  }, [loading, onFileDrop]);

  // Canvas keyboard shortcuts: 1-4 views, L loupe, +/- zoom, 0 reset
  useEffect(() => {
    if (!hasImage) return;
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.metaKey || event.ctrlKey || event.altKey) return;
      if (isEditableElement(event.target)) return;

      if (event.key === "0") {
        event.preventDefault();
        onResetView();
      } else if (event.key === "+" || event.key === "=") {
        event.preventDefault();
        onZoomChange(zoomRef.current * ZOOM_STEP_FACTOR);
      } else if (event.key === "-" || event.key === "_") {
        event.preventDefault();
        onZoomChange(zoomRef.current / ZOOM_STEP_FACTOR);
      } else if (hasSvg && event.key === "1") {
        event.preventDefault();
        setViewMode("vector");
      } else if (hasSvg && event.key === "2") {
        event.preventDefault();
        setViewMode("split");
      } else if (hasSvg && event.key === "3") {
        event.preventDefault();
        setViewMode("original");
      } else if (hasSvg && event.key === "4") {
        event.preventDefault();
        setViewMode("outline");
      } else if (hasSvg && (event.key === "l" || event.key === "L")) {
        event.preventDefault();
        handleToggleLoupe();
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [hasImage, hasSvg, onResetView, onZoomChange, handleToggleLoupe]);

  // Cursor-anchored wheel zoom via direct DOM transform
  useEffect(() => {
    const container = containerRef.current;
    if (!container || !hasImage) return;

    const handleWheel = (event: WheelEvent) => {
      event.preventDefault();
      const currentZoom = zoomRef.current;
      const currentPan = panRef.current;

      const factor = event.ctrlKey
        ? Math.exp(-event.deltaY * 0.01)
        : event.deltaY < 0
          ? 1.15
          : 1 / 1.15;

      const nextZoom = Math.min(
        MAX_ZOOM,
        Math.max(MIN_ZOOM, Math.round(currentZoom * factor * 100) / 100),
      );
      if (nextZoom === currentZoom) return;

      const rect = container.getBoundingClientRect();
      const mouseX = event.clientX - (rect.left + rect.width / 2);
      const mouseY = event.clientY - (rect.top + rect.height / 2);
      const scaleRatio = nextZoom / currentZoom;
      const nextPan = {
        x: mouseX - (mouseX - currentPan.x) * scaleRatio,
        y: mouseY - (mouseY - currentPan.y) * scaleRatio,
      };

      zoomRef.current = nextZoom;
      panRef.current = nextPan;

      if (stageRef.current) {
        stageRef.current.style.transform = `translate3d(${nextPan.x}px, ${nextPan.y}px, 0) scale(${nextZoom})`;
      }
      if (loupeOuterRef.current && lastPointerRef.current) {
        syncLoupeDom(event.clientX, event.clientY);
      }

      if (syncTimeoutRef.current) window.clearTimeout(syncTimeoutRef.current);
      syncTimeoutRef.current = window.setTimeout(() => {
        onZoomChange(nextZoom);
        onPanChange(nextPan);
      }, 45);
    };

    container.addEventListener("wheel", handleWheel, { passive: false });
    return () => {
      container.removeEventListener("wheel", handleWheel);
      if (syncTimeoutRef.current) window.clearTimeout(syncTimeoutRef.current);
    };
  }, [hasImage, onZoomChange, onPanChange, syncLoupeDom]);

  const handlePointerDown = (event: React.PointerEvent<HTMLDivElement>) => {
    if (!hasImage || loading) return;
    if (event.button !== 0 && event.button !== 1) return;

    event.preventDefault();
    event.currentTarget.setPointerCapture(event.pointerId);
    panStartRef.current = {
      pointerId: event.pointerId,
      startX: event.clientX,
      startY: event.clientY,
      originX: panRef.current.x,
      originY: panRef.current.y,
    };
    hideLoupeDom();
    setIsPanning(true);
  };

  const handlePointerMove = (event: React.PointerEvent<HTMLDivElement>) => {
    const panStart = panStartRef.current;
    if (panStart && panStart.pointerId === event.pointerId) {
      panRef.current = {
        x: panStart.originX + (event.clientX - panStart.startX),
        y: panStart.originY + (event.clientY - panStart.startY),
      };

      if (!panRafRef.current) {
        panRafRef.current = window.requestAnimationFrame(() => {
          panRafRef.current = null;
          if (stageRef.current) {
            stageRef.current.style.transform = `translate3d(${panRef.current.x}px, ${panRef.current.y}px, 0) scale(${zoomRef.current})`;
          }
        });
      }
      return;
    }

    if (!loupeActive) return;
    lastPointerRef.current = { clientX: event.clientX, clientY: event.clientY };

    if (!loupeRafRef.current) {
      loupeRafRef.current = window.requestAnimationFrame(() => {
        loupeRafRef.current = null;
        const pos = lastPointerRef.current;
        if (pos) syncLoupeDom(pos.clientX, pos.clientY);
      });
    }
  };

  const handlePointerEnd = (event: React.PointerEvent<HTMLDivElement>) => {
    const start = panStartRef.current;
    if (!start || start.pointerId !== event.pointerId) return;

    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
    panStartRef.current = null;
    setIsPanning(false);
    onPanChange({ ...panRef.current });
  };

  const handlePointerLeave = () => {
    lastPointerRef.current = null;
    hideLoupeDom();
  };

  const handleDragEnter = (event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    dragDepthRef.current += 1;
    setIsDraggingFile(true);
  };

  const handleDragLeave = () => {
    dragDepthRef.current = Math.max(0, dragDepthRef.current - 1);
    if (dragDepthRef.current === 0) setIsDraggingFile(false);
  };

  const handleDrop = (event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    dragDepthRef.current = 0;
    setIsDraggingFile(false);
    const dropped = event.dataTransfer.files?.[0];
    if (dropped) onFileDrop(dropped);
  };

  const pixelatedOriginal = zoom >= 2;
  const effectiveView: CanvasViewMode = hasSvg ? viewMode : "original";

  return (
    <div
      ref={containerRef}
      onDragEnter={handleDragEnter}
      onDragOver={(event) => event.preventDefault()}
      onDragLeave={handleDragLeave}
      onDrop={handleDrop}
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerEnd}
      onPointerCancel={handlePointerEnd}
      onPointerLeave={handlePointerLeave}
      onDoubleClick={() => {
        if (hasImage) onResetView();
      }}
      aria-busy={loading}
      aria-label="Studio canvas"
      className={cn(
        "relative flex min-h-120 flex-1 items-center justify-center overflow-hidden p-4 pb-40 select-none sm:p-8 sm:pb-32 lg:min-h-0 lg:pb-8",
        CANVAS_BG_CLASSES[canvasBg],
        hasImage && "touch-none",
        hasImage && (isPanning ? "cursor-grabbing" : "cursor-grab"),
        isDraggingFile && "ring-2 ring-primary ring-inset",
      )}
    >
      {hasImage && !loading && (
        <CanvasViewBar
          hasSvg={hasSvg}
          viewMode={viewMode}
          loupeEnabled={loupePinned}
          loupeAutoActive={loupeAutoActive}
          zoom={zoom}
          imageSize={imageSize}
          onViewModeChange={setViewMode}
          onToggleLoupe={handleToggleLoupe}
        />
      )}

      {hasSvg && !loading && effectiveView === "split" && (
        <>
          <span className="pointer-events-none absolute top-16 left-4 z-10 rounded-lg border border-studio-border/80 bg-studio-panel/90 px-2.5 py-1 font-mono text-[11px] font-medium text-studio-foreground shadow-xs backdrop-blur-sm sm:top-4">
            Original
          </span>
          <span className="pointer-events-none absolute top-16 right-4 z-10 rounded-lg border border-studio-border/80 bg-studio-panel/90 px-2.5 py-1 font-mono text-[11px] font-medium text-studio-foreground shadow-xs backdrop-blur-sm sm:top-4 lg:right-20">
            Vector
          </span>
        </>
      )}

      {!hasImage ? (
        <CanvasEmptyState
          isDraggingFile={isDraggingFile}
          onChooseImage={onChooseImage}
        />
      ) : (
        <div className="flex h-full w-full items-center justify-center">
          <div
            ref={stageRef}
            style={{
              width: stageSize ? `${stageSize.width}px` : undefined,
              height: stageSize ? `${stageSize.height}px` : undefined,
              aspectRatio: stageSize ? undefined : `${artworkRatio}`,
              transform: `translate3d(${pan.x}px, ${pan.y}px, 0) scale(${zoom})`,
              transformOrigin: "center",
            }}
            className="relative flex max-h-[78vh] max-w-[85vw] shrink-0 items-center justify-center select-none will-change-transform"
          >
            {effectiveView === "original" && originalUrl && (
              // eslint-disable-next-line @next/next/no-img-element
              <img
                src={originalUrl}
                alt="Original raster image"
                draggable={false}
                onLoad={(event) => {
                  const img = event.currentTarget;
                  if (img.naturalWidth > 0 && img.naturalHeight > 0) {
                    setNaturalSize({
                      url: originalUrl,
                      width: img.naturalWidth,
                      height: img.naturalHeight,
                    });
                  }
                }}
                style={{
                  imageRendering: pixelatedOriginal ? "pixelated" : "auto",
                }}
                className="pointer-events-none block h-full w-full object-contain"
              />
            )}

            {effectiveView === "vector" && svgContent && (
              <CanvasSvgLayer svgContent={svgContent} />
            )}

            {effectiveView === "outline" && svgContent && (
              <CanvasSvgLayer
                svgContent={svgContent}
                className="vector-mode-lines"
              />
            )}

            {effectiveView === "split" && originalUrl && svgContent && (
              <>
                <div
                  style={{ clipPath: `inset(0 ${100 - splitPercent}% 0 0)` }}
                  className="pointer-events-none absolute inset-0"
                >
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img
                    src={originalUrl}
                    alt="Original raster comparison side"
                    draggable={false}
                    style={{
                      imageRendering: pixelatedOriginal ? "pixelated" : "auto",
                    }}
                    className="block h-full w-full object-contain"
                  />
                </div>
                <div
                  style={{ clipPath: `inset(0 0 0 ${splitPercent}%)` }}
                  className="pointer-events-none absolute inset-0"
                >
                  <CanvasSvgLayer svgContent={svgContent} />
                </div>
                <CanvasSplitHandle
                  splitPercent={splitPercent}
                  zoom={zoom}
                  onSplitChange={setSplitPercent}
                />
              </>
            )}
          </div>
        </div>
      )}

      {loupeActive && originalUrl && svgContent && (
        <CanvasLoupe
          outerRef={loupeOuterRef}
          innerRef={loupeInnerRef}
          originalUrl={originalUrl}
          svgContent={svgContent}
          radius={LENS_RADIUS}
        />
      )}

      {hasImage && isDraggingFile && (
        <div className="pointer-events-none absolute inset-4 z-40 flex items-center justify-center rounded-2xl border-2 border-dashed border-primary bg-studio-surface/80 backdrop-blur-xs">
          <div className="flex items-center gap-2.5 rounded-xl border border-studio-border bg-studio-panel px-4 py-2.5 text-sm font-medium text-studio-foreground shadow-lg">
            <Upload className="size-4 text-primary" aria-hidden="true" />
            <span>Drop image to replace canvas</span>
          </div>
        </div>
      )}

      {hasImage && !loading && (
        <p
          aria-hidden="true"
          className="pointer-events-none absolute bottom-4 left-4 hidden rounded-xl border border-studio-border/70 bg-studio-panel/85 px-3 py-1.5 font-mono text-[11px] text-studio-muted backdrop-blur-sm xl:block"
        >
          Scroll zoom · Drag pan · Double-click reset
          {hasSvg ? " · 1–4 views · L loupe" : " · Ctrl+V paste"}
        </p>
      )}

      {loading && <CanvasLoadingOverlay />}
    </div>
  );
}
