"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  MAX_ZOOM,
  MIN_ZOOM,
  StudioCanvas,
  StudioControls,
} from "@/components/studio";
import type {
  CanvasBg,
  CanvasPan,
  QuotaInfo,
  TraceMode,
  VectorizeApiResponse,
  VectorizeStats,
} from "@/components/studio";
import apiClient from "@/lib/api-client";
import { getErrorMessage } from "@/lib/error";
import {
  createEpsBlob,
  createRasterBlob,
  downloadBlob,
  downloadSvg,
} from "@/lib/export-artwork";
import { WORKSPACE_HEIGHT } from "@/lib/layout";
import { errorToast, successToast } from "@/lib/toast";
import { cn } from "@/lib/utils";

export default function StudioPage() {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const copyTimeoutRef = useRef<number | null>(null);

  const [file, setFile] = useState<File | null>(null);
  const [originalUrl, setOriginalUrl] = useState<string | null>(null);
  const [mode, setMode] = useState<TraceMode>("auto");
  const [transparentBg, setTransparentBg] = useState<boolean>(false);
  const [canvasBg, setCanvasBg] = useState<CanvasBg>("surface");
  const [zoom, setZoom] = useState<number>(1);
  const [pan, setPan] = useState<CanvasPan>({ x: 0, y: 0 });
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [svgOutput, setSvgOutput] = useState<string | null>(null);
  const [stats, setStats] = useState<VectorizeStats | null>(null);
  const [quota, setQuota] = useState<QuotaInfo | null>(null);
  const [copied, setCopied] = useState<boolean>(false);
  const [exportingEps, setExportingEps] = useState<boolean>(false);

  const svgDataUrl = useMemo(() => {
    if (!svgOutput) return null;
    const blob = new Blob([svgOutput], { type: "image/svg+xml;charset=utf-8" });
    return URL.createObjectURL(blob);
  }, [svgOutput]);

  const baseName = useMemo(
    () => file?.name?.replace(/\.[^.]+$/, "") || "vectorized",
    [file],
  );

  useEffect(() => {
    if (!originalUrl) return;
    return () => URL.revokeObjectURL(originalUrl);
  }, [originalUrl]);

  useEffect(() => {
    if (!svgDataUrl) return;
    return () => URL.revokeObjectURL(svgDataUrl);
  }, [svgDataUrl]);

  useEffect(() => {
    return () => {
      if (copyTimeoutRef.current) {
        window.clearTimeout(copyTimeoutRef.current);
      }
    };
  }, []);

  const handleFileSelect = useCallback((selected: File | null) => {
    if (!selected) return;
    setError(null);
    setSvgOutput(null);
    setStats(null);
    setQuota(null);
    setFile(selected);
    setOriginalUrl(URL.createObjectURL(selected));
    setZoom(1);
    setPan({ x: 0, y: 0 });
  }, []);

  const handleClearImage = useCallback(() => {
    setFile(null);
    setOriginalUrl(null);
    setSvgOutput(null);
    setStats(null);
    setError(null);
    setZoom(1);
    setPan({ x: 0, y: 0 });
  }, []);

  const handleChooseImage = useCallback(() => {
    fileInputRef.current?.click();
  }, []);

  const handleZoomChange = useCallback((next: number) => {
    setZoom(Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, Math.round(next * 100) / 100)));
  }, []);

  const handleResetView = useCallback(() => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
  }, []);

  const handleVectorize = useCallback(async () => {
    if (!file) return;
    setLoading(true);
    setError(null);
    try {
      const formData = new FormData();
      formData.append("image", file);
      formData.append("mode", mode);
      formData.append("includeBg", transparentBg ? "false" : "true");

      const response = await apiClient<VectorizeApiResponse>("/vectorize", {
        method: "POST",
        body: formData,
      });

      setSvgOutput(response.data.svg);
      setStats(response.data.stats);
      setQuota(response.data.quota ?? null);
    } catch (err: unknown) {
      const message = getErrorMessage(
        err,
        "Vectorization failed. Please check that the engine service is running.",
      );
      setError(message);
      errorToast("Vectorization failed", message);
    } finally {
      setLoading(false);
    }
  }, [file, mode, transparentBg]);

  const handleDownloadSvg = useCallback(() => {
    if (!svgOutput) return;
    downloadSvg(svgOutput, `${baseName}.svg`);
  }, [svgOutput, baseName]);

  const handleDownloadPng4x = useCallback(async () => {
    if (!svgOutput || !stats) return;
    try {
      const blob = await createRasterBlob(svgOutput, stats, "image/png", {
        scale: 4,
      });
      downloadBlob(blob, `${baseName}-4x.png`);
    } catch (err: unknown) {
      errorToast(
        "PNG export failed",
        getErrorMessage(err, "The SVG preview could not be rendered."),
      );
    }
  }, [svgOutput, stats, baseName]);

  const handleDownloadJpg4x = useCallback(async () => {
    if (!svgOutput || !stats) return;
    try {
      const blob = await createRasterBlob(svgOutput, stats, "image/jpeg", {
        scale: 4,
        background: "#ffffff",
        quality: 0.92,
      });
      downloadBlob(blob, `${baseName}-4x.jpg`);
    } catch (err: unknown) {
      errorToast(
        "JPG export failed",
        getErrorMessage(err, "The SVG preview could not be rendered."),
      );
    }
  }, [svgOutput, stats, baseName]);

  const handleDownloadEps = useCallback(async () => {
    if (!svgOutput || exportingEps) return;
    setExportingEps(true);
    try {
      const blob = await createEpsBlob(svgOutput);
      downloadBlob(blob, `${baseName}.eps`);
    } catch (err: unknown) {
      errorToast(
        "EPS export failed",
        getErrorMessage(err, "The EPS file could not be generated."),
      );
    } finally {
      setExportingEps(false);
    }
  }, [svgOutput, baseName, exportingEps]);

  const handleCopy = useCallback(async () => {
    if (!svgOutput) return;
    try {
      await navigator.clipboard.writeText(svgOutput);
      setCopied(true);
      successToast("SVG copied to clipboard");
      if (copyTimeoutRef.current) {
        window.clearTimeout(copyTimeoutRef.current);
      }
      copyTimeoutRef.current = window.setTimeout(() => setCopied(false), 1800);
    } catch (err: unknown) {
      errorToast(
        "Copy failed",
        getErrorMessage(err, "Clipboard access was blocked."),
      );
    }
  }, [svgOutput]);

  return (
    <div
      className={cn(
        "relative flex min-h-0 flex-col bg-studio-surface lg:flex-row lg:overflow-hidden",
        WORKSPACE_HEIGHT,
      )}
    >
      <input
        ref={fileInputRef}
        type="file"
        accept="image/png,image/jpeg,image/webp,image/gif,image/bmp,image/tiff"
        className="hidden"
        onChange={(event) => {
          handleFileSelect(event.target.files?.[0] ?? null);
          event.target.value = "";
        }}
      />

      <StudioCanvas
        originalUrl={originalUrl}
        svgContent={svgOutput}
        loading={loading}
        zoom={zoom}
        pan={pan}
        canvasBg={canvasBg}
        onChooseImage={handleChooseImage}
        onFileDrop={handleFileSelect}
        onZoomChange={handleZoomChange}
        onPanChange={setPan}
        onResetView={handleResetView}
      />

      <StudioControls
        file={file}
        quota={quota}
        error={error}
        loading={loading}
        mode={mode}
        transparentBg={transparentBg}
        canvasBg={canvasBg}
        zoom={zoom}
        copied={copied}
        stats={stats}
        hasSvg={Boolean(svgOutput)}
        exportingEps={exportingEps}
        onChooseImage={handleChooseImage}
        onClearImage={handleClearImage}
        onModeChange={setMode}
        onTransparentBgChange={setTransparentBg}
        onVectorize={handleVectorize}
        onCanvasBgChange={setCanvasBg}
        onZoomChange={handleZoomChange}
        onResetView={handleResetView}
        onCopy={handleCopy}
        onDownloadSvg={handleDownloadSvg}
        onDownloadPng={handleDownloadPng4x}
        onDownloadJpg={handleDownloadJpg4x}
        onDownloadEps={handleDownloadEps}
      />
    </div>
  );
}
