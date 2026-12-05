import apiClient from "@/lib/api-client";

export interface ArtworkSize {
  width: number;
  height: number;
}

export type RasterMimeType = "image/png" | "image/jpeg";

export interface RasterExportOptions {
  scale?: number;
  background?: string;
  maxDimension?: number;
  quality?: number;
}

const createSvgImage = (svg: string): Promise<HTMLImageElement> =>
  new Promise((resolve, reject) => {
    const blob = new Blob([svg], { type: "image/svg+xml;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const image = new Image();

    const cleanup = () => URL.revokeObjectURL(url);

    image.addEventListener("load", () => {
      cleanup();
      resolve(image);
    });
    image.addEventListener("error", () => {
      cleanup();
      reject(new Error("The SVG preview could not be rendered."));
    });
    image.src = url;
  });

const resolveScale = (
  size: ArtworkSize,
  scale: number,
  maxDimension?: number,
) => {
  const longestSide = Math.max(size.width, size.height, 1);
  if (!maxDimension || longestSide * scale <= maxDimension) return scale;
  return Math.max(0.1, maxDimension / longestSide);
};

export async function renderSvgToCanvas(
  svg: string,
  size: ArtworkSize,
  options: RasterExportOptions = {},
): Promise<HTMLCanvasElement> {
  const { scale = 1, background, maxDimension } = options;
  const effectiveScale = resolveScale(size, scale, maxDimension);
  const image = await createSvgImage(svg);

  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round(size.width * effectiveScale));
  canvas.height = Math.max(1, Math.round(size.height * effectiveScale));

  const context = canvas.getContext("2d");
  if (!context) {
    throw new Error("Canvas rendering is unavailable.");
  }

  if (background) {
    context.fillStyle = background;
    context.fillRect(0, 0, canvas.width, canvas.height);
  }

  context.drawImage(image, 0, 0, canvas.width, canvas.height);
  return canvas;
}

const canvasToBlob = (
  canvas: HTMLCanvasElement,
  type: RasterMimeType,
  quality?: number,
): Promise<Blob> =>
  new Promise((resolve, reject) => {
    canvas.toBlob(
      (blob) => {
        if (!blob) {
          reject(new Error("Could not encode the canvas."));
          return;
        }
        resolve(blob);
      },
      type,
      quality,
    );
  });

export async function createRasterBlob(
  svg: string,
  size: ArtworkSize,
  type: RasterMimeType,
  options: RasterExportOptions = {},
): Promise<Blob> {
  const canvas = await renderSvgToCanvas(svg, size, options);
  return canvasToBlob(canvas, type, options.quality);
}

/**
 * Converts the vector SVG into a true editable EPS document on the engine.
 * The engine uses svglib/reportlab, so paths stay as PostScript vectors.
 */
export async function createEpsBlob(svg: string): Promise<Blob> {
  return apiClient<Blob, "blob">("/vectorize/export", {
    method: "POST",
    body: svg,
    headers: { "Content-Type": "image/svg+xml" },
    responseType: "blob",
  });
}

export function downloadBlob(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.rel = "noopener";
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function downloadSvg(svg: string, filename: string) {
  downloadBlob(
    new Blob([svg], { type: "image/svg+xml;charset=utf-8" }),
    filename,
  );
}
