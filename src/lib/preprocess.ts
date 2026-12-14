export const IMAGENET_MEAN = [0.485, 0.456, 0.406] as const;
export const IMAGENET_STD = [0.229, 0.224, 0.225] as const;
export const CACHE_SIZE = 512;
export const BLACK_THRESHOLD = 10;

export interface BoundingBox {
  x: number;
  y: number;
  w: number;
  h: number;
}

/**
 * Mirrors crop_black_border from preprocessing.py using 8-connected components
 * on luminance > threshold. Falls back to full bounds if <10% area.
 */
export function findFundusBoundingBox(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  threshold = BLACK_THRESHOLD
): BoundingBox {
  const total = width * height;
  if (total === 0) return { x: 0, y: 0, w: width, h: height };

  const mask = new Uint8Array(total);
  for (let i = 0; i < total; i++) {
    const o = i * 4;
    const gray = 0.299 * rgba[o] + 0.587 * rgba[o + 1] + 0.114 * rgba[o + 2];
    if (gray > threshold) mask[i] = 1;
  }

  const visited = new Uint8Array(total);
  const queue = new Int32Array(total);

  let bestArea = 0;
  let bestBox: BoundingBox = { x: 0, y: 0, w: width, h: height };

  for (let idx = 0; idx < total; idx++) {
    if (mask[idx] === 0 || visited[idx] === 1) continue;

    let head = 0;
    let tail = 0;
    queue[tail++] = idx;
    visited[idx] = 1;

    let minX = width;
    let minY = height;
    let maxX = 0;
    let maxY = 0;
    let area = 0;

    while (head < tail) {
      const cur = queue[head++];
      const cy = (cur / width) | 0;
      const cx = cur - cy * width;
      area++;

      if (cx < minX) minX = cx;
      if (cx > maxX) maxX = cx;
      if (cy < minY) minY = cy;
      if (cy > maxY) maxY = cy;

      for (let dy = -1; dy <= 1; dy++) {
        const ny = cy + dy;
        if (ny < 0 || ny >= height) continue;
        for (let dx = -1; dx <= 1; dx++) {
          if (dx === 0 && dy === 0) continue;
          const nx = cx + dx;
          if (nx < 0 || nx >= width) continue;
          const nIdx = ny * width + nx;
          if (mask[nIdx] === 1 && visited[nIdx] === 0) {
            visited[nIdx] = 1;
            queue[tail++] = nIdx;
          }
        }
      }
    }

    if (area > bestArea) {
      bestArea = area;
      bestBox = {
        x: minX,
        y: minY,
        w: maxX - minX + 1,
        h: maxY - minY + 1,
      };
    }
  }

  if (bestArea === 0 || bestBox.w * bestBox.h < 0.1 * total) {
    return { x: 0, y: 0, w: width, h: height };
  }

  return bestBox;
}

export function normalizeRgbaToNchw(
  rgba: Uint8ClampedArray,
  size: number
): Float32Array {
  const plane = size * size;
  const tensor = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    const o = i * 4;
    tensor[i] = (rgba[o] / 255 - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
    tensor[plane + i] = (rgba[o + 1] / 255 - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
    tensor[2 * plane + i] = (rgba[o + 2] / 255 - IMAGENET_MEAN[2]) / IMAGENET_STD[2];
  }
  return tensor;
}

export interface PreprocessedImage {
  tensorData: Float32Array;
  inputSize: number;
  previewDataUrl: string;
  originalWidth: number;
  originalHeight: number;
  cropBox: BoundingBox;
}

export async function preprocessImageFile(
  srcUrl: string,
  inputSize: number
): Promise<PreprocessedImage> {
  const img = await new Promise<HTMLImageElement>((resolve, reject) => {
    const el = new Image();
    el.crossOrigin = "anonymous";
    el.onload = () => resolve(el);
    el.onerror = () => reject(new Error("Could not decode the selected image file."));
    el.src = srcUrl;
  });

  const w = img.naturalWidth;
  const h = img.naturalHeight;
  if (!w || !h) {
    throw new Error("Image has zero dimensions.");
  }

  // Cap analysis canvas if image is huge so connected-components stays instant
  const maxProbe = 1024;
  const scale = Math.min(1, maxProbe / Math.max(w, h));
  const pw = Math.max(1, Math.round(w * scale));
  const ph = Math.max(1, Math.round(h * scale));

  const probeCanvas = document.createElement("canvas");
  probeCanvas.width = pw;
  probeCanvas.height = ph;
  const probeCtx = probeCanvas.getContext("2d", { willReadFrequently: true });
  if (!probeCtx) throw new Error("Canvas 2D context is unavailable in this browser.");
  probeCtx.drawImage(img, 0, 0, pw, ph);
  const probeRgba = probeCtx.getImageData(0, 0, pw, ph).data;

  const probeBox = findFundusBoundingBox(probeRgba, pw, ph);
  const cropBox: BoundingBox = {
    x: Math.round(probeBox.x / scale),
    y: Math.round(probeBox.y / scale),
    w: Math.min(w, Math.max(1, Math.round(probeBox.w / scale))),
    h: Math.min(h, Math.max(1, Math.round(probeBox.h / scale))),
  };

  // Pad to square and resize to 512x512 (matching preprocess_cache_512)
  const side = Math.max(cropBox.w, cropBox.h);
  const cacheCanvas = document.createElement("canvas");
  cacheCanvas.width = CACHE_SIZE;
  cacheCanvas.height = CACHE_SIZE;
  const cacheCtx = cacheCanvas.getContext("2d");
  if (!cacheCtx) throw new Error("Canvas 2D context is unavailable.");

  cacheCtx.fillStyle = "#000000";
  cacheCtx.fillRect(0, 0, CACHE_SIZE, CACHE_SIZE);
  cacheCtx.imageSmoothingEnabled = true;
  cacheCtx.imageSmoothingQuality = "high";

  const drawScale = CACHE_SIZE / side;
  const dw = cropBox.w * drawScale;
  const dh = cropBox.h * drawScale;
  const dx = (CACHE_SIZE - dw) / 2;
  const dy = (CACHE_SIZE - dh) / 2;
  cacheCtx.drawImage(
    img,
    cropBox.x,
    cropBox.y,
    cropBox.w,
    cropBox.h,
    dx,
    dy,
    dw,
    dh
  );

  const previewDataUrl = cacheCanvas.toDataURL("image/png");

  // Final resize to model inputSize (300 or 512)
  let targetCanvas = cacheCanvas;
  if (inputSize !== CACHE_SIZE) {
    targetCanvas = document.createElement("canvas");
    targetCanvas.width = inputSize;
    targetCanvas.height = inputSize;
    const tCtx = targetCanvas.getContext("2d");
    if (!tCtx) throw new Error("Canvas 2D context is unavailable.");
    tCtx.imageSmoothingEnabled = true;
    tCtx.imageSmoothingQuality = "high";
    tCtx.drawImage(cacheCanvas, 0, 0, inputSize, inputSize);
  }

  const finalRgba = targetCanvas
    .getContext("2d", { willReadFrequently: true })!
    .getImageData(0, 0, inputSize, inputSize).data;

  return {
    tensorData: normalizeRgbaToNchw(finalRgba, inputSize),
    inputSize,
    previewDataUrl,
    originalWidth: w,
    originalHeight: h,
    cropBox,
  };
}

export function softmax(logits: ArrayLike<number>): number[] {
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > max) max = logits[i];
  }
  const exps = new Array<number>(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(logits[i] - max);
    exps[i] = e;
    sum += e;
  }
  return exps.map((e) => e / sum);
}
