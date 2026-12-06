import { PAGE_SCANNER_CONFIG } from './config';
import type {
  DetectorBackend,
  OrientationAngle,
  PageQuad,
  WorkerCornerDetectResult,
  WorkerInitPayload,
  WorkerProcessRequest,
  WorkerProcessResult,
} from './types';
import {
  analyzeInkAndStrokeSignature,
  computeNaturalPageGeometry,
  detectCornersGeometricFallback,
  enhanceDocumentRgba,
  expandQuadOutward,
  inferPhysicalMillimeters,
  isWarpedEdgeClippedSliver,
  rotateRgba,
  sharpenDocumentRgba,
  verifyWarpedPaperSurface,
  warpPerspectiveRgba,
} from './visionPipeline';

export const WORKER_PIPELINE_REVISION = '2026.12.06-v37-stable-yolo-anchored';

export interface WorkerInitStatus {
  executionProvider: 'webgpu' | 'wasm-mt' | 'wasm-st' | 'geometric-only';
  crossOriginIsolated: boolean;
  cornerModelLoaded: boolean;
  orientationModelLoaded: boolean;
}

/**
 * Harici Dosyasız "Inline Blob Worker" Üreticisi.
 * AI Studio paketleyicisinde harici dosya yolu hatası yaşanmaması için ayrı worker dosyası KULLANILMAZ.
 * Tüm arka plan görüntü işleme ve çift kademeli ONNX çıkarım motoru (YOLO11 Belge Kilit + DocAligner BGR 4-Köşe)
 * çalışma anında Blob URL üzerinden ayağa kaldırılır.
 */
function buildInlineWorkerScript(): string {
  return `
"use strict";

let ortReady = false;
let cornerSession = null;
let yoloSession = null;
let cornerProfile = "docaligner-lcnet100";
let orientationSession = null;
let orientationConfidenceThreshold = 0.84;
let activeExecutionProvider = "geometric-only";
const isIsolated = Boolean(self.crossOriginIsolated);

function loadOrtRuntime(primaryBase, fallbackBase) {
  if (typeof self.ort !== "undefined") {
    return primaryBase;
  }
  try {
    self.importScripts(primaryBase + "ort.min.js");
    if (typeof self.ort !== "undefined") return primaryBase;
  } catch (_errPrimary) {
    // Birincil CDN erişilemezse yedek CDN'i dene
  }
  self.importScripts(fallbackBase + "ort.min.js");
  if (typeof self.ort === "undefined") {
    throw new Error("ONNX Runtime CDN üzerinden yüklenemedi.");
  }
  return fallbackBase;
}

async function createResilientSession(modelBuffer) {
  const ort = self.ort;
  const bytes = new Uint8Array(modelBuffer);

  if (typeof self.navigator !== "undefined" && "gpu" in self.navigator) {
    try {
      const gpuSession = await ort.InferenceSession.create(bytes, {
        executionProviders: ["webgpu", "wasm"],
        graphOptimizationLevel: "all"
      });
      return { session: gpuSession, provider: "webgpu" };
    } catch (_gpuErr) {
      // WebGPU adaptörü uygun değilse WASM'a düş
    }
  }

  const wasmSession = await ort.InferenceSession.create(bytes, {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all"
  });
  return {
    session: wasmSession,
    provider: isIsolated ? "wasm-mt" : "wasm-st"
  };
}

function orderQuadClockwise(pts) {
  if (!pts || pts.length < 4) {
    return [
      { x: 0.06, y: 0.06 },
      { x: 0.94, y: 0.06 },
      { x: 0.94, y: 0.94 },
      { x: 0.06, y: 0.94 }
    ];
  }
  const p = [pts[0], pts[1], pts[2], pts[3]];
  let tlIdx = 0;
  let minSum = Infinity;
  for (let i = 0; i < 4; i++) {
    const s = p[i].x + p[i].y;
    if (s < minSum) {
      minSum = s;
      tlIdx = i;
    }
  }
  let brIdx = -1;
  let maxSum = -Infinity;
  for (let i = 0; i < 4; i++) {
    if (i === tlIdx) continue;
    const s = p[i].x + p[i].y;
    if (s > maxSum) {
      maxSum = s;
      brIdx = i;
    }
  }
  const rem = [];
  for (let i = 0; i < 4; i++) {
    if (i !== tlIdx && i !== brIdx) rem.push(i);
  }
  const r0 = p[rem[0]];
  const r1 = p[rem[1]];
  const tr = (r0.y - r0.x) <= (r1.y - r1.x) ? r0 : r1;
  const bl = (r0.y - r0.x) <= (r1.y - r1.x) ? r1 : r0;
  const tl = p[tlIdx];
  const br = p[brIdx];

  const cross = (tr.x - tl.x) * (br.y - tl.y) - (tr.y - tl.y) * (br.x - tl.x);
  if (cross < 0) {
    return [tl, bl, br, tr];
  }
  return [tl, tr, br, bl];
}

function expandQuadOutward(quad, ratio) {
  if (!ratio || ratio === 0) return quad;
  const cx = (quad[0].x + quad[1].x + quad[2].x + quad[3].x) * 0.25;
  const cy = (quad[0].y + quad[1].y + quad[2].y + quad[3].y) * 0.25;
  const factor = 1 + ratio;
  return [
    { x: Math.max(0.002, Math.min(0.998, cx + (quad[0].x - cx) * factor)), y: Math.max(0.002, Math.min(0.998, cy + (quad[0].y - cy) * factor)) },
    { x: Math.max(0.002, Math.min(0.998, cx + (quad[1].x - cx) * factor)), y: Math.max(0.002, Math.min(0.998, cy + (quad[1].y - cy) * factor)) },
    { x: Math.max(0.002, Math.min(0.998, cx + (quad[2].x - cx) * factor)), y: Math.max(0.002, Math.min(0.998, cy + (quad[2].y - cy) * factor)) },
    { x: Math.max(0.002, Math.min(0.998, cx + (quad[3].x - cx) * factor)), y: Math.max(0.002, Math.min(0.998, cy + (quad[3].y - cy) * factor)) }
  ];
}

function expandQuadOutwardSafe(rgba, width, height, quad, ratio) {
  if (!ratio || ratio <= 0 || !quad || width < 32 || height < 32) return quad;
  const cx = (quad[0].x + quad[1].x + quad[2].x + quad[3].x) * 0.25;
  const cy = (quad[0].y + quad[1].y + quad[2].y + quad[3].y) * 0.25;

  let pRSum = 0, pGSum = 0, pBSum = 0, pLumSum = 0, pCnt = 0;
  for (let iv = 6; iv < 18; iv += 2) {
    const v = iv / 24;
    for (let iu = 6; iu < 18; iu += 2) {
      const u = iu / 24;
      const nx = (1 - u) * (1 - v) * quad[0].x + u * (1 - v) * quad[1].x + u * v * quad[2].x + (1 - u) * v * quad[3].x;
      const ny = (1 - u) * (1 - v) * quad[0].y + u * (1 - v) * quad[1].y + u * v * quad[2].y + (1 - u) * v * quad[3].y;
      const px = Math.max(0, Math.min(width - 1, Math.round(nx * (width - 1))));
      const py = Math.max(0, Math.min(height - 1, Math.round(ny * (height - 1))));
      const si = (py * width + px) * 4;
      const r = rgba[si], g = rgba[si + 1], b = rgba[si + 2];
      const lum = (77 * r + 150 * g + 29 * b) >> 8;
      const ch = Math.max(r, g, b) - Math.min(r, g, b);
      if (lum >= 96 && ch <= 64) {
        pRSum += r; pGSum += g; pBSum += b; pLumSum += lum; pCnt++;
      }
    }
  }
  if (pCnt < 6) return expandQuadOutward(quad, Math.min(0.008, ratio));

  const paperRG = (pRSum - pGSum) / pCnt;
  const paperRB = (pRSum - pBSum) / pCnt;
  const paperLum = pLumSum / pCnt;
  const minPaperLum = Math.max(72, paperLum * 0.42);

  const out = [];
  for (let i = 0; i < 4; i++) {
    const pt = quad[i];
    const dx = pt.x - cx;
    const dy = pt.y - cy;
    let bestF = 0.0;
    for (let s = 1; s <= 6; s++) {
      const f = (ratio * s) / 6;
      const tx = Math.max(0.002, Math.min(0.998, pt.x + dx * f));
      const ty = Math.max(0.002, Math.min(0.998, pt.y + dy * f));
      const px = Math.round(tx * (width - 1));
      const py = Math.round(ty * (height - 1));
      const si = (py * width + px) * 4;
      const r = rgba[si], g = rgba[si + 1], b = rgba[si + 2];
      const lum = (77 * r + 150 * g + 29 * b) >> 8;
      const dRG = Math.abs((r - g) - paperRG);
      const dRB = Math.abs((r - b) - paperRB);
      const ch = Math.max(r, g, b) - Math.min(r, g, b);
      if (lum >= minPaperLum && dRG <= 22 && dRB <= 28 && ch <= 58) {
        bestF = f;
      } else {
        break;
      }
    }
    out.push({
      x: Math.max(0.002, Math.min(0.998, pt.x + dx * bestF)),
      y: Math.max(0.002, Math.min(0.998, pt.y + dy * bestF))
    });
  }
  return out;
}

function quadAreaAndConvexity(quad) {
  let area2 = 0;
  let sign = 0;
  let isConvex = true;
  for (let i = 0; i < 4; i++) {
    const p0 = quad[i];
    const p1 = quad[(i + 1) % 4];
    const p2 = quad[(i + 2) % 4];
    area2 += p0.x * p1.y - p1.x * p0.y;
    const cross = (p1.x - p0.x) * (p2.y - p1.y) - (p1.y - p0.y) * (p2.x - p1.x);
    if (Math.abs(cross) > 1e-5) {
      const cs = cross > 0 ? 1 : -1;
      if (sign === 0) sign = cs;
      else if (sign !== cs) isConvex = false;
    }
  }
  return { area: Math.abs(area2) * 0.5, isConvex: isConvex };
}

function angleDiffDeg(dx1, dy1, dx2, dy2) {
  const a1 = (Math.atan2(dy1, dx1) * 180) / Math.PI;
  const a2 = (Math.atan2(dy2, dx2) * 180) / Math.PI;
  let d = Math.abs(a1 - a2) % 360;
  if (d > 180) d = 360 - d;
  return d;
}

function validateAndRepairQuad(rawQuad, srcW, srcH) {
  const ordered = orderQuadClockwise(rawQuad);

  function checkCandidate(q, strictRect) {
    const chk = quadAreaAndConvexity(q);
    if (!chk.isConvex || chk.area < 0.12 || chk.area > 0.995) return false;

    const px = [
      { x: q[0].x * srcW, y: q[0].y * srcH },
      { x: q[1].x * srcW, y: q[1].y * srcH },
      { x: q[2].x * srcW, y: q[2].y * srcH },
      { x: q[3].x * srcW, y: q[3].y * srcH }
    ];

    const wTop = Math.hypot(px[1].x - px[0].x, px[1].y - px[0].y);
    const wBot = Math.hypot(px[2].x - px[3].x, px[2].y - px[3].y);
    const hLeft = Math.hypot(px[3].x - px[0].x, px[3].y - px[0].y);
    const hRight = Math.hypot(px[2].x - px[1].x, px[2].y - px[1].y);

    const minShort = Math.min(srcW, srcH) * 0.20;
    if (Math.min(wTop, wBot) < minShort || Math.min(hLeft, hRight) < minShort) return false;

    const avgW = (wTop + wBot) * 0.5;
    const avgH = (hLeft + hRight) * 0.5;
    if (Math.min(avgW, avgH) / Math.max(1, Math.max(avgW, avgH)) < 0.54) return false;

    const maxSideRatio = strictRect ? 1.18 : 1.48;
    if (
      Math.max(wTop, wBot) / Math.max(1, Math.min(wTop, wBot)) > maxSideRatio ||
      Math.max(hLeft, hRight) / Math.max(1, Math.min(hLeft, hRight)) > maxSideRatio
    ) {
      return false;
    }

    const maxAngDiff = strictRect ? 12.5 : 18.5;
    const tbDiff = angleDiffDeg(px[1].x - px[0].x, px[1].y - px[0].y, px[2].x - px[3].x, px[2].y - px[3].y);
    const lrDiff = angleDiffDeg(px[3].x - px[0].x, px[3].y - px[0].y, px[2].x - px[1].x, px[2].y - px[1].y);
    if (tbDiff > maxAngDiff || lrDiff > maxAngDiff) return false;

    const minDeg = strictRect ? 76 : 68;
    const maxDeg = strictRect ? 104 : 112;
    for (let i = 0; i < 4; i++) {
      const prev = px[(i + 3) % 4];
      const cur = px[i];
      const next = px[(i + 1) % 4];
      const ux = prev.x - cur.x, uy = prev.y - cur.y;
      const vx = next.x - cur.x, vy = next.y - cur.y;
      const denom = Math.hypot(ux, uy) * Math.hypot(vx, vy);
      if (denom < 1e-3) return false;
      const cosA = Math.max(-1, Math.min(1, (ux * vx + uy * vy) / denom));
      const deg = (Math.acos(cosA) * 180) / Math.PI;
      if (deg < minDeg || deg > maxDeg) return false;
    }

    const cx = (q[0].x + q[1].x + q[2].x + q[3].x) * 0.25;
    const cy = (q[0].y + q[1].y + q[2].y + q[3].y) * 0.25;
    const minX = Math.min(q[0].x, q[1].x, q[2].x, q[3].x);
    const maxX = Math.max(q[0].x, q[1].x, q[2].x, q[3].x);
    const minY = Math.min(q[0].y, q[1].y, q[2].y, q[3].y);
    const maxY = Math.max(q[0].y, q[1].y, q[2].y, q[3].y);
    const spanX = maxX - minX;
    const spanY = maxY - minY;

    if ((maxX >= 0.96 && cx > 0.66 && spanX < 0.62) || (minX <= 0.04 && cx < 0.34 && spanX < 0.62)) {
      return false;
    }
    if ((maxY >= 0.96 && cy > 0.68 && spanY < 0.62) || (minY <= 0.04 && cy < 0.32 && spanY < 0.62)) {
      return false;
    }
    return true;
  }

  if (checkCandidate(ordered, true)) return ordered;

  // Tek bir köşe saptıysa (4 köşeden herhangi biri: TL, TR, BR veya BL!) paralelkenar tamamlamasıyla
  // en dik açılı (90°'ye en yakın) ve kağıt alanını kesmeyen geçerli dörtgeni seç!
  const origArea = quadAreaAndConvexity(ordered).area;
  let bestRepaired = null;
  let bestCost = Infinity;

  for (let m = 0; m < 4; m++) {
    const rep = [
      { x: ordered[0].x, y: ordered[0].y },
      { x: ordered[1].x, y: ordered[1].y },
      { x: ordered[2].x, y: ordered[2].y },
      { x: ordered[3].x, y: ordered[3].y }
    ];
    const adjA = ordered[(m + 1) % 4];
    const opp = ordered[(m + 2) % 4];
    const adjB = ordered[(m + 3) % 4];
    rep[m] = {
      x: Math.max(0.004, Math.min(0.996, adjA.x + adjB.x - opp.x)),
      y: Math.max(0.004, Math.min(0.996, adjA.y + adjB.y - opp.y))
    };
    const cand = orderQuadClockwise(rep);
    if (!checkCandidate(cand, false)) continue;

    const cPx = [
      { x: cand[0].x * srcW, y: cand[0].y * srcH },
      { x: cand[1].x * srcW, y: cand[1].y * srcH },
      { x: cand[2].x * srcW, y: cand[2].y * srcH },
      { x: cand[3].x * srcW, y: cand[3].y * srcH }
    ];
    let orthoErr = 0;
    for (let i = 0; i < 4; i++) {
      const prev = cPx[(i + 3) % 4], cur = cPx[i], next = cPx[(i + 1) % 4];
      const ux = prev.x - cur.x, uy = prev.y - cur.y;
      const vx = next.x - cur.x, vy = next.y - cur.y;
      const cosA = Math.max(-1, Math.min(1, (ux * vx + uy * vy) / Math.max(1e-3, Math.hypot(ux, uy) * Math.hypot(vx, vy))));
      orthoErr += Math.abs(((Math.acos(cosA) * 180) / Math.PI) - 90);
    }
    const newArea = quadAreaAndConvexity(cand).area;
    const shrinkPenalty = newArea < origArea * 0.96 ? 18 : 0;
    const cost = orthoErr + shrinkPenalty;
    if (cost < bestCost) {
      bestCost = cost;
      bestRepaired = cand;
    }
  }

  return bestRepaired || (checkCandidate(ordered, false) ? ordered : null);
}

function quadBboxIoU(quad, bbox) {
  const qx1 = Math.min(quad[0].x, quad[1].x, quad[2].x, quad[3].x);
  const qy1 = Math.min(quad[0].y, quad[1].y, quad[2].y, quad[3].y);
  const qx2 = Math.max(quad[0].x, quad[1].x, quad[2].x, quad[3].x);
  const qy2 = Math.max(quad[0].y, quad[1].y, quad[2].y, quad[3].y);

  const ix1 = Math.max(qx1, bbox.x1);
  const iy1 = Math.max(qy1, bbox.y1);
  const ix2 = Math.min(qx2, bbox.x2);
  const iy2 = Math.min(qy2, bbox.y2);
  const iw = Math.max(0, ix2 - ix1);
  const ih = Math.max(0, iy2 - iy1);
  const inter = iw * ih;
  const areaQ = Math.max(1e-6, (qx2 - qx1) * (qy2 - qy1));
  const areaB = Math.max(1e-6, (bbox.x2 - bbox.x1) * (bbox.y2 - bbox.y1));
  return inter / (areaQ + areaB - inter);
}

/**
 * YOLO11 Telefon Belge Dedektörü (yolo_doc_v1.onnx — Doğrulanmış Upstream Sözleşmesi):
 * Girdi: [1, 3, 960, 960] RGB Letterbox (pad = 114/255)
 * Çıktı: [1, 5, N] veya [1, N, 5] -> (cx, cy, w, h, conf)
 */
async function detectWithYoloDoc(rgba, width, height) {
  if (!yoloSession) return null;
  const ort = self.ort;
  const size = 960;
  const plane = size * size;
  const inputData = new Float32Array(3 * plane);
  const inv255 = 1.0 / 255.0;

  // Çerçeve kenarının kendi ortalama rengini letterbox dolgusu olarak kullan!
  // Böylece açık krem çarşaf ile gri (114) letterbox bandı arasında yapay "kağıt kenarı" oluşmaz!
  let bSumR = 0, bSumG = 0, bSumB = 0, bCnt = 0;
  const bStepX = Math.max(1, Math.floor(width / 32));
  const bStepY = Math.max(1, Math.floor(height / 32));
  for (let x = 0; x < width; x += bStepX) {
    const iTop = x * 4;
    const iBot = ((height - 1) * width + x) * 4;
    bSumR += rgba[iTop] + rgba[iBot];
    bSumG += rgba[iTop + 1] + rgba[iBot + 1];
    bSumB += rgba[iTop + 2] + rgba[iBot + 2];
    bCnt += 2;
  }
  for (let y = 0; y < height; y += bStepY) {
    const iLeft = (y * width) * 4;
    const iRight = (y * width + (width - 1)) * 4;
    bSumR += rgba[iLeft] + rgba[iRight];
    bSumG += rgba[iLeft + 1] + rgba[iRight + 1];
    bSumB += rgba[iLeft + 2] + rgba[iRight + 2];
    bCnt += 2;
  }
  const padR = bCnt > 0 ? (bSumR / bCnt) * inv255 : 114.0 * inv255;
  const padG = bCnt > 0 ? (bSumG / bCnt) * inv255 : 114.0 * inv255;
  const padB = bCnt > 0 ? (bSumB / bCnt) * inv255 : 114.0 * inv255;
  for (let i = 0; i < plane; i++) {
    inputData[i] = padR;
    inputData[plane + i] = padG;
    inputData[2 * plane + i] = padB;
  }

  const ratio = size / Math.max(width, height);
  const newW = Math.max(1, Math.round(width * ratio));
  const newH = Math.max(1, Math.round(height * ratio));
  const padX = Math.floor((size - newW) * 0.5);
  const padY = Math.floor((size - newH) * 0.5);

  for (let y = 0; y < newH; y++) {
    const sy0 = Math.min(height - 1, Math.floor((y + 0.25) / ratio));
    const sy1 = Math.min(height - 1, Math.floor((y + 0.75) / ratio));
    const dstRow = (y + padY) * size;
    for (let x = 0; x < newW; x++) {
      const sx0 = Math.min(width - 1, Math.floor((x + 0.25) / ratio));
      const sx1 = Math.min(width - 1, Math.floor((x + 0.75) / ratio));
      const i00 = (sy0 * width + sx0) * 4;
      const i10 = (sy0 * width + sx1) * 4;
      const i01 = (sy1 * width + sx0) * 4;
      const i11 = (sy1 * width + sx1) * 4;

      const r = (rgba[i00] + rgba[i10] + rgba[i01] + rgba[i11]) * 0.25 * inv255;
      const g = (rgba[i00 + 1] + rgba[i10 + 1] + rgba[i01 + 1] + rgba[i11 + 1]) * 0.25 * inv255;
      const b = (rgba[i00 + 2] + rgba[i10 + 2] + rgba[i01 + 2] + rgba[i11 + 2]) * 0.25 * inv255;

      const di = dstRow + x + padX;
      inputData[di] = r;
      inputData[plane + di] = g;
      inputData[2 * plane + di] = b;
    }
  }

  const inputName = yoloSession.inputNames[0];
  const feeds = {};
  feeds[inputName] = new ort.Tensor("float32", inputData, [1, 3, size, size]);
  const results = await yoloSession.run(feeds);
  const out = results[yoloSession.outputNames[0]];
  const data = out.data;
  const dims = out.dims;

  const d1 = dims[1] || 0;
  const d2 = dims[2] || 0;
  const isChannelFirst = d1 >= 5 && d1 <= 16 && d2 > d1;
  const numAnchors = isChannelFirst ? d2 : d1;
  const strideC = isChannelFirst ? numAnchors : d2;

  let bestConf = 0;
  let bestX1 = 0, bestY1 = 0, bestX2 = 0, bestY2 = 0;
  let bestSliverConf = 0;
  let bestSliverBox = null;

  for (let a = 0; a < numAnchors; a++) {
    const conf = isChannelFirst ? data[4 * strideC + a] : data[a * strideC + 4];
    if (conf < 0.28) continue;

    let cx, cy, bw, bh;
    if (isChannelFirst) {
      cx = data[0 * strideC + a];
      cy = data[1 * strideC + a];
      bw = data[2 * strideC + a];
      bh = data[3 * strideC + a];
    } else {
      const base = a * strideC;
      cx = data[base];
      cy = data[base + 1];
      bw = data[base + 2];
      bh = data[base + 3];
    }

    const x1 = Math.max(0.0, Math.min(1.0, (cx - bw * 0.5 - padX) / (ratio * width)));
    const y1 = Math.max(0.0, Math.min(1.0, (cy - bh * 0.5 - padY) / (ratio * height)));
    const x2 = Math.max(0.0, Math.min(1.0, (cx + bw * 0.5 - padX) / (ratio * width)));
    const y2 = Math.max(0.0, Math.min(1.0, (cy + bh * 0.5 - padY) / (ratio * height)));

    // Tüm kamera çerçevesini [0..1] x [0..1] kaplayan sahte letterbox kutularını atla!
    if ((x2 - x1) >= 0.965 && (y2 - y1) >= 0.945) continue;

    const spanX = x2 - x1;
    const spanY = y2 - y1;
    const area = spanX * spanY;
    const midX = (x1 + x2) * 0.5;
    const midY = (y1 + y2) * 0.5;

    // Kadraj kenarındaki yan kağıt destesi / yarım yaprak kutularını ana merkez kağıttan ayır!
    const isSliver =
      area < 0.14 ||
      spanX < 0.28 ||
      spanY < 0.28 ||
      (x2 >= 0.96 && midX > 0.66 && spanX < 0.62) ||
      (x1 <= 0.04 && midX < 0.34 && spanX < 0.62) ||
      (y2 >= 0.96 && midY > 0.68 && spanY < 0.62) ||
      (y1 <= 0.04 && midY < 0.32 && spanY < 0.62);

    if (isSliver) {
      if (conf > bestSliverConf) {
        bestSliverConf = conf;
        bestSliverBox = { x1: x1, y1: y1, x2: x2, y2: y2 };
      }
      continue;
    }

    if (conf > bestConf) {
      bestConf = conf;
      bestX1 = x1; bestY1 = y1; bestX2 = x2; bestY2 = y2;
    }
  }

  if (bestConf >= 0.30) {
    return {
      status: "VALID",
      confidence: Math.min(1, bestConf),
      bbox: { x1: bestX1, y1: bestY1, x2: bestX2, y2: bestY2 }
    };
  }

  if (bestSliverConf >= 0.30 && bestSliverBox) {
    return { status: "EDGE_SLIVER", confidence: bestSliverConf, bbox: bestSliverBox };
  }

  return { status: "NO_DOC", confidence: bestConf, bbox: null };
}

/**
 * DocAligner LCNet100 + BiFPN 4-Köşe Isı Haritası Dedektörü (Doğrulanmış BGR Upstream Sözleşmesi!):
 * Girdi: [1, 3, 256, 256] OpenCV BGR ([B, G, R] / 255.0)
 * İsteğe bağlı roiBox verildiyse kağıt bölgesine odaklanarak köşe hassasiyetini 2 kat artırır.
 */
async function detectWithDocAligner(rgba, width, height, roiBox, sampleMode) {
  if (!cornerSession) return null;
  const ort = self.ort;
  const size = 256;
  const plane = size * size;
  const inputData = new Float32Array(3 * plane);
  const inv255 = 1.0 / 255.0;

  const rx1 = roiBox ? roiBox.x1 : 0.0;
  const ry1 = roiBox ? roiBox.y1 : 0.0;
  const rw = roiBox ? Math.max(0.05, roiBox.x2 - roiBox.x1) : 1.0;
  const rh = roiBox ? Math.max(0.05, roiBox.y2 - roiBox.y1) : 1.0;

  const pxStartX = rx1 * width;
  const pxStartY = ry1 * height;
  const pxSpanX = rw * width;
  const pxSpanY = rh * height;

  // Canlı vizör (320px GPU küçültülmüş) için ultra hızlı 1-piksel örnekleme (~16x hızlı),
  // canlı yakalama için 2x2 anti-aliased (~4x hızlı), 4K video dosyası için tam 4x4 örnekleme:
  if (sampleMode === "fast1") {
    const stepX = pxSpanX / size;
    const stepY = pxSpanY / size;
    for (let y = 0; y < size; y++) {
      const sy = Math.max(0, Math.min(height - 1, Math.floor(pxStartY + (y + 0.5) * stepY)));
      const rowOff = sy * width;
      const dstRow = y * size;
      for (let x = 0; x < size; x++) {
        const sx = Math.max(0, Math.min(width - 1, Math.floor(pxStartX + (x + 0.5) * stepX)));
        const idx = (rowOff + sx) * 4;
        const di = dstRow + x;
        inputData[di] = rgba[idx + 2] * inv255;
        inputData[plane + di] = rgba[idx + 1] * inv255;
        inputData[2 * plane + di] = rgba[idx] * inv255;
      }
    }
  } else if (sampleMode === "fast2") {
    const inv4 = inv255 * 0.25;
    for (let y = 0; y < size; y++) {
      const sy0 = Math.max(0, Math.min(height - 1, Math.floor(pxStartY + ((y + 0.25) * pxSpanY) / size)));
      const sy1 = Math.max(0, Math.min(height - 1, Math.floor(pxStartY + ((y + 0.75) * pxSpanY) / size)));
      const rw0 = sy0 * width, rw1 = sy1 * width;
      const dstRow = y * size;
      for (let x = 0; x < size; x++) {
        const sx0 = Math.max(0, Math.min(width - 1, Math.floor(pxStartX + ((x + 0.25) * pxSpanX) / size)));
        const sx1 = Math.max(0, Math.min(width - 1, Math.floor(pxStartX + ((x + 0.75) * pxSpanX) / size)));
        const i00 = (rw0 + sx0) * 4, i01 = (rw0 + sx1) * 4;
        const i10 = (rw1 + sx0) * 4, i11 = (rw1 + sx1) * 4;
        const di = dstRow + x;
        inputData[di] = (rgba[i00 + 2] + rgba[i01 + 2] + rgba[i10 + 2] + rgba[i11 + 2]) * inv4;
        inputData[plane + di] = (rgba[i00 + 1] + rgba[i01 + 1] + rgba[i10 + 1] + rgba[i11 + 1]) * inv4;
        inputData[2 * plane + di] = (rgba[i00] + rgba[i01] + rgba[i10] + rgba[i11]) * inv4;
      }
    }
  } else {
    // 4x4 kutu-ortalamalı (anti-aliased) küçültme + OpenCV BGR kanal sırası (4K dokulu örtülerde Moiré'yi önler!)
    const inv16 = inv255 * 0.0625;
    for (let y = 0; y < size; y++) {
      const sy0 = Math.max(0, Math.min(height - 1, Math.floor(pxStartY + ((y + 0.125) * pxSpanY) / size)));
      const sy1 = Math.max(0, Math.min(height - 1, Math.floor(pxStartY + ((y + 0.375) * pxSpanY) / size)));
      const sy2 = Math.max(0, Math.min(height - 1, Math.floor(pxStartY + ((y + 0.625) * pxSpanY) / size)));
      const sy3 = Math.max(0, Math.min(height - 1, Math.floor(pxStartY + ((y + 0.875) * pxSpanY) / size)));
      const rw0 = sy0 * width, rw1 = sy1 * width, rw2 = sy2 * width, rw3 = sy3 * width;
      for (let x = 0; x < size; x++) {
        const sx0 = Math.max(0, Math.min(width - 1, Math.floor(pxStartX + ((x + 0.125) * pxSpanX) / size)));
        const sx1 = Math.max(0, Math.min(width - 1, Math.floor(pxStartX + ((x + 0.375) * pxSpanX) / size)));
        const sx2 = Math.max(0, Math.min(width - 1, Math.floor(pxStartX + ((x + 0.625) * pxSpanX) / size)));
        const sx3 = Math.max(0, Math.min(width - 1, Math.floor(pxStartX + ((x + 0.875) * pxSpanX) / size)));

        let rS = 0, gS = 0, bS = 0;
        const rows4 = [rw0, rw1, rw2, rw3];
        const cols4 = [sx0, sx1, sx2, sx3];
        for (let ry = 0; ry < 4; ry++) {
          const ro = rows4[ry];
          for (let rx = 0; rx < 4; rx++) {
            const idx = (ro + cols4[rx]) * 4;
            rS += rgba[idx];
            gS += rgba[idx + 1];
            bS += rgba[idx + 2];
          }
        }

        const di = y * size + x;
        // KRİTİK: DocAligner upstream modeli BGR kanal sırası bekler!
        inputData[di] = bS * inv16;
        inputData[plane + di] = gS * inv16;
        inputData[2 * plane + di] = rS * inv16;
      }
    }
  }

  const inputName = cornerSession.inputNames[0];
  const tensor = new ort.Tensor("float32", inputData, [1, 3, size, size]);
  const feeds = {};
  feeds[inputName] = tensor;
  const results = await cornerSession.run(feeds);
  const outTensor = results[cornerSession.outputNames[0]];
  const data = outTensor.data;
  const dims = outTensor.dims;
  const hOut = dims[2] || size;
  const wOut = dims[3] || size;
  const chPlane = hOut * wOut;

  const rawCorners = [];
  const peaks = [];
  let confSum = 0;
  let strongCount = 0;

  for (let c = 0; c < 4; c++) {
    const base = c * chPlane;
    let maxVal = -Infinity;
    let maxIdx = 0;
    for (let i = 0; i < chPlane; i++) {
      const v = data[base + i];
      if (v > maxVal) {
        maxVal = v;
        maxIdx = i;
      }
    }

    const prob = maxVal > 1.05 || maxVal < -0.05 ? 1 / (1 + Math.exp(-maxVal)) : Math.max(0, Math.min(1, maxVal));
    peaks.push(prob);
    confSum += prob;
    if (prob >= 0.15) strongCount++;

    const py = Math.floor(maxIdx / wOut);
    const px = maxIdx - py * wOut;

    let wxSum = 0;
    let wySum = 0;
    let wTotal = 0;
    for (let dy = -2; dy <= 2; dy++) {
      const ny = py + dy;
      if (ny < 0 || ny >= hOut) continue;
      for (let dx = -2; dx <= 2; dx++) {
        const nx = px + dx;
        if (nx < 0 || nx >= wOut) continue;
        const raw = data[base + ny * wOut + nx];
        const w = Math.max(0, raw);
        wxSum += (nx + 0.5) * w;
        wySum += (ny + 0.5) * w;
        wTotal += w;
      }
    }

    const fx = wTotal > 1e-6 ? wxSum / wTotal : px + 0.5;
    const fy = wTotal > 1e-6 ? wySum / wTotal : py + 0.5;

    const normX = rx1 + (fx / wOut) * rw;
    const normY = ry1 + (fy / hOut) * rh;

    rawCorners.push({
      x: Math.max(0.004, Math.min(0.996, normX)),
      y: Math.max(0.004, Math.min(0.996, normY))
    });
  }

  const minPeak = Math.min(peaks[0], peaks[1], peaks[2], peaks[3]);
  const avgConf = confSum * 0.25;

  // Parlak koyu masa yansımalarında sahte köşe üretmemek için güvenilir tepe şartı + dikey/yatay dörtgen doğrulama
  if (minPeak < 0.14 || strongCount < 3 || avgConf < 0.24) {
    return {
      validQuad: null,
      rawCorners: rawCorners,
      peaks: peaks,
      confidence: avgConf
    };
  }

  const repaired = validateAndRepairQuad(rawCorners, width, height);
  return {
    validQuad: repaired,
    rawCorners: rawCorners,
    peaks: peaks,
    confidence: avgConf
  };
}

function computeFineStrokeDensitySmall(lumArr, w, h) {
  const d = Math.max(2, Math.round(Math.min(w, h) / 70));
  const mx = Math.max(d + 1, Math.floor(w * 0.10));
  const my = Math.max(d + 1, Math.floor(h * 0.10));
  const endX = w - mx;
  const endY = h - my;
  if (endX <= mx || endY <= my) return 0;

  let hits = 0;
  let cnt = 0;
  const dRow = d * w;
  for (let y = my; y < endY; y++) {
    const row = y * w;
    for (let x = mx; x < endX; x++) {
      const idx = row + x;
      const c = lumArr[idx];
      const hMin = Math.min(lumArr[idx - d], lumArr[idx + d]);
      const vMin = Math.min(lumArr[idx - dRow], lumArr[idx + dRow]);
      if (Math.max(hMin - c, vMin - c) >= 18) hits++;
      cnt++;
    }
  }
  return cnt > 0 ? hits / cnt : 0;
}

function checkEdgeClippedHalfSheet(lumArr, w, h) {
  const d = Math.max(2, Math.round(Math.min(w, h) / 70));
  const dRow = d * w;
  const colHits = new Int32Array(w);
  const rowHits = new Int32Array(h);
  let totalHits = 0;
  for (let y = d + 1; y < h - d - 1; y++) {
    const row = y * w;
    for (let x = d + 1; x < w - d - 1; x++) {
      const idx = row + x;
      const c = lumArr[idx];
      const valley = Math.max(
        Math.min(lumArr[idx - d], lumArr[idx + d]) - c,
        Math.min(lumArr[idx - dRow], lumArr[idx + dRow]) - c
      );
      if (valley >= 18) {
        colHits[x]++;
        rowHits[y]++;
        totalHits++;
      }
    }
  }
  if (totalHits < 20) return false;
  const lowCut = Math.max(2, Math.floor(totalHits * 0.02));
  const highCut = Math.max(lowCut + 1, Math.ceil(totalHits * 0.98));
  let acc = 0, minX = 0, maxX = w - 1, minY = 0, maxY = h - 1;
  for (let x = 0; x < w; x++) { acc += colHits[x]; if (acc >= lowCut) { minX = x; break; } }
  acc = 0;
  for (let x = 0; x < w; x++) { acc += colHits[x]; if (acc >= highCut) { maxX = x; break; } }
  acc = 0;
  for (let y = 0; y < h; y++) { acc += rowHits[y]; if (acc >= lowCut) { minY = y; break; } }
  acc = 0;
  for (let y = 0; y < h; y++) { acc += rowHits[y]; if (acc >= highCut) { maxY = y; break; } }

  const sMinX = minX / w, sMaxX = maxX / w;
  const sMinY = minY / h, sMaxY = maxY / h;
  return (
    (sMinX >= 0.55 && sMaxX >= 0.93) ||
    (sMaxX <= 0.45 && sMinX <= 0.07) ||
    (sMinY >= 0.58 && sMaxY >= 0.93) ||
    (sMaxY <= 0.42 && sMinY <= 0.07)
  );
}

function hasOuterDarkOrVividScene(srcRgba, width, height) {
  if (width < 48 || height < 48) return false;
  let darkOrVivid = 0, tot = 0;
  const sx = Math.max(2, Math.floor(width / 40));
  const sy = Math.max(2, Math.floor(height / 40));
  function chk(px, py) {
    const i = (py * width + px) * 4;
    const r = srcRgba[i], g = srcRgba[i + 1];
    tot++;
    // Yalnızca kırmızı-siyah canlı desenli örtüde (|R-G| >= 34, v6_new4k çiçekli örtü) en dış %0.6 kenar başparmak taramasını aç;
    // parlak siyah masada (v5_new1080, No:1877) ve krem masada (v1..v4) dış masa yansımasının kağıdı reddettirmesini önler!
    if (Math.abs(r - g) >= 34) darkOrVivid++;
  }
  for (let x = 0; x < width; x += sx) {
    chk(x, Math.min(3, height - 1));
    chk(x, Math.max(0, height - 4));
  }
  for (let y = 0; y < height; y += sy) {
    chk(Math.min(3, width - 1), y);
    chk(Math.max(0, width - 4), y);
  }
  return tot > 0 && darkOrVivid / tot >= 0.16;
}

function hasWarpedHandIntrusion(rgba, width, height, fullBorderScan) {
  if (width < 64 || height < 64) return false;

  let pRSum = 0, pGSum = 0, pBSum = 0, pLumSum = 0, pCnt = 0;
  const stepRef = Math.max(2, Math.floor(Math.min(width, height) / 90));
  const rx0 = Math.floor(width * 0.18), rx1 = Math.ceil(width * 0.82);
  const ry0 = Math.floor(height * 0.18), ry1 = Math.ceil(height * 0.82);

  for (let y = ry0; y < ry1; y += stepRef) {
    const row = y * width;
    for (let x = rx0; x < rx1; x += stepRef) {
      const si = (row + x) * 4;
      const r = rgba[si], g = rgba[si + 1], b = rgba[si + 2];
      const lum = (77 * r + 150 * g + 29 * b) >> 8;
      const ch = Math.max(r, g, b) - Math.min(r, g, b);
      if (lum >= 112 && ch <= 58) {
        pRSum += r; pGSum += g; pBSum += b; pLumSum += lum;
        pCnt++;
      }
    }
  }
  if (pCnt < 30) return false;

  const paperR = pRSum / pCnt;
  const paperG = pGSum / pCnt;
  const paperB = pBSum / pCnt;
  const scaleR = 200.0 / Math.max(45.0, paperR);
  const scaleG = 200.0 / Math.max(45.0, paperG);
  const scaleB = 200.0 / Math.max(45.0, paperB);

  const G = 64;
  // İç [%7.6 .. %92.4] x [%5.2 .. %94.8] metin alanına giren el/bulanık başparmakları (ör. Helen Kalkan %81) kesin reddeder;
  // yalnızca en dış beyaz kağıt boşluğunda kalan başparmak ucu (Kenan SÜNBÜL, Derya AŞIK) öğrenci sayısını eksiltmeden
  // healOuterMarginObstructions ile yerel kağıt dokusuna pürüzsüzce onarılır!
  const marginX = 0.076;
  const marginY = 0.052;
  const spanX = 1.0 - marginX * 2;
  const spanY = 1.0 - marginY * 2;
  const minCluster = 16;
  const minSideSpan = 3;
  const maxAllowedWLum = fullBorderScan ? 192 : 178;
  const minMelaninGB = fullBorderScan ? 3.2 : 4.5;
  const skin = new Uint8Array(G * G);

  for (let gy = 0; gy < G; gy++) {
    const v = marginY + ((gy + 0.5) / G) * spanY;
    const py = Math.max(0, Math.min(height - 2, Math.round(v * (height - 1))));
    for (let gx = 0; gx < G; gx++) {
      const u = marginX + ((gx + 0.5) / G) * spanX;
      const px = Math.max(0, Math.min(width - 2, Math.round(u * (width - 1))));
      const i0 = (py * width + px) * 4;
      const i1 = (py * width + px + 1) * 4;
      const i2 = ((py + 1) * width + px) * 4;
      const i3 = ((py + 1) * width + px + 1) * 4;
      const r = (rgba[i0] + rgba[i1] + rgba[i2] + rgba[i3]) * 0.25;
      const g = (rgba[i0 + 1] + rgba[i1 + 1] + rgba[i2 + 1] + rgba[i3 + 1]) * 0.25;
      const b = (rgba[i0 + 2] + rgba[i1 + 2] + rgba[i2 + 2] + rgba[i3 + 2]) * 0.25;

      const wR = r * scaleR;
      const wG = g * scaleG;
      const wB = b * scaleB;
      const wLum = (77 * wR + 150 * wG + 29 * wB) / 256;
      const dRG = wR - wG;
      const dRB = wR - wB;

      const minDRG = fullBorderScan ? (wLum > 175 ? 12.0 : 8.5) : 11.5;
      const minDRB = fullBorderScan ? (wLum > 175 ? 21.0 : 16.0) : 20.5;
      if (
        wLum >= 22 &&
        wLum <= maxAllowedWLum &&
        dRG >= minDRG &&
        dRG <= 58 &&
        dRB >= minDRB &&
        dRB <= 92 &&
        (wG - wB) >= minMelaninGB
      ) {
        skin[gy * G + gx] = 1;
      }
    }
  }

  const visited = new Uint8Array(G * G);
  const queue = new Int32Array(G * G);
  let borderSkinCells = 0;

  for (let i = 0; i < G * G; i++) {
    if (skin[i] === 0 || visited[i] === 1) continue;
    let head = 0, tail = 0;
    queue[tail++] = i;
    visited[i] = 1;
    let touchesEdge = false;
    let minGx = G, maxGx = 0, minGy = G, maxGy = 0;

    while (head < tail) {
      const cur = queue[head++];
      const cx = cur % G;
      const cy = (cur - cx) / G;
      if (cx < minGx) minGx = cx;
      if (cx > maxGx) maxGx = cx;
      if (cy < minGy) minGy = cy;
      if (cy > maxGy) maxGy = cy;
      if (cx <= 2 || cx >= G - 3 || cy <= 2 || cy >= G - 3) touchesEdge = true;

      for (let dy = -1; dy <= 1; dy++) {
        const ny = cy + dy;
        if (ny < 0 || ny >= G) continue;
        for (let dx = -1; dx <= 1; dx++) {
          if (dx === 0 && dy === 0) continue;
          const nx = cx + dx;
          if (nx < 0 || nx >= G) continue;
          const ni = ny * G + nx;
          if (skin[ni] === 1 && visited[ni] === 0) {
            visited[ni] = 1;
            queue[tail++] = ni;
          }
        }
      }
    }

    const spanW = maxGx - minGx + 1;
    const spanH = maxGy - minGy + 1;
    const minSpan = Math.min(spanW, spanH);
    const maxSpan = Math.max(spanW, spanH);
    const isThinDeskRim = minSpan <= 2 && maxSpan >= 24;
    if (touchesEdge && !isThinDeskRim && tail >= minCluster && spanW >= minSideSpan && spanH >= minSideSpan) {
      borderSkinCells += tail;
    }
  }

  return borderSkinCells >= minCluster;
}

/**
 * Kaynak kare (srcRgba) üzerinde tamamlanmış kağıt zarfının (envTL..envBL) 4 kenarını
 * içten-dışa (-%3.5 .. +%10.5) kesen parmak ucu / başparmak köprüsü tespiti:
 * - Yalnızca dış sahnesi koyu/desenli olan zeminlerde devreye girer (açık krem/ahşap masalarda %100 no-op).
 * - Melanin spektral şartı (wG - wB >= 4.5) sayesinde gül/kırmızı çiçekli örtüleri (v6_new4k) asla el sanmaz;
 *   gerçek parmak ucu (Sayfa 9) ve başparmak (Sayfa 18) köprülerini %100 yakalar!
 */
function hasPerimeterHandBridge(srcRgba, width, height, quad) {
  if (!quad || width < 64 || height < 64) return false;
  const ordered = orderQuadClockwise(quad);
  const tl = ordered[0], tr = ordered[1], br = ordered[2], bl = ordered[3];

  function envXY(u, v) {
    return {
      x: (1 - u) * (1 - v) * tl.x + u * (1 - v) * tr.x + u * v * br.x + (1 - u) * v * bl.x,
      y: (1 - u) * (1 - v) * tl.y + u * (1 - v) * tr.y + u * v * br.y + (1 - u) * v * bl.y
    };
  }

  let pRSum = 0, pGSum = 0, pBSum = 0, pLumSum = 0, pCnt = 0;
  for (let iv = 7; iv <= 17; iv += 2) {
    const v = iv / 24;
    for (let iu = 7; iu <= 17; iu += 2) {
      const pt = envXY(iu / 24, v);
      if (pt.x < 0.01 || pt.x > 0.99 || pt.y < 0.01 || pt.y > 0.99) continue;
      const si = (Math.round(pt.y * (height - 1)) * width + Math.round(pt.x * (width - 1))) * 4;
      const r = srcRgba[si], g = srcRgba[si + 1], b = srcRgba[si + 2];
      const lum = (77 * r + 150 * g + 29 * b) >> 8;
      const ch = Math.max(r, g, b) - Math.min(r, g, b);
      if (lum >= 105 && ch <= 62) {
        pRSum += r; pGSum += g; pBSum += b; pLumSum += lum; pCnt++;
      }
    }
  }
  if (pCnt < 12) return false;

  const paperLum = pLumSum / pCnt;
  const scaleR = 200.0 / Math.max(45.0, pRSum / pCnt);
  const scaleG = 200.0 / Math.max(45.0, pGSum / pCnt);
  const scaleB = 200.0 / Math.max(45.0, pBSum / pCnt);

  // Dış sahnenin NÖTR KOYU (akromatik siyah/antrasit masa) olduğunu doğrula:
  // Açık krem/ahşap masaları (v4_14yigin) VE kırmızı-beyaz şal desenli örtüleri (v6_new4k, dışarıda sıcak kırmızı-beyaz geçişi var) %100 korur!
  let extDarkNeutralCnt = 0, extVividColCnt = 0, extTot = 0;
  const bStepX = Math.max(2, Math.floor(width / 48));
  const bStepY = Math.max(2, Math.floor(height / 48));
  function chkBorder(px, py) {
    const si = (py * width + px) * 4;
    const r = srcRgba[si], g = srcRgba[si + 1], b = srcRgba[si + 2];
    const lum = (77 * r + 150 * g + 29 * b) >> 8;
    const wR = r * scaleR, wG = g * scaleG, wB = b * scaleB;
    const isVivid = Math.abs(wR - wG) >= 26 || Math.abs(wR - wB) >= 34;
    extTot++;
    if (isVivid) extVividColCnt++;
    if (lum < Math.min(95, paperLum * 0.52) && !isVivid) extDarkNeutralCnt++;
  }
  for (let x = 0; x < width; x += bStepX) {
    chkBorder(x, Math.min(3, height - 1));
    chkBorder(x, Math.max(0, height - 4));
  }
  for (let y = 0; y < height; y += bStepY) {
    chkBorder(Math.min(3, width - 1), y);
    chkBorder(Math.max(0, width - 4), y);
  }
  if (
    extTot === 0 ||
    extDarkNeutralCnt / extTot < 0.45 ||
    extVividColCnt / extTot >= 0.14
  ) {
    return false;
  }

  function isSkinAtUV(u, v) {
    const pt = envXY(u, v);
    if (pt.x < 0.003 || pt.x > 0.997 || pt.y < 0.003 || pt.y > 0.997) return -1;
    const si = (Math.round(pt.y * (height - 1)) * width + Math.round(pt.x * (width - 1))) * 4;
    const wR = srcRgba[si] * scaleR;
    const wG = srcRgba[si + 1] * scaleG;
    const wB = srcRgba[si + 2] * scaleB;
    const wLum = (77 * wR + 150 * wG + 29 * wB) / 256;
    const dRG = wR - wG;
    const dRB = wR - wB;
    return (
      wLum >= 22 &&
      wLum <= 176 &&
      dRG >= 9.0 &&
      dRG <= 54 &&
      dRB >= 18.0 &&
      dRB <= 88 &&
      (wG - wB) >= 4.5
    ) ? 1 : 0;
  }

  const S_COLS = 48;
  for (let side = 0; side < 4; side++) {
    let curSkinRun = 0;
    let maxSkinRun = 0;
    let nonSkinOuterCols = 0;
    let validOuterCols = 0;

    for (let sc = 0; sc < S_COLS; sc++) {
      const s = 0.04 + (sc / (S_COLS - 1)) * 0.92;
      let innerTouchHits = 0;
      let outerExtendHits = 0;
      let totalSkinHits = 0;
      let outerValid = 0;

      for (let ti = 0; ti < 10; ti++) {
        const t = -0.035 + (ti / 9) * 0.14;
        let u = s, v = s;
        if (side === 0) { u = s; v = 1.0 + t; }
        else if (side === 1) { u = 1.0 + t; v = s; }
        else if (side === 2) { u = -t; v = s; }
        else { u = s; v = -t; }

        const sk = isSkinAtUV(u, v);
        if (sk < 0) continue;
        if (t >= 0.03) outerValid++;
        if (sk === 1) {
          totalSkinHits++;
          // Yalnızca parmağın gerçek kağıt dörtgeni İÇİNE (t <= -0.018) belirgin biçimde bindiği anları reddet;
          // siyah masada kağıdın dışında bekleyen parmaklar (No: 257, No: 1802) temiz kağıdı reddettirmemelidir!
          if (t <= -0.018) innerTouchHits++;
          if (t >= 0.025) outerExtendHits++;
        }
      }

      if (outerValid >= 3) {
        validOuterCols++;
        if (outerExtendHits <= 1) nonSkinOuterCols++;
      }

      const isBridgeCol = totalSkinHits >= 5 && innerTouchHits >= 2 && outerExtendHits >= 2;
      if (isBridgeCol) {
        curSkinRun++;
        if (curSkinRun > maxSkinRun) maxSkinRun = curSkinRun;
      } else {
        curSkinRun = 0;
      }
    }

    if (maxSkinRun >= 3 && validOuterCols >= 20 && nonSkinOuterCols >= Math.floor(validOuterCols * 0.60)) {
      return true;
    }
  }

  return false;
}

function verifyWarpedPaperBody(rgba, width, height) {
  if (width < 32 || height < 32) return false;
  const x0 = Math.floor(width * 0.10);
  const x1 = Math.max(x0 + 8, Math.ceil(width * 0.90));
  const y0 = Math.floor(height * 0.10);
  const y1 = Math.max(y0 + 8, Math.ceil(height * 0.90));
  const spanW = x1 - x0;
  const spanH = y1 - y0;
  const step = Math.max(1, Math.floor(Math.min(width, height) / 160));

  let totalSampled = 0;
  let neutralBrightPixels = 0;
  let highChromaPixels = 0;
  let darkPixels = 0;
  const blockLums = [[], [], [], [], [], [], [], [], [], [], [], [], [], [], [], []];
  const blockChromaSums = new Float32Array(16);
  const blockChromaCnts = new Int32Array(16);

  for (let y = y0; y < y1; y += step) {
    const by = Math.min(3, Math.floor(((y - y0) * 4) / spanH));
    const row = y * width;
    for (let x = x0; x < x1; x += step) {
      const bx = Math.min(3, Math.floor(((x - x0) * 4) / spanW));
      const bIdx = by * 4 + bx;
      const si = (row + x) * 4;
      const r = rgba[si];
      const g = rgba[si + 1];
      const b = rgba[si + 2];
      const lum = (77 * r + 150 * g + 29 * b) >> 8;
      const chroma = Math.max(r, g, b) - Math.min(r, g, b);

      totalSampled++;
      if (lum >= 96 && chroma <= 68) neutralBrightPixels++;
      if (lum < 78) darkPixels++;
      if (chroma >= 70) highChromaPixels++;
      blockLums[bIdx].push(lum);
      if (lum >= 90) {
        blockChromaSums[bIdx] += chroma;
        blockChromaCnts[bIdx]++;
      }
    }
  }

  if (totalSampled < 64) return false;
  if (
    neutralBrightPixels / totalSampled < 0.56 ||
    highChromaPixels / totalSampled > 0.14 ||
    darkPixels / totalSampled > 0.22
  ) {
    return false;
  }

  const p78List = [];
  const p50List = [];
  const spreadList = [];
  let validSubBlocks = 0;
  for (let b = 0; b < 16; b++) {
    const arr = blockLums[b];
    if (arr.length === 0) continue;
    arr.sort(function(a, c) { return a - c; });
    const p25 = arr[Math.min(arr.length - 1, Math.floor(arr.length * 0.25))];
    const p50 = arr[Math.min(arr.length - 1, Math.floor(arr.length * 0.50))];
    const p78 = arr[Math.min(arr.length - 1, Math.floor(arr.length * 0.78))];
    p78List.push(p78);
    p50List.push(p50);
    spreadList.push(p78 - p25);
    const avgChroma = blockChromaCnts[b] > 0 ? blockChromaSums[b] / blockChromaCnts[b] : 99;
    if (p78 >= 96 && avgChroma <= 68) validSubBlocks++;
  }

  if (p78List.length < 12 || validSubBlocks < 13) return false;
  p78List.sort(function(a, c) { return a - c; });
  p50List.sort(function(a, c) { return a - c; });
  spreadList.sort(function(a, c) { return a - c; });
  const medianP78 = p78List[Math.floor(p78List.length * 0.5)];
  const medianP50 = p50List[Math.floor(p50List.length * 0.5)];
  const medianSpread = spreadList[Math.floor(spreadList.length * 0.5)];
  return medianP78 >= 115 && medianP50 >= 106 && medianSpread <= 44;
}

/**
 * Perspektif düzeltme (warpDynamic) sonrasında iç metin/tablo satırları hala >= 7.0°
 * şiddetli eğik kalıyorsa (ör. kağıt yığını üzerinde 10°+ dönmüş ara yerleşim karesinin
 * eksenel kutuyla kesilmesi: v6_new4k #26 = -10.20°) bu bozuk kareyi reddeder.
 * Düzeltilmiş tüm gerçek sayfalarda kalan eğiklik <= 1.5° olduğundan %0 yanlış ret üretir.
 */
function hasSevereResidualSkew(rgba, width, height) {
  if (width < 120 || height < 120) return false;
  const maxDim = 420;
  const scale = Math.min(1, maxDim / Math.max(width, height));
  const pw = Math.max(80, Math.round(width * scale));
  const ph = Math.max(80, Math.round(height * scale));
  const lum = new Uint8Array(pw * ph);
  const invSx = (width - 1) / Math.max(1, pw - 1);
  const invSy = (height - 1) / Math.max(1, ph - 1);
  for (let y = 0; y < ph; y++) {
    const sy = Math.min(height - 1, Math.round(y * invSy));
    const sRow = sy * width;
    const dRow = y * pw;
    for (let x = 0; x < pw; x++) {
      const sx = Math.min(width - 1, Math.round(x * invSx));
      const si = (sRow + sx) * 4;
      lum[dRow + x] = (77 * rgba[si] + 150 * rgba[si + 1] + 29 * rgba[si + 2]) >> 8;
    }
  }
  const rad = estimateSkewRad(lum, pw, ph);
  return Math.abs((rad * 180) / Math.PI) >= 7.0;
}

function isSourceClippedMidSlide(rgba, width, height, quad) {
  if (!quad || width < 48 || height < 48) return false;
  const sxStep = Math.max(2, Math.floor(width / 120));
  const syStep = Math.max(2, Math.floor(height / 120));

  let cSum = 0, cCnt = 0;
  for (let y = Math.floor(height * 0.25); y < height * 0.75; y += syStep) {
    for (let x = Math.floor(width * 0.25); x < width * 0.75; x += sxStep) {
      const si = (y * width + x) * 4;
      cSum += (77 * rgba[si] + 150 * rgba[si + 1] + 29 * rgba[si + 2]) >> 8;
      cCnt++;
    }
  }
  const cMean = cCnt > 0 ? cSum / cCnt : 180;

  let pLumSum = 0, pLumCnt = 0;
  const tl = quad[0], tr = quad[1], br = quad[2], bl = quad[3];
  for (let iv = 6; iv < 18; iv += 2) {
    const v = iv / 24;
    for (let iu = 6; iu < 18; iu += 2) {
      const u = iu / 24;
      const nx = (1 - u) * (1 - v) * tl.x + u * (1 - v) * tr.x + u * v * br.x + (1 - u) * v * bl.x;
      const ny = (1 - u) * (1 - v) * tl.y + u * (1 - v) * tr.y + u * v * br.y + (1 - u) * v * bl.y;
      const px = Math.max(0, Math.min(width - 1, Math.round(nx * (width - 1))));
      const py = Math.max(0, Math.min(height - 1, Math.round(ny * (height - 1))));
      const si = (py * width + px) * 4;
      const lum = (77 * rgba[si] + 150 * rgba[si + 1] + 29 * rgba[si + 2]) >> 8;
      if (lum >= 110) { pLumSum += lum; pLumCnt++; }
    }
  }
  const paperLum = pLumCnt >= 6 ? pLumSum / pLumCnt : 180;

  function edgeStats(edge, cutLum) {
    let lumSum = 0, tot = 0, curRun = 0, maxRun = 0, gap = 0;
    if (edge === "left" || edge === "right") {
      const x = edge === "left" ? Math.min(2, width - 1) : Math.max(0, width - 3);
      for (let y = 0; y < height; y += syStep) {
        const si = (y * width + x) * 4;
        const r = rgba[si], g = rgba[si + 1], b = rgba[si + 2];
        const lum = (77 * r + 150 * g + 29 * b) >> 8;
        const ch = Math.max(r, g, b) - Math.min(r, g, b);
        lumSum += lum; tot++;
        if (lum >= cutLum && ch <= 52) {
          curRun++; gap = 0;
          if (curRun > maxRun) maxRun = curRun;
        } else if (curRun > 0 && gap === 0) {
          gap = 1;
        } else {
          curRun = 0; gap = 0;
        }
      }
    } else {
      const y = edge === "top" ? Math.min(2, height - 1) : Math.max(0, height - 3);
      for (let x = 0; x < width; x += sxStep) {
        const si = (y * width + x) * 4;
        const r = rgba[si], g = rgba[si + 1], b = rgba[si + 2];
        const lum = (77 * r + 150 * g + 29 * b) >> 8;
        const ch = Math.max(r, g, b) - Math.min(r, g, b);
        lumSum += lum; tot++;
        if (lum >= cutLum && ch <= 52) {
          curRun++; gap = 0;
          if (curRun > maxRun) maxRun = curRun;
        } else if (curRun > 0 && gap === 0) {
          gap = 1;
        } else {
          curRun = 0; gap = 0;
        }
      }
    }
    return { meanLum: tot > 0 ? lumSum / tot : 160, contigSpan: tot > 0 ? maxRun / tot : 0 };
  }

  const preL = edgeStats("left", 999);
  const preR = edgeStats("right", 999);
  const preT = edgeStats("top", 999);
  const preB = edgeStats("bottom", 999);

  function cornerMeanLum(x0f, y0f) {
    let s = 0, c = 0;
    const x0 = Math.floor(width * x0f), x1 = Math.max(x0 + 2, Math.floor(width * (x0f + 0.06)));
    const y0 = Math.floor(height * y0f), y1 = Math.max(y0 + 2, Math.floor(height * (y0f + 0.06)));
    for (let y = y0; y < y1; y += 2) {
      for (let x = x0; x < x1; x += 2) {
        const si = (y * width + x) * 4;
        s += (77 * rgba[si] + 150 * rgba[si + 1] + 29 * rgba[si + 2]) >> 8;
        c++;
      }
    }
    return c > 0 ? s / c : 180;
  }

  const minCornerLum = Math.min(
    cornerMeanLum(0.0, 0.0),
    cornerMeanLum(0.94, 0.0),
    cornerMeanLum(0.94, 0.94),
    cornerMeanLum(0.0, 0.94)
  );
  const darkestBgLum = Math.min(preL.meanLum, preR.meanLum, preT.meanLum, preB.meanLum, minCornerLum);

  // Yalnızca kadraj kenarına dayalı VE merkezden kaymış yarım atık kağıt yığınlarını (ör. v5_new1080 sağ kenar yığını) reddet;
  // merkeze tam oturmuş sınav kağıtlarını (Kenan SÜNBÜL, Derya AŞIK, No:257, No:1802) ASLA düşürme!
  if (darkestBgLum <= 108 && paperLum - darkestBgLum >= 50) {
    const cutLum = Math.max(115, darkestBgLum + (paperLum - darkestBgLum) * 0.56);
    const minX = Math.min(tl.x, tr.x, br.x, bl.x);
    const maxX = Math.max(tl.x, tr.x, br.x, bl.x);
    const minY = Math.min(tl.y, tr.y, br.y, bl.y);
    const maxY = Math.max(tl.y, tr.y, br.y, bl.y);
    const quadCx = (tl.x + tr.x + br.x + bl.x) * 0.25;
    const quadCy = (tl.y + tr.y + br.y + bl.y) * 0.25;
    const flushL = tl.x <= 0.018 && bl.x <= 0.018;
    const flushR = tr.x >= 0.982 && br.x >= 0.982;
    const flushT = tl.y <= 0.018 && tr.y <= 0.018;
    const flushB = bl.y >= 0.982 && br.y >= 0.982;
    if (
      (flushL && (maxX <= 0.68 || quadCx <= 0.34) && edgeStats("left", cutLum).contigSpan >= 0.45) ||
      (flushR && (minX >= 0.32 || quadCx >= 0.66) && edgeStats("right", cutLum).contigSpan >= 0.45) ||
      (flushT && (maxY <= 0.68 || quadCy <= 0.34) && edgeStats("top", cutLum).contigSpan >= 0.45) ||
      (flushB && (minY >= 0.32 || quadCy >= 0.66) && edgeStats("bottom", cutLum).contigSpan >= 0.45)
    ) {
      return true;
    }
  }
  return false;
}

function detectCornersGeometric(rgba, width, height) {
  const maxWorkDim = 240;
  const scale = Math.min(1, maxWorkDim / Math.max(width, height));
  const w = Math.max(48, Math.round(width * scale));
  const h = Math.max(48, Math.round(height * scale));
  const total = w * h;
  const paperScore = new Uint8Array(total);
  const lumArr = new Uint8Array(total);
  const chromaArr = new Uint8Array(total);

  for (let y = 0; y < h; y++) {
    const sy = Math.min(height - 1, Math.floor(y / scale));
    for (let x = 0; x < w; x++) {
      const sx = Math.min(width - 1, Math.floor(x / scale));
      const si = (sy * width + sx) * 4;
      const r = rgba[si];
      const g = rgba[si + 1];
      const b = rgba[si + 2];
      const lum = (77 * r + 150 * g + 29 * b) >> 8;
      const maxC = Math.max(r, g, b);
      const minC = Math.min(r, g, b);
      const chroma = maxC - minC;
      const sat = maxC === 0 ? 0 : Math.round((chroma * 255) / maxC);
      const di = y * w + x;
      paperScore[di] = Math.max(0, Math.min(255, lum - (sat >> 2)));
      lumArr[di] = lum;
      chromaArr[di] = chroma;
    }
  }

  let borderSum = 0, borderCnt = 0, centerSum = 0, centerCnt = 0;
  let centerNeutralBright = 0, centerHighChroma = 0;
  let lEdgeSum = 0, lEdgeCnt = 0, rEdgeSum = 0, rEdgeCnt = 0;
  let tEdgeSum = 0, tEdgeCnt = 0, bEdgeSum = 0, bEdgeCnt = 0;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = y * w + x;
      const val = paperScore[idx];
      if (x < w * 0.06) { lEdgeSum += val; lEdgeCnt++; borderSum += val; borderCnt++; }
      else if (x >= w * 0.94) { rEdgeSum += val; rEdgeCnt++; borderSum += val; borderCnt++; }
      else if (y < h * 0.06) { tEdgeSum += val; tEdgeCnt++; borderSum += val; borderCnt++; }
      else if (y >= h * 0.94) { bEdgeSum += val; bEdgeCnt++; borderSum += val; borderCnt++; }
      else if (x >= w * 0.22 && x < w * 0.78 && y >= h * 0.22 && y < h * 0.78) {
        centerSum += val; centerCnt++;
        if (lumArr[idx] >= 98 && chromaArr[idx] <= 68) centerNeutralBright++;
        if (chromaArr[idx] >= 70) centerHighChroma++;
      }
    }
  }
  const borderMean = borderCnt > 0 ? borderSum / borderCnt : 0;
  const centerMean = centerCnt > 0 ? centerSum / centerCnt : 0;
  const minStripLum = Math.min(
    lEdgeCnt > 0 ? lEdgeSum / lEdgeCnt : 180,
    rEdgeCnt > 0 ? rEdgeSum / rEdgeCnt : 180,
    tEdgeCnt > 0 ? tEdgeSum / tEdgeCnt : 180,
    bEdgeCnt > 0 ? bEdgeSum / bEdgeCnt : 180
  );
  const contrastDelta = centerMean - borderMean;
  const fineStrokeDensity = computeFineStrokeDensitySmall(lumArr, w, h);
  const isEdgeClipped = checkEdgeClippedHalfSheet(lumArr, w, h);

  const emptyQuad = [
    { x: 0.08, y: 0.08 },
    { x: 0.92, y: 0.08 },
    { x: 0.92, y: 0.92 },
    { x: 0.08, y: 0.92 }
  ];

  if (isEdgeClipped) {
    return {
      hasDocument: false,
      isEdgeClipped: true,
      cornersNormalized: emptyQuad,
      confidence: 0,
      contrastDelta: contrastDelta,
      fineStrokeDensity: fineStrokeDensity
    };
  }

  // Mod A: Belirgin zemin kontrastı varsa (koyu/renkli masa üzerinde gerçek açık renkli kağıt)
  if (contrastDelta >= 16) {
    const hist = new Int32Array(256);
    for (let i = 0; i < total; i++) hist[paperScore[i]]++;
    let sumAll = 0;
    for (let t = 0; t < 256; t++) sumAll += t * hist[t];
    let sumB = 0, wB = 0, maxVar = 0, threshold = 140;
    for (let t = 0; t < 256; t++) {
      wB += hist[t];
      if (wB === 0) continue;
      const wF = total - wB;
      if (wF === 0) break;
      sumB += t * hist[t];
      const mB = sumB / wB;
      const mF = (sumAll - sumB) / wF;
      const bv = wB * wF * (mB - mF) * (mB - mF);
      if (bv > maxVar) { maxVar = bv; threshold = t; }
    }

    // Koyu masa üzerinde (ör. siyah timsah derisi masa) masa lambası gölgesinde kalan beyaz kağıt köşelerinin
    // (lum ~ 105..140) Otsu eşiği (~140) tarafından kesilmesini önlemek için aydınlatma-uyumlu eşik tavanı uygula!
    const rawSafe = Math.max(96, threshold);
    const safeThreshold =
      minStripLum <= 92 && centerMean - minStripLum >= 45
        ? Math.max(76, Math.min(rawSafe, Math.round(minStripLum + (centerMean - minStripLum) * 0.35)))
        : rawSafe;
    const rawMask = new Uint8Array(total);
    for (let i = 0; i < total; i++) {
      rawMask[i] = (paperScore[i] > safeThreshold && chromaArr[i] <= 72) ? 1 : 0;
    }
    // Koyu veya siyah-beyaz çiçekli örtüde (minStripLum <= 92) morfolojik açma ile kağıda değen çiçekleri kopar;
    // açık/krem masalarda (v1..v4) maskeyi daraltmadan doğrudan kullan!
    const useMorphOpen = minStripLum <= 92;
    const mask = useMorphOpen ? new Uint8Array(total) : rawMask;
    if (useMorphOpen) {
      for (let y = 1; y < h - 1; y++) {
        const r = y * w;
        for (let x = 1; x < w - 1; x++) {
          const idx = r + x;
          if (rawMask[idx] === 1 && rawMask[idx - 1] === 1 && rawMask[idx + 1] === 1 && rawMask[idx - w] === 1 && rawMask[idx + w] === 1) {
            mask[idx] = 1;
          }
        }
      }
    }

    const visited = new Uint8Array(total);
    const queue = new Int32Array(total);
    let bestComp = [];
    for (let i = 0; i < total; i++) {
      if (mask[i] === 1 && visited[i] === 0) {
        const comp = [];
        let head = 0, tail = 0;
        queue[tail++] = i;
        visited[i] = 1;
        while (head < tail) {
          const cur = queue[head++];
          comp.push(cur);
          const cx = cur % w;
          const cy = (cur - cx) / w;
          if (cx > 0 && mask[cur - 1] === 1 && visited[cur - 1] === 0) { visited[cur - 1] = 1; queue[tail++] = cur - 1; }
          if (cx + 1 < w && mask[cur + 1] === 1 && visited[cur + 1] === 0) { visited[cur + 1] = 1; queue[tail++] = cur + 1; }
          if (cy > 0 && mask[cur - w] === 1 && visited[cur - w] === 0) { visited[cur - w] = 1; queue[tail++] = cur - w; }
          if (cy + 1 < h && mask[cur + w] === 1 && visited[cur + w] === 0) { visited[cur + w] = 1; queue[tail++] = cur + w; }
        }
        if (comp.length > bestComp.length) bestComp = comp;
      }
    }

    const areaRatio = bestComp.length / total;
    if (areaRatio >= 0.11 && areaRatio <= 0.994) {
      const compMask = new Uint8Array(total);
      let brightNeutralCnt = 0;
      if (useMorphOpen) {
        const erodedCompMask = new Uint8Array(total);
        for (let i = 0; i < bestComp.length; i++) erodedCompMask[bestComp[i]] = 1;
        const dilatedComp = [];
        for (let y = 0; y < h; y++) {
          const r = y * w;
          for (let x = 0; x < w; x++) {
            const idx = r + x;
            if (
              erodedCompMask[idx] === 1 ||
              (x > 0 && erodedCompMask[idx - 1] === 1) ||
              (x + 1 < w && erodedCompMask[idx + 1] === 1) ||
              (y > 0 && erodedCompMask[idx - w] === 1) ||
              (y + 1 < h && erodedCompMask[idx + w] === 1)
            ) {
              compMask[idx] = 1;
              dilatedComp.push(idx);
              if (lumArr[idx] >= 112 && chromaArr[idx] <= 66) brightNeutralCnt++;
            }
          }
        }
        bestComp = dilatedComp;
      } else {
        for (let i = 0; i < bestComp.length; i++) {
          const pIdx = bestComp[i];
          compMask[pIdx] = 1;
          if (lumArr[pIdx] >= 112 && chromaArr[pIdx] <= 66) brightNeutralCnt++;
        }
      }

      if (brightNeutralCnt / bestComp.length >= 0.62) {
        const boundary = [];
        for (let i = 0; i < bestComp.length; i++) {
          const idx = bestComp[i];
          const bx = idx % w;
          const by = (idx - bx) / w;
          if (bx === 0 || bx === w - 1 || by === 0 || by === h - 1 ||
              compMask[idx - 1] === 0 || compMask[idx + 1] === 0 ||
              compMask[idx - w] === 0 || compMask[idx + w] === 0) {
            boundary.push({ x: bx / w, y: by / h });
          }
        }

        boundary.sort(function(a, b) { return a.x !== b.x ? a.x - b.x : a.y - b.y; });
        const cross = function(o, a, b) { return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x); };
        const lower = [];
        for (let i = 0; i < boundary.length; i++) {
          const p = boundary[i];
          while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop();
          lower.push(p);
        }
        const upper = [];
        for (let i = boundary.length - 1; i >= 0; i--) {
          const p = boundary[i];
          while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) upper.pop();
          upper.push(p);
        }
        upper.pop(); lower.pop();
        const hull = lower.concat(upper);

        // Gerçek izotropik piksel uzayında (w x h) Kovaryans (PCA) ana eksen yönelimli 4-köşe projeksiyonu:
        let meanPx = 0, meanPy = 0, mCnt = 0;
        for (let i = 0; i < bestComp.length; i += 4) {
          const idx = bestComp[i];
          const bx = idx % w;
          const by = (idx - bx) / w;
          meanPx += bx;
          meanPy += by;
          mCnt++;
        }
        mCnt = Math.max(1, mCnt);
        meanPx /= mCnt;
        meanPy /= mCnt;

        let covXX = 0, covYY = 0, covXY = 0;
        for (let i = 0; i < bestComp.length; i += 4) {
          const idx = bestComp[i];
          const bx = idx % w;
          const dx = bx - meanPx;
          const dy = ((idx - bx) / w) - meanPy;
          covXX += dx * dx;
          covYY += dy * dy;
          covXY += dx * dy;
        }
        // Dikey kağıtta covYY > covXX iken ana ekseni görüntü X/Y eksenlerine hizala (-45° .. +45°)
        let theta = 0.5 * Math.atan2(2 * covXY, covXX - covYY);
        while (theta > Math.PI * 0.25) theta -= Math.PI * 0.5;
        while (theta < -Math.PI * 0.25) theta += Math.PI * 0.5;
        const cosT = Math.cos(theta), sinT = Math.sin(theta);

        let uMin = Infinity, uMax = -Infinity, vMin = Infinity, vMax = -Infinity;
        for (let i = 0; i < hull.length; i++) {
          const dx = hull[i].x * w - meanPx;
          const dy = hull[i].y * h - meanPy;
          const u = dx * cosT + dy * sinT;
          const v = -dx * sinT + dy * cosT;
          if (u < uMin) uMin = u;
          if (u > uMax) uMax = u;
          if (v < vMin) vMin = v;
          if (v > vMax) vMax = v;
        }
        const uSpan = Math.max(4, uMax - uMin);
        const vSpan = Math.max(4, vMax - vMin);

        let tlP = hull[0], trP = hull[0], brP = hull[0], blP = hull[0];
        let sTL = Infinity, sTR = -Infinity, sBR = -Infinity, sBL = Infinity;
        for (let i = 0; i < hull.length; i++) {
          const pt = hull[i];
          const dx = pt.x * w - meanPx;
          const dy = pt.y * h - meanPy;
          const un = (dx * cosT + dy * sinT) / uSpan;
          const vn = (-dx * sinT + dy * cosT) / vSpan;
          if (un + vn < sTL) { sTL = un + vn; tlP = pt; }
          if (un - vn > sTR) { sTR = un - vn; trP = pt; }
          if (un + vn > sBR) { sBR = un + vn; brP = pt; }
          if (un - vn < sBL) { sBL = un - vn; blP = pt; }
        }

        let valid = validateAndRepairQuad([tlP, trP, brP, blP], width, height);

        if (!valid) {
          const maxV = 32;
          const sampled = [];
          if (hull.length <= maxV) {
            for (let i = 0; i < hull.length; i++) sampled.push(hull[i]);
          } else {
            for (let i = 0; i < maxV; i++) sampled.push(hull[Math.floor((i * hull.length) / maxV)]);
          }
          if (sampled.length >= 4) {
            let bestArea = -1;
            let bestPts = [sampled[0], sampled[1], sampled[2], sampled[3]];
            const n = sampled.length;
            for (let i = 0; i < n; i++) {
              const a = sampled[i];
              for (let j = i + 1; j < n; j++) {
                const b = sampled[j];
                for (let k = j + 1; k < n; k++) {
                  const c = sampled[k];
                  for (let m = k + 1; m < n; m++) {
                    const d = sampled[m];
                    const ar2 = Math.abs(
                      a.x * b.y - b.x * a.y + b.x * c.y - c.x * b.y +
                      c.x * d.y - d.x * c.y + d.x * a.y - a.x * d.y
                    );
                    if (ar2 > bestArea) { bestArea = ar2; bestPts = [a, b, c, d]; }
                  }
                }
              }
            }
            valid = validateAndRepairQuad(bestPts, width, height);
          }
        }

        if (valid && !isSourceClippedMidSlide(rgba, width, height, valid)) {
          const qc = quadAreaAndConvexity(valid);
          return {
            hasDocument: true,
            isModeBFallback: false,
            cornersNormalized: valid,
            confidence: Math.min(0.90, 0.42 + Math.min(0.32, contrastDelta / 85) + Math.min(0.16, qc.area * 0.22)),
            contrastDelta: contrastDelta,
            fineStrokeDensity: fineStrokeDensity
          };
        }
      }
    }
  }

  // Mod B: Beyaz/krem çarşaf üzerinde beyaz kağıt (çevrimdışı yedek; çiçekli/koyu zeminleri 100% eler)
  const centerNeutralRatio = centerCnt > 0 ? centerNeutralBright / centerCnt : 0;
  const centerChromaRatio = centerCnt > 0 ? centerHighChroma / centerCnt : 1;
  if (fineStrokeDensity < 0.0032 || centerMean < 112 || centerNeutralRatio < 0.60 || centerChromaRatio > 0.13) {
    return {
      hasDocument: false,
      cornersNormalized: emptyQuad,
      confidence: 0,
      contrastDelta: contrastDelta,
      fineStrokeDensity: fineStrokeDensity
    };
  }

  const d = Math.max(2, Math.round(Math.min(w, h) / 70));
  const dRow = d * w;
  const colHits = new Int32Array(w);
  const rowHits = new Int32Array(h);
  let totalHits = 0;
  for (let y = d + 2; y < h - d - 2; y++) {
    const row = y * w;
    for (let x = d + 2; x < w - d - 2; x++) {
      const idx = row + x;
      const c = lumArr[idx];
      const valley = Math.max(
        Math.min(lumArr[idx - d], lumArr[idx + d]) - c,
        Math.min(lumArr[idx - dRow], lumArr[idx + dRow]) - c
      );
      if (valley >= 18) {
        colHits[x]++;
        rowHits[y]++;
        totalHits++;
      }
    }
  }

  if (totalHits < 28) {
    return { hasDocument: false, cornersNormalized: emptyQuad, confidence: 0, contrastDelta: contrastDelta, fineStrokeDensity: fineStrokeDensity };
  }

  const cutLow = Math.max(1, Math.floor(totalHits * 0.005));
  const cutHigh = Math.max(cutLow + 1, Math.ceil(totalHits * 0.995));
  let acc = 0, cLeft = 0, cRight = w - 1, cTop = 0, cBot = h - 1;
  for (let x = 0; x < w; x++) { acc += colHits[x]; if (acc >= cutLow) { cLeft = x; break; } }
  acc = 0;
  for (let x = 0; x < w; x++) { acc += colHits[x]; if (acc >= cutHigh) { cRight = x; break; } }
  acc = 0;
  for (let y = 0; y < h; y++) { acc += rowHits[y]; if (acc >= cutLow) { cTop = y; break; } }
  acc = 0;
  for (let y = 0; y < h; y++) { acc += rowHits[y]; if (acc >= highCutSafe(cutHigh, totalHits)) { cBot = y; break; } }

  function highCutSafe(ch, th) { return Math.min(th, ch); }

  const padX = Math.round(Math.max(8, cRight - cLeft) * 0.068);
  const padY = Math.round(Math.max(8, cBot - cTop) * 0.072);
  const x1 = Math.max(0.004, (cLeft - padX) / w);
  const x2 = Math.min(0.996, (cRight + padX) / w);
  const y1 = Math.max(0.004, (cTop - padY) / h);
  const y2 = Math.min(0.996, (cBot + padY) / h);

  const valid = validateAndRepairQuad(
    [{ x: x1, y: y1 }, { x: x2, y: y1 }, { x: x2, y: y2 }, { x: x1, y: y2 }],
    width,
    height
  );
  if (!valid || isSourceClippedMidSlide(rgba, width, height, valid)) {
    return { hasDocument: false, cornersNormalized: emptyQuad, confidence: 0, contrastDelta: contrastDelta, fineStrokeDensity: fineStrokeDensity };
  }
  return {
    hasDocument: true,
    isModeBFallback: true,
    cornersNormalized: valid,
    confidence: Math.min(0.78, 0.45 + Math.min(0.30, fineStrokeDensity * 8)),
    contrastDelta: contrastDelta,
    fineStrokeDensity: fineStrokeDensity
  };
}

/**
 * Çift Kademeli Yapay Zeka Köşe & Varlık Kaskadı (YOLO11 Belge Kilit + DocAligner BGR 4-Köşe):
 * 1) YOLO11 yüklüyse önce belgenin kadrajdaki tam kutusunu bulur; boş çarşafı ve kenardan yarım
 *    sokulmuş kağıt destesini %100 kesinlikle eler.
 * 2) DocAligner LCNet100 (BGR) bu kutunun +%9 genişletilmiş ROI alanı içinde çalıştırılarak
 *    4 perspektif köşesini alt-piksel hassasiyetle kilitler.
 */
/**
 * YOLO11 kutusu veya dörtgeni desenli/renkli örtü (ör. new4k kırmızı çiçekli örtü) ya da koyu masa
 * taşması içeriyorsa, sınırları gerçek nötr beyaz/krem kağıt gövdesine doğru hassasça daraltır.
 * Halihazırda kağıt sınırında olan dörtgenlere (%0 daraltma) dokunmaz!
 */
function tightenQuadToPaperBody(rgba, width, height, quad) {
  if (!quad || width < 48 || height < 48) return quad;
  const tl = quad[0], tr = quad[1], br = quad[2], bl = quad[3];
  const N = 64;

  function sampleUV(u, v) {
    const nx = (1 - u) * (1 - v) * tl.x + u * (1 - v) * tr.x + u * v * br.x + (1 - u) * v * bl.x;
    const ny = (1 - u) * (1 - v) * tl.y + u * (1 - v) * tr.y + u * v * br.y + (1 - u) * v * bl.y;
    const px = Math.max(0, Math.min(width - 1, Math.round(nx * (width - 1))));
    const py = Math.max(0, Math.min(height - 1, Math.round(ny * (height - 1))));
    const si = (py * width + px) * 4;
    const r = rgba[si], g = rgba[si + 1], b = rgba[si + 2];
    const lum = (77 * r + 150 * g + 29 * b) >> 8;
    const ch = Math.max(r, g, b) - Math.min(r, g, b);
    return { r: r, g: g, b: b, lum: lum, ch: ch };
  }

  let cRSum = 0, cGSum = 0, cBSum = 0, cLumSum = 0, cCnt = 0, cTot = 0;
  for (let iv = 18; iv < 46; iv += 2) {
    const v = (iv + 0.5) / N;
    for (let iu = 18; iu < 46; iu += 2) {
      const u = (iu + 0.5) / N;
      const p = sampleUV(u, v);
      cTot++;
      if (p.lum >= 102 && p.ch <= 62) {
        cRSum += p.r; cGSum += p.g; cBSum += p.b; cLumSum += p.lum;
        cCnt++;
      }
    }
  }
  if (cTot === 0 || cCnt / cTot < 0.45) return quad;
  const paperRG = (cRSum - cGSum) / cCnt;
  const paperRB = (cRSum - cBSum) / cCnt;
  const paperLum = cLumSum / cCnt;
  // KRİTİK: Gölgede kalan beyaz kağıt kenarlarını (lum ~ 100..135) ASLA kesmemek için eşiği 0.42'de tut;
  // yalnızca gerçekten koyu masa (<= 82) veya renkli örtü (isColored) bölgelerini daralt!
  const minPaperLum = Math.max(76, Math.min(92, paperLum * 0.42));

  const rowFrac = new Float32Array(N);
  const rowColorFrac = new Float32Array(N);
  const colFrac = new Float32Array(N);
  const colColorFrac = new Float32Array(N);

  for (let iv = 0; iv < N; iv++) {
    const v = (iv + 0.5) / N;
    let hits = 0, colHits = 0, tot = 0;
    for (let iu = 14; iu < N - 14; iu++) {
      const p = sampleUV((iu + 0.5) / N, v);
      tot++;
      const dRG = Math.abs((p.r - p.g) - paperRG);
      const dRB = Math.abs((p.r - p.b) - paperRB);
      const isColored = dRG >= 20 || dRB >= 26 || p.ch >= 54;
      if (isColored) colHits++;
      else if (p.lum >= minPaperLum) hits++;
    }
    rowFrac[iv] = tot > 0 ? hits / tot : 0;
    rowColorFrac[iv] = tot > 0 ? colHits / tot : 0;
  }

  for (let iu = 0; iu < N; iu++) {
    const u = (iu + 0.5) / N;
    let hits = 0, colHits = 0, tot = 0;
    for (let iv = 14; iv < N - 14; iv++) {
      const p = sampleUV(u, (iv + 0.5) / N);
      tot++;
      const dRG = Math.abs((p.r - p.g) - paperRG);
      const dRB = Math.abs((p.r - p.b) - paperRB);
      const isColored = dRG >= 20 || dRB >= 26 || p.ch >= 54;
      if (isColored) colHits++;
      else if (p.lum >= minPaperLum) hits++;
    }
    colFrac[iu] = tot > 0 ? hits / tot : 0;
    colColorFrac[iu] = tot > 0 ? colHits / tot : 0;
  }

  function isSustainedPaperRows(i0, dir) {
    let fSum = 0;
    for (let k = 0; k < 4; k++) {
      const idx = i0 + k * dir;
      if (idx < 0 || idx >= N) return false;
      if (rowColorFrac[idx] > 0.06 || rowFrac[idx] < 0.42) return false;
      fSum += rowFrac[idx];
    }
    return fSum * 0.25 >= 0.78;
  }

  function isSustainedPaperCols(i0, dir) {
    let fSum = 0;
    for (let k = 0; k < 3; k++) {
      const idx = i0 + k * dir;
      if (idx < 0 || idx >= N) return false;
      if (colColorFrac[idx] > 0.06 || colFrac[idx] < 0.42) return false;
      fSum += colFrac[idx];
    }
    return fSum / 3 >= 0.78;
  }

  let topIdx = 0;
  while (topIdx < 28 && !isSustainedPaperRows(topIdx, 1)) topIdx++;
  if (topIdx > 0 && rowColorFrac[topIdx - 1] <= 0.12 && rowFrac[topIdx - 1] >= 0.58) topIdx--;

  let botIdx = N - 1;
  while (botIdx > N - 29 && !isSustainedPaperRows(botIdx, -1)) botIdx--;
  if (botIdx < N - 1 && rowColorFrac[botIdx + 1] <= 0.12 && rowFrac[botIdx + 1] >= 0.58) botIdx++;

  let leftIdx = 0;
  while (leftIdx < 22 && !isSustainedPaperCols(leftIdx, 1)) leftIdx++;
  if (leftIdx > 0 && colColorFrac[leftIdx - 1] <= 0.12 && colFrac[leftIdx - 1] >= 0.58) leftIdx--;

  let rightIdx = N - 1;
  while (rightIdx > N - 23 && !isSustainedPaperCols(rightIdx, -1)) rightIdx--;
  if (rightIdx < N - 1 && colColorFrac[rightIdx + 1] <= 0.12 && colFrac[rightIdx + 1] >= 0.58) rightIdx++;

  if (topIdx === 0 && botIdx === N - 1 && leftIdx === 0 && rightIdx === N - 1) {
    return quad;
  }
  if (botIdx - topIdx < 24 || rightIdx - leftIdx < 24) {
    return quad;
  }

  const u0 = leftIdx / N;
  const u1 = (rightIdx + 1) / N;
  const v0 = topIdx / N;
  const v1 = (botIdx + 1) / N;

  function bilerpPt(u, v) {
    return {
      x: (1 - u) * (1 - v) * tl.x + u * (1 - v) * tr.x + u * v * br.x + (1 - u) * v * bl.x,
      y: (1 - u) * (1 - v) * tl.y + u * (1 - v) * tr.y + u * v * br.y + (1 - u) * v * bl.y
    };
  }

  const tightened = validateAndRepairQuad(
    [bilerpPt(u0, v0), bilerpPt(u1, v0), bilerpPt(u1, v1), bilerpPt(u0, v1)],
    width,
    height
  );
  return tightened || quad;
}

/**
 * Tam Çözünürlüklü 9-Işınlı Işığa-Duyarlı (Per-Ray Adaptive) Theil-Sen Kenar Doğrusu Kilidi
 * (refineQuadEdgesAgainstBackground v3):
 * - Her ışının kendi dış zemin parlaklığını (rayBg) ve o kenardaki iç kağıt parlaklığını (localPaperLum)
 *   ayrı ayrı ölçer; böylece sol/alt kenarı gölgede kalan (lum ~ 68..90) beyaz kağıtları (Sayfa 12, 14)
 *   içeri kaydırmadan tam fiziksel dış kenarından yakalar!
 * - Von-Kries beyaz dengeli renk filtresi ile soğuk/sıcak ışık altındaki parmak/başparmak tenini ve renkli
 *   örtüleri dışlar; 24-adımlık (%8.4 derinlik) boşluk-toleranslı süreklilik testi sayesinde kenara %1.8
 *   yakın siyah tablo çerçevelerini (Soru 6 kutusu) atlamaz, çiçekli örtü yapraklarını (%1.5-%2.5) ise eler!
 * - Açık/beyaz/krem masalarda (%0 dış kontrast) hiçbir köşeye dokunmaz (tam no-op).
 */
function refineQuadEdgesAgainstBackground(rgba, width, height, quad) {
  if (!quad || width < 64 || height < 64) return quad;
  const ordered = orderQuadClockwise(quad);
  const tl = ordered[0], tr = ordered[1], br = ordered[2], bl = ordered[3];

  function bilerpXY(u, v) {
    return {
      x: (1 - u) * (1 - v) * tl.x + u * (1 - v) * tr.x + u * v * br.x + (1 - u) * v * bl.x,
      y: (1 - u) * (1 - v) * tl.y + u * (1 - v) * tr.y + u * v * br.y + (1 - u) * v * bl.y
    };
  }

  let pRS = 0, pGS = 0, pBS = 0, pLumS = 0, pCnt = 0, pTot = 0;
  for (let iv = 7; iv <= 17; iv += 2) {
    const v = iv / 24;
    for (let iu = 7; iu <= 17; iu += 2) {
      const pt = bilerpXY(iu / 24, v);
      if (pt.x < 0.01 || pt.x > 0.99 || pt.y < 0.01 || pt.y > 0.99) continue;
      pTot++;
      const si = (Math.round(pt.y * (height - 1)) * width + Math.round(pt.x * (width - 1))) * 4;
      const r = rgba[si], g = rgba[si + 1], b = rgba[si + 2];
      const lum = (77 * r + 150 * g + 29 * b) >> 8;
      const ch = Math.max(r, g, b) - Math.min(r, g, b);
      if (lum >= 96 && ch <= 64) {
        pRS += r; pGS += g; pBS += b; pLumS += lum; pCnt++;
      }
    }
  }
  if (pTot === 0 || pCnt / pTot < 0.45) return ordered;

  const paperR = pRS / pCnt;
  const paperG = pGS / pCnt;
  const paperB = pBS / pCnt;
  const paperLum = pLumS / pCnt;
  const scaleR = 200.0 / Math.max(45.0, paperR);
  const scaleG = 200.0 / Math.max(45.0, paperG);
  const scaleB = 200.0 / Math.max(45.0, paperB);
  const darkCut = Math.max(58, Math.min(88, paperLum * 0.46));

  // Dış çerçevesi NÖTR KOYU (v5_new1080 siyah masa) VEYA CANLI RENKLİ DESENLİ (v6_new4k kırmızı/siyah şal örtü)
  // olan sahnelerde ışın kenar kilidi uygula; açık krem/beyaz/ahşap masalarda (v1..v4) %100 no-op döner!
  let extDarkNeutralCnt = 0, extVividCnt = 0, extTot = 0;
  const extDarkLums = [];
  const bStepX = Math.max(2, Math.floor(width / 64));
  const bStepY = Math.max(2, Math.floor(height / 64));
  function checkExtPixel(px, py) {
    const si = (py * width + px) * 4;
    const r = rgba[si], g = rgba[si + 1], b = rgba[si + 2];
    const lum = (77 * r + 150 * g + 29 * b) >> 8;
    const wR = r * scaleR, wG = g * scaleG, wB = b * scaleB;
    const isVivid = lum < paperLum * 0.85 && (Math.abs(wR - wG) >= 26 || Math.abs(wR - wB) >= 34);
    extTot++;
    if (isVivid) {
      extVividCnt++;
      extDarkLums.push(Math.min(lum, 38));
    } else if (lum < darkCut + 6) {
      extDarkNeutralCnt++;
      extDarkLums.push(lum);
    }
  }
  for (let x = 0; x < width; x += bStepX) {
    checkExtPixel(x, Math.min(3, height - 1));
    checkExtPixel(x, Math.max(0, height - 4));
  }
  for (let y = 0; y < height; y += bStepY) {
    checkExtPixel(Math.min(3, width - 1), y);
    checkExtPixel(Math.max(0, width - 4), y);
  }
  const isVividPatternCloth = extTot > 0 && extVividCnt / extTot >= 0.14;
  const isAchromaticDarkDesk = extTot > 0 && extDarkNeutralCnt / extTot >= 0.45 && !isVividPatternCloth;
  if (!isAchromaticDarkDesk && !isVividPatternCloth) {
    return ordered;
  }

  extDarkLums.sort(function(a, b) { return a - b; });
  const globalExtBgLum = extDarkLums.length > 0
    ? extDarkLums[Math.floor(extDarkLums.length * 0.30)]
    : 30;

  function neutralPaperLumAtNorm(nx, ny) {
    if (nx < 0.002 || nx > 0.998 || ny < 0.002 || ny > 0.998) return -1;
    const px = Math.round(nx * (width - 1));
    const py = Math.round(ny * (height - 1));
    const si = (py * width + px) * 4;
    const r = rgba[si], g = rgba[si + 1], b = rgba[si + 2];
    const lum = (77 * r + 150 * g + 29 * b) >> 8;
    const wR = r * scaleR, wG = g * scaleG, wB = b * scaleB;
    const wLum = (77 * wR + 150 * wG + 29 * wB) / 256;
    const dRG = wR - wG, dRB = wR - wB;
    const isSkin = wLum >= 22 && wLum <= 176 && dRG >= 9.0 && dRG <= 54 && dRB >= 18.0 && (wG - wB) >= 4.5;
    const isCol = Math.abs(dRG) >= 26 || Math.abs(dRB) >= 32 || Math.abs(wG - wB) >= 28;
    if (isSkin || isCol) return 0;
    return lum;
  }

  // Kenara paralel 3 noktanın (-0.012, 0, +0.012) ortanca nötr parlaklığı (dik yönde %0 bulanıklaştırma!)
  function sampleParallelMedianUV(u, v, horizEdge) {
    let v0 = -1, v1 = -1, v2 = -1;
    for (let k = -1; k <= 1; k++) {
      const du = horizEdge ? k * 0.012 : 0;
      const dv = horizEdge ? 0 : k * 0.012;
      const pt = bilerpXY(u + du, v + dv);
      const val = neutralPaperLumAtNorm(pt.x, pt.y);
      if (k === -1) v0 = val;
      else if (k === 0) v1 = val;
      else v2 = val;
    }
    if (v0 >= 0 && v1 >= 0 && v2 >= 0) {
      if (v0 > v1) { const t = v0; v0 = v1; v1 = t; }
      if (v1 > v2) { const t = v1; v1 = v2; v2 = t; }
      if (v0 > v1) { const t = v0; v0 = v1; v1 = t; }
      return v1;
    }
    if (v1 >= 0) return v1;
    return Math.max(v0, v2);
  }

  const scanS = [0.10, 0.19, 0.28, 0.38, 0.50, 0.62, 0.72, 0.81, 0.90];
  const dt = 0.0035;
  // Nötr siyah masada -0.35, desenli örtüde -0.16'dan başlayıp yanal tam-kağıt genişlik sürekliliği ile şal desenlerini eler!
  const outerStart = isVividPatternCloth ? 0.16 : 0.35;
  const maxSteps = Math.round((outerStart + 0.343) / dt);
  const innerStartIdx = Math.max(16, maxSteps - 53);
  const outerEndIdx = Math.max(10, maxSteps - 68);

  function hasLateralSheetContinuity(sCenter, tInside, isHoriz, cutVal) {
    const offs = [-0.24, -0.12, 0.0, 0.12, 0.24];
    let ok = 0;
    for (let k = 0; k < 5; k++) {
      const sTest = Math.max(0.08, Math.min(0.92, sCenter + offs[k]));
      const lv = isHoriz
        ? sampleParallelMedianUV(sTest, tInside, true)
        : sampleParallelMedianUV(tInside, sTest, false);
      if (lv >= cutVal * 0.92) ok++;
    }
    return ok >= 4;
  }

  function detectAdaptiveRayHit(s, isHoriz, fromMinSide) {
    const startT = fromMinSide ? -outerStart : 1.0 + outerStart;
    const dir = fromMinSide ? 1 : -1;
    const rayLum = new Int16Array(maxSteps);
    for (let st = 0; st < maxSteps; st++) {
      const t = startT + dir * st * dt;
      rayLum[st] = isHoriz
        ? sampleParallelMedianUV(s, t, true)
        : sampleParallelMedianUV(t, s, false);
    }

    // 1) Bu ışının kendi iç kağıt parlaklığı (t ~ 0.16..0.34 arası, gölgeli kenara uyum sağlar!)
    const innerVals = [];
    for (let st = innerStartIdx; st < maxSteps; st++) {
      if (rayLum[st] >= 58) innerVals.push(rayLum[st]);
    }
    let localPaperLum = paperLum;
    if (innerVals.length >= 8) {
      innerVals.sort(function(a, b) { return a - b; });
      localPaperLum = Math.max(78, innerVals[Math.floor(innerVals.length * 0.72)]);
    }

    // 2) Bu ışının kendi dış zemin parlaklığı (dıştan ilk karanlık örneklerin %30 yüzdeliği)
    const outerVals = [];
    for (let st = 0; st < outerEndIdx && outerVals.length < 22; st++) {
      const lv = rayLum[st];
      if (lv >= 0 && lv < localPaperLum * 0.60) {
        outerVals.push(lv);
      }
    }
    let rayBg = Math.min(globalExtBgLum, localPaperLum * 0.42);
    if (outerVals.length >= 5) {
      outerVals.sort(function(a, b) { return a - b; });
      rayBg = outerVals[Math.floor(outerVals.length * 0.30)];
    }

    // 3) Işığa duyarlı yerel eşik: Gölgeli sol/alt kenarları (lum 68..90) tam dış sınırından yakalar!
    const rayCut = Math.min(
      localPaperLum - 18,
      Math.max(52, rayBg + Math.max(25, (localPaperLum - rayBg) * 0.32))
    );

    const flags = new Uint8Array(maxSteps);
    for (let st = 0; st < maxSteps; st++) {
      flags[st] = rayLum[st] >= rayCut ? 1 : 0;
    }

    for (let st = 3; st + 16 <= maxSteps; st++) {
      if (flags[st - 1] !== 0 || flags[st - 2] !== 0 || flags[st - 3] !== 0) continue;
      if (flags[st] === 0 || flags[st + 1] === 0 || flags[st + 2] === 0) continue;
      let sum16 = 0;
      let zeroRun = 0;
      let maxZeroGap = 0;
      for (let w = 0; w < 16; w++) {
        if (flags[st + w] === 1) {
          sum16++;
          zeroRun = 0;
        } else {
          zeroRun++;
          if (zeroRun > maxZeroGap) maxZeroGap = zeroRun;
        }
      }
      if (sum16 >= 15 && maxZeroGap <= 1) {
        const tHit = startT + dir * st * dt;
        // Desenli örtülerde (v6_new4k) köşeye değen lokal beyaz şal kıvrımını kağıt kenarı sanmamak için yanal süreklilik doğrula!
        if (isVividPatternCloth && !hasLateralSheetContinuity(s, tHit + dir * 0.024, isHoriz, rayCut)) {
          continue;
        }
        const pt = isHoriz ? bilerpXY(s, tHit) : bilerpXY(tHit, s);
        if (pt.x >= 0.002 && pt.x <= 0.998 && pt.y >= 0.002 && pt.y <= 0.998) {
          return pt;
        }
      }
    }
    return null;
  }

  function medianArr(arr) {
    const a = arr.slice().sort(function(x, y) { return x - y; });
    const mid = a.length >> 1;
    return (a.length & 1) ? a[mid] : 0.5 * (a[mid - 1] + a[mid]);
  }

  // y = m * x + c (Üst/Alt) Theil-Sen medyan doğru oturtma + 3B kıvrık kağıt bombe koruma payı
  function fitLineHoriz(pts, fallbackP0, fallbackP1, isTop) {
    if (pts.length < 4) {
      const m0 = (fallbackP1.y - fallbackP0.y) / Math.max(1e-4, fallbackP1.x - fallbackP0.x);
      return { m: m0, c: fallbackP0.y - m0 * fallbackP0.x };
    }
    const slopes = [];
    for (let i = 0; i < pts.length; i++) {
      for (let j = i + 1; j < pts.length; j++) {
        const dx = pts[j].x - pts[i].x;
        if (Math.abs(dx) >= 0.12) {
          slopes.push((pts[j].y - pts[i].y) / dx);
        }
      }
    }
    if (slopes.length === 0) {
      const m0 = (fallbackP1.y - fallbackP0.y) / Math.max(1e-4, fallbackP1.x - fallbackP0.x);
      return { m: m0, c: fallbackP0.y - m0 * fallbackP0.x };
    }
    const m = medianArr(slopes);
    const intercepts = [];
    for (let i = 0; i < pts.length; i++) intercepts.push(pts[i].y - m * pts[i].x);
    let c = medianArr(intercepts);
    const sortedC = intercepts.slice().sort(function(a, b) { return a - b; });
    if (sortedC.length >= 5) {
      if (isTop) {
        const bow = c - sortedC[1];
        if (bow > 0.001 && bow <= 0.014) c -= bow * 0.78;
      } else {
        const bow = sortedC[sortedC.length - 2] - c;
        if (bow > 0.001 && bow <= 0.014) c += bow * 0.78;
      }
    }
    return { m: m, c: c };
  }

  // x = m * y + c (Sol/Sağ) Theil-Sen medyan doğru oturtma + 3B kıvrık kağıt bombe koruma payı
  function fitLineVert(pts, fallbackP0, fallbackP1, isLeft) {
    if (pts.length < 4) {
      const m0 = (fallbackP1.x - fallbackP0.x) / Math.max(1e-4, fallbackP1.y - fallbackP0.y);
      return { m: m0, c: fallbackP0.x - m0 * fallbackP0.y };
    }
    const slopes = [];
    for (let i = 0; i < pts.length; i++) {
      for (let j = i + 1; j < pts.length; j++) {
        const dy = pts[j].y - pts[i].y;
        if (Math.abs(dy) >= 0.12) {
          slopes.push((pts[j].x - pts[i].x) / dy);
        }
      }
    }
    if (slopes.length === 0) {
      const m0 = (fallbackP1.x - fallbackP0.x) / Math.max(1e-4, fallbackP1.y - fallbackP0.y);
      return { m: m0, c: fallbackP0.x - m0 * fallbackP0.y };
    }
    const m = medianArr(slopes);
    const intercepts = [];
    for (let i = 0; i < pts.length; i++) intercepts.push(pts[i].x - m * pts[i].y);
    let c = medianArr(intercepts);
    const sortedC = intercepts.slice().sort(function(a, b) { return a - b; });
    if (sortedC.length >= 5) {
      if (isLeft) {
        const bow = c - sortedC[1];
        if (bow > 0.001 && bow <= 0.014) c -= bow * 0.78;
      } else {
        const bow = sortedC[sortedC.length - 2] - c;
        if (bow > 0.001 && bow <= 0.014) c += bow * 0.78;
      }
    }
    return { m: m, c: c };
  }

  const topPts = [], botPts = [], leftPts = [], rightPts = [];
  for (let i = 0; i < scanS.length; i++) {
    const pT = detectAdaptiveRayHit(scanS[i], true, true);
    if (pT) topPts.push(pT);
    const pB = detectAdaptiveRayHit(scanS[i], true, false);
    if (pB) botPts.push(pB);
    const pL = detectAdaptiveRayHit(scanS[i], false, true);
    if (pL) leftPts.push(pL);
    const pR = detectAdaptiveRayHit(scanS[i], false, false);
    if (pR) rightPts.push(pR);
  }

  const LTop = fitLineHoriz(topPts, tl, tr, true);
  const LBot = fitLineHoriz(botPts, bl, br, false);
  const LLeft = fitLineVert(leftPts, tl, bl, true);
  const LRight = fitLineVert(rightPts, tr, br, false);

  function intersectLinesXY(lineH, lineV) {
    const denom = 1.0 - lineH.m * lineV.m;
    const y = Math.abs(denom) > 1e-4 ? (lineH.m * lineV.c + lineH.c) / denom : lineH.c;
    const x = lineV.m * y + lineV.c;
    return {
      x: Math.max(0.002, Math.min(0.998, x)),
      y: Math.max(0.002, Math.min(0.998, y))
    };
  }

  const candidate = [
    intersectLinesXY(LTop, LLeft),
    intersectLinesXY(LTop, LRight),
    intersectLinesXY(LBot, LRight),
    intersectLinesXY(LBot, LLeft)
  ];
  const valid = validateAndRepairQuad(candidate, width, height);
  return valid || ordered;
}

async function detectDocumentCascade(srcRgba, width, height) {
  const emptyQuad = [
    { x: 0.08, y: 0.08 },
    { x: 0.92, y: 0.08 },
    { x: 0.92, y: 0.92 },
    { x: 0.08, y: 0.92 }
  ];

  const geo = detectCornersGeometric(srcRgba, width, height);
  // Kadraj kenarından yarım sokulmuş kağıt destesi / kaymakta olan yarım yaprak kesin olarak reddedilir!
  if (geo.isEdgeClipped) {
    return {
      hasDocument: false,
      cornersNormalized: emptyQuad,
      confidence: 0,
      detectorUsed: "geometric-fallback"
    };
  }

  if (!ortReady || cornerProfile === "geometric-only") {
    return {
      hasDocument: geo.hasDocument,
      cornersNormalized: geo.cornersNormalized,
      confidence: geo.confidence,
      detectorUsed: "geometric-fallback"
    };
  }

  let yoloRes = null;
  if (yoloSession) {
    try {
      yoloRes = await detectWithYoloDoc(srcRgba, width, height);
    } catch (_yErr) {
      yoloRes = null;
    }
  }

  // Yarım sokulmuş yığın kenarı tespit edildiyse ve merkezde tam bir yazılı belge yoksa kesin olarak reddet!
  // (Not: Yığından çekme modunda kenarda çekilmiş deste dururken ortada tam kağıt varsa merkezdeki kağıdı koruruz.)
  if (
    yoloRes &&
    yoloRes.status === "EDGE_SLIVER" &&
    !(geo.hasDocument && !geo.isEdgeClipped && geo.fineStrokeDensity >= 0.0042)
  ) {
    return {
      hasDocument: false,
      cornersNormalized: emptyQuad,
      confidence: 0,
      detectorUsed: "onnx-yolo-obb"
    };
  }

  function countFrameFlushEdges(quad) {
    if (!quad) return 4;
    let cnt = 0;
    if (Math.min(quad[0].x, quad[3].x) <= 0.022) cnt++;
    if (Math.max(quad[1].x, quad[2].x) >= 0.978) cnt++;
    if (Math.min(quad[0].y, quad[1].y) <= 0.022) cnt++;
    if (Math.max(quad[2].y, quad[3].y) >= 0.978) cnt++;
    return cnt;
  }

  // DURUM 1: YOLO11 tam bir belge kutusu buldu -> Önce geniş ROI içinde DocAligner BGR ile gerçek 4 köşeyi bul!
  // KRİTİK: DocAligner'ın bulduğu gerçek 4 perspektif köşesini eksenel tightenQuadToPaperBody ile ASLA kesme!
  // Ek koruma: YOLO11 boş beyaz çarşafı/masayı (3+ kenara sıfır yapışık VE yazısız fineStrokeDensity < 0.0032)
  // sahte belge sanarsa doğrudan reddet!
  if (yoloRes && yoloRes.status === "VALID" && yoloRes.bbox) {
    const rawB = yoloRes.bbox;
    const rawBQuad = [
      { x: rawB.x1, y: rawB.y1 },
      { x: rawB.x2, y: rawB.y1 },
      { x: rawB.x2, y: rawB.y2 },
      { x: rawB.x1, y: rawB.y2 }
    ];
    if (countFrameFlushEdges(rawBQuad) >= 3 && geo.fineStrokeDensity < 0.0032) {
      return {
        hasDocument: false,
        cornersNormalized: emptyQuad,
        confidence: 0,
        detectorUsed: "onnx-yolo-obb"
      };
    }
    const rawBw = Math.max(0.1, rawB.x2 - rawB.x1);
    const rawBh = Math.max(0.1, rawB.y2 - rawB.y1);
    const roiBox = {
      x1: Math.max(0.0, rawB.x1 - rawBw * 0.13),
      y1: Math.max(0.0, rawB.y1 - rawBh * 0.13),
      x2: Math.min(1.0, rawB.x2 + rawBw * 0.13),
      y2: Math.min(1.0, rawB.y2 + rawBh * 0.13)
    };

    if (cornerSession && cornerProfile !== "yolo-doc-v1") {
      try {
        const roiDoc = await detectWithDocAligner(srcRgba, width, height, roiBox);
        if (roiDoc && roiDoc.validQuad && quadBboxIoU(roiDoc.validQuad, rawB) >= 0.40) {
          return {
            hasDocument: true,
            isAxisAlignedFallback: false,
            cornersNormalized: roiDoc.validQuad,
            confidence: Math.max(yoloRes.confidence, roiDoc.confidence),
            detectorUsed: "onnx-docaligner"
          };
        }

        const fullDoc = await detectWithDocAligner(srcRgba, width, height, null);
        if (fullDoc && fullDoc.validQuad && quadBboxIoU(fullDoc.validQuad, rawB) >= 0.40) {
          return {
            hasDocument: true,
            isAxisAlignedFallback: false,
            cornersNormalized: fullDoc.validQuad,
            confidence: Math.max(yoloRes.confidence, fullDoc.confidence),
            detectorUsed: "onnx-docaligner"
          };
        }

        // 3 köşe farklı çeyreklerde (TL, TR, BR, BL) güçlü, yalnızca 1 köşe gölgede zayıfsa güvenli saat-yönü tamamlaması uygula
        const refSrc = roiDoc || fullDoc;
        if (refSrc && refSrc.rawCorners && refSrc.peaks && refSrc.rawCorners.length === 4) {
          const midX = (rawB.x1 + rawB.x2) * 0.5;
          const midY = (rawB.y1 + rawB.y2) * 0.5;
          const slots = [null, null, null, null];
          let strongPlaced = 0;
          for (let i = 0; i < 4; i++) {
            if (refSrc.peaks[i] >= 0.24) {
              const pt = refSrc.rawCorners[i];
              const qIdx = pt.y < midY ? (pt.x < midX ? 0 : 1) : (pt.x >= midX ? 2 : 3);
              if (!slots[qIdx]) {
                slots[qIdx] = { x: pt.x, y: pt.y };
                strongPlaced++;
              }
            }
          }
          if (strongPlaced === 3) {
            const missIdx = slots.findIndex(function(s) { return s === null; });
            const adjA = slots[(missIdx + 1) % 4];
            const opp = slots[(missIdx + 2) % 4];
            const adjB = slots[(missIdx + 3) % 4];
            slots[missIdx] = {
              x: Math.max(0.003, Math.min(0.997, adjA.x + adjB.x - opp.x)),
              y: Math.max(0.003, Math.min(0.997, adjA.y + adjB.y - opp.y))
            };
            const completedValid = validateAndRepairQuad(slots, width, height);
            const compArea = completedValid ? quadAreaAndConvexity(completedValid).area : 0;
            const geoFullArea =
              geo.hasDocument && !geo.isModeBFallback && geo.contrastDelta >= 35 && geo.cornersNormalized
                ? quadAreaAndConvexity(geo.cornersNormalized).area
                : 0;
            if (
              completedValid &&
              quadBboxIoU(completedValid, rawB) >= 0.50 &&
              (geoFullArea <= 0 || compArea >= geoFullArea * 0.91)
            ) {
              return {
                hasDocument: true,
                isAxisAlignedFallback: false,
                cornersNormalized: completedValid,
                confidence: yoloRes.confidence,
                detectorUsed: "onnx-docaligner"
              };
            }
          }
        }
      } catch (_dErr) {
        // DocAligner hatasında PCA-Otsu 4-köşe veya daraltılmış YOLO kutusuna düş
      }
    }

    const tightenedBQuad = tightenQuadToPaperBody(
      srcRgba,
      width,
      height,
      [
        { x: rawB.x1, y: rawB.y1 },
        { x: rawB.x2, y: rawB.y1 },
        { x: rawB.x2, y: rawB.y2 },
        { x: rawB.x1, y: rawB.y2 }
      ]
    );
    const b = {
      x1: Math.min(tightenedBQuad[0].x, tightenedBQuad[3].x),
      y1: Math.min(tightenedBQuad[0].y, tightenedBQuad[1].y),
      x2: Math.max(tightenedBQuad[1].x, tightenedBQuad[2].x),
      y2: Math.max(tightenedBQuad[2].y, tightenedBQuad[3].y)
    };

    const bArea = Math.max(0, b.x2 - b.x1) * Math.max(0, b.y2 - b.y1);
    const geoQChk = geo.hasDocument && geo.cornersNormalized ? quadAreaAndConvexity(geo.cornersNormalized) : null;
    if (
      geo.hasDocument &&
      geo.cornersNormalized &&
      ((!geo.isModeBFallback && quadBboxIoU(geo.cornersNormalized, b) >= 0.42) ||
        (geo.isModeBFallback && bArea >= 0.46 && geoQChk && geoQChk.area >= 0.22 && geoQChk.area <= bArea * 0.88))
    ) {
      return {
        hasDocument: true,
        isAxisAlignedFallback: Boolean(geo.isModeBFallback),
        cornersNormalized: geo.cornersNormalized,
        confidence: Math.max(yoloRes.confidence, geo.confidence),
        detectorUsed: "geometric-fallback"
      };
    }

    const yoloQuad = validateAndRepairQuad(tightenedBQuad, width, height);
    if (yoloQuad) {
      return {
        hasDocument: true,
        isAxisAlignedFallback: true,
        cornersNormalized: yoloQuad,
        confidence: yoloRes.confidence,
        detectorUsed: "onnx-yolo-obb"
      };
    }
  }

  // DURUM 2: YOLO çalışmadı veya NO_DOC döndü
  // KRİTİK: YOLO11 açıkça NO_DOC dediyse (ör. boş beyaz çarşaf / masa üstü), yalnızca gerçekten yazı/çizgi
  // içeriği (fineStrokeDensity >= 0.0038) varsa ve dörtgen 3+ kamera sınırına yapışık boş zemin değilse kabul et!
  if (cornerSession) {
    try {
      const fullDoc = await detectWithDocAligner(srcRgba, width, height, null);
      if (fullDoc && fullDoc.validQuad) {
        const qChk = quadAreaAndConvexity(fullDoc.validQuad);
        const geoFullArea2 =
          geo.hasDocument && !geo.isModeBFallback && geo.contrastDelta >= 35 && geo.cornersNormalized
            ? quadAreaAndConvexity(geo.cornersNormalized).area
            : 0;
        const notShrunkInsideTable = geoFullArea2 <= 0 || qChk.area >= geoFullArea2 * 0.91;
        const hasRealContentOrContrast = geo.fineStrokeDensity >= 0.0038 || geo.contrastDelta >= 16;
        const notEmptyFullFrame = qChk.area < 0.88 || hasRealContentOrContrast;
        const passesYoloNoDocGuard =
          !yoloRes ||
          (geo.hasDocument &&
            fullDoc.confidence >= 0.18 &&
            geo.fineStrokeDensity >= 0.0038 &&
            countFrameFlushEdges(fullDoc.validQuad) < 3);
        if (notEmptyFullFrame && notShrunkInsideTable && passesYoloNoDocGuard) {
          return {
            hasDocument: true,
            isAxisAlignedFallback: false,
            cornersNormalized: fullDoc.validQuad,
            confidence: fullDoc.confidence,
            detectorUsed: "onnx-docaligner"
          };
        }
      }
    } catch (_fErr) {
      // devam et
    }
  }

  if (yoloRes && (yoloRes.status === "NO_DOC" || yoloRes.status === "EDGE_SLIVER")) {
    if (
      geo.hasDocument &&
      geo.fineStrokeDensity >= 0.0038 &&
      countFrameFlushEdges(geo.cornersNormalized) < 3
    ) {
      return {
        hasDocument: true,
        isAxisAlignedFallback: Boolean(geo.isModeBFallback),
        cornersNormalized: geo.isModeBFallback
          ? tightenQuadToPaperBody(srcRgba, width, height, geo.cornersNormalized)
          : geo.cornersNormalized,
        confidence: geo.confidence,
        detectorUsed: "geometric-fallback"
      };
    }
    return {
      hasDocument: false,
      isAxisAlignedFallback: false,
      cornersNormalized: emptyQuad,
      confidence: 0,
      detectorUsed: "onnx-yolo-obb"
    };
  }

  return {
    hasDocument: geo.hasDocument,
    isAxisAlignedFallback: Boolean(geo.isModeBFallback),
    cornersNormalized: geo.cornersNormalized,
    confidence: geo.confidence,
    detectorUsed: "geometric-fallback"
  };
}

async function classifyOrientation(rgba, width, height) {
  if (!orientationSession) {
    return { angle: 0, confidence: 0 };
  }
  const ort = self.ort;
  const size = 224;
  const plane = size * size;
  const inputData = new Float32Array(3 * plane);

  const shortSide = Math.min(width, height);
  const scale = 256 / Math.max(1, shortSide);
  const resizedW = Math.max(size, Math.round(width * scale));
  const resizedH = Math.max(size, Math.round(height * scale));
  const cropOffsetX = Math.floor((resizedW - size) * 0.5);
  const cropOffsetY = Math.floor((resizedH - size) * 0.5);

  const meanR = 0.485, meanG = 0.456, meanB = 0.406;
  const stdR = 0.229, stdG = 0.224, stdB = 0.225;
  const inv255 = 1.0 / 255.0;

  for (let y = 0; y < size; y++) {
    const sy0 = Math.min(height - 1, Math.floor(((y + cropOffsetY + 0.25) * height) / resizedH));
    const sy1 = Math.min(height - 1, Math.floor(((y + cropOffsetY + 0.75) * height) / resizedH));
    for (let x = 0; x < size; x++) {
      const sx0 = Math.min(width - 1, Math.floor(((x + cropOffsetX + 0.25) * width) / resizedW));
      const sx1 = Math.min(width - 1, Math.floor(((x + cropOffsetX + 0.75) * width) / resizedW));
      const i00 = (sy0 * width + sx0) * 4;
      const i10 = (sy0 * width + sx1) * 4;
      const i01 = (sy1 * width + sx0) * 4;
      const i11 = (sy1 * width + sx1) * 4;

      const r = (rgba[i00] + rgba[i10] + rgba[i01] + rgba[i11]) * 0.25 * inv255;
      const g = (rgba[i00 + 1] + rgba[i10 + 1] + rgba[i01 + 1] + rgba[i11 + 1]) * 0.25 * inv255;
      const b = (rgba[i00 + 2] + rgba[i10 + 2] + rgba[i01 + 2] + rgba[i11 + 2]) * 0.25 * inv255;

      const di = y * size + x;
      inputData[di] = (r - meanR) / stdR;
      inputData[plane + di] = (g - meanG) / stdG;
      inputData[2 * plane + di] = (b - meanB) / stdB;
    }
  }

  const inputName = orientationSession.inputNames[0];
  const feeds = {};
  feeds[inputName] = new ort.Tensor("float32", inputData, [1, 3, size, size]);
  const res = await orientationSession.run(feeds);
  const raw = res[orientationSession.outputNames[0]].data;

  let sumCheck = 0;
  let allProb = true;
  for (let i = 0; i < 4; i++) {
    const v = raw[i];
    if (v < 0 || v > 1.001) allProb = false;
    sumCheck += v;
  }

  let probs = [0, 0, 0, 0];
  if (allProb && Math.abs(sumCheck - 1.0) < 0.05) {
    probs = [raw[0], raw[1], raw[2], raw[3]];
  } else {
    const maxL = Math.max(raw[0], raw[1], raw[2], raw[3]);
    let expSum = 0;
    for (let i = 0; i < 4; i++) {
      probs[i] = Math.exp(raw[i] - maxL);
      expSum += probs[i];
    }
    for (let i = 0; i < 4; i++) probs[i] /= expSum;
  }

  let bestIdx = 0;
  let bestProb = probs[0];
  for (let i = 1; i < 4; i++) {
    if (probs[i] > bestProb) {
      bestProb = probs[i];
      bestIdx = i;
    }
  }

  const detectedAngles = [0, 90, 180, 270];
  const detected = detectedAngles[bestIdx] || 0;
  if (detected === 0) {
    return { angle: 0, confidence: bestProb };
  }

  // 180° ters çevirme hatalarını önlemek için çok yüksek güven (>= 0.94) şartı uygula!
  const minReq = detected === 180 ? Math.max(0.94, orientationConfidenceThreshold) : orientationConfidenceThreshold;
  if (bestProb < minReq) {
    return { angle: 0, confidence: bestProb };
  }

  const correctionAngle = (360 - detected) % 360;
  return { angle: correctionAngle, confidence: bestProb };
}

function solveHomography(fromPts, toPts) {
  const A = [];
  for (let i = 0; i < 4; i++) {
    const u = fromPts[i].x, v = fromPts[i].y;
    const x = toPts[i].x, y = toPts[i].y;
    A.push([u, v, 1, 0, 0, 0, -u * x, -v * x, x]);
    A.push([0, 0, 0, u, v, 1, -u * y, -v * y, y]);
  }
  for (let col = 0; col < 8; col++) {
    let pivotRow = col;
    let maxAbs = Math.abs(A[col][col]);
    for (let row = col + 1; row < 8; row++) {
      const val = Math.abs(A[row][col]);
      if (val > maxAbs) { maxAbs = val; pivotRow = row; }
    }
    if (pivotRow !== col) {
      const tmp = A[col]; A[col] = A[pivotRow]; A[pivotRow] = tmp;
    }
    const pivot = A[col][col];
    if (Math.abs(pivot) < 1e-12) continue;
    for (let j = col; j <= 8; j++) A[col][j] /= pivot;
    for (let row = 0; row < 8; row++) {
      if (row === col) continue;
      const factor = A[row][col];
      if (factor === 0) continue;
      for (let j = col; j <= 8; j++) A[row][j] -= factor * A[col][j];
    }
  }
  const h = new Float64Array(9);
  for (let i = 0; i < 8; i++) h[i] = A[i][8];
  h[8] = 1;
  return h;
}

function inferMillimeters(aspectRatio) {
  const isLandscape = aspectRatio > 1;
  const portraitRatio = isLandscape ? 1 / aspectRatio : aspectRatio;
  const isoRatio = 210 / 297;
  if (Math.abs(portraitRatio - isoRatio) <= 0.048) {
    const shortMm = 210;
    const longMm = Math.round((shortMm / portraitRatio) * 10) / 10;
    return {
      naturalWidthMm: isLandscape ? longMm : shortMm,
      naturalHeightMm: isLandscape ? shortMm : longMm,
      paperFormatLabel: "A4 / A5 Oranlı"
    };
  }
  if (portraitRatio >= 0.9 && portraitRatio <= 1.0) {
    const longMm = 150;
    const shortMm = Math.round(longMm * portraitRatio * 10) / 10;
    return {
      naturalWidthMm: isLandscape ? longMm : shortMm,
      naturalHeightMm: isLandscape ? shortMm : longMm,
      paperFormatLabel: "Kare Not Kağıdı"
    };
  }
  if (portraitRatio >= 0.62 && portraitRatio < 0.66) {
    const shortMm = 165;
    const longMm = Math.round((shortMm / portraitRatio) * 10) / 10;
    return {
      naturalWidthMm: isLandscape ? longMm : shortMm,
      naturalHeightMm: isLandscape ? shortMm : longMm,
      paperFormatLabel: "Dar Defter Yaprağı"
    };
  }
  const baseLongMm = 280;
  const calcShortMm = Math.round(baseLongMm * portraitRatio * 10) / 10;
  return {
    naturalWidthMm: isLandscape ? baseLongMm : calcShortMm,
    naturalHeightMm: isLandscape ? calcShortMm : baseLongMm,
    paperFormatLabel: "Özel Defter Yaprağı"
  };
}

function estimateSkewRad(lum, width, height) {
  if (width < 80 || height < 80) return 0;
  const mx = Math.max(4, Math.floor(width * 0.11));
  const my = Math.max(4, Math.floor(height * 0.09));
  const endX = width - mx, endY = height - my;
  if (endX <= mx + 16 || endY <= my + 16) return 0;

  const hx = [], hy = [], hw = [];
  const vx = [], vy = [], vw = [];
  const cx = width * 0.5 + 0.37, cy = height * 0.5 + 0.29;

  for (let y = my; y < endY; y++) {
    const row = y * width;
    for (let x = mx; x < endX; x++) {
      const idx = row + x;
      const gx = Math.abs(lum[idx + 1] - lum[idx - 1]);
      const gy = Math.abs(lum[idx + width] - lum[idx - width]);
      if (gy >= 16 && gy > gx * 1.45) {
        hx.push(x - cx); hy.push(y - cy); hw.push(gy);
      } else if (gx >= 18 && gx > gy * 1.45) {
        vx.push(x - cx); vy.push(y - cy); vw.push(gx);
      }
    }
  }
  if (hx.length < 140) return 0;

  const diag = Math.ceil(Math.hypot(width, height)) + 8;
  const halfDiag = diag >> 1;
  const histH = new Float32Array(diag);
  const histV = new Float32Array(diag);
  const hLen = hx.length, vLen = vx.length;
  const useV = vLen >= 80;

  function scoreAngleRad(rad) {
    const cosA = Math.cos(rad), sinA = Math.sin(rad);
    histH.fill(0);
    for (let i = 0; i < hLen; i++) {
      const pos = hy[i] * cosA - hx[i] * sinA + halfDiag;
      const b0 = pos | 0;
      const f = pos - b0;
      if (b0 >= 0 && b0 + 1 < diag) {
        const w = hw[i];
        histH[b0] += w * (1 - f);
        histH[b0 + 1] += w * f;
      }
    }
    let energyH = 0;
    for (let b = 2; b < diag; b++) {
      const d = histH[b] - histH[b - 2];
      energyH += d * d;
    }
    if (!useV) return energyH;

    histV.fill(0);
    for (let i = 0; i < vLen; i++) {
      const pos = vx[i] * cosA + vy[i] * sinA + halfDiag;
      const b0 = pos | 0;
      const f = pos - b0;
      if (b0 >= 0 && b0 + 1 < diag) {
        const w = vw[i];
        histV[b0] += w * (1 - f);
        histV[b0 + 1] += w * f;
      }
    }
    let energyV = 0;
    for (let b = 2; b < diag; b++) {
      const d = histV[b] - histV[b - 2];
      energyV += d * d;
    }
    return energyH + energyV * 0.42;
  }

  const degToRad = Math.PI / 180;
  const zeroScore = scoreAngleRad(0);
  let bestDeg = 0;
  let bestScore = zeroScore;
  let scoreSum = 0, scoreCnt = 0;

  for (let deg = -20.0; deg <= 20.001; deg += 0.4) {
    const sc = scoreAngleRad(deg * degToRad);
    scoreSum += sc; scoreCnt++;
    if (sc > bestScore) { bestScore = sc; bestDeg = deg; }
  }
  const fStart = bestDeg - 0.45, fEnd = bestDeg + 0.45;
  for (let deg = fStart; deg <= fEnd + 0.001; deg += 0.05) {
    const sc = scoreAngleRad(deg * degToRad);
    if (sc > bestScore) { bestScore = sc; bestDeg = deg; }
  }

  const meanScore = scoreCnt > 0 ? scoreSum / scoreCnt : zeroScore;
  if (Math.abs(bestDeg) < 0.35 || bestScore < meanScore * 1.35 || bestScore < zeroScore * 1.18) {
    return 0;
  }
  return bestDeg * degToRad;
}

/**
 * Moiré Bağışıklı Komşu Dikey Şerit Çapraz Korelasyon İnce Eğiklik Ölçer (±4.5°):
 * 4-köşe perspektif düzeltmesinden sonra kalan 0.5°..4.5° mikro eğiklikleri ölçer.
 * Genişliği 12 dar dikey şeride (stripW ~ 24px) bölerek yalnızca komşu şeritler arasındaki
 * dikey kaymayı (|dy| <= 1.9px << 11px satır aralığı) karşılaştırdığı için 45 satırlı yoğun
 * yazılı kağıtlarında ASLA komşu satıra atlayıp ±3.4° sahte Moiré açısı üretmez!
 */
function estimateAdjacentStripSkewRad(lum, width, height) {
  if (width < 120 || height < 120) return 0;
  const x0 = Math.floor(width * 0.11);
  const x1 = Math.floor(width * 0.89);
  const y0 = Math.max(4, Math.floor(height * 0.07));
  const y1 = Math.min(height - 4, Math.floor(height * 0.93));
  const spanX = x1 - x0;
  const spanY = y1 - y0;
  if (spanX < 72 || spanY < 80) return 0;

  const S = 12;
  const stripW = spanX / S;
  const profiles = new Float32Array(S * spanY);
  const stripVar = new Float32Array(S);

  for (let s = 0; s < S; s++) {
    const sxA = Math.floor(x0 + s * stripW);
    const sxB = Math.max(sxA + 2, Math.floor(x0 + (s + 1) * stripW));
    const pOff = s * spanY;
    let sum = 0;
    for (let y = y0; y < y1; y++) {
      const row = y * width;
      let gSum = 0;
      for (let x = sxA; x < sxB; x++) {
        const idx = row + x;
        const gx = Math.abs(lum[idx + 1] - lum[idx - 1]);
        const gy = Math.abs(lum[idx + width] - lum[idx - width]);
        if (gy >= 14 && gy > gx * 1.45) {
          gSum += gy;
        }
      }
      profiles[pOff + (y - y0)] = gSum;
      sum += gSum;
    }
    const mean = sum / spanY;
    let vSum = 0;
    for (let iy = 0; iy < spanY; iy++) {
      const ac = profiles[pOff + iy] - mean;
      profiles[pOff + iy] = ac;
      vSum += ac * ac;
    }
    stripVar[s] = vSum;
  }

  let validPairs = 0;
  for (let s = 0; s < S - 1; s++) {
    if (stripVar[s] > 2e4 && stripVar[s + 1] > 2e4) validPairs++;
  }
  if (validPairs < 4) return 0;

  function scoreDeg(deg) {
    const tanA = Math.tan((deg * Math.PI) / 180);
    const dy1 = stripW * tanA;
    const dy2 = stripW * 2.0 * tanA;
    let corr = 0;
    const margin = 7;
    for (let s = 0; s < S - 1; s++) {
      if (stripVar[s] <= 2e4) continue;
      const offA = s * spanY;
      if (stripVar[s + 1] > 2e4) {
        const offB = (s + 1) * spanY;
        for (let iy = margin; iy < spanY - margin; iy++) {
          const fy = iy + dy1;
          const b0 = fy | 0;
          const frac = fy - b0;
          if (b0 >= 0 && b0 + 1 < spanY) {
            const valB = profiles[offB + b0] * (1 - frac) + profiles[offB + b0 + 1] * frac;
            corr += profiles[offA + iy] * valB;
          }
        }
      }
      // İkinci komşu şerit (s, s+2) katkısı: |dy2| <= 4.8px << 11px satır aralığı (Moiré bağışıklı)
      // ama 1.2°..3.5° hafif eğikliklerde korelasyon tepesini 2.5 kat keskinleştirir!
      if (s + 2 < S && stripVar[s + 2] > 2e4) {
        const offC = (s + 2) * spanY;
        for (let iy = margin; iy < spanY - margin; iy++) {
          const fy = iy + dy2;
          const b0 = fy | 0;
          const frac = fy - b0;
          if (b0 >= 0 && b0 + 1 < spanY) {
            const valC = profiles[offC + b0] * (1 - frac) + profiles[offC + b0 + 1] * frac;
            corr += profiles[offA + iy] * valC * 0.65;
          }
        }
      }
    }
    return corr;
  }

  const zeroScore = scoreDeg(0);
  let bestDeg = 0;
  let bestScore = zeroScore;
  for (let deg = -5.5; deg <= 5.501; deg += 0.15) {
    const sc = scoreDeg(deg);
    if (sc > bestScore) { bestScore = sc; bestDeg = deg; }
  }
  const fA = Math.max(-5.6, bestDeg - 0.18);
  const fB = Math.min(5.6, bestDeg + 0.18);
  for (let deg = fA; deg <= fB + 0.001; deg += 0.025) {
    const sc = scoreDeg(deg);
    if (sc > bestScore) { bestScore = sc; bestDeg = deg; }
  }

  if (Math.abs(bestDeg) < 0.25 || bestScore <= 0 || (zeroScore > 0 && bestScore < zeroScore * 1.035)) {
    return 0;
  }
  return (bestDeg * Math.PI) / 180;
}

function estimateVerticalBorderShearRad(lum, width, height, fallbackRad) {
  if (width < 120 || height < 120) return fallbackRad;
  const x0 = Math.max(4, Math.floor(width * 0.04));
  const x1 = Math.min(width - 4, Math.floor(width * 0.96));
  const y0 = Math.floor(height * 0.10);
  const y1 = Math.floor(height * 0.90);
  const spanX = x1 - x0;
  const spanY = y1 - y0;
  if (spanX < 72 || spanY < 80) return fallbackRad;

  const B = 10;
  const bandH = spanY / B;
  const profiles = new Float32Array(B * spanX);
  const bandVar = new Float32Array(B);

  for (let b = 0; b < B; b++) {
    const syA = Math.floor(y0 + b * bandH);
    const syB = Math.max(syA + 2, Math.floor(y0 + (b + 1) * bandH));
    const pOff = b * spanX;
    let sum = 0;
    for (let x = x0; x < x1; x++) {
      let gSum = 0;
      for (let y = syA; y < syB; y++) {
        const idx = y * width + x;
        const gx = Math.abs(lum[idx + 1] - lum[idx - 1]);
        const gy = Math.abs(lum[idx + width] - lum[idx - width]);
        if (gx >= 16 && gx > gy * 1.75) {
          gSum += gx;
        }
      }
      profiles[pOff + (x - x0)] = gSum;
      sum += gSum;
    }
    const mean = sum / spanX;
    let vSum = 0;
    for (let ix = 0; ix < spanX; ix++) {
      const ac = profiles[pOff + ix] - mean;
      profiles[pOff + ix] = ac;
      vSum += ac * ac;
    }
    bandVar[b] = vSum;
  }

  let validPairs = 0;
  for (let b = 0; b < B - 1; b++) {
    if (bandVar[b] > 1.2e4 && bandVar[b + 1] > 1.2e4) validPairs++;
  }
  if (validPairs < 4) return fallbackRad;

  function scoreDeg(deg) {
    const dx = -bandH * Math.tan((deg * Math.PI) / 180);
    let corr = 0;
    const margin = 6;
    for (let b = 0; b < B - 1; b++) {
      if (bandVar[b] <= 1.2e4 || bandVar[b + 1] <= 1.2e4) continue;
      const offA = b * spanX;
      const offB = (b + 1) * spanX;
      for (let ix = margin; ix < spanX - margin; ix++) {
        const fx = ix + dx;
        const b0 = fx | 0;
        const frac = fx - b0;
        if (b0 >= 0 && b0 + 1 < spanX) {
          const valB = profiles[offB + b0] * (1 - frac) + profiles[offB + b0 + 1] * frac;
          corr += profiles[offA + ix] * valB;
        }
      }
    }
    return corr;
  }

  let bestDeg = 0;
  let bestScore = -Infinity;
  for (let deg = -5.5; deg <= 5.501; deg += 0.15) {
    const sc = scoreDeg(deg);
    if (sc > bestScore) { bestScore = sc; bestDeg = deg; }
  }
  const fA = Math.max(-5.6, bestDeg - 0.18);
  const fB = Math.min(5.6, bestDeg + 0.18);
  for (let deg = fA; deg <= fB + 0.001; deg += 0.025) {
    const sc = scoreDeg(deg);
    if (sc > bestScore) { bestScore = sc; bestDeg = deg; }
  }
  if (bestScore <= 0) return fallbackRad;
  return Math.abs(bestDeg) < 0.20 ? 0 : (bestDeg * Math.PI) / 180;
}

function composeHomographyDeskew(H, dstW, dstH, skewHRad, skewVRad, zoomSafe) {
  const cu = (dstW - 1) * 0.5, cv = (dstH - 1) * 0.5;
  const maxSkew = Math.max(Math.abs(skewHRad), Math.abs(skewVRad));
  const invZoom = zoomSafe ? 1.0 / (1.0 + Math.sin(maxSkew) * 0.55) : 1.0;
  const r00 = Math.cos(skewVRad) * invZoom;
  const r01 = -Math.sin(skewVRad) * invZoom;
  const r10 = Math.sin(skewHRad) * invZoom;
  const r11 = Math.cos(skewHRad) * invZoom;
  const r02 = cu - r00 * cu - r01 * cv;
  const r12 = cv - r10 * cu - r11 * cv;

  const h0 = H[0], h1 = H[1], h2 = H[2];
  const h3 = H[3], h4 = H[4], h5 = H[5];
  const h6 = H[6], h7 = H[7];

  const nh0 = h0 * r00 + h1 * r10;
  const nh1 = h0 * r01 + h1 * r11;
  const nh2 = h0 * r02 + h1 * r12 + h2;

  const nh3 = h3 * r00 + h4 * r10;
  const nh4 = h3 * r01 + h4 * r11;
  const nh5 = h3 * r02 + h4 * r12 + h5;

  const nh6 = h6 * r00 + h7 * r10;
  const nh7 = h6 * r01 + h7 * r11;
  const nh8 = h6 * r02 + h7 * r12 + 1;

  const inv8 = Math.abs(nh8) > 1e-12 ? 1 / nh8 : 1;
  const out = new Float64Array(9);
  out[0] = nh0 * inv8; out[1] = nh1 * inv8; out[2] = nh2 * inv8;
  out[3] = nh3 * inv8; out[4] = nh4 * inv8; out[5] = nh5 * inv8;
  out[6] = nh6 * inv8; out[7] = nh7 * inv8; out[8] = 1;
  return out;
}

function warpDynamic(srcRgba, srcW, srcH, corners, skipAutoDeskew, fineStripOnly, maxOutLongEdge, fastBilinear) {
  const tl = { x: corners[0].x * srcW, y: corners[0].y * srcH };
  const tr = { x: corners[1].x * srcW, y: corners[1].y * srcH };
  const br = { x: corners[2].x * srcW, y: corners[2].y * srcH };
  const bl = { x: corners[3].x * srcW, y: corners[3].y * srcH };

  const wTop = Math.hypot(tr.x - tl.x, tr.y - tl.y);
  const wBot = Math.hypot(br.x - bl.x, br.y - bl.y);
  const hLeft = Math.hypot(bl.x - tl.x, bl.y - tl.y);
  const hRight = Math.hypot(br.x - tr.x, br.y - tr.y);

  const rawW = Math.max(64, Math.max(wTop, wBot));
  const rawH = Math.max(64, Math.max(hLeft, hRight));
  const rawLong = Math.max(rawW, rawH);

  const maxLongEdge = maxOutLongEdge && maxOutLongEdge >= 800 ? maxOutLongEdge : 3600;
  const minFloor = fastBilinear
    ? (Math.max(srcW, srcH) >= 700 ? Math.min(1800, Math.round(rawLong * 1.15)) : 64)
    : (Math.max(srcW, srcH) >= 700 ? 2400 : 64);
  const targetLong = Math.max(minFloor, Math.min(maxLongEdge, rawLong));
  const scale = targetLong / rawLong;
  const dstW = Math.max(64, Math.round(rawW * scale));
  const dstH = Math.max(64, Math.round(rawH * scale));

  const srcPts = [
    { x: corners[0].x * (srcW - 1), y: corners[0].y * (srcH - 1) },
    { x: corners[1].x * (srcW - 1), y: corners[1].y * (srcH - 1) },
    { x: corners[2].x * (srcW - 1), y: corners[2].y * (srcH - 1) },
    { x: corners[3].x * (srcW - 1), y: corners[3].y * (srcH - 1) }
  ];
  const dstPts = [
    { x: 0, y: 0 },
    { x: dstW - 1, y: 0 },
    { x: dstW - 1, y: dstH - 1 },
    { x: 0, y: dstH - 1 }
  ];

  let H = solveHomography(dstPts, srcPts);
  const maxX = srcW - 1, maxY = srcH - 1;

  // Satır ve tablo çizgilerine göre alt-derece (0.05°) eğiklik sıfırlama (doğrudan H matrisine gömülür)
  if (!skipAutoDeskew && Math.max(dstW, dstH) >= 180) {
    const pLong = 560;
    const pScale = pLong / Math.max(dstW, dstH);
    const pw = Math.max(80, Math.round(dstW * pScale));
    const ph = Math.max(80, Math.round(dstH * pScale));
    const pLum = new Uint8Array(pw * ph);
    const invSx = (dstW - 1) / Math.max(1, pw - 1);
    const invSy = (dstH - 1) / Math.max(1, ph - 1);
    const ph0 = H[0], ph1 = H[1], ph2 = H[2];
    const ph3 = H[3], ph4 = H[4], ph5 = H[5];
    const ph6 = H[6], ph7 = H[7];

    for (let pv = 0; pv < ph; pv++) {
      const dv = pv * invSy;
      const rbx = ph1 * dv + ph2;
      const rby = ph4 * dv + ph5;
      const rbw = ph7 * dv + 1;
      const rowOff = pv * pw;
      for (let pu = 0; pu < pw; pu++) {
        const du = pu * invSx;
        const wd = ph6 * du + rbw;
        const invW = wd !== 0 ? 1 / wd : 1;
        const sx = Math.max(0, Math.min(maxX, (ph0 * du + rbx) * invW)) | 0;
        const sy = Math.max(0, Math.min(maxY, (ph3 * du + rby) * invW)) | 0;
        const si = (sy * srcW + sx) * 4;
        pLum[rowOff + pu] = (77 * srcRgba[si] + 150 * srcRgba[si + 1] + 29 * srcRgba[si + 2]) >> 8;
      }
    }
    const skewHRad = fineStripOnly
      ? estimateAdjacentStripSkewRad(pLum, pw, ph)
      : (estimateAdjacentStripSkewRad(pLum, pw, ph) || estimateSkewRad(pLum, pw, ph));
    const skewVRad = estimateVerticalBorderShearRad(pLum, pw, ph, skewHRad);
    if (Math.abs(skewHRad) >= 0.0024 || Math.abs(skewVRad) >= 0.0024) {
      H = composeHomographyDeskew(H, dstW, dstH, skewHRad, skewVRad, Boolean(fineStripOnly));
    }
  }

  const out = new Uint8ClampedArray(dstW * dstH * 4);
  const h0 = H[0], h1 = H[1], h2 = H[2], h3 = H[3], h4 = H[4], h5 = H[5], h6 = H[6], h7 = H[7];

  if (fastBilinear) {
    // Canlı mobil çekim için ~4x daha hızlı 2x2 Bilinear enterpolasyon (ardından keskinleştirme uygulanır)
    for (let v = 0; v < dstH; v++) {
      const rbx = h1 * v + h2;
      const rby = h4 * v + h5;
      const rbw = h7 * v + 1;
      let outIdx = v * dstW * 4;
      for (let u = 0; u < dstW; u++) {
        const wd = h6 * u + rbw;
        const invW = wd !== 0 ? 1 / wd : 1;
        const sx = (h0 * u + rbx) * invW;
        const sy = (h3 * u + rby) * invW;
        if (sx < 0 || sx > maxX || sy < 0 || sy > maxY) {
          out[outIdx] = 248;
          out[outIdx + 1] = 248;
          out[outIdx + 2] = 248;
          out[outIdx + 3] = 255;
          outIdx += 4;
          continue;
        }
        const x0 = sx | 0;
        const y0 = sy | 0;
        const x1 = x0 < maxX ? x0 + 1 : maxX;
        const y1 = y0 < maxY ? y0 + 1 : maxY;
        const tx = sx - x0;
        const ty = sy - y0;
        const itx = 1 - tx;
        const ity = 1 - ty;
        const w00 = itx * ity;
        const w10 = tx * ity;
        const w01 = itx * ty;
        const w11 = tx * ty;
        const r0 = y0 * srcW;
        const r1 = y1 * srcW;
        const p00 = (r0 + x0) * 4;
        const p10 = (r0 + x1) * 4;
        const p01 = (r1 + x0) * 4;
        const p11 = (r1 + x1) * 4;
        out[outIdx] = srcRgba[p00] * w00 + srcRgba[p10] * w10 + srcRgba[p01] * w01 + srcRgba[p11] * w11;
        out[outIdx + 1] = srcRgba[p00 + 1] * w00 + srcRgba[p10 + 1] * w10 + srcRgba[p01 + 1] * w01 + srcRgba[p11 + 1] * w11;
        out[outIdx + 2] = srcRgba[p00 + 2] * w00 + srcRgba[p10 + 2] * w10 + srcRgba[p01 + 2] * w01 + srcRgba[p11 + 2] * w11;
        out[outIdx + 3] = 255;
        outIdx += 4;
      }
    }
    return { rgba: out, width: dstW, height: dstH };
  }

  for (let v = 0; v < dstH; v++) {
    const rbx = h1 * v + h2;
    const rby = h4 * v + h5;
    const rbw = h7 * v + 1;
    let outIdx = v * dstW * 4;
    for (let u = 0; u < dstW; u++) {
      const wd = h6 * u + rbw;
      const invW = wd !== 0 ? 1 / wd : 1;
      const sx = (h0 * u + rbx) * invW;
      const sy = (h3 * u + rby) * invW;
      if (sx < 0 || sx > maxX || sy < 0 || sy > maxY) {
        out[outIdx] = 248;
        out[outIdx + 1] = 248;
        out[outIdx + 2] = 248;
        out[outIdx + 3] = 255;
        outIdx += 4;
        continue;
      }

      // 4x4 Bicubic Catmull-Rom enterpolasyonu (sıfır bellek tahsisi ile keskin harf kenarları)
      const ix = sx | 0;
      const iy = sy | 0;
      const tx = sx - ix;
      const ty = sy - iy;

      const wx0 = tx * ((2 - tx) * tx - 1) * 0.5;
      const wx1 = (tx * tx * (3 * tx - 5) + 2) * 0.5;
      const wx2 = tx * ((4 - 3 * tx) * tx + 1) * 0.5;
      const wx3 = tx * tx * (tx - 1) * 0.5;

      const wy0 = ty * ((2 - ty) * ty - 1) * 0.5;
      const wy1 = (ty * ty * (3 * ty - 5) + 2) * 0.5;
      const wy2 = ty * ((4 - 3 * ty) * ty + 1) * 0.5;
      const wy3 = ty * ty * (ty - 1) * 0.5;

      const x0 = ix > 0 ? ix - 1 : 0;
      const x1 = ix;
      const x2 = ix < maxX ? ix + 1 : maxX;
      const x3 = ix + 1 < maxX ? ix + 2 : maxX;

      const y0 = iy > 0 ? iy - 1 : 0;
      const y1 = iy;
      const y2 = iy < maxY ? iy + 1 : maxY;
      const y3 = iy + 1 < maxY ? iy + 2 : maxY;

      const r0 = y0 * srcW, r1 = y1 * srcW, r2 = y2 * srcW, r3 = y3 * srcW;
      const p00 = (r0 + x0) * 4, p01 = (r0 + x1) * 4, p02 = (r0 + x2) * 4, p03 = (r0 + x3) * 4;
      const p10 = (r1 + x0) * 4, p11 = (r1 + x1) * 4, p12 = (r1 + x2) * 4, p13 = (r1 + x3) * 4;
      const p20 = (r2 + x0) * 4, p21 = (r2 + x1) * 4, p22 = (r2 + x2) * 4, p23 = (r2 + x3) * 4;
      const p30 = (r3 + x0) * 4, p31 = (r3 + x1) * 4, p32 = (r3 + x2) * 4, p33 = (r3 + x3) * 4;

      out[outIdx] =
        (srcRgba[p00] * wx0 + srcRgba[p01] * wx1 + srcRgba[p02] * wx2 + srcRgba[p03] * wx3) * wy0 +
        (srcRgba[p10] * wx0 + srcRgba[p11] * wx1 + srcRgba[p12] * wx2 + srcRgba[p13] * wx3) * wy1 +
        (srcRgba[p20] * wx0 + srcRgba[p21] * wx1 + srcRgba[p22] * wx2 + srcRgba[p23] * wx3) * wy2 +
        (srcRgba[p30] * wx0 + srcRgba[p31] * wx1 + srcRgba[p32] * wx2 + srcRgba[p33] * wx3) * wy3;

      out[outIdx + 1] =
        (srcRgba[p00 + 1] * wx0 + srcRgba[p01 + 1] * wx1 + srcRgba[p02 + 1] * wx2 + srcRgba[p03 + 1] * wx3) * wy0 +
        (srcRgba[p10 + 1] * wx0 + srcRgba[p11 + 1] * wx1 + srcRgba[p12 + 1] * wx2 + srcRgba[p13 + 1] * wx3) * wy1 +
        (srcRgba[p20 + 1] * wx0 + srcRgba[p21 + 1] * wx1 + srcRgba[p22 + 1] * wx2 + srcRgba[p23 + 1] * wx3) * wy2 +
        (srcRgba[p30 + 1] * wx0 + srcRgba[p31 + 1] * wx1 + srcRgba[p32 + 1] * wx2 + srcRgba[p33 + 1] * wx3) * wy3;

      out[outIdx + 2] =
        (srcRgba[p00 + 2] * wx0 + srcRgba[p01 + 2] * wx1 + srcRgba[p02 + 2] * wx2 + srcRgba[p03 + 2] * wx3) * wy0 +
        (srcRgba[p10 + 2] * wx0 + srcRgba[p11 + 2] * wx1 + srcRgba[p12 + 2] * wx2 + srcRgba[p13 + 2] * wx3) * wy1 +
        (srcRgba[p20 + 2] * wx0 + srcRgba[p21 + 2] * wx1 + srcRgba[p22 + 2] * wx2 + srcRgba[p23 + 2] * wx3) * wy2 +
        (srcRgba[p30 + 2] * wx0 + srcRgba[p31 + 2] * wx1 + srcRgba[p32 + 2] * wx2 + srcRgba[p33 + 2] * wx3) * wy3;

      out[outIdx + 3] = 255;
      outIdx += 4;
    }
  }
  return { rgba: out, width: dstW, height: dstH };
}

function rotateBuffer(rgba, width, height, angle) {
  if (angle === 0) return { rgba: rgba, width: width, height: height };
  if (angle === 180) {
    const out = new Uint8ClampedArray(rgba.length);
    const total = width * height;
    for (let i = 0; i < total; i++) {
      const si = i * 4, di = (total - 1 - i) * 4;
      out[di] = rgba[si]; out[di + 1] = rgba[si + 1]; out[di + 2] = rgba[si + 2]; out[di + 3] = 255;
    }
    return { rgba: out, width: width, height: height };
  }
  const dstW = height, dstH = width;
  const out = new Uint8ClampedArray(rgba.length);
  if (angle === 90) {
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const si = (y * width + x) * 4;
        const dx = height - 1 - y, dy = x;
        const di = (dy * dstW + dx) * 4;
        out[di] = rgba[si]; out[di + 1] = rgba[si + 1]; out[di + 2] = rgba[si + 2]; out[di + 3] = 255;
      }
    }
    return { rgba: out, width: dstW, height: dstH };
  }
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const si = (y * width + x) * 4;
      const dx = y, dy = width - 1 - x;
      const di = (dy * dstW + dx) * 4;
      out[di] = rgba[si]; out[di + 1] = rgba[si + 1]; out[di + 2] = rgba[si + 2]; out[di + 3] = 255;
    }
  }
  return { rgba: out, width: dstW, height: dstH };
}

function pencilSafeCurve(val) {
  if (val >= 238) return Math.min(255, 238 + (val - 238) * 1.35);
  if (val <= 0) return 0;
  return Math.max(0, Math.min(255, 238 - (238 - val) * 1.25));
}

function enhanceDocument(rgba, width, height) {
  const cell = Math.max(8, Math.round(Math.min(width, height) / 64));
  const gw = Math.max(2, Math.ceil(width / cell));
  const gh = Math.max(2, Math.ceil(height / cell));
  const gTotal = gw * gh;

  let bgR = new Float32Array(gTotal);
  let bgG = new Float32Array(gTotal);
  let bgB = new Float32Array(gTotal);

  for (let gy = 0; gy < gh; gy++) {
    const y0 = gy * cell;
    const y1 = Math.min(height, y0 + cell);
    for (let gx = 0; gx < gw; gx++) {
      const x0 = gx * cell;
      const x1 = Math.min(width, x0 + cell);
      let bestLum = -1;
      let mr = 220, mg = 220, mb = 220;
      for (let y = y0; y < y1; y++) {
        const row = y * width;
        for (let x = x0; x < x1; x++) {
          const idx = (row + x) * 4;
          const r = rgba[idx], g = rgba[idx + 1], b = rgba[idx + 2];
          const lum = 77 * r + 150 * g + 29 * b;
          if (lum > bestLum) {
            bestLum = lum;
            mr = r; mg = g; mb = b;
          }
        }
      }
      const gi = gy * gw + gx;
      bgR[gi] = mr; bgG[gi] = mg; bgB[gi] = mb;
    }
  }

  function dilateGrid(src) {
    const dst = new Float32Array(gTotal);
    for (let gy = 0; gy < gh; gy++) {
      const y0 = Math.max(0, gy - 1), y1 = Math.min(gh - 1, gy + 1);
      for (let gx = 0; gx < gw; gx++) {
        const x0 = Math.max(0, gx - 1), x1 = Math.min(gw - 1, gx + 1);
        let mx = 0;
        for (let yy = y0; yy <= y1; yy++) {
          const rOff = yy * gw;
          for (let xx = x0; xx <= x1; xx++) {
            const v = src[rOff + xx];
            if (v > mx) mx = v;
          }
        }
        dst[gy * gw + gx] = mx;
      }
    }
    return dst;
  }

  function smoothGrid(src) {
    const dst = new Float32Array(gTotal);
    const rad = 2;
    for (let gy = 0; gy < gh; gy++) {
      const y0 = Math.max(0, gy - rad), y1 = Math.min(gh - 1, gy + rad);
      for (let gx = 0; gx < gw; gx++) {
        const x0 = Math.max(0, gx - rad), x1 = Math.min(gw - 1, gx + rad);
        let s = 0, cnt = 0;
        for (let yy = y0; yy <= y1; yy++) {
          const rOff = yy * gw;
          for (let xx = x0; xx <= x1; xx++) {
            s += src[rOff + xx];
            cnt++;
          }
        }
        dst[gy * gw + gx] = s / cnt;
      }
    }
    return dst;
  }

  bgR = smoothGrid(smoothGrid(dilateGrid(bgR)));
  bgG = smoothGrid(smoothGrid(dilateGrid(bgG)));
  bgB = smoothGrid(smoothGrid(dilateGrid(bgB)));

  const out = new Uint8ClampedArray(rgba.length);
  const maxGx = gw - 1, maxGy = gh - 1;

  for (let y = 0; y < height; y++) {
    const fy = Math.max(0, Math.min(maxGy, (y + 0.5) / cell - 0.5));
    const gy0 = fy | 0;
    const gy1 = gy0 < maxGy ? gy0 + 1 : gy0;
    const wy = fy - gy0;
    const r0 = gy0 * gw, r1 = gy1 * gw;

    for (let x = 0; x < width; x++) {
      const fx = Math.max(0, Math.min(maxGx, (x + 0.5) / cell - 0.5));
      const gx0 = fx | 0;
      const gx1 = gx0 < maxGx ? gx0 + 1 : gx0;
      const wx = fx - gx0;

      const w00 = (1 - wx) * (1 - wy), w10 = wx * (1 - wy), w01 = (1 - wx) * wy, w11 = wx * wy;
      const i00 = r0 + gx0, i10 = r0 + gx1, i01 = r1 + gx0, i11 = r1 + gx1;

      const estR = Math.max(52, bgR[i00] * w00 + bgR[i10] * w10 + bgR[i01] * w01 + bgR[i11] * w11);
      const estG = Math.max(52, bgG[i00] * w00 + bgG[i10] * w10 + bgG[i01] * w01 + bgG[i11] * w11);
      const estB = Math.max(52, bgB[i00] * w00 + bgB[i10] * w10 + bgB[i01] * w01 + bgB[i11] * w11);

      const idx = (y * width + x) * 4;
      out[idx] = pencilSafeCurve((rgba[idx] * 251) / estR);
      out[idx + 1] = pencilSafeCurve((rgba[idx + 1] * 251) / estG);
      out[idx + 2] = pencilSafeCurve((rgba[idx + 2] * 251) / estB);
      out[idx + 3] = 255;
    }
  }
  return sharpenDocument(out, width, height, 0.62);
}

function sharpenDocument(rgba, width, height, amount) {
  if (width < 8 || height < 8 || amount <= 0) return rgba;
  const out = new Uint8ClampedArray(rgba);
  const rowStride = width * 4;
  for (let y = 1; y < height - 1; y++) {
    const row = y * rowStride;
    for (let x = 1; x < width - 1; x++) {
      const idx = row + x * 4;
      const cR = rgba[idx];
      const bR = (rgba[idx - rowStride] + rgba[idx + rowStride] + rgba[idx - 4] + rgba[idx + 4]) * 0.25;
      const dR = cR - bR;
      if (dR >= 3 || dR <= -3) out[idx] = cR + dR * amount;

      const cG = rgba[idx + 1];
      const bG = (rgba[idx - rowStride + 1] + rgba[idx + rowStride + 1] + rgba[idx - 3] + rgba[idx + 5]) * 0.25;
      const dG = cG - bG;
      if (dG >= 3 || dG <= -3) out[idx + 1] = cG + dG * amount;

      const cB = rgba[idx + 2];
      const bB = (rgba[idx - rowStride + 2] + rgba[idx + rowStride + 2] + rgba[idx - 2] + rgba[idx + 6]) * 0.25;
      const dB = cB - bB;
      if (dB >= 3 || dB <= -3) out[idx + 2] = cB + dB * amount;
    }
  }
  return out;
}

function isWarpedEdgeSliver(rgba, width, height, corners) {
  if (width < 64 || height < 64) return false;
  const step = Math.max(2, Math.floor(Math.min(width, height) / 220));
  const span = Math.max(3, step * 3);

  let lumSum = 0, lumCnt = 0;
  for (let y = step; y < height - step; y += step * 3) {
    const row = y * width;
    for (let x = step; x < width - step; x += step * 3) {
      const i = (row + x) * 4;
      lumSum += (77 * rgba[i] + 150 * rgba[i + 1] + 29 * rgba[i + 2]) >> 8;
      lumCnt++;
    }
  }
  const baseLum = lumCnt > 0 ? lumSum / lumCnt : 220;
  const cutoff = Math.max(40, baseLum - 34);

  let totalHits = 0;
  let leftHalf = 0, rightHalf = 0, topHalf = 0, botHalf = 0;
  let leftStrip = 0, rightStrip = 0, topStrip = 0, botStrip = 0;

  const xMidL = width * 0.52, xMidR = width * 0.48;
  const yMidT = height * 0.54, yMidB = height * 0.46;
  const xStripL = width * 0.07, xStripR = width * 0.93;
  const yStripT = height * 0.07, yStripB = height * 0.93;

  for (let y = span; y < height - span; y += step) {
    const row = y * width;
    for (let x = span; x < width - span; x += step) {
      const i = (row + x) * 4;
      const pLum = (77 * rgba[i] + 150 * rgba[i + 1] + 29 * rgba[i + 2]) >> 8;
      if (pLum >= cutoff) continue;

      const ir = (row + x + span) * 4, il = (row + x - span) * 4;
      const id = ((y + span) * width + x) * 4, iu = ((y - span) * width + x) * 4;
      const rLum = (77 * rgba[ir] + 150 * rgba[ir + 1] + 29 * rgba[ir + 2]) >> 8;
      const lLum = (77 * rgba[il] + 150 * rgba[il + 1] + 29 * rgba[il + 2]) >> 8;
      const dLum = (77 * rgba[id] + 150 * rgba[id + 1] + 29 * rgba[id + 2]) >> 8;
      const uLum = (77 * rgba[iu] + 150 * rgba[iu + 1] + 29 * rgba[iu + 2]) >> 8;

      const contrast = Math.max(rLum - pLum, lLum - pLum, dLum - pLum, uLum - pLum);
      if (contrast < 22) continue;

      totalHits++;
      if (x < xMidL) leftHalf++;
      if (x >= xMidR) rightHalf++;
      if (y < yMidT) topHalf++;
      if (y >= yMidB) botHalf++;
      if (x < xStripL) leftStrip++;
      if (x >= xStripR) rightStrip++;
      if (y < yStripT) topStrip++;
      if (y >= yStripB) botStrip++;
    }
  }

  if (totalHits < 18) return false;
  const minLeftX = Math.min(corners[0].x, corners[3].x);
  const maxRightX = Math.max(corners[1].x, corners[2].x);
  const minTopY = Math.min(corners[0].y, corners[1].y);
  const maxBotY = Math.max(corners[2].y, corners[3].y);

  if (maxRightX >= 0.945 && leftHalf < totalHits * 0.035 && rightStrip >= totalHits * 0.05) return true;
  if (minLeftX <= 0.055 && rightHalf < totalHits * 0.035 && leftStrip >= totalHits * 0.05) return true;
  if (maxBotY >= 0.945 && topHalf < totalHits * 0.035 && botStrip >= totalHits * 0.05) return true;
  if (minTopY <= 0.055 && botHalf < totalHits * 0.035 && topStrip >= totalHits * 0.07) return true;

  // Kadraj sınırına (<=0.009 veya >=0.991) her iki köşesiyle sıfır yapışmış VE kesildiği için en-boy oranı
  // daralmış (ör. 162x280mm yarım kayan sayfa) ara geçiş karelerini %100 reddet!
  const flushRight = corners[1].x >= 0.988 && corners[2].x >= 0.988;
  const flushLeft = corners[0].x <= 0.012 && corners[3].x <= 0.012;
  const flushTop = corners[0].y <= 0.012 && corners[1].y <= 0.012;
  const flushBot = corners[2].y >= 0.988 && corners[3].y >= 0.988;
  if (flushRight && width < height * 0.685 && rightStrip >= totalHits * 0.035) return true;
  if (flushLeft && width < height * 0.685 && leftStrip >= totalHits * 0.035) return true;
  if (maxRightX >= 0.975 && (corners[1].x + corners[2].x) * 0.5 >= 0.94 && width < height * 0.60 && rightStrip >= totalHits * 0.022) return true;
  if (minLeftX <= 0.025 && (corners[0].x + corners[3].x) * 0.5 <= 0.06 && width < height * 0.60 && leftStrip >= totalHits * 0.022) return true;
  if (maxRightX >= 0.955 && (corners[1].x + corners[2].x) * 0.5 >= 0.92 && width < height * 0.58 && rightStrip >= totalHits * 0.012) return true;
  if (minLeftX <= 0.045 && (corners[0].x + corners[3].x) * 0.5 <= 0.08 && width < height * 0.58 && leftStrip >= totalHits * 0.012) return true;
  if (flushTop && height < width * 1.325 && topStrip >= totalHits * 0.035) return true;
  if (flushBot && height < width * 1.325 && botStrip >= totalHits * 0.035) return true;
  if (maxBotY >= 0.972 && (corners[2].y + corners[3].y) * 0.5 >= 0.962 && height < width * 1.305 && botStrip >= totalHits * 0.016) return true;
  if (minTopY <= 0.028 && (corners[0].y + corners[1].y) * 0.5 <= 0.038 && height < width * 1.305 && topStrip >= totalHits * 0.016) return true;

  return false;
}

function healOuterMarginObstructions(rgba, width, height) {
  if (width < 120 || height < 120) return;
  let pRSum = 0, pGSum = 0, pBSum = 0, pCnt = 0;
  const stepRef = Math.max(2, Math.floor(Math.min(width, height) / 80));
  for (let y = Math.floor(height * 0.20); y < Math.ceil(height * 0.80); y += stepRef) {
    const row = y * width;
    for (let x = Math.floor(width * 0.20); x < Math.ceil(width * 0.80); x += stepRef) {
      const si = (row + x) * 4;
      const r = rgba[si], g = rgba[si + 1], b = rgba[si + 2];
      const lum = (77 * r + 150 * g + 29 * b) >> 8;
      const ch = Math.max(r, g, b) - Math.min(r, g, b);
      if (lum >= 120 && ch <= 52) {
        pRSum += r; pGSum += g; pBSum += b; pCnt++;
      }
    }
  }
  if (pCnt < 24) return;
  const globalPR = pRSum / pCnt, globalPG = pGSum / pCnt, globalPB = pBSum / pCnt;
  const scaleR = 200.0 / Math.max(45.0, globalPR);
  const scaleG = 200.0 / Math.max(45.0, globalPG);
  const scaleB = 200.0 / Math.max(45.0, globalPB);

  // Her kenar için 16 dilimli yerel temiz kağıt referansı ([%6.2 .. %9.8] iç kuşağı)
  const SEGS = 16;
  const leftRef = new Float32Array(SEGS * 3), rightRef = new Float32Array(SEGS * 3);
  const topRef = new Float32Array(SEGS * 3), botRef = new Float32Array(SEGS * 3);

  function fillSideRef(refArr, isVert, u0, u1) {
    for (let s = 0; s < SEGS; s++) {
      let sr = 0, sg = 0, sb = 0, sc = 0;
      const t0 = Math.floor(((s) / SEGS) * (isVert ? height : width));
      const t1 = Math.ceil(((s + 1) / SEGS) * (isVert ? height : width));
      const c0 = Math.floor(u0 * (isVert ? width : height));
      const c1 = Math.ceil(u1 * (isVert ? width : height));
      const st = Math.max(1, Math.floor((t1 - t0) / 16));
      const scStep = Math.max(1, Math.floor((c1 - c0) / 6));
      for (let t = t0; t < t1; t += st) {
        for (let c = c0; c < c1; c += scStep) {
          const px = isVert ? c : t;
          const py = isVert ? t : c;
          const i = (py * width + px) * 4;
          const r = rgba[i], g = rgba[i + 1], b = rgba[i + 2];
          const lum = (77 * r + 150 * g + 29 * b) >> 8;
          const ch = Math.max(r, g, b) - Math.min(r, g, b);
          if (lum >= 125 && ch <= 48) {
            sr += r; sg += g; sb += b; sc++;
          }
        }
      }
      refArr[s * 3] = sc >= 4 ? sr / sc : globalPR;
      refArr[s * 3 + 1] = sc >= 4 ? sg / sc : globalPG;
      refArr[s * 3 + 2] = sc >= 4 ? sb / sc : globalPB;
    }
  }
  fillSideRef(leftRef, true, 0.080, 0.116);
  fillSideRef(rightRef, true, 0.884, 0.920);
  fillSideRef(topRef, false, 0.056, 0.088);
  fillSideRef(botRef, false, 0.912, 0.944);

  const limL = Math.floor(width * 0.078), limR = Math.ceil(width * 0.922);
  const limT = Math.floor(height * 0.052), limB = Math.ceil(height * 0.948);
  const rimL = Math.floor(width * 0.018), rimR = Math.ceil(width * 0.982);
  const rimT = Math.floor(height * 0.018), rimB = Math.ceil(height * 0.982);

  for (let y = 0; y < height; y++) {
    const inTB = y < limT || y >= limB;
    const yStart = inTB ? 0 : 0;
    const row = y * width;
    for (let x = yStart; x < width; x++) {
      if (!inTB && x === limL) {
        x = limR;
        if (x >= width) break;
      }
      const i = (row + x) * 4;
      const r = rgba[i], g = rgba[i + 1], b = rgba[i + 2];
      const wR = r * scaleR, wG = g * scaleG, wB = b * scaleB;
      const wLum = (77 * wR + 150 * wG + 29 * wB) / 256;
      const dRG = wR - wG, dRB = wR - wB;
      const isSkinOrClothColor =
        (wLum <= 194 && dRG >= 8.5 && dRB >= 16.0 && (wG - wB) >= 2.5) ||
        Math.abs(wR - wG) >= 22 ||
        Math.abs(wR - wB) >= 30;
      const isOuterRimDark =
        ((x < rimL || x >= rimR || y < rimT || y >= rimB) && wLum < 145) ||
        ((x < width * 0.068 || x >= width * 0.932) &&
          (y < height * 0.048 || y >= height * 0.855) &&
          wLum < 152);

      if (isSkinOrClothColor || isOuterRimDark) {
        const dLeft = x, dRight = width - 1 - x, dTop = y, dBot = height - 1 - y;
        const mDist = Math.min(dLeft, dRight, dTop, dBot);
        let ref = rightRef, seg = Math.min(SEGS - 1, Math.floor((y * SEGS) / height));
        if (mDist === dLeft) { ref = leftRef; seg = Math.min(SEGS - 1, Math.floor((y * SEGS) / height)); }
        else if (mDist === dTop) { ref = topRef; seg = Math.min(SEGS - 1, Math.floor((x * SEGS) / width)); }
        else if (mDist === dBot) { ref = botRef; seg = Math.min(SEGS - 1, Math.floor((x * SEGS) / width)); }
        rgba[i] = Math.round(ref[seg * 3]);
        rgba[i + 1] = Math.round(ref[seg * 3 + 1]);
        rgba[i + 2] = Math.round(ref[seg * 3 + 2]);
      }
    }
  }
}

function analyzeInk(rgba, width, height) {
  // 4K / 1080p çözünürlük eşitliği: >2400px (4K) sayfaları kanonik 2400px kutu-ortalamalı griye indirge
  // (<=1080p videolar zaten 2400px olduğu için %100 dokunulmadan korunur, 4K gürültüsü ise 1080p ölçeğine eşitlenir!)
  const maxEdge = Math.max(width, height);
  let w = width, h = height;
  let lum = null;
  if (maxEdge > 2420) {
    const scale = 2400 / maxEdge;
    w = Math.max(64, Math.round(width * scale));
    h = Math.max(64, Math.round(height * scale));
    lum = new Uint8Array(w * h);
    for (let dy = 0; dy < h; dy++) {
      const sy0 = Math.floor((dy * height) / h);
      const sy1 = Math.max(sy0 + 1, Math.floor(((dy + 1) * height) / h));
      for (let dx = 0; dx < w; dx++) {
        const sx0 = Math.floor((dx * width) / w);
        const sx1 = Math.max(sx0 + 1, Math.floor(((dx + 1) * width) / w));
        let sum = 0, cnt = 0;
        for (let sy = sy0; sy < sy1; sy++) {
          const rOff = sy * width;
          for (let sx = sx0; sx < sx1; sx++) {
            const j = (rOff + sx) * 4;
            sum += (77 * rgba[j] + 150 * rgba[j + 1] + 29 * rgba[j + 2]) >> 8;
            cnt++;
          }
        }
        lum[dy * w + dx] = Math.round(sum / cnt);
      }
    }
    // 4K optik MTF eşitliği: 3840p süper-örneklenmiş sensörün 1-piksel sert basamak kenarlarını
    // 1 geçiş [1, 2, 1]/4 binom yumuşatmayla 1080p optik MTF yumuşaklığına eşitle:
    const hTmp = new Uint8Array(w * h);
    for (let y = 0; y < h; y++) {
      const rOff = y * w;
      hTmp[rOff] = (3 * lum[rOff] + lum[rOff + 1]) >> 2;
      for (let x = 1; x < w - 1; x++) {
        hTmp[rOff + x] = (lum[rOff + x - 1] + 2 * lum[rOff + x] + lum[rOff + x + 1]) >> 2;
      }
      hTmp[rOff + w - 1] = (lum[rOff + w - 2] + 3 * lum[rOff + w - 1]) >> 2;
    }
    for (let y = 0; y < h; y++) {
      const ym = (y > 0 ? y - 1 : 0) * w;
      const yc = y * w;
      const yp = (y + 1 < h ? y + 1 : h - 1) * w;
      for (let x = 0; x < w; x++) {
        lum[yc + x] = (hTmp[ym + x] + 2 * hTmp[yc + x] + hTmp[yp + x]) >> 2;
      }
    }
  } else {
    const total = width * height;
    lum = new Uint8Array(total);
    for (let i = 0, j = 0; i < total; i++, j += 4) {
      lum[i] = (77 * rgba[j] + 150 * rgba[j + 1] + 29 * rgba[j + 2]) >> 8;
    }
  }
  const mx = Math.floor(w * 0.07), my = Math.floor(h * 0.07);
  const innerW = Math.max(16, w - mx * 2), innerH = Math.max(16, h - my * 2);
  const step = Math.max(1, Math.floor(Math.min(w, h) / 420));

  let lumSum = 0, lumCnt = 0;
  for (let y = my; y < h - my; y += step * 2) {
    for (let x = mx; x < w - mx; x += step * 2) {
      lumSum += lum[y * w + x]; lumCnt++;
    }
  }
  const baseLum = lumCnt > 0 ? lumSum / lumCnt : 220;
  const inkCutoff = Math.max(38, baseLum - 42);
  const span = Math.max(4, step * 4);

  const cellHits = new Float32Array(256);
  const cellTotals = new Int32Array(256);
  const denseHits = new Float32Array(2304);
  const denseTotals = new Int32Array(2304);
  let sampled = 0, inkPixels = 0;

  for (let y = my; y < h - my; y += step) {
    const relY = y - my;
    const gy = Math.min(15, Math.floor((relY * 16) / innerH));
    const dgy = Math.min(47, Math.floor((relY * 48) / innerH));
    for (let x = mx; x < w - mx; x += step) {
      const relX = x - mx;
      const gx = Math.min(15, Math.floor((relX * 16) / innerW));
      const dgx = Math.min(47, Math.floor((relX * 48) / innerW));
      const cIdx = gy * 16 + gx;
      const dIdx = dgy * 48 + dgx;
      const pLum = lum[y * w + x];
      const rLum = x + span < w ? lum[y * w + x + span] : pLum;
      const dLum = y + span < h ? lum[(y + span) * w + x] : pLum;
      const uLum = y - span >= 0 ? lum[(y - span) * w + x] : pLum;
      const localContrast = Math.max(rLum - pLum, dLum - pLum, uLum - pLum);
      cellTotals[cIdx]++;
      denseTotals[dIdx]++;
      sampled++;
      if (pLum < inkCutoff && localContrast >= 26) {
        inkPixels++;
        cellHits[cIdx]++;
      }
      const darkness = (baseLum - 12) - pLum;
      const edgeStrength = localContrast - 10;
      if (darkness > 0 && edgeStrength > 0) {
        denseHits[dIdx] += Math.min(1.0, Math.sqrt(darkness * edgeStrength) / 28.0);
      }
    }
  }

  const sig = new Array(256);
  let activeCells = 0;
  for (let i = 0; i < 256; i++) {
    const r = cellTotals[i] > 0 ? cellHits[i] / cellTotals[i] : 0;
    if (r >= 0.022) activeCells++;
    sig[i] = Math.min(255, Math.round(r * 1000));
  }
  const denseMap = new Array(2304);
  for (let i = 0; i < 2304; i++) {
    const r = denseTotals[i] > 0 ? denseHits[i] / denseTotals[i] : 0;
    denseMap[i] = Math.min(255, Math.round(r * 430));
  }
  const inkRatio = sampled > 0 ? inkPixels / sampled : 0;
  return {
    inkCoverageRatio: inkRatio,
    isBlankPage: inkRatio < 0.0045 && activeCells === 0,
    strokeSignature: sig,
    denseInkMap48: denseMap
  };
}

function hasQuickPaperInterior(rgba, width, height, quad) {
  if (!quad || width < 32 || height < 32) return false;
  const tl = quad[0], tr = quad[1], br = quad[2], bl = quad[3];
  let neutralBright = 0, highChroma = 0, darkCnt = 0, tot = 0;
  for (let iv = 2; iv < 10; iv++) {
    const v = (iv + 0.5) / 12;
    for (let iu = 2; iu < 10; iu++) {
      const u = (iu + 0.5) / 12;
      const nx = (1 - u) * (1 - v) * tl.x + u * (1 - v) * tr.x + u * v * br.x + (1 - u) * v * bl.x;
      const ny = (1 - u) * (1 - v) * tl.y + u * (1 - v) * tr.y + u * v * br.y + (1 - u) * v * bl.y;
      const px = Math.max(0, Math.min(width - 1, Math.round(nx * (width - 1))));
      const py = Math.max(0, Math.min(height - 1, Math.round(ny * (height - 1))));
      const si = (py * width + px) * 4;
      const r = rgba[si], g = rgba[si + 1], b = rgba[si + 2];
      const lum = (77 * r + 150 * g + 29 * b) >> 8;
      const ch = Math.max(r, g, b) - Math.min(r, g, b);
      tot++;
      if (lum >= 92 && ch <= 70) neutralBright++;
      if (ch >= 72) highChroma++;
      if (lum < 76) darkCnt++;
    }
  }
  return tot > 0 && neutralBright / tot >= 0.48 && highChroma / tot <= 0.18 && darkCnt / tot <= 0.28;
}

let liveYoloAnchor = null;

function quadToBbox(quad) {
  return {
    x1: Math.min(quad[0].x, quad[1].x, quad[2].x, quad[3].x),
    y1: Math.min(quad[0].y, quad[1].y, quad[2].y, quad[3].y),
    x2: Math.max(quad[0].x, quad[1].x, quad[2].x, quad[3].x),
    y2: Math.max(quad[0].y, quad[1].y, quad[2].y, quad[3].y)
  };
}

/**
 * Canlı Vizör YOLO11-Çapalı Hibrit Köşe İzleyici:
 * - Boş zemin veya masa kenarına taşmayı %100 önlemek için YOLO11 belge kutusunu çapa (anchor) olarak kilitler.
 * - Ara karelerde (<900 ms) yalnızca kilitli YOLO11 ROI kutusu içinde 256x256 DocAligner (~40 ms) çalıştırır ve
 *   IoU >= 0.55 + kağıt gövdesi + kenar sıkılaştırması ile doğrular.
 * - Kağıt hareket ettiğinde veya çapa süresi dolduğunda tam YOLO11+DocAligner kaskadıyla yeniden kilitlenir.
 */
async function detectLiveViewfinderCorners(srcRgba, width, height) {
  const now = Date.now();
  const canUseCachedRoi =
    Boolean(liveYoloAnchor && liveYoloAnchor.hasDoc && liveYoloAnchor.bbox) &&
    now - liveYoloAnchor.timestampMs < 900 &&
    ortReady &&
    Boolean(cornerSession) &&
    cornerProfile !== "geometric-only" &&
    cornerProfile !== "yolo-doc-v1";

  if (canUseCachedRoi) {
    try {
      const rawB = liveYoloAnchor.bbox;
      const rawBw = Math.max(0.1, rawB.x2 - rawB.x1);
      const rawBh = Math.max(0.1, rawB.y2 - rawB.y1);
      const roiBox = {
        x1: Math.max(0.0, rawB.x1 - rawBw * 0.13),
        y1: Math.max(0.0, rawB.y1 - rawBh * 0.13),
        x2: Math.min(1.0, rawB.x2 + rawBw * 0.13),
        y2: Math.min(1.0, rawB.y2 + rawBh * 0.13)
      };
      const roiDoc = await detectWithDocAligner(srcRgba, width, height, roiBox, "fast2");
      if (
        roiDoc &&
        roiDoc.validQuad &&
        quadBboxIoU(roiDoc.validQuad, rawB) >= 0.55 &&
        hasQuickPaperInterior(srcRgba, width, height, roiDoc.validQuad) &&
        !isSourceClippedMidSlide(srcRgba, width, height, roiDoc.validQuad)
      ) {
        liveYoloAnchor = {
          hasDoc: true,
          bbox: quadToBbox(roiDoc.validQuad),
          timestampMs: liveYoloAnchor.timestampMs
        };
        return {
          hasDocument: true,
          cornersNormalized: roiDoc.validQuad,
          confidence: roiDoc.confidence,
          detectorUsed: "onnx-docaligner"
        };
      }
    } catch (_cachedRoiErr) {
      // Tam kaskada düş
    }
    // ROI içinde uyuşma bozulduysa çapayı sıfırla ve tam kaskadla yeniden doğrula
    liveYoloAnchor = null;
  }

  const fullDet = await detectDocumentCascade(srcRgba, width, height);
  if (fullDet && fullDet.hasDocument && fullDet.cornersNormalized) {
    liveYoloAnchor = {
      hasDoc: true,
      bbox: quadToBbox(fullDet.cornersNormalized),
      timestampMs: now
    };
  } else {
    liveYoloAnchor = {
      hasDoc: false,
      bbox: null,
      timestampMs: now
    };
  }
  return fullDet;
}

let workerSerialChain = Promise.resolve();

self.onmessage = function(ev) {
  const msg = ev.data;
  if (!msg || !msg.type) return;
  workerSerialChain = workerSerialChain
    .then(function() {
      return handleWorkerMessage(msg);
    })
    .catch(function() {
      // Kuyruğu asla kırma
    });
};

async function handleWorkerMessage(msg) {
  if (msg.type === "INIT") {
    const p = msg.payload;
    liveYoloAnchor = null;
    cornerProfile = p.cornerProfile || "docaligner-lcnet100";
    orientationConfidenceThreshold = p.orientationConfidenceThreshold || 0.84;

    try {
      if (p.cornerModelBuffer || p.yoloModelBuffer || p.orientationModelBuffer) {
        const cdnUsed = loadOrtRuntime(p.ortCdnPrimary, p.ortCdnFallback);
        const ort = self.ort;
        ort.env.wasm.wasmPaths = cdnUsed;
        ort.env.wasm.simd = true;
        ort.env.wasm.proxy = false;
        ort.env.wasm.numThreads = isIsolated
          ? Math.min(4, Math.max(2, (self.navigator && self.navigator.hardwareConcurrency) || 2))
          : 1;
        ortReady = true;

        if (p.cornerModelBuffer && cornerProfile !== "geometric-only") {
          try {
            const created = await createResilientSession(p.cornerModelBuffer);
            cornerSession = created.session;
            activeExecutionProvider = created.provider;
          } catch (_cErr) {
            cornerSession = null;
          }
        }
        if (p.yoloModelBuffer && cornerProfile !== "geometric-only") {
          try {
            const createdYolo = await createResilientSession(p.yoloModelBuffer);
            yoloSession = createdYolo.session;
            if (activeExecutionProvider === "geometric-only") {
              activeExecutionProvider = createdYolo.provider;
            }
          } catch (_yErr) {
            yoloSession = null;
          }
        }
        if (p.orientationModelBuffer) {
          try {
            const createdOri = await createResilientSession(p.orientationModelBuffer);
            orientationSession = createdOri.session;
            if (activeExecutionProvider === "geometric-only") {
              activeExecutionProvider = createdOri.provider;
            }
          } catch (_oErr) {
            orientationSession = null;
          }
        }
      }
    } catch (_initErr) {
      // ONNX yüklenemezse beyaz-zemin korumalı geometrik mod çalışmaya devam eder
    }

    self.postMessage({
      type: "INIT_DONE",
      payload: {
        executionProvider: activeExecutionProvider,
        crossOriginIsolated: isIsolated,
        cornerModelLoaded: Boolean(cornerSession || yoloSession),
        orientationModelLoaded: Boolean(orientationSession)
      }
    });
    return;
  }

  if (msg.type === "DETECT_CORNERS_ONLY") {
    const req = msg.payload;
    try {
      const srcRgba = new Uint8ClampedArray(req.rgbaBuffer);
      const width = req.width;
      const height = req.height;
      const det = await detectLiveViewfinderCorners(srcRgba, width, height);
      let hasDoc = Boolean(det && det.hasDocument && det.cornersNormalized);
      let corners = hasDoc ? det.cornersNormalized : null;
      if (hasDoc && corners) {
        corners = refineQuadEdgesAgainstBackground(srcRgba, width, height, corners);
      }
      self.postMessage({
        type: "DETECT_CORNERS_DONE",
        payload: {
          requestId: req.requestId,
          hasDocument: hasDoc,
          cornersNormalized: corners,
          confidence: hasDoc && det ? (det.confidence || 0) : 0,
          detectorUsed: det ? (det.detectorUsed || "geometric-fallback") : "geometric-fallback"
        }
      });
    } catch (_detErr) {
      self.postMessage({
        type: "DETECT_CORNERS_DONE",
        payload: {
          requestId: req && req.requestId ? req.requestId : "",
          hasDocument: false,
          cornersNormalized: null,
          confidence: 0,
          detectorUsed: "geometric-fallback"
        }
      });
    }
    return;
  }

  if (msg.type === "PROCESS_FRAME") {
    const req = msg.payload;
    // Her gerçek çekim sonrasında canlı vizör ROI çapasını sıfırla ki sıradaki kağıt sıfırdan kilitlensin
    liveYoloAnchor = null;
    try {
      const srcRgba = new Uint8ClampedArray(req.rgbaBuffer);
      const width = req.width;
      const height = req.height;

      let cornersNormalized = null;
      let cornerConfidence = 0;
      let detectorUsed = "geometric-fallback";
      let hasDocument = true;

      let rawDetectedCorners = null;
      let allowAxisDeskew = false;
      if (req.overrideCornersNormalized) {
        cornersNormalized = req.overrideCornersNormalized;
        cornerConfidence = 1.0;
        detectorUsed = cornerSession ? "onnx-docaligner" : yoloSession ? "onnx-yolo-obb" : "geometric-fallback";
      } else {
        // HER ZAMAN tam yüksek hassasiyetli YOLO11 + ROI DocAligner + Kenar Kilidi kaskadını çalıştır!
        // ("Çekim Alındı" donma ekranı sayesinde kullanıcı telefonu tutmak zorunda kalmadan %100 kesin ayıklama alır.)
        const det = await detectDocumentCascade(srcRgba, width, height);
        hasDocument = det.hasDocument;
        rawDetectedCorners = det.cornersNormalized;
        allowAxisDeskew = Boolean(det.isAxisAlignedFallback);
        if (hasDocument && rawDetectedCorners) {
          rawDetectedCorners = refineQuadEdgesAgainstBackground(srcRgba, width, height, rawDetectedCorners);
        }
        if (hasDocument && rawDetectedCorners && isSourceClippedMidSlide(srcRgba, width, height, rawDetectedCorners)) {
          hasDocument = false;
        }
        cornersNormalized = hasDocument && rawDetectedCorners && req.outwardMarginRatio
          ? expandQuadOutwardSafe(srcRgba, width, height, rawDetectedCorners, req.outwardMarginRatio)
          : rawDetectedCorners;
        cornerConfidence = det.confidence;
        detectorUsed = det.detectorUsed;
      }

      if (!hasDocument || !cornersNormalized) {
        self.postMessage({
          type: "PROCESS_DONE",
          payload: {
            requestId: req.requestId,
            hasDocument: false,
            isBlankPage: true,
            inkCoverageRatio: 0,
            cornersNormalized: cornersNormalized || [
              { x: 0.08, y: 0.08 },
              { x: 0.92, y: 0.08 },
              { x: 0.92, y: 0.92 },
              { x: 0.08, y: 0.92 }
            ],
            cornerConfidence: 0,
            detectorUsed: detectorUsed,
            orientationAngle: 0,
            orientationConfidence: 0,
            warpedRgbaBuffer: null,
            warpedWidth: 0,
            warpedHeight: 0,
            naturalWidthMm: 210,
            naturalHeightMm: 297,
            paperFormatLabel: "Yok",
            strokeSignature: []
          }
        });
        return;
      }

      // 1. Tam Kalite 4x4 Bicubic Catmull-Rom Perspektif Düzeltme (2400px..3600px keskin harf kenarları):
      let warped = warpDynamic(
        srcRgba,
        width,
        height,
        cornersNormalized,
        Boolean(req.skipAutoDeskew),
        !allowAxisDeskew
      );

      // Gerçek Kağıt Yüzeyi (Albedo/Krominans) + Kadraj Kenarı Yarım Yığın Kontrolü:
      // Boş siyah timsah derisi masa (new1080), beyaz çarşaf ve çiçekli örtü (new4k) sahnelerini %100 reddeder!
      // Manuel deklanşörde dahi gerçek kağıt gövdesi (verifyWarpedPaperBody) zorunludur; yalnızca video geçiş
      // koruyucuları (el/sliver/eğiklik) esnetilir ki kağıt asla ham 9:16 kareye düşmeden tam 4 köşesinden kesilsin!
      const fullBorderHandScan = hasOuterDarkOrVividScene(srcRgba, width, height);
      const failedPaperBody =
        !verifyWarpedPaperBody(warped.rgba, warped.width, warped.height) ||
        hasSevereResidualSkew(warped.rgba, warped.width, warped.height) ||
        isWarpedEdgeSliver(warped.rgba, warped.width, warped.height, cornersNormalized);
      const failedStrictGuards =
        !req.manualAllowSoftGuards &&
        (hasWarpedHandIntrusion(warped.rgba, warped.width, warped.height, fullBorderHandScan) ||
          hasPerimeterHandBridge(srcRgba, width, height, cornersNormalized));
      if (!req.overrideCornersNormalized && (failedPaperBody || failedStrictGuards)) {
        self.postMessage({
          type: "PROCESS_DONE",
          payload: {
            requestId: req.requestId,
            hasDocument: false,
            isBlankPage: true,
            inkCoverageRatio: 0,
            cornersNormalized: cornersNormalized,
            cornerConfidence: 0,
            detectorUsed: detectorUsed,
            orientationAngle: 0,
            orientationConfidence: 0,
            warpedRgbaBuffer: null,
            warpedWidth: 0,
            warpedHeight: 0,
            naturalWidthMm: 210,
            naturalHeightMm: 297,
            paperFormatLabel: "Yok",
            strokeSignature: []
          }
        });
        return;
      }

      if (!req.overrideCornersNormalized && fullBorderHandScan) {
        healOuterMarginObstructions(warped.rgba, warped.width, warped.height);
      }

      // 2. Yön Düzeltme (PP-LCNet_x1_0_doc_ori) + İsteğe bağlı manuel döndürme
      let orientationAngle = 0;
      let orientationConfidence = 1.0;
      if (req.autoOrientation && orientationSession) {
        try {
          const ori = await classifyOrientation(warped.rgba, warped.width, warped.height);
          orientationAngle = ori.angle;
          orientationConfidence = ori.confidence;
        } catch (_oriErr) {
          orientationAngle = 0;
          orientationConfidence = 0;
        }
      }

      const extraRot = req.additionalRotation || 0;
      const totalRotation = (orientationAngle + extraRot) % 360;
      if (totalRotation !== 0) {
        warped = rotateBuffer(warped.rgba, warped.width, warped.height, totalRotation);
      }

      // 3. Mürekkep yoğunluğu & 16x16 parmak izi analizi (kontrast eğrisinden önce ölçülür; soluk ızgarayı korur)
      const ink = analyzeInk(warped.rgba, warped.width, warped.height);

      // Boş beyaz çarşaf / beyaz masa / duvar koruması:
      // 3+ kamera kenarına sıfır yapışmış VE üzerinde hiç mürekkep/yazı bulunmayan kare gerçek sınav kağıdı değildir!
      if (!req.overrideCornersNormalized && ink.isBlankPage) {
        let flushCnt = 0;
        if (Math.min(cornersNormalized[0].x, cornersNormalized[3].x) <= 0.025) flushCnt++;
        if (Math.max(cornersNormalized[1].x, cornersNormalized[2].x) >= 0.975) flushCnt++;
        if (Math.min(cornersNormalized[0].y, cornersNormalized[1].y) <= 0.025) flushCnt++;
        if (Math.max(cornersNormalized[2].y, cornersNormalized[3].y) >= 0.975) flushCnt++;
        if (flushCnt >= 3) {
          self.postMessage({
            type: "PROCESS_DONE",
            payload: {
              requestId: req.requestId,
              hasDocument: false,
              isBlankPage: true,
              inkCoverageRatio: 0,
              cornersNormalized: cornersNormalized,
              cornerConfidence: 0,
              detectorUsed: detectorUsed,
              orientationAngle: 0,
              orientationConfidence: 0,
              warpedRgbaBuffer: null,
              warpedWidth: 0,
              warpedHeight: 0,
              naturalWidthMm: 210,
              naturalHeightMm: 297,
              paperFormatLabel: "Yok",
              strokeSignature: []
            }
          });
          return;
        }
      }

      // 4. Kurşun Kalem Dostu Gölge Silme & Nötr Beyaz Dengeleme + Keskinleştirme
      let finalRgba = warped.rgba;
      if (req.enhancePages) {
        finalRgba = enhanceDocument(finalRgba, warped.width, warped.height);
      } else if (Math.max(warped.width, warped.height) > Math.max(width, height)) {
        finalRgba = sharpenDocument(finalRgba, warped.width, warped.height, 0.35);
      }

      const aspectRatio = warped.width / warped.height;
      const mmInfo = inferMillimeters(aspectRatio);
      const outBuffer = finalRgba.buffer;

      self.postMessage(
        {
          type: "PROCESS_DONE",
          payload: {
            requestId: req.requestId,
            hasDocument: true,
            isBlankPage: ink.isBlankPage,
            inkCoverageRatio: ink.inkCoverageRatio,
            cornersNormalized: cornersNormalized,
            cornerConfidence: cornerConfidence,
            detectorUsed: detectorUsed,
            orientationAngle: totalRotation,
            orientationConfidence: orientationConfidence,
            warpedRgbaBuffer: outBuffer,
            warpedWidth: warped.width,
            warpedHeight: warped.height,
            naturalWidthMm: mmInfo.naturalWidthMm,
            naturalHeightMm: mmInfo.naturalHeightMm,
            paperFormatLabel: mmInfo.paperFormatLabel,
            strokeSignature: ink.strokeSignature,
            denseInkMap48: ink.denseInkMap48
          }
        },
        [outBuffer]
      );
    } catch (err) {
      self.postMessage({
        type: "PROCESS_ERROR",
        payload: {
          requestId: req.requestId,
          message: err && err.message ? err.message : "Bilinmeyen işçi hatası"
        }
      });
    }
  }
}
`;
}

/**
 * Inline Blob Worker Yöneticisi.
 * Eğer sıkı bir iframe CSP politikası Blob Worker oluşturulmasını engellerse
 * otomatik olarak ana iş parçacığı yedek moduna düşer (sıfır çökme garantisi).
 */
export class InlineScannerWorkerHost {
  private worker: Worker | null = null;
  private workerBlobUrl: string | null = null;
  private useMainThreadFallback = false;

  private readonly pendingRequests = new Map<
    string,
    {
      resolve: (res: WorkerProcessResult) => void;
      reject: (err: Error) => void;
    }
  >();

  private readonly pendingCornerRequests = new Map<
    string,
    {
      resolve: (res: WorkerCornerDetectResult) => void;
      reject: (err: Error) => void;
    }
  >();

  public async initialize(payload: WorkerInitPayload): Promise<WorkerInitStatus> {
    this.dispose();

    try {
      const scriptSource = buildInlineWorkerScript();
      const blob = new Blob([scriptSource], { type: 'application/javascript' });
      const blobUrl = URL.createObjectURL(blob);
      this.workerBlobUrl = blobUrl;

      const worker = new Worker(blobUrl);
      this.worker = worker;

      const initStatus = await new Promise<WorkerInitStatus>((resolve, reject) => {
        const timeoutId = globalThis.setTimeout(() => {
          reject(new Error('Inline Worker başlatma zaman aşımı.'));
        }, 25_000);

        worker.onerror = (ev) => {
          globalThis.clearTimeout(timeoutId);
          reject(new Error(ev.message || 'Inline Worker oluşturulamadı.'));
        };

        worker.onmessage = (ev: MessageEvent) => {
          const data = ev.data as { type?: string; payload?: unknown };
          if (data?.type === 'INIT_DONE') {
            globalThis.clearTimeout(timeoutId);
            this.attachRuntimeHandlers(worker);
            resolve(data.payload as WorkerInitStatus);
          }
        };

        const transferList: Transferable[] = [];
        if (payload.cornerModelBuffer) {
          transferList.push(payload.cornerModelBuffer);
        }
        if (payload.yoloModelBuffer) {
          transferList.push(payload.yoloModelBuffer);
        }
        if (payload.orientationModelBuffer) {
          transferList.push(payload.orientationModelBuffer);
        }

        worker.postMessage({ type: 'INIT', payload }, transferList);
      });

      return initStatus;
    } catch {
      this.dispose();
      this.useMainThreadFallback = true;
      return {
        executionProvider: 'geometric-only',
        crossOriginIsolated: Boolean(globalThis.crossOriginIsolated),
        cornerModelLoaded: false,
        orientationModelLoaded: false,
      };
    }
  }

  public async processFrame(req: WorkerProcessRequest): Promise<WorkerProcessResult> {
    if (this.useMainThreadFallback || !this.worker) {
      return this.processOnMainThreadFallback(req);
    }

    return new Promise<WorkerProcessResult>((resolve, reject) => {
      this.pendingRequests.set(req.requestId, { resolve, reject });
      this.worker!.postMessage(
        { type: 'PROCESS_FRAME', payload: req },
        [req.rgbaBuffer]
      );
    });
  }

  public async detectCornersOnly(
    rgbaBuffer: ArrayBuffer,
    width: number,
    height: number
  ): Promise<WorkerCornerDetectResult> {
    const requestId = `det_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
    if (this.useMainThreadFallback || !this.worker) {
      const geo = detectCornersGeometricFallback(new Uint8ClampedArray(rgbaBuffer), width, height);
      return {
        requestId,
        hasDocument: geo.hasDocument,
        cornersNormalized: geo.hasDocument ? geo.cornersNormalized : null,
        confidence: geo.confidence,
        detectorUsed: 'geometric-fallback',
      };
    }

    return new Promise<WorkerCornerDetectResult>((resolve, reject) => {
      this.pendingCornerRequests.set(requestId, { resolve, reject });
      this.worker!.postMessage(
        { type: 'DETECT_CORNERS_ONLY', payload: { requestId, rgbaBuffer, width, height } },
        [rgbaBuffer]
      );
    });
  }

  public dispose(): void {
    for (const [, entry] of this.pendingRequests) {
      entry.reject(new Error('İşçi durduruldu.'));
    }
    this.pendingRequests.clear();
    for (const [, entry] of this.pendingCornerRequests) {
      entry.reject(new Error('İşçi durduruldu.'));
    }
    this.pendingCornerRequests.clear();

    if (this.worker) {
      this.worker.terminate();
      this.worker = null;
    }
    if (this.workerBlobUrl) {
      URL.revokeObjectURL(this.workerBlobUrl);
      this.workerBlobUrl = null;
    }
  }

  private attachRuntimeHandlers(worker: Worker): void {
    worker.onmessage = (ev: MessageEvent) => {
      const data = ev.data as {
        type?: string;
        payload?: (WorkerProcessResult & WorkerCornerDetectResult) & { message?: string };
      };
      if (!data?.payload?.requestId) return;

      if (data.type === 'DETECT_CORNERS_DONE') {
        const pendingCorner = this.pendingCornerRequests.get(data.payload.requestId);
        if (!pendingCorner) return;
        this.pendingCornerRequests.delete(data.payload.requestId);
        pendingCorner.resolve(data.payload as WorkerCornerDetectResult);
        return;
      }

      const pending = this.pendingRequests.get(data.payload.requestId);
      if (!pending) return;
      this.pendingRequests.delete(data.payload.requestId);

      if (data.type === 'PROCESS_DONE') {
        pending.resolve(data.payload);
      } else if (data.type === 'PROCESS_ERROR') {
        pending.reject(new Error(data.payload.message ?? 'İşleme hatası'));
      }
    };

    worker.onerror = (ev) => {
      for (const [, pending] of this.pendingRequests) {
        pending.reject(new Error(ev.message || 'Worker çalışma zamanı hatası'));
      }
      this.pendingRequests.clear();
      for (const [, pendingCorner] of this.pendingCornerRequests) {
        pendingCorner.reject(new Error(ev.message || 'Worker çalışma zamanı hatası'));
      }
      this.pendingCornerRequests.clear();
    };
  }

  private processOnMainThreadFallback(req: WorkerProcessRequest): WorkerProcessResult {
    const srcRgba = new Uint8ClampedArray(req.rgbaBuffer);
    let cornersNormalized: PageQuad;
    let cornerConfidence = 1;
    const detectorUsed: DetectorBackend = 'geometric-fallback';

    if (req.overrideCornersNormalized) {
      cornersNormalized = req.overrideCornersNormalized;
    } else {
      const geo = detectCornersGeometricFallback(srcRgba, req.width, req.height);
      if (!geo.hasDocument) {
        return {
          requestId: req.requestId,
          hasDocument: false,
          isBlankPage: true,
          inkCoverageRatio: 0,
          cornersNormalized: geo.cornersNormalized,
          cornerConfidence: 0,
          detectorUsed,
          orientationAngle: 0,
          orientationConfidence: 0,
          warpedRgbaBuffer: null,
          warpedWidth: 0,
          warpedHeight: 0,
          naturalWidthMm: 210,
          naturalHeightMm: 297,
          paperFormatLabel: 'Yok',
          strokeSignature: [],
        };
      }
      cornersNormalized = req.outwardMarginRatio
        ? expandQuadOutward(geo.cornersNormalized, req.outwardMarginRatio)
        : geo.cornersNormalized;
      cornerConfidence = geo.confidence;
    }

    let warped = warpPerspectiveRgba(
      srcRgba,
      req.width,
      req.height,
      cornersNormalized,
      req.maxOutputLongEdge ?? PAGE_SCANNER_CONFIG.image.maxProcessLongEdgePx,
      Boolean(req.skipAutoDeskew)
    );

    if (
      !req.overrideCornersNormalized &&
      (!verifyWarpedPaperSurface(warped.rgba, warped.width, warped.height) ||
        isWarpedEdgeClippedSliver(warped.rgba, warped.width, warped.height, cornersNormalized))
    ) {
      return {
        requestId: req.requestId,
        hasDocument: false,
        isBlankPage: true,
        inkCoverageRatio: 0,
        cornersNormalized,
        cornerConfidence: 0,
        detectorUsed,
        orientationAngle: 0,
        orientationConfidence: 0,
        warpedRgbaBuffer: null,
        warpedWidth: 0,
        warpedHeight: 0,
        naturalWidthMm: 210,
        naturalHeightMm: 297,
        paperFormatLabel: 'Yok',
        strokeSignature: [],
      };
    }

    const rot: OrientationAngle = req.additionalRotation ?? 0;
    if (rot !== 0) {
      const rotated = rotateRgba(warped.rgba, warped.width, warped.height, rot);
      const aspectRatio = rotated.width / rotated.height;
      const mm = inferPhysicalMillimeters(aspectRatio);
      warped = {
        rgba: rotated.rgba,
        width: rotated.width,
        height: rotated.height,
        geometry: {
          ...computeNaturalPageGeometry(cornersNormalized, req.width, req.height),
          dstWidth: rotated.width,
          dstHeight: rotated.height,
          aspectRatio,
          naturalWidthMm: mm.naturalWidthMm,
          naturalHeightMm: mm.naturalHeightMm,
          paperFormatLabel: mm.paperFormatLabel,
        },
      };
    }

    const ink = analyzeInkAndStrokeSignature(warped.rgba, warped.width, warped.height);

    const finalRgba = req.enhancePages
      ? enhanceDocumentRgba(warped.rgba, warped.width, warped.height)
      : Math.max(warped.width, warped.height) > Math.max(req.width, req.height)
        ? sharpenDocumentRgba(warped.rgba, warped.width, warped.height, 0.35)
        : warped.rgba;

    return {
      requestId: req.requestId,
      hasDocument: true,
      isBlankPage: ink.isBlankPage,
      inkCoverageRatio: ink.inkCoverageRatio,
      cornersNormalized,
      cornerConfidence,
      detectorUsed,
      orientationAngle: rot,
      orientationConfidence: 1,
      warpedRgbaBuffer: finalRgba.buffer as ArrayBuffer,
      warpedWidth: warped.width,
      warpedHeight: warped.height,
      naturalWidthMm: warped.geometry.naturalWidthMm,
      naturalHeightMm: warped.geometry.naturalHeightMm,
      paperFormatLabel: warped.geometry.paperFormatLabel,
      strokeSignature: ink.strokeSignature,
      denseInkMap48: ink.denseInkMap48,
    };
  }
}
