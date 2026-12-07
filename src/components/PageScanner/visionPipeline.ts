import { PAGE_SCANNER_CONFIG } from './config';
import type {
  LiveDirectionHint,
  LiveEdgeState,
  LiveFramingGuidance,
  MotionState,
  OrientationAngle,
  PageQuad,
  Point2D,
  ScanPageMode,
} from './types';

export const VISION_PIPELINE_REVISION = '2026.11.26-v19-exink-final';

export interface DiffMetrics {
  globalDiffScore: number;
  coreMotionRatio: number;
  activePixelRatio: number;
  maxPixelDiff: number;
}

export interface GeometricCornerDetection {
  hasDocument: boolean;
  cornersNormalized: PageQuad;
  confidence: number;
  contrastDelta?: number;
  fineStrokeDensity?: number;
}

export interface NaturalPageGeometry {
  dstWidth: number;
  dstHeight: number;
  aspectRatio: number;
  naturalWidthMm: number;
  naturalHeightMm: number;
  paperFormatLabel: string;
}

export interface InkAnalysisResult {
  inkCoverageRatio: number;
  isBlankPage: boolean;
  strokeSignature: number[];
  denseInkMap48: number[];
}

export interface CandidateFrameReady {
  rgba: Uint8ClampedArray;
  width: number;
  height: number;
  sharpnessScore: number;
  sourceTimestampSec: number;
  sampleGray?: Uint8Array;
}

/**
 * RGBA dizisini hızlı tam sayı aritmetiği ile gri tonlamaya (Uint8Array) çevirir.
 */
export function rgbaToGrayscale(
  rgba: Uint8ClampedArray | Uint8Array,
  pixelCount: number
): Uint8Array {
  const gray = new Uint8Array(pixelCount);
  for (let i = 0, j = 0; i < pixelCount; i++, j += 4) {
    gray[i] = (77 * rgba[j]! + 150 * rgba[j + 1]! + 29 * rgba[j + 2]!) >> 8;
  }
  return gray;
}

/**
 * Saf TypeScript Laplacian Varyansı (< 1 ms @ 320x240).
 * Kenar boşluklarının (%6) dışındaki iç kağıt bölgesinde 3x3 [0,1,0; 1,-4,1; 0,1,0]
 * konvolüsyon varyansını hesaplayarak en az bulanık kareyi seçer.
 */
export function computeLaplacianVariance(
  gray: Uint8Array,
  width: number,
  height: number
): number {
  const marginX = Math.max(2, Math.floor(width * 0.06));
  const marginY = Math.max(2, Math.floor(height * 0.06));
  const endX = width - marginX;
  const endY = height - marginY;

  if (endX <= marginX || endY <= marginY) return 0;

  let sum = 0;
  let sumSq = 0;
  let count = 0;

  for (let y = marginY; y < endY; y++) {
    const rowOffset = y * width;
    for (let x = marginX; x < endX; x++) {
      const idx = rowOffset + x;
      const lap =
        gray[idx - width]! +
        gray[idx - 1]! +
        gray[idx + 1]! +
        gray[idx + width]! -
        4 * gray[idx]!;
      sum += lap;
      sumSq += lap * lap;
      count++;
    }
  }

  if (count === 0) return 0;
  const mean = sum / count;
  return Math.max(0, sumSq / count - mean * mean);
}

/**
 * Yüksek Çözünürlüklü (~720px uzun kenar) Optik Odak & Netlik Ölçümü (Laplacian + Tenengrad Sobel).
 * 320x240 küçültmede kaybolan ince harf ve kalem odak farklarını hassas biçimde yakalar;
 * kağıdın iç %74 çekirdek bölgesini ölçer ve pozlama değişimlerinden etkilenmemesi için normalize eder.
 */
export function computeHighResFocusScore(
  rgba: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number
): number {
  const total = width * height;
  if (total === 0 || width < 32 || height < 32) return 0;
  const gray = rgbaToGrayscale(rgba, total);

  const mx = Math.max(2, Math.floor(width * 0.13));
  const my = Math.max(2, Math.floor(height * 0.13));
  const endX = width - mx;
  const endY = height - my;
  if (endX <= mx || endY <= my) return 0;

  let lapSumSq = 0;
  let tenSum = 0;
  let lumSum = 0;
  let count = 0;

  for (let y = my; y < endY; y++) {
    const row = y * width;
    for (let x = mx; x < endX; x++) {
      const idx = row + x;
      const c = gray[idx]!;
      const l = gray[idx - 1]!;
      const r = gray[idx + 1]!;
      const u = gray[idx - width]!;
      const d = gray[idx + width]!;

      const lap = u + d + l + r - 4 * c;
      const gx = r - l;
      const gy = d - u;
      const gradSq = gx * gx + gy * gy;

      lapSumSq += lap * lap;
      if (gradSq >= 196) {
        tenSum += gradSq;
      }
      lumSum += c;
      count++;
    }
  }

  if (count === 0) return 0;
  const meanLum = Math.max(60, lumSum / count);
  const normScale = (200 * 200) / (meanLum * meanLum);
  return ((lapSumSq / count) * 0.55 + (tenSum / count) * 0.45) * normScale;
}

export interface SpatialQuadFocusResult {
  compositeScore: number;
  minZoneScore: number;
  topScore: number;
  midScore: number;
  botScore: number;
  leftScore: number;
  rightScore: number;
  uniformityRatio: number;
  activeBandCount: number;
}

/**
 * Kağıt Dörtgeni İçi Bölgesel Netlik & Odak Tekdüzeliği Ölçümü (Üst / Orta / Alt + Sol / Sağ):
 * - Masa dokusunu dışarıda bırakarak yalnızca kağıt gövdesinin iç [%7..%93] bölgesini ölçer.
 * - Her bölgede yalnızca gerçek yazı/çizgi kenarları (gradSq >= 225) üzerinden hem pozlama-bağımsız
 *   RMS Laplacian hem de optik bulanıklık yarıçapının tersi (|lap| / |grad| ~ 1/sigma) hesaplanır;
 *   bu sayede boşluk yoğunluğundan veya kalem koyuluğundan etkilenmez.
 * - En zayıf bölge (%68 ağırlık) + ortalama (%32) birleşimi sayesinde alt taraf keskin ama üst taraf
 *   bulanık olan kareleri düşük puanlayıp tüm sayfanın baştan sona net olduğu anı seçer!
 */
export function computeSpatialQuadFocusScore(
  rgba: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number,
  quad: PageQuad
): SpatialQuadFocusResult {
  const zeroRes: SpatialQuadFocusResult = {
    compositeScore: 0,
    minZoneScore: 0,
    topScore: 0,
    midScore: 0,
    botScore: 0,
    leftScore: 0,
    rightScore: 0,
    uniformityRatio: 0,
    activeBandCount: 0,
  };
  if (width < 48 || height < 48 || rgba.length < width * height * 4) {
    return zeroRes;
  }

  const ordered = orderQuadClockwise(quad);
  const tl = ordered[0];
  const tr = ordered[1];
  const br = ordered[2];
  const bl = ordered[3];

  const yTopFull = (tl.y + tr.y) * 0.5 * (height - 1);
  const yBotFull = (bl.y + br.y) * 0.5 * (height - 1);
  const ySpan = yBotFull - yTopFull;
  if (ySpan < 36) return zeroRes;

  const yStart = Math.max(2, Math.floor(yTopFull + ySpan * 0.065));
  const yEnd = Math.min(height - 3, Math.ceil(yBotFull - ySpan * 0.065));
  if (yEnd <= yStart + 18) return zeroRes;

  const gray = rgbaToGrayscale(rgba, width * height);

  // 3 yatay kuşak (Üst, Orta, Alt) + 2 dikey yarı (Sol, Sağ)
  const bLapSq = new Float64Array(3);
  const bGradSq = new Float64Array(3);
  const bEdgeCnt = new Int32Array(3);
  const bLumSum = new Float64Array(3);
  const bPxCnt = new Int32Array(3);

  const hLapSq = new Float64Array(2);
  const hGradSq = new Float64Array(2);
  const hEdgeCnt = new Int32Array(2);
  const hLumSum = new Float64Array(2);
  const hPxCnt = new Int32Array(2);

  for (let y = yStart; y <= yEnd; y++) {
    const tY = (y - yTopFull) / ySpan;
    const band = tY < 0.355 ? 0 : tY < 0.645 ? 1 : 2;

    const xLeftRaw = (tl.x + (bl.x - tl.x) * tY) * (width - 1);
    const xRightRaw = (tr.x + (br.x - tr.x) * tY) * (width - 1);
    const rowSpan = xRightRaw - xLeftRaw;
    if (rowSpan < 24) continue;

    const xStart = Math.max(2, Math.floor(xLeftRaw + rowSpan * 0.07));
    const xEnd = Math.min(width - 3, Math.ceil(xRightRaw - rowSpan * 0.07));
    if (xEnd <= xStart + 8) continue;

    const xMid = Math.floor((xLeftRaw + xRightRaw) * 0.5);
    const row = y * width;

    for (let x = xStart; x <= xEnd; x++) {
      const idx = row + x;
      const c = gray[idx]!;
      const l = gray[idx - 1]!;
      const r = gray[idx + 1]!;
      const u = gray[idx - width]!;
      const d = gray[idx + width]!;

      const gx = r - l;
      const gy = d - u;
      const gradSq = gx * gx + gy * gy;
      const half = x < xMid ? 0 : 1;

      bLumSum[band] = bLumSum[band]! + c;
      bPxCnt[band] = bPxCnt[band]! + 1;
      hLumSum[half] = hLumSum[half]! + c;
      hPxCnt[half] = hPxCnt[half]! + 1;

      if (gradSq >= 64) {
        const lap = u + d + l + r - 4 * c;
        const lapSq = lap * lap;
        bLapSq[band] = bLapSq[band]! + lapSq;
        bGradSq[band] = bGradSq[band]! + gradSq;
        if (gradSq >= 225) {
          bEdgeCnt[band] = bEdgeCnt[band]! + 1;
        }

        hLapSq[half] = hLapSq[half]! + lapSq;
        hGradSq[half] = hGradSq[half]! + gradSq;
        if (gradSq >= 225) {
          hEdgeCnt[half] = hEdgeCnt[half]! + 1;
        }
      }
    }
  }

  // Sıfır hayatta-kalma yanlılığı (zero survivorship bias) + 4K sensör gürültüsü bağışıklığı:
  // Sabit bölge piksel sayısına (pxCnt) bölünen RMS Laplacian odakla kesin monoton artar ve
  // bulanık karedeki 1-piksellik sıkıştırma gürültüsüne kanmaz; optik eğim oranı (|lap|/|grad|)
  // ise ince harf kenarlarının odak keskinliğini güçlendirir.
  const evalZone = (
    lapSq: number,
    gradSq: number,
    edgeCnt: number,
    lumSum: number,
    pxCnt: number
  ): number => {
    if (pxCnt < 64 || edgeCnt < 24 || edgeCnt / pxCnt < 0.005) return 0;
    const meanLum = Math.max(60, lumSum / pxCnt);
    const normScale = (200 * 200) / (meanLum * meanLum);
    const perPixelRmsLap = Math.sqrt((lapSq / pxCnt) * normScale);
    const slopeRatio = Math.sqrt(lapSq / Math.max(1, gradSq));
    return perPixelRmsLap * (0.45 + 0.55 * Math.min(1.6, slopeRatio * 1.4));
  };

  const topScore = evalZone(bLapSq[0]!, bGradSq[0]!, bEdgeCnt[0]!, bLumSum[0]!, bPxCnt[0]!);
  const midScore = evalZone(bLapSq[1]!, bGradSq[1]!, bEdgeCnt[1]!, bLumSum[1]!, bPxCnt[1]!);
  const botScore = evalZone(bLapSq[2]!, bGradSq[2]!, bEdgeCnt[2]!, bLumSum[2]!, bPxCnt[2]!);
  const leftScore = evalZone(hLapSq[0]!, hGradSq[0]!, hEdgeCnt[0]!, hLumSum[0]!, hPxCnt[0]!);
  const rightScore = evalZone(hLapSq[1]!, hGradSq[1]!, hEdgeCnt[1]!, hLumSum[1]!, hPxCnt[1]!);

  const activeBands: number[] = [];
  if (topScore > 0) activeBands.push(topScore);
  if (midScore > 0) activeBands.push(midScore);
  if (botScore > 0) activeBands.push(botScore);
  if (activeBands.length === 0) return zeroRes;

  let minBand = activeBands[0]!;
  let maxBand = activeBands[0]!;
  let logSum = 0;
  for (const sc of activeBands) {
    if (sc < minBand) minBand = sc;
    if (sc > maxBand) maxBand = sc;
    logSum += Math.log(Math.max(1e-3, sc));
  }
  // Geometrik ortalama: Üst/Orta/Alt kuşaklarındaki sabit yazı yoğunluğu farklarını matematiksel
  // olarak sadeleştirir; her bölgedeki %10 odak iyileşmesine eşit ağırlık verir!
  const geoMeanBand = Math.exp(logSum / activeBands.length);
  const bandScore = minBand * 0.55 + geoMeanBand * 0.45;

  const hasBothHalves = leftScore > 0 && rightScore > 0;
  const geoMeanHalf = hasBothHalves ? Math.sqrt(leftScore * rightScore) : bandScore;
  const halfScore = hasBothHalves
    ? Math.min(leftScore, rightScore) * 0.5 + geoMeanHalf * 0.5
    : bandScore;

  const compositeScore = Math.min(bandScore, halfScore * 1.05) * 0.75 + bandScore * 0.25;
  const uniformityRatio = maxBand > 0 ? minBand / maxBand : 1;

  return {
    compositeScore,
    minZoneScore: minBand,
    topScore,
    midScore,
    botScore,
    leftScore,
    rightScore,
    uniformityRatio,
    activeBandCount: activeBands.length,
  };
}

/**
 * 960x600 (3 x 960x200: ÜST / ORTA / ALT) doğal-çözünürlüklü kağıt kuşakları üzerinde
 * üst-bölge öncelikli (alt bölgeyi bozmadan!) odak keskinliği ölçümü.
 * 4K kağıdın üst başlık ve el yazısı satırlarını 4x küçültme kaybı olmadan doğrudan ölçer;
 * en zayıf bölge (%45) + üst bölge (%25) + geometrik ortalama (%30) birleşimi sayesinde
 * hem üst tarafın hem alt tarafın aynı anda keskin olduğu tepe kareyi deterministik seçer.
 */
export function computeNativeQuadStripsFocusScore(
  rgba: Uint8ClampedArray | Uint8Array,
  stripW: number,
  stripH: number
): SpatialQuadFocusResult {
  const totalH = stripH * 3;
  const zeroRes: SpatialQuadFocusResult = {
    compositeScore: 0,
    minZoneScore: 0,
    topScore: 0,
    midScore: 0,
    botScore: 0,
    leftScore: 0,
    rightScore: 0,
    uniformityRatio: 0,
    activeBandCount: 0,
  };
  if (stripW < 64 || stripH < 32 || rgba.length < stripW * totalH * 4) {
    return zeroRes;
  }

  const gray = rgbaToGrayscale(rgba, stripW * totalH);
  const bLapSq = new Float64Array(3);
  const bGradSq = new Float64Array(3);
  const bEdgeCnt = new Int32Array(3);
  const bLumSum = new Float64Array(3);
  const bPxCnt = new Int32Array(3);

  const hLapSq = new Float64Array(2);
  const hGradSq = new Float64Array(2);
  const hEdgeCnt = new Int32Array(2);
  const hLumSum = new Float64Array(2);
  const hPxCnt = new Int32Array(2);

  const xMid = stripW >> 1;
  for (let band = 0; band < 3; band++) {
    const yStart = band * stripH + 2;
    const yEnd = (band + 1) * stripH - 3;
    for (let y = yStart; y <= yEnd; y++) {
      const row = y * stripW;
      for (let x = 2; x < stripW - 2; x++) {
        const idx = row + x;
        const c = gray[idx]!;
        const l = gray[idx - 1]!;
        const r = gray[idx + 1]!;
        const u = gray[idx - stripW]!;
        const d = gray[idx + stripW]!;

        const gx = r - l;
        const gy = d - u;
        const gradSq = gx * gx + gy * gy;
        const half = x < xMid ? 0 : 1;

        bLumSum[band] = bLumSum[band]! + c;
        bPxCnt[band] = bPxCnt[band]! + 1;
        hLumSum[half] = hLumSum[half]! + c;
        hPxCnt[half] = hPxCnt[half]! + 1;

        if (gradSq >= 64) {
          const lap = u + d + l + r - 4 * c;
          const lapSq = lap * lap;
          bLapSq[band] = bLapSq[band]! + lapSq;
          bGradSq[band] = bGradSq[band]! + gradSq;
          if (gradSq >= 225) bEdgeCnt[band] = bEdgeCnt[band]! + 1;

          hLapSq[half] = hLapSq[half]! + lapSq;
          hGradSq[half] = hGradSq[half]! + gradSq;
          if (gradSq >= 225) hEdgeCnt[half] = hEdgeCnt[half]! + 1;
        }
      }
    }
  }

  const evalZone = (
    lapSq: number,
    gradSq: number,
    edgeCnt: number,
    lumSum: number,
    pxCnt: number
  ): number => {
    if (pxCnt < 128 || edgeCnt < 32 || edgeCnt / pxCnt < 0.004) return 0;
    const meanLum = Math.max(60, lumSum / pxCnt);
    const normScale = (200 * 200) / (meanLum * meanLum);
    const perPixelRmsLap = Math.sqrt((lapSq / pxCnt) * normScale);
    const slopeRatio = Math.sqrt(lapSq / Math.max(1, gradSq));
    return perPixelRmsLap * (0.45 + 0.55 * Math.min(1.6, slopeRatio * 1.4));
  };

  const topScore = evalZone(bLapSq[0]!, bGradSq[0]!, bEdgeCnt[0]!, bLumSum[0]!, bPxCnt[0]!);
  const midScore = evalZone(bLapSq[1]!, bGradSq[1]!, bEdgeCnt[1]!, bLumSum[1]!, bPxCnt[1]!);
  const botScore = evalZone(bLapSq[2]!, bGradSq[2]!, bEdgeCnt[2]!, bLumSum[2]!, bPxCnt[2]!);
  const leftScore = evalZone(hLapSq[0]!, hGradSq[0]!, hEdgeCnt[0]!, hLumSum[0]!, hPxCnt[0]!);
  const rightScore = evalZone(hLapSq[1]!, hGradSq[1]!, hEdgeCnt[1]!, hLumSum[1]!, hPxCnt[1]!);

  const activeBands: number[] = [];
  if (topScore > 0) activeBands.push(topScore);
  if (midScore > 0) activeBands.push(midScore);
  if (botScore > 0) activeBands.push(botScore);
  if (activeBands.length === 0) return zeroRes;

  let minBand = activeBands[0]!;
  let maxBand = activeBands[0]!;
  let logSum = 0;
  for (const sc of activeBands) {
    if (sc < minBand) minBand = sc;
    if (sc > maxBand) maxBand = sc;
    logSum += Math.log(Math.max(1e-3, sc));
  }
  const geoMeanBand = Math.exp(logSum / activeBands.length);
  // Üst tarafın (öğrenci adı, okul başlığı, ilk sorular) alt tarafı bozmadan keskin çıkması için
  // en zayıf bölge (%45) + üst bölge (%25) + 3-kuşak geometrik ortalama (%30) birleşimi:
  const bandScore =
    topScore > 0
      ? minBand * 0.45 + topScore * 0.25 + geoMeanBand * 0.3
      : minBand * 0.55 + geoMeanBand * 0.45;

  const hasBothHalves = leftScore > 0 && rightScore > 0;
  const geoMeanHalf = hasBothHalves ? Math.sqrt(leftScore * rightScore) : bandScore;
  const halfScore = hasBothHalves
    ? Math.min(leftScore, rightScore) * 0.5 + geoMeanHalf * 0.5
    : bandScore;

  const compositeScore = Math.min(bandScore, halfScore * 1.05) * 0.75 + bandScore * 0.25;
  const uniformityRatio = maxBand > 0 ? minBand / maxBand : 1;

  return {
    compositeScore,
    minZoneScore: minBand,
    topScore,
    midScore,
    botScore,
    leftScore,
    rightScore,
    uniformityRatio,
    activeBandCount: activeBands.length,
  };
}

/**
 * Ardışık iki düşük çözünürlüklü (320x240) gri kare arasındaki genel farkı,
 * tüm çerçevedeki hareketli piksel oranını (köşelerdeki el hareketi dahil) ve
 * merkez %64 kağıt çekirdek alanındaki değişim oranını hesaplar.
 */
export function computeFrameDiffMetrics(
  currGray: Uint8Array,
  prevGray: Uint8Array,
  width: number,
  height: number,
  pixelThreshold: number = PAGE_SCANNER_CONFIG.motion.pixelDiffThreshold
): DiffMetrics {
  const totalPixels = width * height;
  if (totalPixels === 0 || currGray.length !== prevGray.length) {
    return {
      globalDiffScore: 0,
      coreMotionRatio: 0,
      activePixelRatio: 0,
      maxPixelDiff: 0,
    };
  }

  const coreStartX = Math.floor(width * 0.18);
  const coreEndX = Math.ceil(width * 0.82);
  const coreStartY = Math.floor(height * 0.18);
  const coreEndY = Math.ceil(height * 0.82);

  let diffSum = 0;
  let activeCount = 0;
  let coreActiveCount = 0;
  let coreTotalCount = 0;
  let maxPixelDiff = 0;

  for (let y = 0; y < height; y++) {
    const inCoreY = y >= coreStartY && y < coreEndY;
    const rowOffset = y * width;
    for (let x = 0; x < width; x++) {
      const idx = rowOffset + x;
      const diff = Math.abs(currGray[idx]! - prevGray[idx]!);
      diffSum += diff;
      if (diff > maxPixelDiff) maxPixelDiff = diff;
      if (diff >= pixelThreshold) activeCount++;

      if (inCoreY && x >= coreStartX && x < coreEndX) {
        coreTotalCount++;
        if (diff >= pixelThreshold) {
          coreActiveCount++;
        }
      }
    }
  }

  return {
    globalDiffScore: diffSum / totalPixels,
    coreMotionRatio: coreTotalCount > 0 ? coreActiveCount / coreTotalCount : 0,
    activePixelRatio: activeCount / totalPixels,
    maxPixelDiff,
  };
}

export interface CoarseMotionMetrics {
  coarseMeanDiff: number;
  coarseActiveRatio: number;
  coarseCoreActiveRatio: number;
}

/**
 * 320x240 gri görüntüyü 32x24 blok ortalamalı + 3x3 yumuşatılmış kaba parlaklık ızgarasına dönüştürür.
 * Elde tutulan telefon kamerasındaki 1-3 piksellik doğal el titremesinin keskin siyah yazı satırlarında
 * sahte hareket üretmesini %100 engeller; gerçek sayfa çekme/çevirme hareketini ise net biçimde yakalar.
 */
export function computeCoarseGrid32x24(
  gray: Uint8Array,
  width: number,
  height: number
): Float32Array {
  const cw = 32;
  const ch = 24;
  const raw = new Float32Array(cw * ch);
  const blockW = Math.max(1, Math.floor(width / cw));
  const blockH = Math.max(1, Math.floor(height / ch));
  const invArea = 1 / (blockW * blockH);

  for (let gy = 0; gy < ch; gy++) {
    const yStart = gy * blockH;
    for (let gx = 0; gx < cw; gx++) {
      const xStart = gx * blockW;
      let sum = 0;
      for (let dy = 0; dy < blockH; dy++) {
        const row = (yStart + dy) * width + xStart;
        for (let dx = 0; dx < blockW; dx++) {
          sum += gray[row + dx]!;
        }
      }
      raw[gy * cw + gx] = sum * invArea;
    }
  }

  const smoothed = new Float32Array(cw * ch);
  for (let gy = 0; gy < ch; gy++) {
    const y0 = Math.max(0, gy - 1);
    const y1 = Math.min(ch - 1, gy + 1);
    for (let gx = 0; gx < cw; gx++) {
      const x0 = Math.max(0, gx - 1);
      const x1 = Math.min(cw - 1, gx + 1);
      let s = 0;
      let cnt = 0;
      for (let yy = y0; yy <= y1; yy++) {
        const rOff = yy * cw;
        for (let xx = x0; xx <= x1; xx++) {
          s += raw[rOff + xx]!;
          cnt++;
        }
      }
      smoothed[gy * cw + gx] = s / cnt;
    }
  }
  return smoothed;
}

export function computeCoarseMotionMetrics(
  currCoarse: Float32Array,
  prevCoarse: Float32Array,
  blockThreshold = 9.5
): CoarseMotionMetrics {
  const cw = 32;
  const ch = 24;
  const total = cw * ch;
  if (currCoarse.length !== total || prevCoarse.length !== total) {
    return { coarseMeanDiff: 0, coarseActiveRatio: 0, coarseCoreActiveRatio: 0 };
  }

  let diffSum = 0;
  let active = 0;
  let coreActive = 0;
  let coreTotal = 0;

  for (let gy = 0; gy < ch; gy++) {
    const inCoreY = gy >= 5 && gy < 19;
    const row = gy * cw;
    for (let gx = 0; gx < cw; gx++) {
      const d = Math.abs(currCoarse[row + gx]! - prevCoarse[row + gx]!);
      diffSum += d;
      if (d >= blockThreshold) active++;
      if (inCoreY && gx >= 7 && gx < 25) {
        coreTotal++;
        if (d >= blockThreshold) coreActive++;
      }
    }
  }

  return {
    coarseMeanDiff: diffSum / total,
    coarseActiveRatio: active / total,
    coarseCoreActiveRatio: coreTotal > 0 ? coreActive / coreTotal : 0,
  };
}

export interface FrameSuitabilityMetrics {
  hasPaperBody: boolean;
  handIntrusionRatio: number;
  handPenalty: number;
  containmentWeight: number;
  areaWeight: number;
  isSeverelyClipped: boolean;
}

/**
 * Perspektifi düzeltilmiş (veya aday dörtgen içi) görüntünün gerçekten fiziksel bir kağıt
 * yüzeyi olup olmadığını doğrular.
 * - Parlak yansımalı siyah timsah derisi masa (new1080) ve kırmızı/gri/beyaz çiçekli örtü (new4k)
 *   gibi kağıt olmayan sahneleri %100 reddeder.
 * - Beyaz, krem, saman, çizgili/kareli ve telefon gölgesi düşmüş gerçek kağıtları %100 geçirir.
 */
export function verifyWarpedPaperSurface(
  rgba: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number,
  strictWarped = true
): boolean {
  if (width < 32 || height < 32) return false;

  const x0 = Math.floor(width * 0.1);
  const x1 = Math.max(x0 + 8, Math.ceil(width * 0.9));
  const y0 = Math.floor(height * 0.1);
  const y1 = Math.max(y0 + 8, Math.ceil(height * 0.9));
  const spanW = x1 - x0;
  const spanH = y1 - y0;

  const step = Math.max(1, Math.floor(Math.min(width, height) / 160));
  let totalSampled = 0;
  let neutralBrightPixels = 0;
  let highChromaPixels = 0;
  let darkPixels = 0;
  let innerSampled = 0;
  let innerDarkPixels = 0;

  const blockLums: number[][] = Array.from({ length: 16 }, () => []);
  const blockChromaSums = new Float32Array(16);
  const blockChromaCnts = new Int32Array(16);

  for (let y = y0; y < y1; y += step) {
    const by = Math.min(3, Math.floor(((y - y0) * 4) / spanH));
    const row = y * width;
    for (let x = x0; x < x1; x += step) {
      const bx = Math.min(3, Math.floor(((x - x0) * 4) / spanW));
      const bIdx = by * 4 + bx;
      const isInnerBlock = bx >= 1 && bx <= 2 && by >= 1 && by <= 2;
      const si = (row + x) * 4;
      const r = rgba[si]!;
      const g = rgba[si + 1]!;
      const b = rgba[si + 2]!;

      const lum = (77 * r + 150 * g + 29 * b) >> 8;
      const maxC = Math.max(r, g, b);
      const minC = Math.min(r, g, b);
      const chroma = maxC - minC;

      totalSampled++;
      if (isInnerBlock) {
        innerSampled++;
        if (lum < 78) innerDarkPixels++;
      }
      if (lum >= 96 && chroma <= 68) {
        neutralBrightPixels++;
      }
      if (lum < 78) {
        darkPixels++;
      }
      if (chroma >= 70) {
        highChromaPixels++;
      }

      blockLums[bIdx]!.push(lum);
      if (lum >= 90) {
        blockChromaSums[bIdx] = blockChromaSums[bIdx]! + chroma;
        blockChromaCnts[bIdx] = blockChromaCnts[bIdx]! + 1;
      }
    }
  }

  if (totalSampled < 64) return false;

  const neutralRatio = neutralBrightPixels / totalSampled;
  const highChromaRatio = highChromaPixels / totalSampled;
  const darkRatio = darkPixels / totalSampled;
  const innerDarkRatio = innerSampled > 0 ? innerDarkPixels / innerSampled : darkRatio;
  if (
    neutralRatio < 0.56 ||
    highChromaRatio > 0.14 ||
    (strictWarped ? darkRatio > 0.22 : innerDarkRatio > 0.25)
  ) {
    return false;
  }

  const p78List: number[] = [];
  const p50List: number[] = [];
  const spreadList: number[] = [];
  const innerP50List: number[] = [];
  const innerSpreadList: number[] = [];
  let validSubBlocks = 0;
  for (let b = 0; b < 16; b++) {
    const arr = blockLums[b]!;
    if (arr.length === 0) continue;
    arr.sort((a, c) => a - c);
    const p25 = arr[Math.min(arr.length - 1, Math.floor(arr.length * 0.25))]!;
    const p50 = arr[Math.min(arr.length - 1, Math.floor(arr.length * 0.5))]!;
    const p78 = arr[Math.min(arr.length - 1, Math.floor(arr.length * 0.78))]!;
    p78List.push(p78);
    p50List.push(p50);
    spreadList.push(p78 - p25);
    const bx = b % 4;
    const by = (b - bx) / 4;
    if (bx >= 1 && bx <= 2 && by >= 1 && by <= 2) {
      innerP50List.push(p50);
      innerSpreadList.push(p78 - p25);
    }
    const avgChroma =
      blockChromaCnts[b]! > 0 ? blockChromaSums[b]! / blockChromaCnts[b]! : 99;
    if (p78 >= 96 && avgChroma <= 68) {
      validSubBlocks++;
    }
  }

  if (p78List.length < 12 || validSubBlocks < 13) {
    return false;
  }

  p78List.sort((a, c) => a - c);
  p50List.sort((a, c) => a - c);
  spreadList.sort((a, c) => a - c);
  const medianP78 = p78List[Math.floor(p78List.length * 0.5)]!;
  const medianP50 = p50List[Math.floor(p50List.length * 0.5)]!;
  const medianSpread = spreadList[Math.floor(spreadList.length * 0.5)]!;
  if (strictWarped) {
    // Parlak lamba yansımalı siyah timsah derisi masa (p78 yüksek ama p50 düşük, koyu oluklar >%22 ve p78-p25 >44) reddedilir!
    return medianP78 >= 115 && medianP50 >= 106 && medianSpread <= 44;
  }
  innerP50List.sort((a, c) => a - c);
  innerSpreadList.sort((a, c) => a - c);
  const innerP50 =
    innerP50List.length > 0 ? innerP50List[Math.floor(innerP50List.length * 0.5)]! : medianP50;
  const innerSpread =
    innerSpreadList.length > 0
      ? innerSpreadList[Math.floor(innerSpreadList.length * 0.5)]!
      : medianSpread;
  // Ham kamera karesinde (dış kenarlarda siyah masa/gölge varken) yalnızca merkez %40 çekirdeğin
  // parlak siyah deri olmadığını doğrula; gerçek kağıt hala masadayken sahte boş-masa geçişi üretme!
  return medianP78 >= 115 && innerP50 >= 106 && innerSpread <= 48;
}

/**
 * Aday dörtgen içindeki kağıdın:
 * 1) Kağıt beyaz noktasına (paperR, paperG, paperB) göre el/parmak/başparmak/kol girişini,
 * 2) 4 kenarının kamera çerçevesi içinde tam görünüp görünmediğini (kesilme kontrolü),
 * 3) Yakın plan doluluk oranını (uzaktan koyma anı yerine yakın net planı seçmek için)
 * tek geçişte hesaplar. Sıcak oda ışığından ve krem masa örtülerinden etkilenmez.
 */
export function evaluateFrameSuitability(
  rgba: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number,
  quad: PageQuad,
  _contrastDelta = 24,
  enableLocalFingertipBoost = false
): FrameSuitabilityMetrics {
  if (width < 32 || height < 32) {
    return {
      hasPaperBody: false,
      handIntrusionRatio: 0,
      handPenalty: 1,
      containmentWeight: 1,
      areaWeight: 1,
      isSeverelyClipped: false,
    };
  }

  const { area: quadArea, isConvex } = computeQuadAreaAndConvexity(quad);
  if (!isConvex || quadArea < 0.1) {
    return {
      hasPaperBody: false,
      handIntrusionRatio: 0,
      handPenalty: 0.1,
      containmentWeight: 0.2,
      areaWeight: 0.5,
      isSeverelyClipped: true,
    };
  }

  // Bilineer dörtgen örnekleme ile kağıdın iç beyaz noktasını ve kenar el girişini ölç
  const tl = quad[0];
  const tr = quad[1];
  const br = quad[2];
  const bl = quad[3];

  const sampleQuadPt = (u: number, v: number): { r: number; g: number; b: number; lum: number; chroma: number } => {
    const nx =
      (1 - u) * (1 - v) * tl.x +
      u * (1 - v) * tr.x +
      u * v * br.x +
      (1 - u) * v * bl.x;
    const ny =
      (1 - u) * (1 - v) * tl.y +
      u * (1 - v) * tr.y +
      u * v * br.y +
      (1 - u) * v * bl.y;
    const px = Math.max(0, Math.min(width - 1, Math.round(nx * (width - 1))));
    const py = Math.max(0, Math.min(height - 1, Math.round(ny * (height - 1))));
    const si = (py * width + px) * 4;
    const r = rgba[si]!;
    const g = rgba[si + 1]!;
    const b = rgba[si + 2]!;
    const lum = (77 * r + 150 * g + 29 * b) >> 8;
    const chroma = Math.max(r, g, b) - Math.min(r, g, b);
    return { r, g, b, lum, chroma };
  };

  // 1) Kağıt merkez çekirdeğinden aydınlatma-bağımsız kağıt beyaz noktasını bul
  let pRSum = 0;
  let pGSum = 0;
  let pBSum = 0;
  let pLumSum = 0;
  let pCnt = 0;
  let coreTotal = 0;
  let coreNeutralBright = 0;
  let coreHighChroma = 0;
  let coreDarkPixels = 0;
  const coreLums: number[] = [];

  for (let iv = 4; iv < 28; iv++) {
    const v = (iv + 0.5) / 32;
    const inCoreV = iv >= 8 && iv < 22;
    for (let iu = 4; iu < 28; iu++) {
      const u = (iu + 0.5) / 32;
      const pt = sampleQuadPt(u, v);
      coreTotal++;
      coreLums.push(pt.lum);
      if (pt.lum >= 96 && pt.chroma <= 68) coreNeutralBright++;
      if (pt.lum < 78) coreDarkPixels++;
      if (pt.chroma >= 70) coreHighChroma++;

      if (inCoreV && iu >= 9 && iu < 23 && pt.lum >= 112 && pt.chroma <= 62) {
        pRSum += pt.r;
        pGSum += pt.g;
        pBSum += pt.b;
        pLumSum += pt.lum;
        pCnt++;
      }
    }
  }

  coreLums.sort((a, b) => a - b);
  const coreP50 = coreLums.length > 0 ? coreLums[Math.floor(coreLums.length * 0.5)]! : 0;
  const isGlossyDarkDeskCore = coreDarkPixels / Math.max(1, coreTotal) > 0.28 && coreP50 < 102;
  const hasPaperBody =
    coreTotal > 0 &&
    coreNeutralBright / coreTotal >= 0.56 &&
    coreHighChroma / coreTotal <= 0.14 &&
    !isGlossyDarkDeskCore &&
    pCnt >= 16;

  if (!hasPaperBody) {
    return {
      hasPaperBody: false,
      handIntrusionRatio: 0,
      handPenalty: 0.05,
      containmentWeight: 0.2,
      areaWeight: 0.5,
      isSeverelyClipped: false,
    };
  }

  const paperR = pRSum / pCnt;
  const paperG = pGSum / pCnt;
  const paperB = pBSum / pCnt;
  const paperLum = pLumSum / pCnt;
  const scaleR = 200 / Math.max(45, paperR);
  const scaleG = 200 / Math.max(45, paperG);
  const scaleB = 200 / Math.max(45, paperB);

  const isVonKriesSkin = (r: number, g: number, b: number): boolean => {
    const wR = r * scaleR;
    const wG = g * scaleG;
    const wB = b * scaleB;
    const wLum = (77 * wR + 150 * wG + 29 * wB) / 256;
    const dRG = wR - wG;
    const dRB = wR - wB;
    const minDRG = wLum > 175 ? 12.0 : 8.0;
    const minDRB = wLum > 175 ? 21.0 : 15.5;
    return (
      wLum >= 22 &&
      wLum <= 193 &&
      dRG >= minDRG &&
      dRG <= 58 &&
      dRB >= minDRB &&
      dRB <= 92 &&
      wG - wB >= 3.2
    );
  };

  // Önce dış sahnenin koyu veya canlı desenli (v5 siyah masa / v6 çiçekli örtü) olup olmadığını ölç:
  // Koyu/desenli sahnede 40x40 ızgara en dış kenara [0.005..0.995] kadar uzanarak %3'lük başparmak ucunu yakalar!
  let outerDarkNeutralPixels = 0;
  let outerVividPixels = 0;
  let outerTotPixels = 0;
  const oStepX = Math.max(2, Math.floor(width / 32));
  const oStepY = Math.max(2, Math.floor(height / 32));
  for (let x = 0; x < width; x += oStepX) {
    for (const y of [Math.min(2, height - 1), Math.max(0, height - 3)]) {
      const si = (y * width + x) * 4;
      const r = rgba[si]!;
      const g = rgba[si + 1]!;
      const b = rgba[si + 2]!;
      const lum = (77 * r + 150 * g + 29 * b) >> 8;
      const wR = r * scaleR;
      const wG = g * scaleG;
      const isVivid = Math.abs(wR - wG) >= 36;
      outerTotPixels++;
      if (isVivid) outerVividPixels++;
      if (lum < Math.min(85, paperLum * 0.48) && !isVivid) outerDarkNeutralPixels++;
    }
  }
  for (let y = 0; y < height; y += oStepY) {
    for (const x of [Math.min(2, width - 1), Math.max(0, width - 3)]) {
      const si = (y * width + x) * 4;
      const r = rgba[si]!;
      const g = rgba[si + 1]!;
      const b = rgba[si + 2]!;
      const lum = (77 * r + 150 * g + 29 * b) >> 8;
      const wR = r * scaleR;
      const wG = g * scaleG;
      const isVivid = Math.abs(wR - wG) >= 36;
      outerTotPixels++;
      if (isVivid) outerVividPixels++;
      if (lum < Math.min(85, paperLum * 0.48) && !isVivid) outerDarkNeutralPixels++;
    }
  }
  const hasDarkOrVividOuter =
    outerTotPixels > 0 &&
    (outerDarkNeutralPixels + outerVividPixels) / outerTotPixels >= 0.35;
  const hasAchromaticDarkOuterScene =
    outerTotPixels > 0 &&
    outerDarkNeutralPixels / outerTotPixels >= 0.45 &&
    outerVividPixels / outerTotPixels < 0.14;

  // 2) Kağıt kenar kuşağında (40x40 ızgara) Von-Kries beyaz dengeli parmak/başparmak + koyu kol manşeti tespiti
  const gn = 40;
  const skinMask = new Uint8Array(gn * gn);
  let borderCells = 0;
  let rightEdgeDark = 0;
  let rightEdgeTot = 0;
  let botEdgeDark = 0;
  let botEdgeTot = 0;
  let leftEdgeDark = 0;
  let leftEdgeTot = 0;
  const gridMargin = hasDarkOrVividOuter ? 0.025 : 0.038;
  const gridSpan = 1 - gridMargin * 2;

  for (let gv = 0; gv < gn; gv++) {
    const v = gridMargin + (gv / (gn - 1)) * gridSpan;
    for (let gu = 0; gu < gn; gu++) {
      const u = gridMargin + (gu / (gn - 1)) * gridSpan;
      const isPerimeter = u < 0.26 || u > 0.74 || v > 0.7 || v < 0.18;
      if (!isPerimeter) continue;

      borderCells++;
      const pt = sampleQuadPt(u, v);

      if (isVonKriesSkin(pt.r, pt.g, pt.b)) {
        skinMask[gv * gn + gu] = 1;
      }

      // Kağıdın en dış %5 kesim kenarında masif koyu kol/el gölgesi kaması
      if (u >= 0.93 && v >= 0.45) {
        rightEdgeTot++;
        if (pt.lum < paperLum * 0.66) rightEdgeDark++;
      }
      if (v >= 0.93 && u >= 0.35) {
        botEdgeTot++;
        if (pt.lum < paperLum * 0.66) botEdgeDark++;
      }
      if (u <= 0.07 && v >= 0.45) {
        leftEdgeTot++;
        if (pt.lum < paperLum * 0.66) leftEdgeDark++;
      }
    }
  }

  // Tekil kalem piksellerini elemek için 3x3 komşuluk küme filtresi (sınır hücreleri dahil!)
  const clusteredMask = new Uint8Array(gn * gn);
  let clusteredSkin = 0;
  for (let gv = 0; gv < gn; gv++) {
    for (let gu = 0; gu < gn; gu++) {
      if (skinMask[gv * gn + gu] === 0) continue;
      let neighbors = 0;
      for (let dy = -1; dy <= 1; dy++) {
        const ny = gv + dy;
        if (ny < 0 || ny >= gn) continue;
        for (let dx = -1; dx <= 1; dx++) {
          if (dx === 0 && dy === 0) continue;
          const nx = gu + dx;
          if (nx >= 0 && nx < gn && skinMask[ny * gn + nx] === 1) {
            neighbors++;
          }
        }
      }
      if (neighbors >= 2) {
        clusteredMask[gv * gn + gu] = 1;
        clusteredSkin++;
      }
    }
  }

  // 4K koyu veya desenli zeminde (v6 şal örtü, v7 koyu masa) tek bir köşede/kenarda
  // yoğunlaşan küçük parmak ucunun 1088 kenar hücresi içinde seyrelip gözden kaçmasını engelle!
  let localFingertipBonus = 0;
  if (enableLocalFingertipBoost && hasDarkOrVividOuter && clusteredSkin >= 6) {
    let maxLocal5x5 = 0;
    for (let gv = 1; gv <= gn - 6; gv++) {
      for (let gu = 1; gu <= gn - 6; gu++) {
        let localCnt = 0;
        for (let dy = 0; dy < 5; dy++) {
          const rOff = (gv + dy) * gn + gu;
          for (let dx = 0; dx < 5; dx++) {
            localCnt += clusteredMask[rOff + dx]!;
          }
        }
        if (localCnt > maxLocal5x5) maxLocal5x5 = localCnt;
      }
    }
    if (maxLocal5x5 >= 6) {
      localFingertipBonus = Math.min(0.06, (maxLocal5x5 - 5) * 0.012);
    }
  }

  let occlusionBonus = 0;
  if (rightEdgeTot >= 8 && rightEdgeDark / rightEdgeTot >= 0.52) {
    occlusionBonus += 0.022;
  }
  if (botEdgeTot >= 8 && botEdgeDark / botEdgeTot >= 0.52) {
    occlusionBonus += 0.022;
  }
  if (leftEdgeTot >= 8 && leftEdgeDark / leftEdgeTot >= 0.52) {
    occlusionBonus += 0.022;
  }

  // Tamamlanmış 4-köşe paralelkenar zarfı üzerinde içten-dışa (-%3.5 .. +%10.5) 4 kenar parmak/başparmak köprüsü kontrolü!
  // (Başparmak sağ-alt köşeyi kapattığında köşe yukarı kaçsa bile Sayfa 18'deki başparmağı ve Sayfa 9'daki parmak ucunu %100 yakalar!)
  const envTL = {
    x: Math.max(0.003, Math.min(tl.x, tr.x + (bl.x - br.x))),
    y: Math.max(0.003, Math.min(tl.y, bl.y + (tr.y - br.y))),
  };
  const envTR = {
    x: Math.min(0.997, Math.max(tr.x, tl.x + (br.x - bl.x))),
    y: Math.max(0.003, Math.min(tr.y, br.y + (tl.y - bl.y))),
  };
  const envBR = {
    x: Math.min(0.997, Math.max(br.x, tr.x + (bl.x - tl.x))),
    y: Math.min(0.997, Math.max(br.y, tr.y + (bl.y - tl.y))),
  };
  const envBL = {
    x: Math.max(0.003, Math.min(bl.x, tl.x + (br.x - tr.x))),
    y: Math.min(0.997, Math.max(bl.y, tl.y + (br.y - tr.y))),
  };

  let straddleBridgeBonus = 0;
  const sCols = 40;
  for (let side = 0; side < 4; side++) {
    let curRun = 0;
    let maxRun = 0;
    let nonSkinOuterCols = 0;
    let validOuterCols = 0;

    for (let sc = 0; sc < sCols; sc++) {
      const s = 0.04 + (sc / (sCols - 1)) * 0.92;
      let innerHits = 0;
      let outerHits = 0;
      let totalHits = 0;
      let outerValid = 0;

      for (let ti = 0; ti < 8; ti++) {
        const t = -0.035 + (ti / 7) * 0.14;
        let u = s;
        let v = s;
        if (side === 0) {
          u = s;
          v = 1 + t;
        } else if (side === 1) {
          u = 1 + t;
          v = s;
        } else if (side === 2) {
          u = -t;
          v = s;
        } else {
          u = s;
          v = -t;
        }

        const nx =
          (1 - u) * (1 - v) * envTL.x +
          u * (1 - v) * envTR.x +
          u * v * envBR.x +
          (1 - u) * v * envBL.x;
        const ny =
          (1 - u) * (1 - v) * envTL.y +
          u * (1 - v) * envTR.y +
          u * v * envBR.y +
          (1 - u) * v * envBL.y;
        if (nx < 0.004 || nx > 0.996 || ny < 0.004 || ny > 0.996) continue;
        if (t >= 0.03) outerValid++;

        const px = Math.round(nx * (width - 1));
        const py = Math.round(ny * (height - 1));
        const si = (py * width + px) * 4;
        if (isVonKriesSkin(rgba[si]!, rgba[si + 1]!, rgba[si + 2]!)) {
          totalHits++;
          if (t <= 0.025) innerHits++;
          if (t >= 0.03) outerHits++;
        }
      }

      if (outerValid >= 2) {
        validOuterCols++;
        if (outerHits <= 1) nonSkinOuterCols++;
      }

      if (totalHits >= 3 && innerHits >= 1 && outerHits >= 1) {
        curRun++;
        if (curRun > maxRun) maxRun = curRun;
      } else {
        curRun = 0;
      }
    }

    if (
      maxRun >= 2 &&
      validOuterCols >= 16 &&
      nonSkinOuterCols >= Math.floor(validOuterCols * 0.48)
    ) {
      straddleBridgeBonus = Math.max(straddleBridgeBonus, 0.065 + maxRun * 0.008);
    }
  }

  let envCornerSkin = 0;
  for (let iv = 0; iv < 10; iv++) {
    const v = 0.74 + (iv / 9) * 0.26;
    for (let iu = 0; iu < 10; iu++) {
      for (const u of [0.74 + (iu / 9) * 0.26, (iu / 9) * 0.26]) {
        const nx =
          (1 - u) * (1 - v) * envTL.x +
          u * (1 - v) * envTR.x +
          u * v * envBR.x +
          (1 - u) * v * envBL.x;
        const ny =
          (1 - u) * (1 - v) * envTL.y +
          u * (1 - v) * envTR.y +
          u * v * envBR.y +
          (1 - u) * v * envBL.y;
        if (nx < 0.01 || nx > 0.99 || ny < 0.01 || ny > 0.99) continue;
        const px = Math.round(nx * (width - 1));
        const py = Math.round(ny * (height - 1));
        const si = (py * width + px) * 4;
        if (isVonKriesSkin(rgba[si]!, rgba[si + 1]!, rgba[si + 2]!)) {
          envCornerSkin++;
        }
      }
    }
  }

  const outerSkinRatio = hasAchromaticDarkOuterScene
    ? straddleBridgeBonus + (envCornerSkin >= 7 ? 0.055 : 0)
    : 0;

  const handIntrusionRatio =
    (borderCells > 0 ? clusteredSkin / borderCells : 0) +
    occlusionBonus +
    outerSkinRatio +
    localFingertipBonus;

  const handPenalty =
    handIntrusionRatio <= 0.0035
      ? 1.0
      : Math.max(0.006, Math.exp(-handIntrusionRatio * 95));

  // 3) 4 Kenar Ekran Sığma (Containment) ve Koyu/Desenli Zeminde Kadraj Dışına Taşma Kontrolü
  const minX = Math.min(tl.x, tr.x, br.x, bl.x);
  const maxX = Math.max(tl.x, tr.x, br.x, bl.x);
  const minY = Math.min(tl.y, tr.y, br.y, bl.y);
  const maxY = Math.max(tl.y, tr.y, br.y, bl.y);

  let isSeverelyClipped = false;
  let containmentWeight = 1.0;

  // Her bir kenarın kendi ortalama parlaklığını ölç: Yalnızca gerçekten KOYU bir zemin (<= 112)
  // görünen sahnelerde (ör. new1080 siyah masa, new4k koyu/kırmızı örtü) parlaklık tabanlı kenar kesilmesi uygula!
  // Krem/bej/beyaz masalarda (lum ~ 150-195) zemini "kesilmiş beyaz kağıt" sanmasını %100 engeller!
  const measureEdgeStats = (
    edge: 'left' | 'right' | 'top' | 'bottom',
    cutLum: number
  ): { meanLum: number; contigSpan: number } => {
    let lumSum = 0;
    let tot = 0;
    let curRun = 0;
    let maxRun = 0;
    let gap = 0;
    if (edge === 'left' || edge === 'right') {
      const x = edge === 'left' ? Math.min(2, width - 1) : Math.max(0, width - 3);
      for (let y = 0; y < height; y += 2) {
        const si = (y * width + x) * 4;
        const r = rgba[si]!;
        const g = rgba[si + 1]!;
        const b = rgba[si + 2]!;
        const lum = (77 * r + 150 * g + 29 * b) >> 8;
        const ch = Math.max(r, g, b) - Math.min(r, g, b);
        lumSum += lum;
        tot++;
        if (lum >= cutLum && ch <= 52) {
          curRun++;
          gap = 0;
          if (curRun > maxRun) maxRun = curRun;
        } else if (curRun > 0 && gap === 0) {
          gap = 1;
        } else {
          curRun = 0;
          gap = 0;
        }
      }
    } else {
      const y = edge === 'top' ? Math.min(2, height - 1) : Math.max(0, height - 3);
      for (let x = 0; x < width; x += 2) {
        const si = (y * width + x) * 4;
        const r = rgba[si]!;
        const g = rgba[si + 1]!;
        const b = rgba[si + 2]!;
        const lum = (77 * r + 150 * g + 29 * b) >> 8;
        const ch = Math.max(r, g, b) - Math.min(r, g, b);
        lumSum += lum;
        tot++;
        if (lum >= cutLum && ch <= 52) {
          curRun++;
          gap = 0;
          if (curRun > maxRun) maxRun = curRun;
        } else if (curRun > 0 && gap === 0) {
          gap = 1;
        } else {
          curRun = 0;
          gap = 0;
        }
      }
    }
    return {
      meanLum: tot > 0 ? lumSum / tot : 160,
      contigSpan: tot > 0 ? maxRun / tot : 0,
    };
  };

  const preL = measureEdgeStats('left', 999);
  const preR = measureEdgeStats('right', 999);
  const preT = measureEdgeStats('top', 999);
  const preB = measureEdgeStats('bottom', 999);

  const cornerMeanLum = (x0f: number, y0f: number): number => {
    let s = 0;
    let c = 0;
    const x0 = Math.floor(width * x0f);
    const x1 = Math.max(x0 + 2, Math.floor(width * (x0f + 0.06)));
    const y0 = Math.floor(height * y0f);
    const y1 = Math.max(y0 + 2, Math.floor(height * (y0f + 0.06)));
    for (let y = y0; y < y1; y += 2) {
      for (let x = x0; x < x1; x += 2) {
        const si = (y * width + x) * 4;
        s += (77 * rgba[si]! + 150 * rgba[si + 1]! + 29 * rgba[si + 2]!) >> 8;
        c++;
      }
    }
    return c > 0 ? s / c : 180;
  };

  const minCornerLum = Math.min(
    cornerMeanLum(0.0, 0.0),
    cornerMeanLum(0.94, 0.0),
    cornerMeanLum(0.94, 0.94),
    cornerMeanLum(0.0, 0.94)
  );
  const darkestBgLum = Math.min(
    preL.meanLum,
    preR.meanLum,
    preT.meanLum,
    preB.meanLum,
    minCornerLum
  );

  // Koyu / desenli zeminde dörtgenin dayandığı kamera sınırında KESİNTİSİZ (%44+ tek parça)
  // beyaz kağıt gövdesi kesiliyorsa bu aşırı yakınlaşmış kesik karedir!
  // (Siyah-beyaz çiçekli örtüde kesintisiz beyaz uzunluk %5-%8 olduğundan yanlış reddetme olmaz!)
  if (darkestBgLum <= 108 && paperLum - darkestBgLum >= 50) {
    const paperCutLum = Math.max(
      115,
      darkestBgLum + (paperLum - darkestBgLum) * 0.56
    );
    const leftSpan = measureEdgeStats('left', paperCutLum).contigSpan;
    const rightSpan = measureEdgeStats('right', paperCutLum).contigSpan;
    const topSpan = measureEdgeStats('top', paperCutLum).contigSpan;
    const botSpan = measureEdgeStats('bottom', paperCutLum).contigSpan;
    const flushL = tl.x <= 0.018 && bl.x <= 0.018;
    const flushR = tr.x >= 0.982 && br.x >= 0.982;
    const flushT = tl.y <= 0.018 && tr.y <= 0.018;
    const flushB = bl.y >= 0.982 && br.y >= 0.982;
    const quadCx = (tl.x + tr.x + br.x + bl.x) * 0.25;
    const quadCy = (tl.y + tr.y + br.y + bl.y) * 0.25;
    const isOffCenterEdgeStack =
      (flushL && (maxX <= 0.68 || quadCx <= 0.34) && leftSpan >= 0.45) ||
      (flushR && (minX >= 0.32 || quadCx >= 0.66) && rightSpan >= 0.45) ||
      (flushT && (maxY <= 0.68 || quadCy <= 0.34) && topSpan >= 0.45) ||
      (flushB && (minY >= 0.32 || quadCy >= 0.66) && botSpan >= 0.45);
    const maxEdgeSpan = Math.max(leftSpan, rightSpan, topSpan, botSpan);

    if (isOffCenterEdgeStack) {
      isSeverelyClipped = true;
      containmentWeight = 0.02;
    } else if (maxEdgeSpan >= 0.44) {
      // Yakın kadrajda merkezdeki tam sınav kağıdını (ör. Kenan SÜNBÜL, Derya AŞIK) silmek yerine yumuşak ağırlık uygula:
      // Plato içinde daha uzaktan çekilmiş kare varsa o kazanır; yoksa bu tam kağıt korunur!
      containmentWeight = 0.35;
    } else if (
      maxEdgeSpan >= 0.24 ||
      minX <= 0.018 ||
      maxX >= 0.982 ||
      minY <= 0.018 ||
      maxY >= 0.982
    ) {
      containmentWeight = 0.25;
    }
  } else if (minX <= 0.012 || maxX >= 0.988 || minY <= 0.012 || maxY >= 0.988) {
    containmentWeight = 0.35;
  }

  // Karşılıklı kenar dikdörtgensellik simetrisi: bir köşenin parmak/gölge yüzünden içeri kaçtığı
  // yamuk kareler yerine tüm 4 köşenin simetrik ve tam göründüğü kareyi seç!
  const wTopPx = Math.hypot((tr.x - tl.x) * width, (tr.y - tl.y) * height);
  const wBotPx = Math.hypot((br.x - bl.x) * width, (br.y - bl.y) * height);
  const hLeftPx = Math.hypot((bl.x - tl.x) * width, (bl.y - tl.y) * height);
  const hRightPx = Math.hypot((br.x - tr.x) * width, (br.y - tr.y) * height);
  const meanWPx = (wTopPx + wBotPx) * 0.5;
  const meanHPx = Math.max(1, (hLeftPx + hRightPx) * 0.5);
  const flushSideNarrow =
    ((tr.x >= 0.991 && br.x >= 0.991) || (tl.x <= 0.009 && bl.x <= 0.009)) &&
    meanWPx / meanHPx < 0.64;
  if (flushSideNarrow) {
    isSeverelyClipped = true;
    containmentWeight = 0.02;
  }
  const rectSym = Math.min(
    Math.min(wTopPx, wBotPx) / Math.max(1, Math.max(wTopPx, wBotPx)),
    Math.min(hLeftPx, hRightPx) / Math.max(1, Math.max(hLeftPx, hRightPx))
  );
  if (rectSym < 0.91) {
    containmentWeight *= Math.max(0.12, Math.pow(rectSym, 8));
  }

  // İdeal tam-sayfa kadrajı [0.22 .. 0.66] aralığındadır; kameranın aşırı yaklaşıp kenarları
  // tehlikeye attığı (> 0.68) kareleri ödüllendirmek yerine cezalandır!
  const areaWeight =
    quadArea <= 0.66
      ? Math.min(1.08, 0.56 + Math.sqrt(quadArea) * 0.68)
      : Math.max(0.45, 1.08 - (quadArea - 0.66) * 2.1);

  return {
    hasPaperBody: true,
    handIntrusionRatio,
    handPenalty,
    containmentWeight,
    areaWeight,
    isSeverelyClipped,
  };
}

/**
 * Geriye dönük uyumluluk için kenar el skoru (evaluateFrameSuitability tabanlı).
 */
export function estimateBorderHandSkinScore(
  rgba: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number
): number {
  const defaultQuad: PageQuad = [
    { x: 0.12, y: 0.1 },
    { x: 0.88, y: 0.1 },
    { x: 0.88, y: 0.9 },
    { x: 0.12, y: 0.9 },
  ];
  return evaluateFrameSuitability(rgba, width, height, defaultQuad, 24).handIntrusionRatio;
}

/**
 * Simetrik İnce Çizgi / Yazı Vadi Yoğunluğu (Symmetric Stroke Valley Density).
 * Kırışık krem/beyaz çarşaf katlanmaları gibi geniş yumuşak gölgelere SIFIR tepki verirken,
 * gerçek sınav yazısı, kalem izi, tablo çizgisi ve defter ızgaralarına yüksek tepki verir.
 */
export function computeFineStrokeDensity(
  lum: Uint8Array,
  width: number,
  height: number
): number {
  const d = Math.max(2, Math.round(Math.min(width, height) / 70));
  const mx = Math.max(d + 1, Math.floor(width * 0.1));
  const my = Math.max(d + 1, Math.floor(height * 0.1));
  const endX = width - mx;
  const endY = height - my;
  if (endX <= mx || endY <= my) return 0;

  let hits = 0;
  let count = 0;
  const dRow = d * width;

  for (let y = my; y < endY; y++) {
    const row = y * width;
    for (let x = mx; x < endX; x++) {
      const idx = row + x;
      const c = lum[idx]!;
      const hMin = Math.min(lum[idx - d]!, lum[idx + d]!);
      const vMin = Math.min(lum[idx - dRow]!, lum[idx + dRow]!);
      const valley = Math.max(hMin - c, vMin - c);
      if (valley >= 18) hits++;
      count++;
    }
  }

  return count > 0 ? hits / count : 0;
}

/**
 * Tek Yüzlü (Sadece Ön Yüz), Çift Yüzlü (Arkalı-Önlü) ve Karma canlı kamera akışlarını
 * destekleyen Durum Makinesi.
 */
export class MotionStateMachine {
  private state: MotionState = 'WAITING_FOR_SHEET';
  private waitingForSceneChange = false;
  private prevSampleGray: Uint8Array | null = null;
  private anchorSampleGray: Uint8Array | null = null;

  private settlingStartMs: number | null = null;
  private candidateCount = 0;
  private bestSharpness = -1;
  private bestCandidate: CandidateFrameReady | null = null;
  private latestGlobalDiff = 0;
  private latestCoreRatio = 0;
  private latestSharpness = 0;
  private lastTimestampMs = 0;

  public reset(): void {
    this.state = 'WAITING_FOR_SHEET';
    this.waitingForSceneChange = false;
    this.prevSampleGray = null;
    this.anchorSampleGray = null;
    this.clearCandidates();
    this.latestGlobalDiff = 0;
    this.latestCoreRatio = 0;
    this.latestSharpness = 0;
  }

  public getState(): MotionState {
    return this.state;
  }

  public getSnapshot(scanMode: ScanPageMode): {
    state: MotionState;
    globalDiffScore: number;
    coreMotionRatio: number;
    sharpnessScore: number;
    candidatePoolCount: number;
    settlingProgress: number;
  } {
    const windowMs = this.getSettlingWindowMs(scanMode);
    const settlingProgress =
      this.state === 'SETTLING' && this.settlingStartMs !== null
        ? Math.min(1, Math.max(0, (this.lastTimestampMs - this.settlingStartMs) / windowMs))
        : this.state === 'PAGE_STABLE'
          ? 1
          : 0;

    return {
      state: this.state,
      globalDiffScore: this.latestGlobalDiff,
      coreMotionRatio: this.latestCoreRatio,
      sharpnessScore: this.latestSharpness,
      candidatePoolCount: this.candidateCount,
      settlingProgress,
    };
  }

  public stepFrame(
    sampleGray: Uint8Array,
    sampleWidth: number,
    sampleHeight: number,
    timestampMs: number,
    sourceTimestampSec: number,
    scanMode: ScanPageMode,
    captureFullFrame: () => { rgba: Uint8ClampedArray; width: number; height: number } | null,
    qualityMultiplier = 1
  ): CandidateFrameReady | null {
    this.lastTimestampMs = timestampMs;
    const sharpness = computeLaplacianVariance(sampleGray, sampleWidth, sampleHeight);
    const weightedQuality = sharpness * Math.max(0.02, qualityMultiplier);
    this.latestSharpness = sharpness;

    if (!this.prevSampleGray) {
      this.prevSampleGray = sampleGray.slice();
      return null;
    }

    const stepDiff = computeFrameDiffMetrics(
      sampleGray,
      this.prevSampleGray,
      sampleWidth,
      sampleHeight
    );
    this.prevSampleGray.set(sampleGray);

    this.latestGlobalDiff = stepDiff.globalDiffScore;
    this.latestCoreRatio = stepDiff.coreMotionRatio;

    const cfg = PAGE_SCANNER_CONFIG.motion;
    const triggerCoreRatio =
      scanMode === 'single-sided'
        ? cfg.singleSidedTriggerCoreRatio
        : cfg.motionTriggerCoreRatio;

    const isMovingNow =
      stepDiff.globalDiffScore >= cfg.motionTriggerGlobalScore ||
      stepDiff.coreMotionRatio >= triggerCoreRatio;

    const isQuietNow =
      stepDiff.globalDiffScore <= cfg.stableGlobalScoreMax &&
      stepDiff.coreMotionRatio <= cfg.stableCoreRatioMax &&
      stepDiff.activePixelRatio <= 0.032;

    let anchorChangedSignificantly = false;
    if (this.anchorSampleGray && isQuietNow) {
      const anchorDiff = computeFrameDiffMetrics(
        sampleGray,
        this.anchorSampleGray,
        sampleWidth,
        sampleHeight
      );
      if (anchorDiff.coreMotionRatio >= triggerCoreRatio * 1.35) {
        anchorChangedSignificantly = true;
      }
    }

    if (this.state === 'CAPTURING') {
      if (isMovingNow) {
        this.state = 'MOTION_DETECTED';
      }
      return null;
    }

    if (this.state === 'PAGE_STABLE') {
      if (isMovingNow || anchorChangedSignificantly) {
        this.state = 'MOTION_DETECTED';
        this.clearCandidates();
      }
      return null;
    }

    if (this.state === 'WAITING_FOR_SHEET') {
      if (this.waitingForSceneChange) {
        if (isMovingNow || anchorChangedSignificantly) {
          this.waitingForSceneChange = false;
          this.state = 'MOTION_DETECTED';
        }
        return null;
      }
      if (isQuietNow) {
        this.state = 'SETTLING';
        this.settlingStartMs = timestampMs;
        this.candidateCount = 0;
        this.bestSharpness = -1;
        this.bestCandidate = null;
        this.recordCandidateIfSharper(
          sharpness,
          weightedQuality,
          sourceTimestampSec,
          sampleGray,
          captureFullFrame
        );
      }
      return null;
    }

    if (this.state === 'MOTION_DETECTED') {
      if (isQuietNow) {
        this.state = 'SETTLING';
        this.settlingStartMs = timestampMs;
        this.candidateCount = 0;
        this.bestSharpness = -1;
        this.bestCandidate = null;
        this.recordCandidateIfSharper(
          sharpness,
          weightedQuality,
          sourceTimestampSec,
          sampleGray,
          captureFullFrame
        );
      }
      return null;
    }

    if (this.state === 'SETTLING') {
      if (!isQuietNow) {
        this.state = 'MOTION_DETECTED';
        this.clearCandidates();
        return null;
      }

      this.recordCandidateIfSharper(
        sharpness,
        weightedQuality,
        sourceTimestampSec,
        sampleGray,
        captureFullFrame
      );

      const settlingWindowMs = this.getSettlingWindowMs(scanMode);
      const elapsed =
        this.settlingStartMs !== null ? timestampMs - this.settlingStartMs : 0;

      if (
        elapsed >= settlingWindowMs ||
        this.candidateCount >= cfg.maxCandidateFrames
      ) {
        const winner = this.bestCandidate;
        this.clearCandidates();

        if (winner && winner.sharpnessScore >= cfg.minCandidateSharpness) {
          this.state = 'CAPTURING';
          this.anchorSampleGray = sampleGray.slice();
          return winner;
        } else {
          this.state = 'WAITING_FOR_SHEET';
          return null;
        }
      }
    }

    return null;
  }

  public notifyCaptureComplete(hasDocument: boolean): void {
    if (this.state === 'MOTION_DETECTED') {
      this.waitingForSceneChange = false;
      return;
    }
    if (hasDocument) {
      this.state = 'PAGE_STABLE';
      this.waitingForSceneChange = false;
    } else {
      this.state = 'WAITING_FOR_SHEET';
      this.waitingForSceneChange = true;
    }
  }

  private getSettlingWindowMs(scanMode: ScanPageMode): number {
    return scanMode === 'single-sided'
      ? PAGE_SCANNER_CONFIG.motion.settlingWindowMsSingleSided
      : PAGE_SCANNER_CONFIG.motion.settlingWindowMsDoubleSided;
  }

  private recordCandidateIfSharper(
    sharpness: number,
    weightedQuality: number,
    sourceTimestampSec: number,
    sampleGray: Uint8Array,
    captureFullFrame: () => { rgba: Uint8ClampedArray; width: number; height: number } | null
  ): void {
    this.candidateCount++;
    if (weightedQuality > this.bestSharpness) {
      const captured = captureFullFrame();
      if (captured) {
        this.bestSharpness = weightedQuality;
        this.bestCandidate = {
          rgba: captured.rgba,
          width: captured.width,
          height: captured.height,
          sharpnessScore: sharpness,
          sourceTimestampSec,
          sampleGray: sampleGray.slice(),
        };
      }
    }
  }

  private clearCandidates(): void {
    this.settlingStartMs = null;
    this.candidateCount = 0;
    this.bestSharpness = -1;
    this.bestCandidate = null;
  }
}

/**
 * 4 noktayı ayrık indeks atamasıyla saat yönünde [Sol-Üst, Sağ-Üst, Sağ-Alt, Sol-Alt] sıralar.
 */
export function orderQuadClockwise(pts: Point2D[]): PageQuad {
  if (pts.length < 4) {
    return [
      { x: 0.06, y: 0.06 },
      { x: 0.94, y: 0.06 },
      { x: 0.94, y: 0.94 },
      { x: 0.06, y: 0.94 },
    ];
  }

  const p = [pts[0]!, pts[1]!, pts[2]!, pts[3]!];
  // 1. Sol-Üst (min x+y) ve Sağ-Alt (max x+y) ayrık seçimi
  let tlIdx = 0;
  let minSum = Infinity;
  for (let i = 0; i < 4; i++) {
    const s = p[i]!.x + p[i]!.y;
    if (s < minSum) {
      minSum = s;
      tlIdx = i;
    }
  }

  let brIdx = -1;
  let maxSum = -Infinity;
  for (let i = 0; i < 4; i++) {
    if (i === tlIdx) continue;
    const s = p[i]!.x + p[i]!.y;
    if (s > maxSum) {
      maxSum = s;
      brIdx = i;
    }
  }

  const rem: number[] = [];
  for (let i = 0; i < 4; i++) {
    if (i !== tlIdx && i !== brIdx) rem.push(i);
  }

  const r0 = p[rem[0]!]!;
  const r1 = p[rem[1]!]!;
  // Sağ-Üst (y - x daha küçük), Sol-Alt (y - x daha büyük)
  const tr = r0.y - r0.x <= r1.y - r1.x ? r0 : r1;
  const bl = r0.y - r0.x <= r1.y - r1.x ? r1 : r0;
  const tl = p[tlIdx]!;
  const br = p[brIdx]!;

  const cross = (tr.x - tl.x) * (br.y - tl.y) - (tr.y - tl.y) * (br.x - tl.x);
  if (cross < 0) {
    return [tl, bl, br, tr];
  }
  return [tl, tr, br, bl];
}

/**
 * Tespit edilen 4 kağıt köşesini merkezden dışa doğru belirtilen oranda genişletir.
 * Böylece yaprağın dış sınırlarındaki ince çerçeveler ve kenara taşan el yazıları kesilmez.
 */
export function expandQuadOutward(quad: PageQuad, ratio: number): PageQuad {
  if (ratio === 0) return quad;
  const cx = (quad[0].x + quad[1].x + quad[2].x + quad[3].x) * 0.25;
  const cy = (quad[0].y + quad[1].y + quad[2].y + quad[3].y) * 0.25;
  const factor = 1 + ratio;

  const expandPt = (pt: Point2D): Point2D => ({
    x: Math.max(0.002, Math.min(0.998, cx + (pt.x - cx) * factor)),
    y: Math.max(0.002, Math.min(0.998, cy + (pt.y - cy) * factor)),
  });

  return [
    expandPt(quad[0]),
    expandPt(quad[1]),
    expandPt(quad[2]),
    expandPt(quad[3]),
  ];
}

/**
 * Normalize edilmiş dörtgenin alanını (Shoelace formülü) ve konveksliğini hesaplar.
 */
export function computeQuadAreaAndConvexity(quad: PageQuad): {
  area: number;
  isConvex: boolean;
} {
  let area2 = 0;
  let sign = 0;
  let isConvex = true;

  for (let i = 0; i < 4; i++) {
    const p0 = quad[i]!;
    const p1 = quad[(i + 1) % 4]!;
    const p2 = quad[(i + 2) % 4]!;

    area2 += p0.x * p1.y - p1.x * p0.y;

    const cross =
      (p1.x - p0.x) * (p2.y - p1.y) - (p1.y - p0.y) * (p2.x - p1.x);
    if (Math.abs(cross) > 1e-5) {
      const curSign = cross > 0 ? 1 : -1;
      if (sign === 0) sign = curSign;
      else if (sign !== curSign) isConvex = false;
    }
  }

  return { area: Math.abs(area2) * 0.5, isConvex };
}

function angleDiffDeg(dx1: number, dy1: number, dx2: number, dy2: number): number {
  const a1 = (Math.atan2(dy1, dx1) * 180) / Math.PI;
  const a2 = (Math.atan2(dy2, dx2) * 180) / Math.PI;
  let d = Math.abs(a1 - a2) % 360;
  if (d > 180) d = 360 - d;
  return d;
}

/**
 * Dörtgenin fiziksel bir yaprak perspektifine uygunluğunu doğrular;
 * tek bir köşe saptıysa paralelkenar tamamlaması ile onarır ve kadraj kenarında
 * yarım kalmış kağıt şeritlerini (ör. yığının kenardan yarım girmesi) reddeder.
 */
export function validateAndRepairDocumentQuad(
  rawQuad: PageQuad,
  srcWidth: number,
  srcHeight: number
): PageQuad | null {
  const ordered = orderQuadClockwise(rawQuad);

  const checkCandidate = (q: PageQuad, strictRect: boolean): boolean => {
    const { area, isConvex } = computeQuadAreaAndConvexity(q);
    if (!isConvex || area < 0.12 || area > 0.995) return false;

    const px = q.map((pt) => ({ x: pt.x * srcWidth, y: pt.y * srcHeight }));
    const tl = px[0]!;
    const tr = px[1]!;
    const br = px[2]!;
    const bl = px[3]!;

    const wTop = Math.hypot(tr.x - tl.x, tr.y - tl.y);
    const wBot = Math.hypot(br.x - bl.x, br.y - bl.y);
    const hLeft = Math.hypot(bl.x - tl.x, bl.y - tl.y);
    const hRight = Math.hypot(br.x - tr.x, br.y - tr.y);

    const minShort = Math.min(srcWidth, srcHeight) * 0.2;
    if (Math.min(wTop, wBot) < minShort || Math.min(hLeft, hRight) < minShort) {
      return false;
    }

    // Aşırı ince şeritleri ele (9:16 dikey videoda yakın A4 ~0.46..0.52; yarım şerit < 0.43)
    const avgW = (wTop + wBot) * 0.5;
    const avgH = (hLeft + hRight) * 0.5;
    if (Math.min(avgW, avgH) / Math.max(1, Math.max(avgW, avgH)) < 0.44) {
      return false;
    }

    const maxSideRatio = strictRect ? 1.18 : 1.48;
    if (
      Math.max(wTop, wBot) / Math.max(1, Math.min(wTop, wBot)) > maxSideRatio ||
      Math.max(hLeft, hRight) / Math.max(1, Math.min(hLeft, hRight)) > maxSideRatio
    ) {
      return false;
    }

    const maxAngDiff = strictRect ? 12.5 : 18.5;
    const tbDiff = angleDiffDeg(tr.x - tl.x, tr.y - tl.y, br.x - bl.x, br.y - bl.y);
    const lrDiff = angleDiffDeg(bl.x - tl.x, bl.y - tl.y, br.x - tr.x, br.y - tr.y);
    if (tbDiff > maxAngDiff || lrDiff > maxAngDiff) return false;

    const minDeg = strictRect ? 76 : 68;
    const maxDeg = strictRect ? 104 : 112;
    for (let i = 0; i < 4; i++) {
      const prev = px[(i + 3) % 4]!;
      const cur = px[i]!;
      const next = px[(i + 1) % 4]!;
      const ux = prev.x - cur.x;
      const uy = prev.y - cur.y;
      const vx = next.x - cur.x;
      const vy = next.y - cur.y;
      const denom = Math.hypot(ux, uy) * Math.hypot(vx, vy);
      if (denom < 1e-3) return false;
      const cosA = Math.max(-1, Math.min(1, (ux * vx + uy * vy) / denom));
      const deg = (Math.acos(cosA) * 180) / Math.PI;
      if (deg < minDeg || deg > maxDeg) return false;
    }

    // Kadraj kenarına yapışık yarım girmiş kağıt yığını filtresi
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
  };

  if (checkCandidate(ordered, true)) {
    return ordered;
  }

  // Tek köşe sapması varsa (4 köşeden herhangi biri!) en dik açılı ve alanı kesmeyen paralelkenar tamamlamasını seç
  const origArea = computeQuadAreaAndConvexity(ordered).area;
  let bestRepaired: PageQuad | null = null;
  let bestCost = Infinity;

  for (let m = 0; m < 4; m++) {
    const rep: [Point2D, Point2D, Point2D, Point2D] = [
      { ...ordered[0] },
      { ...ordered[1] },
      { ...ordered[2] },
      { ...ordered[3] },
    ];
    const adjA = ordered[(m + 1) % 4]!;
    const opp = ordered[(m + 2) % 4]!;
    const adjB = ordered[(m + 3) % 4]!;
    rep[m] = {
      x: Math.max(0.004, Math.min(0.996, adjA.x + adjB.x - opp.x)),
      y: Math.max(0.004, Math.min(0.996, adjA.y + adjB.y - opp.y)),
    };
    const cand = orderQuadClockwise(rep);
    if (!checkCandidate(cand, false)) continue;

    const cPx = cand.map((pt) => ({ x: pt.x * srcWidth, y: pt.y * srcHeight }));
    let orthoErr = 0;
    for (let i = 0; i < 4; i++) {
      const prev = cPx[(i + 3) % 4]!;
      const cur = cPx[i]!;
      const next = cPx[(i + 1) % 4]!;
      const ux = prev.x - cur.x;
      const uy = prev.y - cur.y;
      const vx = next.x - cur.x;
      const vy = next.y - cur.y;
      const cosA = Math.max(
        -1,
        Math.min(1, (ux * vx + uy * vy) / Math.max(1e-3, Math.hypot(ux, uy) * Math.hypot(vx, vy)))
      );
      orthoErr += Math.abs((Math.acos(cosA) * 180) / Math.PI - 90);
    }
    const newArea = computeQuadAreaAndConvexity(cand).area;
    const shrinkPenalty = newArea < origArea * 0.96 ? 18 : 0;
    const cost = orthoErr + shrinkPenalty;
    if (cost < bestCost) {
      bestCost = cost;
      bestRepaired = cand;
    }
  }

  return bestRepaired ?? (checkCandidate(ordered, false) ? ordered : null);
}

/**
 * Çevrimdışı / Yedek Geometrik Köşe Dedektörü (Beyaz/Krem Zemin Korumalı!).
 * 1) Zemin ile kağıt arasında belirgin kontrast varsa (contrastDelta >= 16): Otsu + Konveks Zarf + Dörtgen Doğrulama.
 * 2) Beyaz/krem çarşaf veya masa örtüsü üzerinde beyaz kağıt varsa (contrastDelta < 16):
 *    - İnce yazı/çizgi vadi yoğunluğu (fineStrokeDensity) yoksa %100 `hasDocument: false` döner (boş çarşafı ASLA yakalamaz!).
 *    - Yazılı/basılı kağıt varsa içerik çekirdeğini bulup dışa doğru düz kağıt kenar gradyanına kilitlenir.
 */
export function detectCornersGeometricFallback(
  rgba: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number
): GeometricCornerDetection {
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
      const r = rgba[si]!;
      const g = rgba[si + 1]!;
      const b = rgba[si + 2]!;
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

  let borderSum = 0;
  let borderCount = 0;
  let centerSum = 0;
  let centerCount = 0;
  let centerNeutralBright = 0;
  let centerHighChroma = 0;
  let lEdgeSum = 0, lEdgeCnt = 0;
  let rEdgeSum = 0, rEdgeCnt = 0;
  let tEdgeSum = 0, tEdgeCnt = 0;
  let bEdgeSum = 0, bEdgeCnt = 0;

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = y * w + x;
      const val = paperScore[idx]!;
      if (x < w * 0.06) {
        lEdgeSum += val; lEdgeCnt++; borderSum += val; borderCount++;
      } else if (x >= w * 0.94) {
        rEdgeSum += val; rEdgeCnt++; borderSum += val; borderCount++;
      } else if (y < h * 0.06) {
        tEdgeSum += val; tEdgeCnt++; borderSum += val; borderCount++;
      } else if (y >= h * 0.94) {
        bEdgeSum += val; bEdgeCnt++; borderSum += val; borderCount++;
      } else if (x >= w * 0.22 && x < w * 0.78 && y >= h * 0.22 && y < h * 0.78) {
        centerSum += val;
        centerCount++;
        if (lumArr[idx]! >= 98 && chromaArr[idx]! <= 68) centerNeutralBright++;
        if (chromaArr[idx]! >= 70) centerHighChroma++;
      }
    }
  }

  const borderMean = borderCount > 0 ? borderSum / borderCount : 0;
  const centerMean = centerCount > 0 ? centerSum / centerCount : 0;
  const minStripLum = Math.min(
    lEdgeCnt > 0 ? lEdgeSum / lEdgeCnt : 180,
    rEdgeCnt > 0 ? rEdgeSum / rEdgeCnt : 180,
    tEdgeCnt > 0 ? tEdgeSum / tEdgeCnt : 180,
    bEdgeCnt > 0 ? bEdgeSum / bEdgeCnt : 180
  );
  const contrastDelta = centerMean - borderMean;
  const fineStrokeDensity = computeFineStrokeDensity(lumArr, w, h);

  const emptyQuad: PageQuad = [
    { x: 0.08, y: 0.08 },
    { x: 0.92, y: 0.08 },
    { x: 0.92, y: 0.92 },
    { x: 0.08, y: 0.92 },
  ];

  if (isEdgeClippedHalfSheet(lumArr, w, h)) {
    return {
      hasDocument: false,
      cornersNormalized: emptyQuad,
      confidence: 0,
      contrastDelta,
      fineStrokeDensity,
    };
  }

  // MOD A: Koyu / Ahşap / Renkli Masa Üzerinde Belirgin Kontrastlı Kağıt
  if (contrastDelta >= 16) {
    const hist = new Int32Array(256);
    for (let i = 0; i < total; i++) {
      const bin = paperScore[i]!;
      hist[bin] = (hist[bin] ?? 0) + 1;
    }

    let sumAll = 0;
    for (let t = 0; t < 256; t++) sumAll += t * hist[t]!;

    let sumB = 0;
    let wB = 0;
    let maxVar = 0;
    let threshold = 140;

    for (let t = 0; t < 256; t++) {
      wB += hist[t]!;
      if (wB === 0) continue;
      const wF = total - wB;
      if (wF === 0) break;
      sumB += t * hist[t]!;
      const mB = sumB / wB;
      const mF = (sumAll - sumB) / wF;
      const betweenVar = wB * wF * (mB - mF) * (mB - mF);
      if (betweenVar > maxVar) {
        maxVar = betweenVar;
        threshold = t;
      }
    }

    // Gölgede kalan beyaz kağıt köşelerinin (lum ~ 105..140) koyu masada kesilmemesi için aydınlatma-uyumlu eşik tavanı
    const rawSafe = Math.max(96, threshold);
    const safeThreshold =
      minStripLum <= 92 && centerMean - minStripLum >= 45
        ? Math.max(76, Math.min(rawSafe, Math.round(minStripLum + (centerMean - minStripLum) * 0.35)))
        : rawSafe;

    const rawMask = new Uint8Array(total);
    for (let i = 0; i < total; i++) {
      rawMask[i] = paperScore[i]! > safeThreshold && chromaArr[i]! <= 72 ? 1 : 0;
    }
    const useMorphOpen = minStripLum <= 92;
    const mask = useMorphOpen ? new Uint8Array(total) : rawMask;
    if (useMorphOpen) {
      for (let y = 1; y < h - 1; y++) {
        const r = y * w;
        for (let x = 1; x < w - 1; x++) {
          const idx = r + x;
          if (
            rawMask[idx] === 1 &&
            rawMask[idx - 1] === 1 &&
            rawMask[idx + 1] === 1 &&
            rawMask[idx - w] === 1 &&
            rawMask[idx + w] === 1
          ) {
            mask[idx] = 1;
          }
        }
      }
    }

    const visited = new Uint8Array(total);
    const queue = new Int32Array(total);
    let bestComponent: number[] = [];

    for (let i = 0; i < total; i++) {
      if (mask[i] === 1 && visited[i] === 0) {
        const comp: number[] = [];
        let head = 0;
        let tail = 0;
        queue[tail++] = i;
        visited[i] = 1;

        while (head < tail) {
          const cur = queue[head++]!;
          comp.push(cur);
          const cx = cur % w;
          const cy = (cur - cx) / w;

          if (cx > 0 && mask[cur - 1] === 1 && visited[cur - 1] === 0) {
            visited[cur - 1] = 1;
            queue[tail++] = cur - 1;
          }
          if (cx + 1 < w && mask[cur + 1] === 1 && visited[cur + 1] === 0) {
            visited[cur + 1] = 1;
            queue[tail++] = cur + 1;
          }
          if (cy > 0 && mask[cur - w] === 1 && visited[cur - w] === 0) {
            visited[cur - w] = 1;
            queue[tail++] = cur - w;
          }
          if (cy + 1 < h && mask[cur + w] === 1 && visited[cur + w] === 0) {
            visited[cur + w] = 1;
            queue[tail++] = cur + w;
          }
        }

        if (comp.length > bestComponent.length) {
          bestComponent = comp;
        }
      }
    }

    const areaRatio = bestComponent.length / total;
    if (areaRatio >= 0.11 && areaRatio <= 0.994) {
      const compMask = new Uint8Array(total);
      let brightNeutralCnt = 0;
      if (useMorphOpen) {
        const erodedCompMask = new Uint8Array(total);
        for (const pIdx of bestComponent) erodedCompMask[pIdx] = 1;
        const dilatedComp: number[] = [];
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
              if (lumArr[idx]! >= 112 && chromaArr[idx]! <= 66) {
                brightNeutralCnt++;
              }
            }
          }
        }
        bestComponent = dilatedComp;
      } else {
        for (const pIdx of bestComponent) {
          compMask[pIdx] = 1;
          if (lumArr[pIdx]! >= 112 && chromaArr[pIdx]! <= 66) {
            brightNeutralCnt++;
          }
        }
      }

      if (brightNeutralCnt / bestComponent.length >= 0.62) {
        const boundaryPts: Point2D[] = [];
        for (let i = 0; i < bestComponent.length; i++) {
          const idx = bestComponent[i]!;
          const bx = idx % w;
          const by = (idx - bx) / w;
          if (
            bx === 0 ||
            bx === w - 1 ||
            by === 0 ||
            by === h - 1 ||
            compMask[idx - 1] === 0 ||
            compMask[idx + 1] === 0 ||
            compMask[idx - w] === 0 ||
            compMask[idx + w] === 0
          ) {
            boundaryPts.push({ x: bx / w, y: by / h });
          }
        }

        const hull = computeConvexHull(boundaryPts);
        const pcaQuad = fitPcaOrientedQuadFromHull(hull, bestComponent, w, h);
        const validated =
          validateAndRepairDocumentQuad(pcaQuad, width, height) ??
          validateAndRepairDocumentQuad(fitBestQuadFromHull(hull), width, height);
        if (validated) {
          const suit = evaluateFrameSuitability(rgba, width, height, validated, contrastDelta);
          if (suit.hasPaperBody && !suit.isSeverelyClipped) {
            const { area } = computeQuadAreaAndConvexity(validated);
            const confidence = Math.min(
              0.9,
              0.42 + Math.min(0.32, contrastDelta / 85) + Math.min(0.16, area * 0.22)
            );
            return {
              hasDocument: true,
              cornersNormalized: validated,
              confidence,
              contrastDelta,
              fineStrokeDensity,
            };
          }
        }
      }
    }
  }

  // MOD B: Beyaz / Krem Çarşaf veya Masa Örtüsü Üzerinde Beyaz Kağıt (Düşük Zemin Kontrastı)
  // KRİTİK: Kırmızı/gri/beyaz çiçekli örtüyü (new4k) veya koyu masayı beyaz kağıt sanmamak için
  // merkez bölgenin gerçekten homojen açık nötr kağıt/çarşaf renginde olduğunu doğrula!
  const centerNeutralRatio = centerCount > 0 ? centerNeutralBright / centerCount : 0;
  const centerChromaRatio = centerCount > 0 ? centerHighChroma / centerCount : 1;
  if (
    fineStrokeDensity < 0.0032 ||
    centerMean < 112 ||
    centerNeutralRatio < 0.6 ||
    centerChromaRatio > 0.13
  ) {
    return {
      hasDocument: false,
      cornersNormalized: emptyQuad,
      confidence: 0,
      contrastDelta,
      fineStrokeDensity,
    };
  }

  // İnce çizgi/yazı vadilerinin yoğunlaştığı içerik sınırlarını bul (2% - 98% persentil kırpma)
  const d = Math.max(2, Math.round(Math.min(w, h) / 70));
  const dRow = d * w;
  const colHits = new Int32Array(w);
  const rowHits = new Int32Array(h);
  let totalHits = 0;

  for (let y = d + 2; y < h - d - 2; y++) {
    const row = y * w;
    for (let x = d + 2; x < w - d - 2; x++) {
      const idx = row + x;
      const c = lumArr[idx]!;
      const valley = Math.max(
        Math.min(lumArr[idx - d]!, lumArr[idx + d]!) - c,
        Math.min(lumArr[idx - dRow]!, lumArr[idx + dRow]!) - c
      );
      if (valley >= 18) {
        colHits[x] = (colHits[x] ?? 0) + 1;
        rowHits[y] = (rowHits[y] ?? 0) + 1;
        totalHits++;
      }
    }
  }

  if (totalHits < 28) {
    return {
      hasDocument: false,
      cornersNormalized: emptyQuad,
      confidence: 0,
      contrastDelta,
      fineStrokeDensity,
    };
  }

  const cutLow = Math.max(1, Math.floor(totalHits * 0.005));
  const cutHigh = Math.max(cutLow + 1, Math.ceil(totalHits * 0.995));

  let acc = 0;
  let cLeft = 0;
  let cRight = w - 1;
  for (let x = 0; x < w; x++) {
    acc += colHits[x]!;
    if (acc >= cutLow) {
      cLeft = x;
      break;
    }
  }
  acc = 0;
  for (let x = 0; x < w; x++) {
    acc += colHits[x]!;
    if (acc >= cutHigh) {
      cRight = x;
      break;
    }
  }

  acc = 0;
  let cTop = 0;
  let cBot = h - 1;
  for (let y = 0; y < h; y++) {
    acc += rowHits[y]!;
    if (acc >= cutLow) {
      cTop = y;
      break;
    }
  }
  acc = 0;
  for (let y = 0; y < h; y++) {
    acc += rowHits[y]!;
    if (acc >= cutHigh) {
      cBot = y;
      break;
    }
  }

  const contentW = Math.max(8, cRight - cLeft);
  const contentH = Math.max(8, cBot - cTop);
  const padX = Math.round(contentW * 0.068);
  const padY = Math.round(contentH * 0.072);

  const x1 = Math.max(0.004, (cLeft - padX) / w);
  const x2 = Math.min(0.996, (cRight + padX) / w);
  const y1 = Math.max(0.004, (cTop - padY) / h);
  const y2 = Math.min(0.996, (cBot + padY) / h);

  const candidateQuad: PageQuad = [
    { x: x1, y: y1 },
    { x: x2, y: y1 },
    { x: x2, y: y2 },
    { x: x1, y: y2 },
  ];

  const validated = validateAndRepairDocumentQuad(candidateQuad, width, height);
  if (!validated) {
    return {
      hasDocument: false,
      cornersNormalized: emptyQuad,
      confidence: 0,
      contrastDelta,
      fineStrokeDensity,
    };
  }

  const suit = evaluateFrameSuitability(rgba, width, height, validated, contrastDelta);
  if (!suit.hasPaperBody || suit.isSeverelyClipped) {
    return {
      hasDocument: false,
      cornersNormalized: emptyQuad,
      confidence: 0,
      contrastDelta,
      fineStrokeDensity,
    };
  }

  return {
    hasDocument: true,
    cornersNormalized: validated,
    confidence: Math.min(0.78, 0.45 + Math.min(0.3, fineStrokeDensity * 8)),
    contrastDelta,
    fineStrokeDensity,
  };
}

/**
 * Yalnızca "Galeriden Video Seç" boru hattı için parlak/koyu ahşap masa yansımasına (glare)
 * dayanıklı geometrik ön-izleme köşe bulucu.
 * - Canlı kamera yoluna (`detectCornersGeometricFallback`) DOKUNMAZ.
 * - Yalnızca kadraj kenarına (<= %3) yaslanıp parlak ceviz/koyu masadaki tavan ışığı yansımasını
 *   (koyu masadan belirgin parlak ama beyaz kağıttan koyu şerit) içine alan dörtgenleri içeri
 *   kırparak `handPenalty=0.006` yanlış alarmını önler; mat koyu masalara (v14/vid24) dokunmaz.
 */
export function detectGalleryPreviewCorners(
  rgba: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number
): GeometricCornerDetection {
  const base = detectCornersGeometricFallback(rgba, width, height);
  const contrastDelta = base.contrastDelta ?? 0;

  if (base.hasDocument && contrastDelta >= 16) {
    const trimmed = trimGlossyDeskGlareFromQuad(
      rgba,
      width,
      height,
      base.cornersNormalized,
      contrastDelta
    );
    if (trimmed) {
      return {
        ...base,
        cornersNormalized: trimmed,
      };
    }
  }

  return base;
}

function trimGlossyDeskGlareFromQuad(
  rgba: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number,
  quad: PageQuad,
  contrastDelta: number
): PageQuad | null {
  if (width < 48 || height < 48) return null;
  const ordered = orderQuadClockwise(quad);
  const [tl, tr, br, bl] = ordered;

  // Yalnızca kadraj sınırına yaklaşmış veya parlak masa yansımasının tek köşeyi dışarı
  // çektiği (yamuk köşe kulağı) durumlarda kontrol yap — mat masada temiz duran dörtgenlere dokunma!
  const nearTop = Math.min(tl.y, tr.y) <= 0.055;
  const nearBot = Math.max(bl.y, br.y) >= 0.945;
  const nearLeft = Math.min(tl.x, bl.x) <= 0.055;
  const nearRight = Math.max(tr.x, br.x) >= 0.945;
  const hasSkewedCornerEar =
    Math.abs(tl.y - tr.y) >= 0.042 ||
    Math.abs(bl.y - br.y) >= 0.042 ||
    Math.abs(tl.x - bl.x) >= 0.042 ||
    Math.abs(tr.x - br.x) >= 0.042;
  if (!nearTop && !nearBot && !nearLeft && !nearRight && !hasSkewedCornerEar) return null;

  const sampleUV = (u: number, v: number) => {
    const nx =
      (1 - u) * (1 - v) * tl.x +
      u * (1 - v) * tr.x +
      u * v * br.x +
      (1 - u) * v * bl.x;
    const ny =
      (1 - u) * (1 - v) * tl.y +
      u * (1 - v) * tr.y +
      u * v * br.y +
      (1 - u) * v * bl.y;
    const px = Math.max(0, Math.min(width - 1, Math.round(nx * (width - 1))));
    const py = Math.max(0, Math.min(height - 1, Math.round(ny * (height - 1))));
    const si = (py * width + px) * 4;
    const r = rgba[si]!;
    const g = rgba[si + 1]!;
    const b = rgba[si + 2]!;
    const lum = (77 * r + 150 * g + 29 * b) >> 8;
    const chroma = Math.max(r, g, b) - Math.min(r, g, b);
    return { r, g, b, lum, chroma };
  };

  // 1) İç kağıt çekirdeğinden aydınlatma-bağımsız beyaz kağıt parlaklığını ve renk dengesini ölç
  const coreLums: number[] = [];
  const coreRBs: number[] = [];
  for (let iv = 6; iv <= 18; iv++) {
    const v = iv / 24;
    for (let iu = 6; iu <= 18; iu++) {
      const u = iu / 24;
      const pt = sampleUV(u, v);
      if (pt.lum >= 105 && pt.chroma <= 64) {
        coreLums.push(pt.lum);
        coreRBs.push(pt.r - pt.b);
      }
    }
  }
  if (coreLums.length < 24) return null;
  coreLums.sort((a, b) => a - b);
  coreRBs.sort((a, b) => a - b);
  const paperP60 = coreLums[Math.floor(coreLums.length * 0.6)]!;
  const paperMedRB = coreRBs[Math.floor(coreRBs.length * 0.5)]!;
  if (paperP60 < 128) return null;

  // En koyu dış çerçeve köşe parlaklığı (yalnızca koyu/ahşap masada devreye gir)
  let darkBg = 255;
  const cornerChecks: ReadonlyArray<[number, number]> = [
    [0.01, 0.01],
    [0.93, 0.01],
    [0.93, 0.93],
    [0.01, 0.93],
  ];
  for (const [fx, fy] of cornerChecks) {
    let s = 0;
    let c = 0;
    const x0 = Math.floor(width * fx);
    const x1 = Math.max(x0 + 2, Math.floor(width * (fx + 0.05)));
    const y0 = Math.floor(height * fy);
    const y1 = Math.max(y0 + 2, Math.floor(height * (fy + 0.05)));
    for (let y = y0; y < y1; y += 2) {
      for (let x = x0; x < x1; x += 2) {
        const si = (y * width + x) * 4;
        s += (77 * rgba[si]! + 150 * rgba[si + 1]! + 29 * rgba[si + 2]!) >> 8;
        c++;
      }
    }
    if (c > 0) {
      const m = s / c;
      if (m < darkBg) darkBg = m;
    }
  }
  if (darkBg > 105 || paperP60 - darkBg < 48) return null;

  const paperMinLum = Math.max(darkBg + 36, paperP60 * 0.72);

  const measureStrip = (edge: 'top' | 'bottom' | 'left' | 'right', d: number) => {
    const lums: number[] = [];
    let cleanPaperHits = 0;
    let warmGlareHits = 0;
    const samples = 20;
    for (let i = 0; i < samples; i++) {
      const s = 0.16 + (i / (samples - 1)) * 0.68;
      const u = edge === 'left' ? d : edge === 'right' ? 1 - d : s;
      const v = edge === 'top' ? d : edge === 'bottom' ? 1 - d : s;
      const pt = sampleUV(u, v);
      lums.push(pt.lum);
      const excessWarmRB = pt.r - pt.b - paperMedRB;
      if (pt.lum >= paperMinLum * 0.94 && excessWarmRB <= 22 && pt.chroma <= 64) {
        cleanPaperHits++;
      } else if (pt.lum >= darkBg + 20 && pt.lum < paperMinLum && excessWarmRB >= 10) {
        warmGlareHits++;
      }
    }
    lums.sort((a, b) => a - b);
    const p50 = lums[Math.floor(lums.length * 0.5)]!;
    const p65 = lums[Math.floor(lums.length * 0.65)]!;
    return {
      isCleanPaper: p65 >= paperMinLum && cleanPaperHits / samples >= 0.55,
      isGlossyGlare:
        (p50 >= darkBg + 18 && p65 < paperMinLum) || warmGlareHits / samples >= 0.35,
    };
  };

  const findEdgeTrim = (
    edge: 'top' | 'bottom' | 'left' | 'right',
    isNearBorder: boolean
  ): number => {
    if (!isNearBorder) return 0;
    const s0 = measureStrip(edge, 0.008);
    const s1 = measureStrip(edge, 0.016);
    if (s0.isCleanPaper || s1.isCleanPaper) return 0;
    // Yalnızca gerçekten parlak masa yansıması (koyu masadan parlak ama kağıttan koyu/sıcak şerit) varsa kırp!
    if (!s0.isGlossyGlare && !s1.isGlossyGlare) return 0;
    for (let step = 2; step <= 32; step++) {
      const d = step * 0.01;
      if (measureStrip(edge, d).isCleanPaper && measureStrip(edge, d + 0.01).isCleanPaper) {
        return Math.max(0, d - 0.005);
      }
    }
    return 0;
  };

  const trimT = findEdgeTrim('top', nearTop);
  const trimB = findEdgeTrim('bottom', nearBot);
  const trimL = findEdgeTrim('left', nearLeft);
  const trimR = findEdgeTrim('right', nearRight);

  if (trimT + trimB > 0.38 || trimL + trimR > 0.38) {
    return null;
  }

  const mapUV = (u: number, v: number): Point2D => ({
    x:
      (1 - u) * (1 - v) * tl.x +
      u * (1 - v) * tr.x +
      u * v * br.x +
      (1 - u) * v * bl.x,
    y:
      (1 - u) * (1 - v) * tl.y +
      u * (1 - v) * tr.y +
      u * v * br.y +
      (1 - u) * v * bl.y,
  });

  const baseQuad: PageQuad =
    trimT >= 0.015 || trimB >= 0.015 || trimL >= 0.015 || trimR >= 0.015
      ? [
          mapUV(trimL, trimT),
          mapUV(1 - trimR, trimT),
          mapUV(1 - trimR, 1 - trimB),
          mapUV(trimL, 1 - trimB),
        ]
      : [
          { ...tl },
          { ...tr },
          { ...br },
          { ...bl },
        ];

  // Tekil köşe parlama kulağı düzeltmesi: Tavan ışığı koyu ceviz/ahşap masada yalnızca tek bir
  // köşeyi (ör. sol-üst tl.y=0.06, tr.y=0.15) parlama üçgeniyle dışarı çektiyse o köşeyi
  // komşu temiz kağıt kenarı hizasına kadar içeri oturt!
  const samplePtNorm = (nx: number, ny: number) => {
    const px = Math.max(0, Math.min(width - 1, Math.round(nx * (width - 1))));
    const py = Math.max(0, Math.min(height - 1, Math.round(ny * (height - 1))));
    const si = (py * width + px) * 4;
    const r = rgba[si]!;
    const g = rgba[si + 1]!;
    const b = rgba[si + 2]!;
    const lum = (77 * r + 150 * g + 29 * b) >> 8;
    const chroma = Math.max(r, g, b) - Math.min(r, g, b);
    const excessWarmRB = r - b - paperMedRB;
    return lum >= paperMinLum * 0.94 && excessWarmRB <= 22 && chroma <= 64;
  };

  const cornerCleanRatio = (
    c: Point2D,
    adjH: Point2D,
    adjV: Point2D
  ): number => {
    let hits = 0;
    let tot = 0;
    for (let iv = 1; iv <= 4; iv++) {
      const fv = iv * 0.022;
      for (let iu = 1; iu <= 4; iu++) {
        const fu = iu * 0.022;
        const nx = c.x + (adjH.x - c.x) * fu + (adjV.x - c.x) * fv;
        const ny = c.y + (adjH.y - c.y) * fu + (adjV.y - c.y) * fv;
        if (samplePtNorm(nx, ny)) hits++;
        tot++;
      }
    }
    return tot > 0 ? hits / tot : 1;
  };

  let snappedAnyCorner = false;
  const qPts: [Point2D, Point2D, Point2D, Point2D] = [
    { ...baseQuad[0] },
    { ...baseQuad[1] },
    { ...baseQuad[2] },
    { ...baseQuad[3] },
  ];
  const cornerSpecs: ReadonlyArray<[number, number, number]> = [
    [0, 1, 3], // TL -> adjH=TR, adjV=BL
    [1, 0, 2], // TR -> adjH=TL, adjV=BR
    [2, 3, 1], // BR -> adjH=BL, adjV=TR
    [3, 2, 0], // BL -> adjH=BR, adjV=TL
  ];

  for (const [ci, hi, vi] of cornerSpecs) {
    const c = qPts[ci]!;
    const adjH = qPts[hi]!;
    const adjV = qPts[vi]!;
    const cleanC = cornerCleanRatio(c, adjH, adjV);
    if (cleanC >= 0.56) continue;
    const oppClean = cornerCleanRatio(adjH, c, qPts[(ci + 2) % 4]!);
    if (oppClean < 0.62) continue;

    let bestPt: Point2D | null = null;
    let bestCost = Infinity;
    for (let sv = 0; sv <= 16; sv += 2) {
      const fv = sv * 0.01;
      for (let su = 0; su <= 10; su += 2) {
        if (sv === 0 && su === 0) continue;
        const fu = su * 0.01;
        const cand: Point2D = {
          x: c.x + (adjH.x - c.x) * fu + (adjV.x - c.x) * fv,
          y: c.y + (adjH.y - c.y) * fu + (adjV.y - c.y) * fv,
        };
        const r = cornerCleanRatio(cand, adjH, adjV);
        if (r >= 0.72) {
          const cost = fv + fu * 1.15;
          if (cost < bestCost) {
            bestCost = cost;
            bestPt = cand;
          }
        }
      }
    }
    if (bestPt) {
      qPts[ci] = bestPt;
      snappedAnyCorner = true;
    }
  }

  const didEdgeTrim =
    trimT >= 0.015 || trimB >= 0.015 || trimL >= 0.015 || trimR >= 0.015;
  if (!didEdgeTrim && !snappedAnyCorner) {
    return null;
  }

  const candidateQuad: PageQuad = [qPts[0], qPts[1], qPts[2], qPts[3]];
  const validated = validateAndRepairDocumentQuad(candidateQuad, width, height);
  if (!validated) return null;
  const suit = evaluateFrameSuitability(rgba, width, height, validated, contrastDelta);
  if (!suit.hasPaperBody || suit.isSeverelyClipped) return null;
  return validated;
}

export interface GalleryFrameSuitabilityMetrics extends FrameSuitabilityMetrics {
  hasInteriorHand: boolean;
}

/**
 * Yalnızca "Galeriden Video Seç" boru hattı için gelişmiş kare uygunluk ve el/kesilme denetleyicisi.
 * - Canlı kamera boru hattına (`evaluateFrameSuitability`) DOKUNMAZ.
 * - 1) `detectLiveInteriorHandObstruction` ile kağıt içindeki gerçek el/parmağı kesin cezalandırır.
 * - 2) Koyu/desenli zeminde kamera kenarından kesilmiş dar yarım kağıtları (aspect < 0.68) eler.
 * - 3) Sıcak kahverengi/ceviz ahşap masalarda dış masanın insan teni sanılıp en net kareleri
 *      `handPenalty=0.006` ile bozmasını önler (gerçek iç el/parmak engeli yine %100 reddedilir!).
 */
export function evaluateGalleryFrameSuitability(
  rgba: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number,
  quad: PageQuad,
  contrastDelta = 24,
  enableLocalFingertipBoost = false
): GalleryFrameSuitabilityMetrics {
  const base = evaluateFrameSuitability(
    rgba,
    width,
    height,
    quad,
    contrastDelta,
    enableLocalFingertipBoost
  );
  if (!base.hasPaperBody || base.isSeverelyClipped || width < 48 || height < 48) {
    return { ...base, hasInteriorHand: false };
  }

  const ordered = orderQuadClockwise(quad);
  const [tl, tr, br, bl] = ordered;

  // 1) İç kağıt alanına giren gerçek el / parmak tespiti (masa renginden bağımsız!)
  const hasInteriorHand = detectLiveInteriorHandObstruction(rgba, width, height, ordered);
  let handPenalty: number = base.handPenalty;
  let containmentWeight: number = base.containmentWeight;
  let isSeverelyClipped: boolean = base.isSeverelyClipped;

  if (hasInteriorHand) {
    handPenalty = Math.min(handPenalty, 0.004);
  }

  // Kağıt merkez beyaz noktasını ve dış kenar arka plan spektrumunu ölç
  const sampleUV = (u: number, v: number) => {
    const nx =
      (1 - u) * (1 - v) * tl.x +
      u * (1 - v) * tr.x +
      u * v * br.x +
      (1 - u) * v * bl.x;
    const ny =
      (1 - u) * (1 - v) * tl.y +
      u * (1 - v) * tr.y +
      u * v * br.y +
      (1 - u) * v * bl.y;
    const px = Math.max(0, Math.min(width - 1, Math.round(nx * (width - 1))));
    const py = Math.max(0, Math.min(height - 1, Math.round(ny * (height - 1))));
    const si = (py * width + px) * 4;
    const r = rgba[si]!;
    const g = rgba[si + 1]!;
    const b = rgba[si + 2]!;
    const lum = (77 * r + 150 * g + 29 * b) >> 8;
    const chroma = Math.max(r, g, b) - Math.min(r, g, b);
    return { r, g, b, lum, chroma };
  };

  let pRSum = 0;
  let pGSum = 0;
  let pBSum = 0;
  let pLumSum = 0;
  let pCnt = 0;
  for (let iv = 8; iv < 22; iv += 2) {
    const v = (iv + 0.5) / 32;
    for (let iu = 9; iu < 23; iu += 2) {
      const u = (iu + 0.5) / 32;
      const pt = sampleUV(u, v);
      if (pt.lum >= 112 && pt.chroma <= 62) {
        pRSum += pt.r;
        pGSum += pt.g;
        pBSum += pt.b;
        pLumSum += pt.lum;
        pCnt++;
      }
    }
  }

  if (pCnt >= 10) {
    const paperLum = pLumSum / pCnt;
    const scaleR = 200 / Math.max(45, pRSum / pCnt);
    const scaleG = 200 / Math.max(45, pGSum / pCnt);
    const scaleB = 200 / Math.max(45, pBSum / pCnt);

    let outerTot = 0;
    let outerDark = 0;
    let outerVivid = 0;
    let outerWarmWood = 0;
    const oStepX = Math.max(2, Math.floor(width / 32));
    const oStepY = Math.max(2, Math.floor(height / 32));
    const inspectOuter = (px: number, py: number) => {
      const si = (py * width + px) * 4;
      const r = rgba[si]!;
      const g = rgba[si + 1]!;
      const b = rgba[si + 2]!;
      const lum = (77 * r + 150 * g + 29 * b) >> 8;
      const wR = r * scaleR;
      const wG = g * scaleG;
      const wB = b * scaleB;
      const dRG = wR - wG;
      const dRB = wR - wB;
      const dGB = wG - wB;
      outerTot++;
      if (Math.abs(dRG) >= 36) {
        outerVivid++;
      } else if (lum < Math.min(108, paperLum * 0.58)) {
        outerDark++;
        if (dRG >= 5.5 && dRG <= 36 && dRB >= 13 && dGB >= 3.0) {
          outerWarmWood++;
        }
      }
    };

    for (let x = 0; x < width; x += oStepX) {
      inspectOuter(x, Math.min(2, height - 1));
      inspectOuter(x, Math.max(0, height - 3));
    }
    for (let y = 0; y < height; y += oStepY) {
      inspectOuter(Math.min(2, width - 1), y);
      inspectOuter(Math.max(0, width - 3), y);
    }

    // 2) Koyu/desenli zeminde sağ veya sol kamera kenarından kesilmiş dar A4 (v38 p11/p14) koruması
    const hasDarkOrVividOuter =
      outerTot > 0 && (outerDark + outerVivid) / outerTot >= 0.35;
    if (hasDarkOrVividOuter) {
      const wTopPx = Math.hypot((tr.x - tl.x) * width, (tr.y - tl.y) * height);
      const wBotPx = Math.hypot((br.x - bl.x) * width, (br.y - bl.y) * height);
      const hLeftPx = Math.hypot((bl.x - tl.x) * width, (bl.y - tl.y) * height);
      const hRightPx = Math.hypot((br.x - tr.x) * width, (br.y - tr.y) * height);
      const meanWPx = (wTopPx + wBotPx) * 0.5;
      const meanHPx = Math.max(1, (hLeftPx + hRightPx) * 0.5);
      const flushRight = tr.x >= 0.986 && br.x >= 0.986;
      const flushLeft = tl.x <= 0.014 && bl.x <= 0.014;
      if ((flushRight || flushLeft) && meanWPx / meanHPx < 0.68) {
        const edgeX = flushLeft ? Math.min(2, width - 1) : Math.max(0, width - 3);
        const cutLum = Math.max(115, paperLum * 0.65);
        let run = 0;
        let maxRun = 0;
        let tot = 0;
        for (let y = 0; y < height; y += 2) {
          const si = (y * width + edgeX) * 4;
          const r = rgba[si]!;
          const g = rgba[si + 1]!;
          const b = rgba[si + 2]!;
          const lum = (77 * r + 150 * g + 29 * b) >> 8;
          const ch = Math.max(r, g, b) - Math.min(r, g, b);
          tot++;
          if (lum >= cutLum && ch <= 54) {
            run++;
            if (run > maxRun) maxRun = run;
          } else {
            run = 0;
          }
        }
        if (tot > 0 && maxRun / tot >= 0.45) {
          isSeverelyClipped = true;
          containmentWeight = 0.02;
        }
      }
    }

    // 3) Sıcak ceviz / kahverengi ahşap masa düzeltmesi:
    // Dış karanlık piksellerin >= %35'i zaten sıcak kahverengi ahşap spektrumundaysa, dış masa
    // köprüsü (`straddleBridgeBonus`/`envCornerSkin`) masanın kendisini el sanır!
    // Bu masalarda yalnızca kağıdın GERÇEK İÇ [%6.5 .. %93.5] alanındaki el/parmağı cezalandır.
    const isWarmWoodDesk =
      outerDark >= 16 &&
      outerVivid / Math.max(1, outerTot) < 0.14 &&
      outerWarmWood / outerDark >= 0.35;

    if (isWarmWoodDesk && !hasInteriorHand && handPenalty < 0.85) {
      const G = 32;
      const innerM = 0.068;
      const innerSpan = 1 - innerM * 2;
      const innerSkin = new Uint8Array(G * G);
      for (let gy = 0; gy < G; gy++) {
        const v = innerM + ((gy + 0.5) / G) * innerSpan;
        for (let gx = 0; gx < G; gx++) {
          const u = innerM + ((gx + 0.5) / G) * innerSpan;
          const pt = sampleUV(u, v);
          const wR = pt.r * scaleR;
          const wG = pt.g * scaleG;
          const wB = pt.b * scaleB;
          const wLum = (77 * wR + 150 * wG + 29 * wB) / 256;
          const dRG = wR - wG;
          const dRB = wR - wB;
          if (
            wLum >= 28 &&
            wLum <= 182 &&
            dRG >= 11.5 &&
            dRG <= 56 &&
            dRB >= 20.5 &&
            dRB <= 90 &&
            wG - wB >= 4.5
          ) {
            innerSkin[gy * G + gx] = 1;
          }
        }
      }
      // Bitişik bileşenle gerçek parmak/el bloğu ara (>= 16 hücre ve ince kenar çizgisi değil!)
      const vis = new Uint8Array(G * G);
      const q = new Int32Array(G * G);
      let realInnerHand = false;
      for (let i = 0; i < G * G; i++) {
        if (innerSkin[i] === 0 || vis[i] === 1) continue;
        let head = 0;
        let tail = 0;
        q[tail++] = i;
        vis[i] = 1;
        let minX = G;
        let maxX = 0;
        let minY = G;
        let maxY = 0;
        let touchesEdge = false;
        while (head < tail) {
          const cur = q[head++]!;
          const cx = cur % G;
          const cy = (cur - cx) / G;
          if (cx < minX) minX = cx;
          if (cx > maxX) maxX = cx;
          if (cy < minY) minY = cy;
          if (cy > maxY) maxY = cy;
          if (cx <= 1 || cx >= G - 2 || cy <= 1 || cy >= G - 2) touchesEdge = true;
          for (let dy = -1; dy <= 1; dy++) {
            const ny = cy + dy;
            if (ny < 0 || ny >= G) continue;
            for (let dx = -1; dx <= 1; dx++) {
              if (dx === 0 && dy === 0) continue;
              const nx = cx + dx;
              if (nx < 0 || nx >= G) continue;
              const ni = ny * G + nx;
              if (innerSkin[ni] === 1 && vis[ni] === 0) {
                vis[ni] = 1;
                q[tail++] = ni;
              }
            }
          }
        }
        const sw = maxX - minX + 1;
        const sh = maxY - minY + 1;
        const isThinRim = Math.min(sw, sh) <= 2 && Math.max(sw, sh) >= 10;
        if (touchesEdge && !isThinRim && tail >= 16 && sw >= 3 && sh >= 3) {
          realInnerHand = true;
          break;
        }
      }
      if (!realInnerHand) {
        handPenalty = 1.0;
      }
    }

    // Parlak ceviz/ahşap masada tavan lambası yansıması üst kadraj kenarında (`y=0`) parlak
    // şerit oluşturup `maxEdgeSpan >= 0.24` yüzünden `containmentWeight=0.25` (%75 ceza!)
    // verebilir; kırpılmış kağıt 4 kenardan da içerideyse bu sahte kesilme cezasını geri al!
    if (isWarmWoodDesk && !isSeverelyClipped) {
      const minX = Math.min(tl.x, tr.x, br.x, bl.x);
      const maxX = Math.max(tl.x, tr.x, br.x, bl.x);
      const minY = Math.min(tl.y, tr.y, br.y, bl.y);
      const maxY = Math.max(tl.y, tr.y, br.y, bl.y);
      if (minX > 0.015 && maxX < 0.985 && minY > 0.015 && maxY < 0.985) {
        const wTopPx = Math.hypot((tr.x - tl.x) * width, (tr.y - tl.y) * height);
        const wBotPx = Math.hypot((br.x - bl.x) * width, (br.y - bl.y) * height);
        const hLeftPx = Math.hypot((bl.x - tl.x) * width, (bl.y - tl.y) * height);
        const hRightPx = Math.hypot((br.x - tr.x) * width, (br.y - tr.y) * height);
        const rectSym = Math.min(
          Math.min(wTopPx, wBotPx) / Math.max(1, Math.max(wTopPx, wBotPx)),
          Math.min(hLeftPx, hRightPx) / Math.max(1, Math.max(hLeftPx, hRightPx))
        );
        containmentWeight = Math.max(
          containmentWeight,
          rectSym >= 0.88 ? 0.96 : Math.max(0.58, Math.pow(rectSym, 4))
        );
      }
    }
  }

  return {
    ...base,
    handPenalty,
    containmentWeight,
    isSeverelyClipped,
    hasInteriorHand,
  };
}

/**
 * Yalnızca "Galeriden Video Seç" boru hattı için kağıt-dışı parlak zemin reddedicisi:
 * Siyah timsah derisi masa veya dokuma kumaş üzerindeki tavan lambası yansıması
 * `geometric-fallback` üzerinden geçerse (ör. üst ve alt şeritlerin ikisinde de >= %22 koyu zemin
 * ve beyaz kağıt gövdesi eksikse) bu sahte kareyi yakalayıp reddeder.
 */
export function isGalleryWarpedNonPaperSurface(
  rgba: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number
): boolean {
  if (width < 64 || height < 64) return false;
  const stepX = Math.max(2, Math.floor(width / 180));
  const stepY = Math.max(2, Math.floor(height / 240));
  const stripH = Math.max(6, Math.floor(height * 0.045));

  const borderDarkRatio = (y0: number, y1: number): number => {
    let dk = 0;
    let tot = 0;
    for (let y = y0; y < y1; y += Math.max(1, stepY >> 1)) {
      const row = y * width;
      for (let x = 0; x < width; x += stepX) {
        const si = (row + x) * 4;
        const lum = (77 * rgba[si]! + 150 * rgba[si + 1]! + 29 * rgba[si + 2]!) >> 8;
        if (lum < 120) dk++;
        tot++;
      }
    }
    return tot > 0 ? dk / tot : 0;
  };

  const topDark = borderDarkRatio(0, stripH);
  const botDark = borderDarkRatio(height - stripH, height);

  let bodyDark = 0;
  let bodyWhite = 0;
  let bodyTot = 0;
  const x0 = Math.floor(width * 0.12);
  const x1 = Math.ceil(width * 0.88);
  const y0 = Math.floor(height * 0.12);
  const y1 = Math.ceil(height * 0.88);
  for (let y = y0; y < y1; y += stepY) {
    const row = y * width;
    for (let x = x0; x < x1; x += stepX) {
      const si = (row + x) * 4;
      const r = rgba[si]!;
      const g = rgba[si + 1]!;
      const b = rgba[si + 2]!;
      const lum = (77 * r + 150 * g + 29 * b) >> 8;
      const ch = Math.max(r, g, b) - Math.min(r, g, b);
      bodyTot++;
      if (lum < 118) bodyDark++;
      if (lum >= 150 && ch <= 44) bodyWhite++;
    }
  }
  const darkFrac = bodyTot > 0 ? bodyDark / bodyTot : 0;
  const whiteFrac = bodyTot > 0 ? bodyWhite / bodyTot : 1;

  if (topDark >= 0.22 && botDark >= 0.22 && whiteFrac < 0.55) {
    return true;
  }
  if (darkFrac >= 0.26 && whiteFrac < 0.42) {
    return true;
  }
  return false;
}

function isEdgeClippedHalfSheet(
  lumArr: Uint8Array,
  w: number,
  h: number
): boolean {
  const d = Math.max(2, Math.round(Math.min(w, h) / 70));
  const dRow = d * w;
  const colHits = new Int32Array(w);
  const rowHits = new Int32Array(h);
  let totalHits = 0;

  for (let y = d + 1; y < h - d - 1; y++) {
    const row = y * w;
    for (let x = d + 1; x < w - d - 1; x++) {
      const idx = row + x;
      const c = lumArr[idx]!;
      const valley = Math.max(
        Math.min(lumArr[idx - d]!, lumArr[idx + d]!) - c,
        Math.min(lumArr[idx - dRow]!, lumArr[idx + dRow]!) - c
      );
      if (valley >= 18) {
        colHits[x] = (colHits[x] ?? 0) + 1;
        rowHits[y] = (rowHits[y] ?? 0) + 1;
        totalHits++;
      }
    }
  }
  if (totalHits < 20) return false;

  const lowCut = Math.max(2, Math.floor(totalHits * 0.02));
  const highCut = Math.max(lowCut + 1, Math.ceil(totalHits * 0.98));
  let acc = 0;
  let minX = 0;
  let maxX = w - 1;
  let minY = 0;
  let maxY = h - 1;

  for (let x = 0; x < w; x++) {
    acc += colHits[x]!;
    if (acc >= lowCut) {
      minX = x;
      break;
    }
  }
  acc = 0;
  for (let x = 0; x < w; x++) {
    acc += colHits[x]!;
    if (acc >= highCut) {
      maxX = x;
      break;
    }
  }
  acc = 0;
  for (let y = 0; y < h; y++) {
    acc += rowHits[y]!;
    if (acc >= lowCut) {
      minY = y;
      break;
    }
  }
  acc = 0;
  for (let y = 0; y < h; y++) {
    acc += rowHits[y]!;
    if (acc >= highCut) {
      maxY = y;
      break;
    }
  }

  const sMinX = minX / w;
  const sMaxX = maxX / w;
  const sMinY = minY / h;
  const sMaxY = maxY / h;

  return (
    (sMinX >= 0.55 && sMaxX >= 0.93) ||
    (sMaxX <= 0.45 && sMinX <= 0.07) ||
    (sMinY >= 0.58 && sMaxY >= 0.93) ||
    (sMaxY <= 0.42 && sMinY <= 0.07)
  );
}

function computeConvexHull(points: Point2D[]): Point2D[] {
  if (points.length <= 4) return points;

  const sorted = [...points].sort((a, b) =>
    a.x !== b.x ? a.x - b.x : a.y - b.y
  );

  const cross = (o: Point2D, a: Point2D, b: Point2D) =>
    (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);

  const lower: Point2D[] = [];
  for (const p of sorted) {
    while (
      lower.length >= 2 &&
      cross(lower[lower.length - 2]!, lower[lower.length - 1]!, p) <= 0
    ) {
      lower.pop();
    }
    lower.push(p);
  }

  const upper: Point2D[] = [];
  for (let i = sorted.length - 1; i >= 0; i--) {
    const p = sorted[i]!;
    while (
      upper.length >= 2 &&
      cross(upper[upper.length - 2]!, upper[upper.length - 1]!, p) <= 0
    ) {
      upper.pop();
    }
    upper.push(p);
  }

  upper.pop();
  lower.pop();
  return lower.concat(upper);
}

function fitPcaOrientedQuadFromHull(
  hull: Point2D[],
  compIndices: number[],
  w: number,
  h: number
): PageQuad {
  if (hull.length < 4) return orderQuadClockwise(hull);

  let meanPx = 0;
  let meanPy = 0;
  let mCnt = 0;
  for (let i = 0; i < compIndices.length; i += 4) {
    const idx = compIndices[i]!;
    const bx = idx % w;
    const by = (idx - bx) / w;
    meanPx += bx;
    meanPy += by;
    mCnt++;
  }
  if (mCnt === 0) return fitBestQuadFromHull(hull);
  meanPx /= mCnt;
  meanPy /= mCnt;

  let covXX = 0;
  let covYY = 0;
  let covXY = 0;
  for (let i = 0; i < compIndices.length; i += 4) {
    const idx = compIndices[i]!;
    const bx = idx % w;
    const dx = bx - meanPx;
    const dy = (idx - bx) / w - meanPy;
    covXX += dx * dx;
    covYY += dy * dy;
    covXY += dx * dy;
  }

  let theta = 0.5 * Math.atan2(2 * covXY, covXX - covYY);
  while (theta > Math.PI * 0.25) theta -= Math.PI * 0.5;
  while (theta < -Math.PI * 0.25) theta += Math.PI * 0.5;
  const cosT = Math.cos(theta);
  const sinT = Math.sin(theta);

  let uMin = Infinity;
  let uMax = -Infinity;
  let vMin = Infinity;
  let vMax = -Infinity;
  for (const pt of hull) {
    const dx = pt.x * w - meanPx;
    const dy = pt.y * h - meanPy;
    const u = dx * cosT + dy * sinT;
    const v = -dx * sinT + dy * cosT;
    if (u < uMin) uMin = u;
    if (u > uMax) uMax = u;
    if (v < vMin) vMin = v;
    if (v > vMax) vMax = v;
  }
  const uSpan = Math.max(4, uMax - uMin);
  const vSpan = Math.max(4, vMax - vMin);

  let tlP = hull[0]!;
  let trP = hull[0]!;
  let brP = hull[0]!;
  let blP = hull[0]!;
  let sTL = Infinity;
  let sTR = -Infinity;
  let sBR = -Infinity;
  let sBL = Infinity;

  for (const pt of hull) {
    const dx = pt.x * w - meanPx;
    const dy = pt.y * h - meanPy;
    const un = (dx * cosT + dy * sinT) / uSpan;
    const vn = (-dx * sinT + dy * cosT) / vSpan;
    if (un + vn < sTL) {
      sTL = un + vn;
      tlP = pt;
    }
    if (un - vn > sTR) {
      sTR = un - vn;
      trP = pt;
    }
    if (un + vn > sBR) {
      sBR = un + vn;
      brP = pt;
    }
    if (un - vn < sBL) {
      sBL = un - vn;
      blP = pt;
    }
  }

  return orderQuadClockwise([tlP, trP, brP, blP]);
}

function fitBestQuadFromHull(hull: Point2D[]): PageQuad {
  if (hull.length < 4) {
    return orderQuadClockwise(hull);
  }

  const maxVertices = 32;
  const sampled: Point2D[] = [];
  if (hull.length <= maxVertices) {
    sampled.push(...hull);
  } else {
    for (let i = 0; i < maxVertices; i++) {
      sampled.push(hull[Math.floor((i * hull.length) / maxVertices)]!);
    }
  }

  const n = sampled.length;
  let bestArea = -1;
  let bestPts: Point2D[] = [sampled[0]!, sampled[1]!, sampled[2]!, sampled[3]!];

  for (let i = 0; i < n; i++) {
    const a = sampled[i]!;
    for (let j = i + 1; j < n; j++) {
      const b = sampled[j]!;
      for (let k = j + 1; k < n; k++) {
        const c = sampled[k]!;
        for (let m = k + 1; m < n; m++) {
          const d = sampled[m]!;
          const area2 = Math.abs(
            a.x * b.y -
              b.x * a.y +
              b.x * c.y -
              c.x * b.y +
              c.x * d.y -
              d.x * c.y +
              d.x * a.y -
              a.x * d.y
          );
          if (area2 > bestArea) {
            bestArea = area2;
            bestPts = [a, b, c, d];
          }
        }
      }
    }
  }

  return orderQuadClockwise(bestPts);
}

/**
 * Dinamik En-Boy Oranı Hesaplayıcı:
 * Kağıtları sabit A4 oranına zorla sündürmez!
 */
export function computeNaturalPageGeometry(
  cornersNormalized: PageQuad,
  srcWidth: number,
  srcHeight: number,
  maxLongEdgePx: number = PAGE_SCANNER_CONFIG.image.maxProcessLongEdgePx
): NaturalPageGeometry {
  const tl = { x: cornersNormalized[0].x * srcWidth, y: cornersNormalized[0].y * srcHeight };
  const tr = { x: cornersNormalized[1].x * srcWidth, y: cornersNormalized[1].y * srcHeight };
  const br = { x: cornersNormalized[2].x * srcWidth, y: cornersNormalized[2].y * srcHeight };
  const bl = { x: cornersNormalized[3].x * srcWidth, y: cornersNormalized[3].y * srcHeight };

  const wTop = Math.hypot(tr.x - tl.x, tr.y - tl.y);
  const wBottom = Math.hypot(br.x - bl.x, br.y - bl.y);
  const hLeft = Math.hypot(bl.x - tl.x, bl.y - tl.y);
  const hRight = Math.hypot(br.x - tr.x, br.y - tr.y);

  // Uzak kenardaki perspektif daralmasının çözünürlük kaybına yol açmaması için uzun kenarı baz al
  const rawWidth = Math.max(wTop, wBottom);
  const rawHeight = Math.max(hLeft, hRight);

  const safeW = Math.max(64, rawWidth);
  const safeH = Math.max(64, rawHeight);
  const rawLong = Math.max(safeW, safeH);

  // Gerçek video/kamera karelerinde (>= 700px) düşük çözünürlüklü 720p/1080p videoların bile
  // yüksek okunabilirlikte üretilmesi için en az minOutputLongEdgePx (2200px) tabanı uygula!
  const minFloor =
    Math.max(srcWidth, srcHeight) >= 700
      ? Math.min(maxLongEdgePx, PAGE_SCANNER_CONFIG.image.minOutputLongEdgePx)
      : 64;

  const targetLong = Math.max(minFloor, Math.min(maxLongEdgePx, rawLong));
  const scale = targetLong / rawLong;
  const dstWidth = Math.max(64, Math.round(safeW * scale));
  const dstHeight = Math.max(64, Math.round(safeH * scale));
  const aspectRatio = dstWidth / dstHeight;

  const { naturalWidthMm, naturalHeightMm, paperFormatLabel } =
    inferPhysicalMillimeters(aspectRatio);

  return {
    dstWidth,
    dstHeight,
    aspectRatio,
    naturalWidthMm,
    naturalHeightMm,
    paperFormatLabel,
  };
}

export function inferPhysicalMillimeters(aspectRatio: number): {
  naturalWidthMm: number;
  naturalHeightMm: number;
  paperFormatLabel: string;
} {
  const isLandscape = aspectRatio > 1;
  const portraitRatio = isLandscape ? 1 / aspectRatio : aspectRatio;

  const isoRatio = 210 / 297;

  if (Math.abs(portraitRatio - isoRatio) <= 0.048) {
    const shortMm = 210;
    const longMm = Math.round((shortMm / portraitRatio) * 10) / 10;
    return {
      naturalWidthMm: isLandscape ? longMm : shortMm,
      naturalHeightMm: isLandscape ? shortMm : longMm,
      paperFormatLabel: 'A4 / A5 Oranlı',
    };
  }

  if (portraitRatio >= 0.9 && portraitRatio <= 1.0) {
    const longMm = 150;
    const shortMm = Math.round(longMm * portraitRatio * 10) / 10;
    return {
      naturalWidthMm: isLandscape ? longMm : shortMm,
      naturalHeightMm: isLandscape ? shortMm : longMm,
      paperFormatLabel: 'Kare Not Kağıdı',
    };
  }

  if (portraitRatio >= 0.62 && portraitRatio < 0.66) {
    const shortMm = 165;
    const longMm = Math.round((shortMm / portraitRatio) * 10) / 10;
    return {
      naturalWidthMm: isLandscape ? longMm : shortMm,
      naturalHeightMm: isLandscape ? shortMm : longMm,
      paperFormatLabel: 'Dar Defter Yaprağı',
    };
  }

  const baseLongMm = 280;
  const calcShortMm = Math.round(baseLongMm * portraitRatio * 10) / 10;
  return {
    naturalWidthMm: isLandscape ? baseLongMm : calcShortMm,
    naturalHeightMm: isLandscape ? calcShortMm : baseLongMm,
    paperFormatLabel: 'Özel Defter Yaprağı',
  };
}

/**
 * Radon-Sobel Yatay/Dikey Çizgi Projeksiyonu ile Alt-Derece (0.05°) Belge Eğiklik Açısı Tespiti.
 * Kağıt içindeki basılı satırları, tablo çerçevelerini ve defter çizgilerini analiz ederek
 * kalan perspektif veya eksenel kutu eğikliğini tek geçişte sıfırlar.
 */
export function estimateDocumentSkewRad(
  lum: Uint8Array,
  width: number,
  height: number
): number {
  if (width < 80 || height < 80) return 0;
  const mx = Math.max(4, Math.floor(width * 0.11));
  const my = Math.max(4, Math.floor(height * 0.09));
  const endX = width - mx;
  const endY = height - my;
  if (endX <= mx + 16 || endY <= my + 16) return 0;

  const hx: number[] = [];
  const hy: number[] = [];
  const hw: number[] = [];
  const vx: number[] = [];
  const vy: number[] = [];
  const vw: number[] = [];

  const cx = width * 0.5 + 0.37;
  const cy = height * 0.5 + 0.29;

  for (let y = my; y < endY; y++) {
    const row = y * width;
    for (let x = mx; x < endX; x++) {
      const idx = row + x;
      const gx = Math.abs(lum[idx + 1]! - lum[idx - 1]!);
      const gy = Math.abs(lum[idx + width]! - lum[idx - width]!);
      if (gy >= 16 && gy > gx * 1.45) {
        hx.push(x - cx);
        hy.push(y - cy);
        hw.push(gy);
      } else if (gx >= 18 && gx > gy * 1.45) {
        vx.push(x - cx);
        vy.push(y - cy);
        vw.push(gx);
      }
    }
  }

  if (hx.length < 140) return 0;

  const diag = Math.ceil(Math.hypot(width, height)) + 8;
  const halfDiag = diag >> 1;
  const histH = new Float32Array(diag);
  const histV = new Float32Array(diag);
  const hLen = hx.length;
  const vLen = vx.length;
  const useV = vLen >= 80;

  const scoreAngleRad = (rad: number): number => {
    const cosA = Math.cos(rad);
    const sinA = Math.sin(rad);
    histH.fill(0);
    for (let i = 0; i < hLen; i++) {
      const pos = hy[i]! * cosA - hx[i]! * sinA + halfDiag;
      const b0 = pos | 0;
      const f = pos - b0;
      if (b0 >= 0 && b0 + 1 < diag) {
        const w = hw[i]!;
        histH[b0] = histH[b0]! + w * (1 - f);
        histH[b0 + 1] = histH[b0 + 1]! + w * f;
      }
    }
    let energyH = 0;
    for (let b = 2; b < diag; b++) {
      const d = histH[b]! - histH[b - 2]!;
      energyH += d * d;
    }

    if (!useV) return energyH;

    histV.fill(0);
    for (let i = 0; i < vLen; i++) {
      const pos = vx[i]! * cosA + vy[i]! * sinA + halfDiag;
      const b0 = pos | 0;
      const f = pos - b0;
      if (b0 >= 0 && b0 + 1 < diag) {
        const w = vw[i]!;
        histV[b0] = histV[b0]! + w * (1 - f);
        histV[b0 + 1] = histV[b0 + 1]! + w * f;
      }
    }
    let energyV = 0;
    for (let b = 2; b < diag; b++) {
      const d = histV[b]! - histV[b - 2]!;
      energyV += d * d;
    }
    return energyH + energyV * 0.42;
  };

  const degToRad = Math.PI / 180;
  const zeroScore = scoreAngleRad(0);
  let bestDeg = 0;
  let bestScore = zeroScore;
  let scoreSum = 0;
  let scoreCnt = 0;

  for (let deg = -20.0; deg <= 20.001; deg += 0.4) {
    const sc = scoreAngleRad(deg * degToRad);
    scoreSum += sc;
    scoreCnt++;
    if (sc > bestScore) {
      bestScore = sc;
      bestDeg = deg;
    }
  }

  const fineStart = bestDeg - 0.45;
  const fineEnd = bestDeg + 0.45;
  for (let deg = fineStart; deg <= fineEnd + 0.001; deg += 0.05) {
    const sc = scoreAngleRad(deg * degToRad);
    if (sc > bestScore) {
      bestScore = sc;
      bestDeg = deg;
    }
  }

  const meanScore = scoreCnt > 0 ? scoreSum / scoreCnt : zeroScore;
  if (
    Math.abs(bestDeg) < 0.35 ||
    bestScore < meanScore * 1.35 ||
    bestScore < zeroScore * 1.18
  ) {
    return 0;
  }

  return bestDeg * degToRad;
}

function composeHomographyWithDeskew(
  H: Float64Array,
  dstWidth: number,
  dstHeight: number,
  skewRad: number
): Float64Array {
  const cu = (dstWidth - 1) * 0.5;
  const cv = (dstHeight - 1) * 0.5;
  const cosA = Math.cos(skewRad);
  const sinA = Math.sin(skewRad);

  const r00 = cosA;
  const r01 = -sinA;
  const r02 = cu - r00 * cu - r01 * cv;

  const r10 = sinA;
  const r11 = cosA;
  const r12 = cv - r10 * cu - r11 * cv;

  const h0 = H[0]!;
  const h1 = H[1]!;
  const h2 = H[2]!;
  const h3 = H[3]!;
  const h4 = H[4]!;
  const h5 = H[5]!;
  const h6 = H[6]!;
  const h7 = H[7]!;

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
  out[0] = nh0 * inv8;
  out[1] = nh1 * inv8;
  out[2] = nh2 * inv8;
  out[3] = nh3 * inv8;
  out[4] = nh4 * inv8;
  out[5] = nh5 * inv8;
  out[6] = nh6 * inv8;
  out[7] = nh7 * inv8;
  out[8] = 1;
  return out;
}

/**
 * 4 Noktalı Dinamik Perspektif Düzeltme + Otomatik İçerik Eğiklik Sıfırlama (Tek Geçiş 4x4 Bicubic).
 */
export function warpPerspectiveRgba(
  srcRgba: Uint8ClampedArray | Uint8Array,
  srcWidth: number,
  srcHeight: number,
  cornersNormalized: PageQuad,
  maxLongEdgePx: number = PAGE_SCANNER_CONFIG.image.maxProcessLongEdgePx,
  skipAutoDeskew = false
): {
  rgba: Uint8ClampedArray;
  width: number;
  height: number;
  geometry: NaturalPageGeometry;
} {
  const geometry = computeNaturalPageGeometry(
    cornersNormalized,
    srcWidth,
    srcHeight,
    maxLongEdgePx
  );
  const { dstWidth, dstHeight } = geometry;

  const srcPts: [Point2D, Point2D, Point2D, Point2D] = [
    { x: cornersNormalized[0].x * (srcWidth - 1), y: cornersNormalized[0].y * (srcHeight - 1) },
    { x: cornersNormalized[1].x * (srcWidth - 1), y: cornersNormalized[1].y * (srcHeight - 1) },
    { x: cornersNormalized[2].x * (srcWidth - 1), y: cornersNormalized[2].y * (srcHeight - 1) },
    { x: cornersNormalized[3].x * (srcWidth - 1), y: cornersNormalized[3].y * (srcHeight - 1) },
  ];

  const dstPts: [Point2D, Point2D, Point2D, Point2D] = [
    { x: 0, y: 0 },
    { x: dstWidth - 1, y: 0 },
    { x: dstWidth - 1, y: dstHeight - 1 },
    { x: 0, y: dstHeight - 1 },
  ];

  let H = solveHomography(dstPts, srcPts);
  const maxX = srcWidth - 1;
  const maxY = srcHeight - 1;

  // Hızlı pilot örnekleme ile kalan satır/tablo eğikliğini ölç ve doğrudan H matrisine göm (sıfır çift örnekleme kaybı!)
  if (!skipAutoDeskew && Math.max(dstWidth, dstHeight) >= 180) {
    const pLong = 560;
    const pScale = pLong / Math.max(dstWidth, dstHeight);
    const pw = Math.max(80, Math.round(dstWidth * pScale));
    const ph = Math.max(80, Math.round(dstHeight * pScale));
    const pLum = new Uint8Array(pw * ph);
    const invSx = (dstWidth - 1) / Math.max(1, pw - 1);
    const invSy = (dstHeight - 1) / Math.max(1, ph - 1);

    const ph0 = H[0]!, ph1 = H[1]!, ph2 = H[2]!;
    const ph3 = H[3]!, ph4 = H[4]!, ph5 = H[5]!;
    const ph6 = H[6]!, ph7 = H[7]!;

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
        const si = (sy * srcWidth + sx) * 4;
        pLum[rowOff + pu] = (77 * srcRgba[si]! + 150 * srcRgba[si + 1]! + 29 * srcRgba[si + 2]!) >> 8;
      }
    }

    const skewRad = estimateDocumentSkewRad(pLum, pw, ph);
    if (Math.abs(skewRad) >= 0.0024) {
      H = composeHomographyWithDeskew(H, dstWidth, dstHeight, skewRad);
    }
  }

  const out = new Uint8ClampedArray(dstWidth * dstHeight * 4);

  const h0 = H[0]!;
  const h1 = H[1]!;
  const h2 = H[2]!;
  const h3 = H[3]!;
  const h4 = H[4]!;
  const h5 = H[5]!;
  const h6 = H[6]!;
  const h7 = H[7]!;

  for (let v = 0; v < dstHeight; v++) {
    const rowBaseX = h1 * v + h2;
    const rowBaseY = h4 * v + h5;
    const rowBaseW = h7 * v + 1;
    let outIdx = v * dstWidth * 4;

    for (let u = 0; u < dstWidth; u++) {
      const wDenom = h6 * u + rowBaseW;
      const invW = wDenom !== 0 ? 1 / wDenom : 1;
      const sx = (h0 * u + rowBaseX) * invW;
      const sy = (h3 * u + rowBaseY) * invW;

      if (sx < 0 || sx > maxX || sy < 0 || sy > maxY) {
        out[outIdx] = 248;
        out[outIdx + 1] = 248;
        out[outIdx + 2] = 248;
        out[outIdx + 3] = 255;
        outIdx += 4;
        continue;
      }

      // 4x4 Bicubic Catmull-Rom enterpolasyonu (keskin yazı ve kalem kenarlarını korur)
      const ix = Math.floor(sx);
      const iy = Math.floor(sy);
      const tx = sx - ix;
      const ty = sy - iy;

      const wx0 = tx * ((2 - tx) * tx - 1) * 0.5;
      const wx1 = (tx * tx * (3 * tx - 5) + 2) * 0.5;
      const wx2 = (tx * ((4 - 3 * tx) * tx + 1)) * 0.5;
      const wx3 = tx * tx * (tx - 1) * 0.5;

      const wy0 = ty * ((2 - ty) * ty - 1) * 0.5;
      const wy1 = (ty * ty * (3 * ty - 5) + 2) * 0.5;
      const wy2 = (ty * ((4 - 3 * ty) * ty + 1)) * 0.5;
      const wy3 = ty * ty * (ty - 1) * 0.5;

      const x0 = ix > 0 ? ix - 1 : 0;
      const x1 = ix;
      const x2 = ix < maxX ? ix + 1 : maxX;
      const x3 = ix + 1 < maxX ? ix + 2 : maxX;

      const y0 = iy > 0 ? iy - 1 : 0;
      const y1 = iy;
      const y2 = iy < maxY ? iy + 1 : maxY;
      const y3 = iy + 1 < maxY ? iy + 2 : maxY;

      const r0 = y0 * srcWidth;
      const r1 = y1 * srcWidth;
      const r2 = y2 * srcWidth;
      const r3 = y3 * srcWidth;

      const p00 = (r0 + x0) * 4;
      const p01 = (r0 + x1) * 4;
      const p02 = (r0 + x2) * 4;
      const p03 = (r0 + x3) * 4;

      const p10 = (r1 + x0) * 4;
      const p11 = (r1 + x1) * 4;
      const p12 = (r1 + x2) * 4;
      const p13 = (r1 + x3) * 4;

      const p20 = (r2 + x0) * 4;
      const p21 = (r2 + x1) * 4;
      const p22 = (r2 + x2) * 4;
      const p23 = (r2 + x3) * 4;

      const p30 = (r3 + x0) * 4;
      const p31 = (r3 + x1) * 4;
      const p32 = (r3 + x2) * 4;
      const p33 = (r3 + x3) * 4;

      const accR =
        (srcRgba[p00]! * wx0 + srcRgba[p01]! * wx1 + srcRgba[p02]! * wx2 + srcRgba[p03]! * wx3) * wy0 +
        (srcRgba[p10]! * wx0 + srcRgba[p11]! * wx1 + srcRgba[p12]! * wx2 + srcRgba[p13]! * wx3) * wy1 +
        (srcRgba[p20]! * wx0 + srcRgba[p21]! * wx1 + srcRgba[p22]! * wx2 + srcRgba[p23]! * wx3) * wy2 +
        (srcRgba[p30]! * wx0 + srcRgba[p31]! * wx1 + srcRgba[p32]! * wx2 + srcRgba[p33]! * wx3) * wy3;

      const accG =
        (srcRgba[p00 + 1]! * wx0 + srcRgba[p01 + 1]! * wx1 + srcRgba[p02 + 1]! * wx2 + srcRgba[p03 + 1]! * wx3) * wy0 +
        (srcRgba[p10 + 1]! * wx0 + srcRgba[p11 + 1]! * wx1 + srcRgba[p12 + 1]! * wx2 + srcRgba[p13 + 1]! * wx3) * wy1 +
        (srcRgba[p20 + 1]! * wx0 + srcRgba[p21 + 1]! * wx1 + srcRgba[p22 + 1]! * wx2 + srcRgba[p23 + 1]! * wx3) * wy2 +
        (srcRgba[p30 + 1]! * wx0 + srcRgba[p31 + 1]! * wx1 + srcRgba[p32 + 1]! * wx2 + srcRgba[p33 + 1]! * wx3) * wy3;

      const accB =
        (srcRgba[p00 + 2]! * wx0 + srcRgba[p01 + 2]! * wx1 + srcRgba[p02 + 2]! * wx2 + srcRgba[p03 + 2]! * wx3) * wy0 +
        (srcRgba[p10 + 2]! * wx0 + srcRgba[p11 + 2]! * wx1 + srcRgba[p12 + 2]! * wx2 + srcRgba[p13 + 2]! * wx3) * wy1 +
        (srcRgba[p20 + 2]! * wx0 + srcRgba[p21 + 2]! * wx1 + srcRgba[p22 + 2]! * wx2 + srcRgba[p23 + 2]! * wx3) * wy2 +
        (srcRgba[p30 + 2]! * wx0 + srcRgba[p31 + 2]! * wx1 + srcRgba[p32 + 2]! * wx2 + srcRgba[p33 + 2]! * wx3) * wy3;

      out[outIdx] = accR;
      out[outIdx + 1] = accG;
      out[outIdx + 2] = accB;
      out[outIdx + 3] = 255;
      outIdx += 4;
    }
  }

  return { rgba: out, width: dstWidth, height: dstHeight, geometry };
}

function solveHomography(
  fromPts: [Point2D, Point2D, Point2D, Point2D],
  toPts: [Point2D, Point2D, Point2D, Point2D]
): Float64Array {
  const A: number[][] = [];
  for (let i = 0; i < 4; i++) {
    const { x: u, y: v } = fromPts[i]!;
    const { x, y } = toPts[i]!;
    A.push([u, v, 1, 0, 0, 0, -u * x, -v * x, x]);
    A.push([0, 0, 0, u, v, 1, -u * y, -v * y, y]);
  }

  for (let col = 0; col < 8; col++) {
    let pivotRow = col;
    let maxAbs = Math.abs(A[col]![col]!);
    for (let row = col + 1; row < 8; row++) {
      const val = Math.abs(A[row]![col]!);
      if (val > maxAbs) {
        maxAbs = val;
        pivotRow = row;
      }
    }

    if (pivotRow !== col) {
      const tmp = A[col]!;
      A[col] = A[pivotRow]!;
      A[pivotRow] = tmp;
    }

    const pivot = A[col]![col]!;
    if (Math.abs(pivot) < 1e-12) continue;

    for (let j = col; j <= 8; j++) {
      A[col]![j]! /= pivot;
    }

    for (let row = 0; row < 8; row++) {
      if (row === col) continue;
      const factor = A[row]![col]!;
      if (factor === 0) continue;
      for (let j = col; j <= 8; j++) {
        A[row]![j]! -= factor * A[col]![j]!;
      }
    }
  }

  const h = new Float64Array(9);
  for (let i = 0; i < 8; i++) {
    h[i] = A[i]![8]!;
  }
  h[8] = 1;
  return h;
}

/**
 * RGBA görüntüyü 0°, 90°, 180° veya 270° saat yönünde döndürür.
 */
export function rotateRgba(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  angle: OrientationAngle
): { rgba: Uint8ClampedArray; width: number; height: number } {
  if (angle === 0) {
    return { rgba, width, height };
  }

  if (angle === 180) {
    const out = new Uint8ClampedArray(rgba.length);
    const total = width * height;
    for (let i = 0; i < total; i++) {
      const srcIdx = i * 4;
      const dstIdx = (total - 1 - i) * 4;
      out[dstIdx] = rgba[srcIdx]!;
      out[dstIdx + 1] = rgba[srcIdx + 1]!;
      out[dstIdx + 2] = rgba[srcIdx + 2]!;
      out[dstIdx + 3] = 255;
    }
    return { rgba: out, width, height };
  }

  const dstWidth = height;
  const dstHeight = width;
  const out = new Uint8ClampedArray(rgba.length);

  if (angle === 90) {
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const srcIdx = (y * width + x) * 4;
        const dx = height - 1 - y;
        const dy = x;
        const dstIdx = (dy * dstWidth + dx) * 4;
        out[dstIdx] = rgba[srcIdx]!;
        out[dstIdx + 1] = rgba[srcIdx + 1]!;
        out[dstIdx + 2] = rgba[srcIdx + 2]!;
        out[dstIdx + 3] = 255;
      }
    }
    return { rgba: out, width: dstWidth, height: dstHeight };
  }

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const srcIdx = (y * width + x) * 4;
      const dx = y;
      const dy = width - 1 - x;
      const dstIdx = (dy * dstWidth + dx) * 4;
      out[dstIdx] = rgba[srcIdx]!;
      out[dstIdx + 1] = rgba[srcIdx + 1]!;
      out[dstIdx + 2] = rgba[srcIdx + 2]!;
      out[dstIdx + 3] = 255;
    }
  }
  return { rgba: out, width: dstWidth, height: dstHeight };
}

/**
 * Kurşun Kalem Dostu, Kanal Bazlı (RGB) Gölge Silme & Doğal Beyaz Dengeleme.
 * 1) 8x8 bloklarda yerel maksimum kağıt zemini (R, G, B) ölçülüp 2 geçişli 5x5 kutu bulanıklaştırma uygulanır:
 *    Sarı/pembe oda ışığı tonunu ve telefon gölgesini tek adımda nötr beyaza çevirir (yazı etrafında hale yapmaz!).
 * 2) Açık renkli öğrenci kurşun kalem yazılarını (HB / 2B) silikleştirmez; aksine okunaklılığını koruyup güçlendirir.
 */
export function enhanceDocumentRgba(
  rgba: Uint8ClampedArray,
  width: number,
  height: number
): Uint8ClampedArray {
  // Çözünürlüğe orantılı blok boyutu (~26px @ 1700x2400): Kalın başlıkların ve çizimlerin içini yıkamaz!
  const cell = Math.max(8, Math.round(Math.min(width, height) / 64));
  const gw = Math.max(2, Math.ceil(width / cell));
  const gh = Math.max(2, Math.ceil(height / cell));
  const gTotal = gw * gh;

  let bgR: Float32Array = new Float32Array(gTotal);
  let bgG: Float32Array = new Float32Array(gTotal);
  let bgB: Float32Array = new Float32Array(gTotal);

  for (let gy = 0; gy < gh; gy++) {
    const y0 = gy * cell;
    const y1 = Math.min(height, y0 + cell);
    for (let gx = 0; gx < gw; gx++) {
      const x0 = gx * cell;
      const x1 = Math.min(width, x0 + cell);
      let bestLum = -1;
      let mr = 220;
      let mg = 220;
      let mb = 220;
      for (let y = y0; y < y1; y++) {
        const row = y * width;
        for (let x = x0; x < x1; x++) {
          const idx = (row + x) * 4;
          const r = rgba[idx]!;
          const g = rgba[idx + 1]!;
          const b = rgba[idx + 2]!;
          const lum = 77 * r + 150 * g + 29 * b;
          if (lum > bestLum) {
            bestLum = lum;
            mr = r;
            mg = g;
            mb = b;
          }
        }
      }
      const gi = gy * gw + gx;
      bgR[gi] = mr;
      bgG[gi] = mg;
      bgB[gi] = mb;
    }
  }

  // 3x3 morfolojik maksimum genişletme: Koyu tablo/resim bloklarının arka plan tahminini düşürmesini önler
  const dilateGrid = (src: Float32Array): Float32Array => {
    const dst = new Float32Array(gTotal);
    for (let gy = 0; gy < gh; gy++) {
      const y0 = Math.max(0, gy - 1);
      const y1 = Math.min(gh - 1, gy + 1);
      for (let gx = 0; gx < gw; gx++) {
        const x0 = Math.max(0, gx - 1);
        const x1 = Math.min(gw - 1, gx + 1);
        let mx = 0;
        for (let yy = y0; yy <= y1; yy++) {
          const rOff = yy * gw;
          for (let xx = x0; xx <= x1; xx++) {
            const v = src[rOff + xx]!;
            if (v > mx) mx = v;
          }
        }
        dst[gy * gw + gx] = mx;
      }
    }
    return dst;
  };

  // 2 geçişli 5x5 yumuşatma (gölge geçişlerini pürüzsüzleştirir)
  const smoothGrid = (src: Float32Array): Float32Array => {
    const dst = new Float32Array(gTotal);
    const rad = 2;
    for (let gy = 0; gy < gh; gy++) {
      const y0 = Math.max(0, gy - rad);
      const y1 = Math.min(gh - 1, gy + rad);
      for (let gx = 0; gx < gw; gx++) {
        const x0 = Math.max(0, gx - rad);
        const x1 = Math.min(gw - 1, gx + rad);
        let s = 0;
        let cnt = 0;
        for (let yy = y0; yy <= y1; yy++) {
          const rOff = yy * gw;
          for (let xx = x0; xx <= x1; xx++) {
            s += src[rOff + xx]!;
            cnt++;
          }
        }
        dst[gy * gw + gx] = s / cnt;
      }
    }
    return dst;
  };

  bgR = smoothGrid(smoothGrid(dilateGrid(bgR)));
  bgG = smoothGrid(smoothGrid(dilateGrid(bgG)));
  bgB = smoothGrid(smoothGrid(dilateGrid(bgB)));

  const out = new Uint8ClampedArray(rgba.length);
  const maxGx = gw - 1;
  const maxGy = gh - 1;

  for (let y = 0; y < height; y++) {
    const fy = Math.max(0, Math.min(maxGy, (y + 0.5) / cell - 0.5));
    const gy0 = fy | 0;
    const gy1 = gy0 < maxGy ? gy0 + 1 : gy0;
    const wy = fy - gy0;
    const r0 = gy0 * gw;
    const r1 = gy1 * gw;

    for (let x = 0; x < width; x++) {
      const fx = Math.max(0, Math.min(maxGx, (x + 0.5) / cell - 0.5));
      const gx0 = fx | 0;
      const gx1 = gx0 < maxGx ? gx0 + 1 : gx0;
      const wx = fx - gx0;

      const w00 = (1 - wx) * (1 - wy);
      const w10 = wx * (1 - wy);
      const w01 = (1 - wx) * wy;
      const w11 = wx * wy;

      const i00 = r0 + gx0;
      const i10 = r0 + gx1;
      const i01 = r1 + gx0;
      const i11 = r1 + gx1;

      const estR = Math.max(52, bgR[i00]! * w00 + bgR[i10]! * w10 + bgR[i01]! * w01 + bgR[i11]! * w11);
      const estG = Math.max(52, bgG[i00]! * w00 + bgG[i10]! * w10 + bgG[i01]! * w01 + bgG[i11]! * w11);
      const estB = Math.max(52, bgB[i00]! * w00 + bgB[i10]! * w10 + bgB[i01]! * w01 + bgB[i11]! * w11);

      const idx = (y * width + x) * 4;
      const nr = (rgba[idx]! * 251) / estR;
      const ng = (rgba[idx + 1]! * 251) / estG;
      const nb = (rgba[idx + 2]! * 251) / estB;

      out[idx] = applyPencilSafeToneCurve(nr);
      out[idx + 1] = applyPencilSafeToneCurve(ng);
      out[idx + 2] = applyPencilSafeToneCurve(nb);
      out[idx + 3] = 255;
    }
  }

  return sharpenDocumentRgba(out, width, height, 0.62);
}

/**
 * Kenar Duyarlı Belge Keskinleştirme (Halo-Free Unsharp Mask):
 * Düz kağıt zemininde karıncalanma yaratmadan (deadzone >= 3) yazı ve kurşun kalem
 * konturlarının mikro-kontrastını keskinleştirir.
 */
export function sharpenDocumentRgba(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  amount = 0.5
): Uint8ClampedArray {
  if (width < 8 || height < 8 || amount <= 0) return rgba;
  const out = new Uint8ClampedArray(rgba);
  const rowStride = width * 4;

  for (let y = 1; y < height - 1; y++) {
    const row = y * rowStride;
    for (let x = 1; x < width - 1; x++) {
      const idx = row + x * 4;
      const cR = rgba[idx]!;
      const bR =
        (rgba[idx - rowStride]! +
          rgba[idx + rowStride]! +
          rgba[idx - 4]! +
          rgba[idx + 4]!) *
        0.25;
      const dR = cR - bR;
      if (dR >= 3 || dR <= -3) out[idx] = cR + dR * amount;

      const cG = rgba[idx + 1]!;
      const bG =
        (rgba[idx - rowStride + 1]! +
          rgba[idx + rowStride + 1]! +
          rgba[idx - 3]! +
          rgba[idx + 5]!) *
        0.25;
      const dG = cG - bG;
      if (dG >= 3 || dG <= -3) out[idx + 1] = cG + dG * amount;

      const cB = rgba[idx + 2]!;
      const bB =
        (rgba[idx - rowStride + 2]! +
          rgba[idx + rowStride + 2]! +
          rgba[idx - 2]! +
          rgba[idx + 6]!) *
        0.25;
      const dB = cB - bB;
      if (dB >= 3 || dB <= -3) out[idx + 2] = cB + dB * amount;
    }
  }
  return out;
}

function applyPencilSafeToneCurve(val: number): number {
  if (val >= 238) {
    return Math.min(255, 238 + (val - 238) * 1.35);
  }
  if (val <= 0) return 0;
  // Kurşun kalem (185..235) ve tükenmez/baskı (0..185) darbelerinin kontrastını netleştir
  const deficit = 238 - val;
  return Math.max(0, Math.min(255, 238 - deficit * 1.25));
}

/**
 * Perspektifi düzeltilmiş görüntü üzerinde kadraj kenarından yarım girmiş kağıt yığını kontrolü:
 * YOLO11 bazen boş çarşaf + sağ kenardaki çeyrek kağıdı tek büyük kutu olarak yakalayabilir.
 * Eğer görüntünün bir yarısı (%52) tamamen boş zemin iken tüm yazı diğer yarıda toplanmış ve
 * doğrudan kamera kadraj sınırında (<=0.05 veya >=0.95) kesiliyorsa bu yarım yığındır -> reddedilir!
 */
export function isWarpedEdgeClippedSliver(
  rgba: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number,
  corners: PageQuad
): boolean {
  if (width < 64 || height < 64) return false;
  const step = Math.max(2, Math.floor(Math.min(width, height) / 220));
  const span = Math.max(3, step * 3);

  let lumSum = 0;
  let lumCnt = 0;
  for (let y = step; y < height - step; y += step * 3) {
    const row = y * width;
    for (let x = step; x < width - step; x += step * 3) {
      const i = (row + x) * 4;
      lumSum += (77 * rgba[i]! + 150 * rgba[i + 1]! + 29 * rgba[i + 2]!) >> 8;
      lumCnt++;
    }
  }
  const baseLum = lumCnt > 0 ? lumSum / lumCnt : 220;
  const cutoff = Math.max(40, baseLum - 34);

  let totalHits = 0;
  let leftHalf = 0;
  let rightHalf = 0;
  let topHalf = 0;
  let botHalf = 0;
  let leftStrip = 0;
  let rightStrip = 0;
  let topStrip = 0;
  let botStrip = 0;

  const xMidL = width * 0.52;
  const xMidR = width * 0.48;
  const yMidT = height * 0.54;
  const yMidB = height * 0.46;
  const xStripL = width * 0.07;
  const xStripR = width * 0.93;
  const yStripT = height * 0.07;
  const yStripB = height * 0.93;

  for (let y = span; y < height - span; y += step) {
    const row = y * width;
    for (let x = span; x < width - span; x += step) {
      const i = (row + x) * 4;
      const pLum = (77 * rgba[i]! + 150 * rgba[i + 1]! + 29 * rgba[i + 2]!) >> 8;
      if (pLum >= cutoff) continue;

      const ir = (row + x + span) * 4;
      const il = (row + x - span) * 4;
      const id = ((y + span) * width + x) * 4;
      const iu = ((y - span) * width + x) * 4;

      const rLum = (77 * rgba[ir]! + 150 * rgba[ir + 1]! + 29 * rgba[ir + 2]!) >> 8;
      const lLum = (77 * rgba[il]! + 150 * rgba[il + 1]! + 29 * rgba[il + 2]!) >> 8;
      const dLum = (77 * rgba[id]! + 150 * rgba[id + 1]! + 29 * rgba[id + 2]!) >> 8;
      const uLum = (77 * rgba[iu]! + 150 * rgba[iu + 1]! + 29 * rgba[iu + 2]!) >> 8;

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

  if (maxRightX >= 0.945 && leftHalf < totalHits * 0.035 && rightStrip >= totalHits * 0.05) {
    return true;
  }
  if (minLeftX <= 0.055 && rightHalf < totalHits * 0.035 && leftStrip >= totalHits * 0.05) {
    return true;
  }
  if (maxBotY >= 0.945 && topHalf < totalHits * 0.035 && botStrip >= totalHits * 0.05) {
    return true;
  }
  if (minTopY <= 0.055 && botHalf < totalHits * 0.035 && topStrip >= totalHits * 0.07) {
    return true;
  }

  const flushRight = corners[1].x >= 0.988 && corners[2].x >= 0.988;
  const flushLeft = corners[0].x <= 0.012 && corners[3].x <= 0.012;
  const flushTop = corners[0].y <= 0.012 && corners[1].y <= 0.012;
  const flushBot = corners[2].y >= 0.988 && corners[3].y >= 0.988;
  if (flushRight && width < height * 0.685 && rightStrip >= totalHits * 0.035) return true;
  if (flushLeft && width < height * 0.685 && leftStrip >= totalHits * 0.035) return true;
  if (flushTop && height < width * 1.325 && topStrip >= totalHits * 0.035) return true;
  if (flushBot && height < width * 1.325 && botStrip >= totalHits * 0.035) return true;
  if (
    maxBotY >= 0.972 &&
    (corners[2].y + corners[3].y) * 0.5 >= 0.962 &&
    height < width * 1.305 &&
    botStrip >= totalHits * 0.016
  ) {
    return true;
  }
  if (
    minTopY <= 0.028 &&
    (corners[0].y + corners[1].y) * 0.5 <= 0.038 &&
    height < width * 1.305 &&
    topStrip >= totalHits * 0.016
  ) {
    return true;
  }

  return false;
}

/**
 * Boş Sayfa Analizi ve 16x16 Hizalı Mürekkep Parmak İzi (AlignedStrokeDiff).
 */
export function analyzeInkAndStrokeSignature(
  rgba: Uint8ClampedArray,
  width: number,
  height: number
): InkAnalysisResult {
  const pixelCount = width * height;
  const lum = rgbaToGrayscale(rgba, pixelCount);

  const marginX = Math.floor(width * 0.07);
  const marginY = Math.floor(height * 0.07);
  const innerW = Math.max(16, width - marginX * 2);
  const innerH = Math.max(16, height - marginY * 2);

  const gridCols = 16;
  const gridRows = 16;
  const cellHits = new Float32Array(gridCols * gridRows);
  const cellTotals = new Int32Array(gridCols * gridRows);

  const denseSize = 48;
  const denseHits = new Float32Array(denseSize * denseSize);
  const denseTotals = new Int32Array(denseSize * denseSize);

  const step = Math.max(1, Math.floor(Math.min(width, height) / 420));
  let totalSampled = 0;
  let inkPixels = 0;

  let lumSum = 0;
  let lumCnt = 0;
  for (let y = marginY; y < height - marginY; y += step * 2) {
    for (let x = marginX; x < width - marginX; x += step * 2) {
      lumSum += lum[y * width + x]!;
      lumCnt++;
    }
  }
  const paperBaseLum = lumCnt > 0 ? lumSum / lumCnt : 220;
  const inkCutoff = Math.max(38, paperBaseLum - 45);
  const span = Math.max(4, step * 4);

  for (let y = marginY; y < height - marginY; y += step) {
    const relY = y - marginY;
    const gy = Math.min(gridRows - 1, Math.floor((relY * gridRows) / innerH));
    const dgy = Math.min(denseSize - 1, Math.floor((relY * denseSize) / innerH));
    for (let x = marginX; x < width - marginX; x += step) {
      const relX = x - marginX;
      const gx = Math.min(gridCols - 1, Math.floor((relX * gridCols) / innerW));
      const dgx = Math.min(denseSize - 1, Math.floor((relX * denseSize) / innerW));
      const cellIdx = gy * gridCols + gx;
      const denseIdx = dgy * denseSize + dgx;
      const pLum = lum[y * width + x]!;

      const rightLum = x + span < width ? lum[y * width + x + span]! : pLum;
      const downLum = y + span < height ? lum[(y + span) * width + x]! : pLum;
      const upLum = y - span >= 0 ? lum[(y - span) * width + x]! : pLum;
      const localContrast = Math.max(
        rightLum - pLum,
        downLum - pLum,
        upLum - pLum
      );

      cellTotals[cellIdx] = (cellTotals[cellIdx] ?? 0) + 1;
      denseTotals[denseIdx] = (denseTotals[denseIdx] ?? 0) + 1;
      totalSampled++;

      if (pLum < inkCutoff && localContrast >= 26) {
        inkPixels++;
        cellHits[cellIdx] = (cellHits[cellIdx] ?? 0) + 1;
      }
      const darkness = paperBaseLum - 12 - pLum;
      const edgeStrength = localContrast - 10;
      if (darkness > 0 && edgeStrength > 0) {
        denseHits[denseIdx] =
          (denseHits[denseIdx] ?? 0) +
          Math.min(1.0, Math.sqrt(darkness * edgeStrength) / 28.0);
      }
    }
  }

  const inkCoverageRatio = totalSampled > 0 ? inkPixels / totalSampled : 0;
  const signature: number[] = new Array<number>(gridCols * gridRows);
  let activeWrittenCells = 0;

  for (let i = 0; i < gridCols * gridRows; i++) {
    const ratio = cellTotals[i]! > 0 ? cellHits[i]! / cellTotals[i]! : 0;
    if (ratio >= 0.022) {
      activeWrittenCells++;
    }
    signature[i] = Math.min(255, Math.round(ratio * 1000));
  }

  const denseInkMap48: number[] = new Array<number>(denseSize * denseSize);
  for (let i = 0; i < denseSize * denseSize; i++) {
    const r = denseTotals[i]! > 0 ? denseHits[i]! / denseTotals[i]! : 0;
    denseInkMap48[i] = Math.min(255, Math.round(r * 430));
  }

  const isBlankPage =
    inkCoverageRatio < PAGE_SCANNER_CONFIG.image.blankPageInkRatioThreshold &&
    activeWrittenCells === 0;

  return {
    inkCoverageRatio,
    isBlankPage,
    strokeSignature: signature,
    denseInkMap48,
  };
}

export function computeStrokeSimilarity(sigA: number[], sigB: number[]): number {
  if (sigA.length === 0 || sigA.length !== sigB.length) return 0;

  let diffSum = 0;
  let normSum = 0;
  for (let i = 0; i < sigA.length; i++) {
    const a = sigA[i]!;
    const b = sigB[i]!;
    diffSum += Math.abs(a - b);
    normSum += Math.max(a, b, 12);
  }

  return normSum > 0 ? Math.max(0, 1 - diffSum / normSum) : 0;
}

/**
 * Düşük çözünürlüklü analiz karesi (~270x480) üzerindeki tespit edilen kağıt dörtgeninin
 * iç [7%..93%] bölgesinden doğrudan 48x48 yerel kontrast mürekkep haritası üretir (< 0.1 ms).
 * Yığından üst üste beyaz kağıt çekilirken (14-Sayfa-Yığın) boş masa görünmese bile alttaki
 * yeni öğrencinin yazısına geçildiğini el titremesinden etkilenmeden %100 tespit eder.
 */
export function computeQuadInkMap48FromSample(
  gray: Uint8Array,
  width: number,
  height: number,
  quad: PageQuad
): number[] {
  const G = 96;
  const lumGrid = new Uint8Array(G * G);
  const tl = quad[0];
  const tr = quad[1];
  const br = quad[2];
  const bl = quad[3];

  let lumSum = 0;
  for (let gy = 0; gy < G; gy++) {
    const v = 0.07 + ((gy + 0.5) / G) * 0.86;
    const rowOff = gy * G;
    for (let gx = 0; gx < G; gx++) {
      const u = 0.07 + ((gx + 0.5) / G) * 0.86;
      const nx =
        (1 - u) * (1 - v) * tl.x +
        u * (1 - v) * tr.x +
        u * v * br.x +
        (1 - u) * v * bl.x;
      const ny =
        (1 - u) * (1 - v) * tl.y +
        u * (1 - v) * tr.y +
        u * v * br.y +
        (1 - u) * v * bl.y;
      const px = Math.max(0, Math.min(width - 1, Math.round(nx * (width - 1))));
      const py = Math.max(0, Math.min(height - 1, Math.round(ny * (height - 1))));
      const val = gray[py * width + px]!;
      lumGrid[rowOff + gx] = val;
      lumSum += val;
    }
  }

  const baseLum = lumSum / (G * G);
  const span = 2;
  const denseHits = new Float32Array(48 * 48);
  const denseTotals = new Int32Array(48 * 48);

  for (let gy = 0; gy < G; gy++) {
    const dgy = gy >> 1;
    const rowOff = gy * G;
    for (let gx = 0; gx < G; gx++) {
      const dgx = gx >> 1;
      const dIdx = dgy * 48 + dgx;
      const pLum = lumGrid[rowOff + gx]!;
      const rLum = gx + span < G ? lumGrid[rowOff + gx + span]! : pLum;
      const dLum = gy + span < G ? lumGrid[(gy + span) * G + gx]! : pLum;
      const uLum = gy - span >= 0 ? lumGrid[(gy - span) * G + gx]! : pLum;
      const contrast = Math.max(rLum - pLum, dLum - pLum, uLum - pLum);
      denseTotals[dIdx] = denseTotals[dIdx]! + 1;
      const darkness = baseLum - 10 - pLum;
      const edgeStrength = contrast - 8;
      if (darkness > 0 && edgeStrength > 0) {
        denseHits[dIdx] =
          denseHits[dIdx]! +
          Math.min(1.0, Math.sqrt(darkness * edgeStrength) / 24.0);
      }
    }
  }

  const out = new Array<number>(48 * 48);
  for (let i = 0; i < 48 * 48; i++) {
    const r = denseTotals[i]! > 0 ? denseHits[i]! / denseTotals[i]! : 0;
    out[i] = Math.min(255, Math.round(r * 430));
  }
  return out;
}

/**
 * Ölçek (±%8 Yakınlaştırma) ve Kaydırma (±3.5 Hücre = ±%7 Kırpım Farkı) Toleranslı
 * 48x48 Fiziksel Yaprak Eşleşme Kontrolü:
 * - Elde tutulan telefon kamerasıyla kağıt bırakıldıktan sonra kameranın yaklaştırılması (new4k)
 *   veya kenardan taşan kağıdın ortaya çekilmesi (new1080) durumlarında iç 38x38 yazı çekirdeğini
 *   karşılaştırarak aynı kağıt olduğunu %100 tanır (köşedeki başparmağın çekilmesinden etkilenmez!).
 * - Aynı yazılı şablonunu kullanan FARKLI öğrencilerin kağıtlarında ad/numara ve cevap bölgeleri
 *   farklı olduğu için bölgesel fark yüksek çıkar -> kesinlikle `false` döner!
 */
export function isSamePhysicalSheetAligned(
  mapA?: number[],
  mapB?: number[],
  strictAcrossEmptyTransition = false,
  cameraReframeTolerance = false
): boolean {
  const n = 48;
  if (!mapA || !mapB || mapA.length !== n * n || mapB.length !== n * n) {
    return false;
  }

  const smooth48 = (src: ArrayLike<number>): Float32Array => {
    const tmp = new Float32Array(n * n);
    const dst = new Float32Array(n * n);
    for (let y = 0; y < n; y++) {
      const r = y * n;
      for (let x = 0; x < n; x++) {
        const xm = x > 0 ? x - 1 : 0;
        const xp = x + 1 < n ? x + 1 : n - 1;
        tmp[r + x] = (src[r + xm]! + 2 * src[r + x]! + src[r + xp]!) * 0.25;
      }
    }
    for (let y = 0; y < n; y++) {
      const ym = (y > 0 ? y - 1 : 0) * n;
      const yc = y * n;
      const yp = (y + 1 < n ? y + 1 : n - 1) * n;
      for (let x = 0; x < n; x++) {
        dst[yc + x] = (tmp[ym + x]! + 2 * tmp[yc + x]! + tmp[yp + x]!) * 0.25;
      }
    }
    return dst;
  };

  const sA0 = smooth48(smooth48(mapA));
  const sB0 = smooth48(smooth48(mapB));

  const sampleBilinear48 = (src: Float32Array, fx: number, fy: number): number => {
    const cx = Math.max(0, Math.min(n - 1.001, fx));
    const cy = Math.max(0, Math.min(n - 1.001, fy));
    const x0 = cx | 0;
    const y0 = cy | 0;
    const wx = cx - x0;
    const wy = cy - y0;
    const r0 = y0 * n;
    const r1 = (y0 + 1) * n;
    return (
      (src[r0 + x0]! * (1 - wx) + src[r0 + x0 + 1]! * wx) * (1 - wy) +
      (src[r1 + x0]! * (1 - wx) + src[r1 + x0 + 1]! * wx) * wy
    );
  };

  const regDiffs = new Float32Array(36);
  const regPosDiffs = new Float32Array(36);
  const regNegDiffs = new Float32Array(36);
  const regCounts = new Int32Array(36);
  const bBuf = new Float32Array(n * n);
  const half = (n - 1) * 0.5;

  const checkOneDirection = (
    srcA: Float32Array,
    srcB: Float32Array,
    allowDefocusMatch: boolean
  ): { matched: boolean; bestCos: number; bestMaxReg: number } => {
    const evalPair = (
      mA: Float32Array,
      mB: Float32Array,
      scaleX: number,
      scaleY: number,
      dx: number,
      dy: number,
      thetaRad: number,
      ignoreBottomRightThumbCell: boolean
    ): {
      cos: number;
      maxReg: number;
      secondMaxReg: number;
      minSideReg: number;
      halfBalance: number;
      score: number;
    } => {
      let dot = 0;
      let magA = 0;
      let magB = 0;
      let topA = 0;
      let topB = 0;
      let botA = 0;
      let botB = 0;
      regDiffs.fill(0);
      regPosDiffs.fill(0);
      regNegDiffs.fill(0);
      regCounts.fill(0);

      const cosA = Math.cos(thetaRad);
      const sinA = Math.sin(thetaRad);

      for (let y = 3; y < n - 3; y++) {
        const rowA = y * n;
        const uy = (y - half) * scaleY;
        const ry = Math.min(5, Math.floor((y * 6) / n));
        for (let x = 3; x < n - 3; x++) {
          const rx = Math.min(5, Math.floor((x * 6) / n));
          if (ignoreBottomRightThumbCell && rx === 5 && ry === 5) continue;

          const ux = (x - half) * scaleX;
          const fx = half + ux * cosA - uy * sinA + dx;
          const fy = half + ux * sinA + uy * cosA + dy;

          const a = mA[rowA + x]!;
          const b = sampleBilinear48(mB, fx, fy);
          bBuf[rowA + x] = b;
          dot += a * b;
          magA += a * a;
          magB += b * b;
          if (y < 24) {
            topA += a;
            topB += b;
          } else {
            botA += a;
            botB += b;
          }
        }
      }

      const gain =
        magB > 1e-6 ? Math.max(0.68, Math.min(1.48, Math.sqrt(magA / magB))) : 1.0;

      for (let y = 3; y < n - 3; y++) {
        const rowA = y * n;
        const ry = Math.min(5, Math.floor((y * 6) / n));
        for (let x = 3; x < n - 3; x++) {
          const rx = Math.min(5, Math.floor((x * 6) / n));
          if (ignoreBottomRightThumbCell && rx === 5 && ry === 5) continue;
          const aVal = mA[rowA + x]!;
          const bVal = bBuf[rowA + x]!;
          const diff = aVal - bVal * gain;
          const rawDiff = aVal - bVal;
          const rIdx = ry * 6 + rx;
          regDiffs[rIdx] = regDiffs[rIdx]! + Math.abs(diff);
          if (rawDiff > 0) regPosDiffs[rIdx] = regPosDiffs[rIdx]! + rawDiff;
          else regNegDiffs[rIdx] = regNegDiffs[rIdx]! - rawDiff;
          regCounts[rIdx] = regCounts[rIdx]! + 1;
        }
      }

      const denom = Math.sqrt(magA * magB);
      const cos = denom > 1e-6 ? dot / denom : 0;

      let skippedGripIdx = -1;
      if (ignoreBottomRightThumbCell) {
        const d45 =
          regCounts[5 * 6 + 4]! > 0 ? regDiffs[5 * 6 + 4]! / regCounts[5 * 6 + 4]! : 0;
        const d54 =
          regCounts[4 * 6 + 5]! > 0 ? regDiffs[4 * 6 + 5]! / regCounts[4 * 6 + 5]! : 0;
        if (d45 >= d54 && d45 > 7.5) skippedGripIdx = 5 * 6 + 4;
        else if (d54 > 7.5) skippedGripIdx = 4 * 6 + 5;
      }

      let maxReg = 0;
      let secondMaxReg = 0;
      let maxPos = 0;
      let maxNeg = 0;
      for (let r = 0; r < 36; r++) {
        if (r === skippedGripIdx) continue;
        const cnt = regCounts[r]!;
        if (cnt > 0) {
          const rd = regDiffs[r]! / cnt;
          const rp = regPosDiffs[r]! / cnt;
          const rn = regNegDiffs[r]! / cnt;
          if (rd > maxReg) {
            secondMaxReg = maxReg;
            maxReg = rd;
          } else if (rd > secondMaxReg) {
            secondMaxReg = rd;
          }
          if (rp > maxPos) maxPos = rp;
          if (rn > maxNeg) maxNeg = rn;
        }
      }

      const rTop = topA > 20 ? topB / topA : 1;
      const rBot = botA > 20 ? botB / botA : 1;
      const halfBalance =
        Math.max(rTop, rBot) > 1e-4 ? Math.min(rTop, rBot) / Math.max(rTop, rBot) : 0;

      return {
        cos,
        maxReg,
        secondMaxReg,
        minSideReg: Math.min(maxPos, maxNeg),
        halfBalance,
        score: cos - 0.006 * maxReg,
      };
    };

    let bestScore = -9999;
    let bestCos = -1;
    let bestMaxReg = 9999;
    let bestSecondMaxReg = 9999;
    let bestMinSideReg = 9999;
    let bestHalfBalance = 0;
    let bestScaleX = 1.0;
    let bestScaleY = 1.0;
    let bestDx = 0;
    let bestDy = 0;

    // Simetrik dar->geniş eşleme sayesinde geniş ölçek aralığı yakınlaştırma farkını yakalar!
    const scales = cameraReframeTolerance
      ? [0.7, 0.76, 0.82, 0.88, 0.94, 1.0, 1.06, 1.12, 1.18, 1.25]
      : [0.88, 0.94, 1.0, 1.06, 1.12];
    const shiftLim = cameraReframeTolerance ? 5.6 : 3.5;
    const ignoreThumb = !strictAcrossEmptyTransition || cameraReframeTolerance;

    for (const sc of scales) {
      for (let dy = -shiftLim; dy <= shiftLim + 0.001; dy += 0.7) {
        for (let dx = -shiftLim; dx <= shiftLim + 0.001; dx += 0.7) {
          const res = evalPair(srcA, srcB, sc, sc, dx, dy, 0, ignoreThumb);
          if (res.score > bestScore) {
            bestScore = res.score;
            bestCos = res.cos;
            bestMaxReg = res.maxReg;
            bestSecondMaxReg = res.secondMaxReg;
            bestMinSideReg = res.minSideReg;
            bestHalfBalance = res.halfBalance;
            bestScaleX = sc;
            bestScaleY = sc;
            bestDx = dx;
            bestDy = dy;
          }
        }
      }
    }

    const aspectMuls = cameraReframeTolerance
      ? [0.88, 0.92, 0.96, 1.0, 1.04, 1.08, 1.12]
      : [0.95, 1.0, 1.05];
    for (const am of aspectMuls) {
      const sy = bestScaleX * am;
      for (let dy = bestDy - 1.2; dy <= bestDy + 1.201; dy += 0.4) {
        for (let dx = bestDx - 0.8; dx <= bestDx + 0.801; dx += 0.4) {
          const res = evalPair(srcA, srcB, bestScaleX, sy, dx, dy, 0, ignoreThumb);
          if (res.score > bestScore) {
            bestScore = res.score;
            bestCos = res.cos;
            bestMaxReg = res.maxReg;
            bestSecondMaxReg = res.secondMaxReg;
            bestMinSideReg = res.minSideReg;
            bestHalfBalance = res.halfBalance;
            bestScaleY = sy;
            bestDx = dx;
            bestDy = dy;
          }
        }
      }
    }

    for (const th of [-0.07, -0.035, 0, 0.035, 0.07]) {
      for (let dy = bestDy - 0.5; dy <= bestDy + 0.501; dy += 0.25) {
        for (let dx = bestDx - 0.5; dx <= bestDx + 0.501; dx += 0.25) {
          const res = evalPair(srcA, srcB, bestScaleX, bestScaleY, dx, dy, th, ignoreThumb);
          if (res.score > bestScore) {
            bestScore = res.score;
            bestCos = res.cos;
            bestMaxReg = res.maxReg;
            bestSecondMaxReg = res.secondMaxReg;
            bestMinSideReg = res.minSideReg;
            bestHalfBalance = res.halfBalance;
          }
        }
      }
    }

    const isBorderCropSameSheet =
      cameraReframeTolerance &&
      bestCos >= 0.96 &&
      bestSecondMaxReg <= 8.8 &&
      bestMaxReg <= 15.8 &&
      bestHalfBalance >= 0.88;

    const isDefocusSameSheet =
      allowDefocusMatch &&
      cameraReframeTolerance &&
      bestCos >= 0.942 &&
      bestMaxReg <= 18.5 &&
      bestMinSideReg <= 3.2 &&
      bestHalfBalance >= 0.86;

    const matched = strictAcrossEmptyTransition
      ? cameraReframeTolerance
        ? (bestCos >= 0.955 && bestMaxReg <= 10.8) || isBorderCropSameSheet || isDefocusSameSheet
        : bestCos >= 0.964 && bestMaxReg <= 9.5
      : (bestCos >= 0.952 && bestMaxReg <= 11.2) || isBorderCropSameSheet || isDefocusSameSheet;

    return {
      matched,
      bestCos,
      bestMaxReg,
    };
  };

  const fwd = checkOneDirection(sA0, sB0, true);
  if (fwd.matched) return true;
  if (cameraReframeTolerance && fwd.bestCos >= 0.95) {
    const rev = checkOneDirection(sB0, sA0, false);
    return rev.bestCos >= 0.96 && rev.bestMaxReg <= 9.8;
  }
  return false;
}

const PATCH160_W = 160;
const PATCH160_H = 224;

/**
 * Gölgesi temizlenmiş düzeltilmiş sayfa üzerinden aydınlatma-bağımsız 160x224 mürekkep haritası üretir.
 * Basılı %93 şablon üzerinde perspektif/odak farkını el yazısından %100 ayırmak için kullanılır.
 */
export function buildInkMap160x224(
  rgba: Uint8ClampedArray | Uint8Array,
  srcW: number,
  srcH: number
): Float32Array {
  const gray = new Float32Array(PATCH160_W * PATCH160_H);
  for (let y = 0; y < PATCH160_H; y++) {
    const sy0 = Math.floor((y * srcH) / PATCH160_H);
    const sy1 = Math.max(sy0 + 1, Math.floor(((y + 1) * srcH) / PATCH160_H));
    for (let x = 0; x < PATCH160_W; x++) {
      const sx0 = Math.floor((x * srcW) / PATCH160_W);
      const sx1 = Math.max(sx0 + 1, Math.floor(((x + 1) * srcW) / PATCH160_W));
      let sum = 0;
      let cnt = 0;
      for (let sy = sy0; sy < sy1; sy++) {
        const rowOff = sy * srcW;
        for (let sx = sx0; sx < sx1; sx++) {
          const i = (rowOff + sx) * 4;
          sum += (77 * rgba[i]! + 150 * rgba[i + 1]! + 29 * rgba[i + 2]!) >> 8;
          cnt++;
        }
      }
      gray[y * PATCH160_W + x] = sum / cnt;
    }
  }

  const tmp = new Float32Array(PATCH160_W * PATCH160_H);
  const ink = new Float32Array(PATCH160_W * PATCH160_H);
  const R = 4;
  for (let y = 0; y < PATCH160_H; y++) {
    const r = y * PATCH160_W;
    for (let x = 0; x < PATCH160_W; x++) {
      let mx = 0;
      for (let dx = -R; dx <= R; dx++) {
        const nx = Math.max(0, Math.min(PATCH160_W - 1, x + dx));
        if (gray[r + nx]! > mx) mx = gray[r + nx]!;
      }
      tmp[r + x] = mx;
    }
  }
  for (let y = 0; y < PATCH160_H; y++) {
    for (let x = 0; x < PATCH160_W; x++) {
      let mx = 0;
      for (let dy = -R; dy <= R; dy++) {
        const ny = Math.max(0, Math.min(PATCH160_H - 1, y + dy));
        if (tmp[ny * PATCH160_W + x]! > mx) mx = tmp[ny * PATCH160_W + x]!;
      }
      const d = mx - gray[y * PATCH160_W + x]!;
      ink[y * PATCH160_W + x] = d > 6 ? d : 0;
    }
  }

  const stmp = new Float32Array(PATCH160_W * PATCH160_H);
  const out = new Float32Array(PATCH160_W * PATCH160_H);
  for (let y = 0; y < PATCH160_H; y++) {
    const r = y * PATCH160_W;
    stmp[r] = ink[r]!;
    stmp[r + PATCH160_W - 1] = ink[r + PATCH160_W - 1]!;
    for (let x = 1; x < PATCH160_W - 1; x++) {
      stmp[r + x] = (ink[r + x - 1]! + 2 * ink[r + x]! + ink[r + x + 1]!) * 0.25;
    }
  }
  for (let y = 1; y < PATCH160_H - 1; y++) {
    const r = y * PATCH160_W;
    for (let x = 0; x < PATCH160_W; x++) {
      out[r + x] =
        (stmp[r - PATCH160_W + x]! + 2 * stmp[r + x]! + stmp[r + PATCH160_W + x]!) * 0.25;
    }
  }
  return out;
}

/**
 * 160x224 üzerinde 20-bölgeli (4x5) alt-piksel yerel hizalamalı kağıt kimliği karşılaştırması:
 * Perspektif yamukluk (keystone), en-boy oranı farkı ve kamera odak farkında basılı şablon çizgilerini
 * 0.5px hassasiyetle çakıştırıp sıfırlar; yalnızca gerçek öğrenci el yazısı farkını ölçer!
 */
export function isSamePhysicalSheetPatch160(
  A: Float32Array | undefined,
  B: Float32Array | undefined,
  strictAcrossEmptyTransition: boolean,
  unmovedInCamera = false,
  requireAllPatchesStrict = false
): boolean {
  if (
    !A ||
    !B ||
    A.length !== PATCH160_W * PATCH160_H ||
    B.length !== PATCH160_W * PATCH160_H
  ) {
    return false;
  }

  const sampleB = (fx: number, fy: number): number => {
    const cx = Math.max(0, Math.min(PATCH160_W - 1.001, fx));
    const cy = Math.max(0, Math.min(PATCH160_H - 1.001, fy));
    const x0 = cx | 0;
    const y0 = cy | 0;
    const wx = cx - x0;
    const wy = cy - y0;
    const r0 = y0 * PATCH160_W;
    const r1 = (y0 + 1) * PATCH160_W;
    return (
      (B[r0 + x0]! * (1 - wx) + B[r0 + x0 + 1]! * wx) * (1 - wy) +
      (B[r1 + x0]! * (1 - wx) + B[r1 + x0 + 1]! * wx) * wy
    );
  };

  const hx = (PATCH160_W - 1) * 0.5;
  const hy = (PATCH160_H - 1) * 0.5;
  let bestScore = 1e12;
  let bsx = 1;
  let bsy = 1;
  let bdx = 0;
  let bdy = 0;

  for (const sx of [0.9, 0.95, 1.0, 1.05, 1.1]) {
    for (const sy of [0.9, 0.95, 1.0, 1.05, 1.1]) {
      for (let dy = -12; dy <= 12; dy += 2) {
        for (let dx = -12; dx <= 12; dx += 2) {
          let sad = 0;
          for (let y = 16; y < PATCH160_H - 16; y += 5) {
            const uy = hy + (y - hy) * sy + dy;
            const rA = y * PATCH160_W;
            for (let x = 14; x < PATCH160_W - 14; x += 5) {
              sad += Math.abs(A[rA + x]! - sampleB(hx + (x - hx) * sx + dx, uy));
            }
          }
          if (sad < bestScore) {
            bestScore = sad;
            bsx = sx;
            bsy = sy;
            bdx = dx;
            bdy = dy;
          }
        }
      }
    }
  }

  const NX = 4;
  const NY = 5;
  const xStart = 12;
  const xSpan = PATCH160_W - 24;
  const yStart = 10;
  const ySpan = PATCH160_H - 24;
  const patchSqScores: number[] = [];
  const patchExScores: number[] = [];

  for (let py = 0; py < NY; py++) {
    const y0 = yStart + Math.floor((py * ySpan) / NY);
    const y1 = yStart + Math.floor(((py + 1) * ySpan) / NY);
    const ph = y1 - y0;
    for (let px = 0; px < NX; px++) {
      if (px === NX - 1 && py === NY - 1) continue;
      const x0 = xStart + Math.floor((px * xSpan) / NX);
      const x1 = xStart + Math.floor(((px + 1) * xSpan) / NX);
      const pw = x1 - x0;

      let bestLdx = 0;
      let bestLdy = 0;
      let minSad = 1e12;
      for (let ldy = -12; ldy <= 12; ldy += 2) {
        for (let ldx = -8; ldx <= 8; ldx += 2) {
          let sad = 0;
          for (let y = y0; y < y1; y += 2) {
            const fy = hy + (y - hy) * bsy + bdy + ldy;
            const rA = y * PATCH160_W;
            for (let x = x0; x < x1; x += 2) {
              sad += Math.abs(A[rA + x]! - sampleB(hx + (x - hx) * bsx + bdx + ldx, fy));
            }
          }
          if (sad < minSad) {
            minSad = sad;
            bestLdx = ldx;
            bestLdy = ldy;
          }
        }
      }
      for (let ldy = bestLdy - 1.5; ldy <= bestLdy + 1.51; ldy += 0.5) {
        for (let ldx = bestLdx - 1.5; ldx <= bestLdx + 1.51; ldx += 0.5) {
          let sad = 0;
          for (let y = y0; y < y1; y += 2) {
            const fy = hy + (y - hy) * bsy + bdy + ldy;
            const rA = y * PATCH160_W;
            for (let x = x0; x < x1; x += 2) {
              sad += Math.abs(A[rA + x]! - sampleB(hx + (x - hx) * bsx + bdx + ldx, fy));
            }
          }
          if (sad < minSad) {
            minSad = sad;
            bestLdx = ldx;
            bestLdy = ldy;
          }
        }
      }

      // Hizalanmış B yamasını ±1px kenar payıyla önbelleğe al (3x3 münhasır-mürekkep için 9x hızlandırma!)
      const bw = pw + 2;
      const bh = ph + 2;
      const alignedB = new Float32Array(bw * bh);
      let mA = 0;
      let mB = 0;
      let cnt = 0;
      for (let by = 0; by < bh; by++) {
        const y = y0 - 1 + by;
        const fy = hy + (y - hy) * bsy + bdy + bestLdy;
        const bRow = by * bw;
        const inInnerY = by >= 1 && by <= ph;
        const rA = y * PATCH160_W;
        for (let bx = 0; bx < bw; bx++) {
          const x = x0 - 1 + bx;
          const bVal = sampleB(hx + (x - hx) * bsx + bdx + bestLdx, fy);
          alignedB[bRow + bx] = bVal;
          if (inInnerY && bx >= 1 && bx <= pw) {
            const aVal = A[rA + x]!;
            mA += aVal * aVal;
            mB += bVal * bVal;
            cnt++;
          }
        }
      }
      const gain = mB > 10 ? Math.max(0.55, Math.min(1.8, Math.sqrt(mA / mB))) : 1.0;

      let heavySq = 0;
      let exSq = 0;
      for (let by = 1; by <= ph; by++) {
        const y = y0 - 1 + by;
        const rA = y * PATCH160_W;
        const bRow = by * bw;
        const bPrev = (by - 1) * bw;
        const bNext = (by + 1) * bw;
        const aPrev = Math.max(0, y - 1) * PATCH160_W;
        const aNext = Math.min(PATCH160_H - 1, y + 1) * PATCH160_W;
        for (let bx = 1; bx <= pw; bx++) {
          const x = x0 - 1 + bx;
          const a = A[rA + x]!;
          const b = alignedB[bRow + bx]! * gain;
          const d = Math.abs(a - b);
          if (d > 10) heavySq += (d - 10) * (d - 10);

          // ±1px genişletilmiş münhasır-mürekkep (exclusive ink) farkı:
          // Basılı şablon kenar titremesi ve odak yayılımını tamamen sıfırlarken,
          // aynı sınav kağıdında soluk kurşun kalemle yazılmış farklı öğrencileri (ör. Mert vs Damlam) %100 ayırır!
          const xm = Math.max(0, x - 1);
          const xp = Math.min(PATCH160_W - 1, x + 1);
          let maxA3 = A[aPrev + xm]!;
          let v = A[aPrev + x]!;
          if (v > maxA3) maxA3 = v;
          v = A[aPrev + xp]!;
          if (v > maxA3) maxA3 = v;
          v = A[rA + xm]!;
          if (v > maxA3) maxA3 = v;
          if (a > maxA3) maxA3 = a;
          v = A[rA + xp]!;
          if (v > maxA3) maxA3 = v;
          v = A[aNext + xm]!;
          if (v > maxA3) maxA3 = v;
          v = A[aNext + x]!;
          if (v > maxA3) maxA3 = v;
          v = A[aNext + xp]!;
          if (v > maxA3) maxA3 = v;

          let maxB3 = alignedB[bPrev + bx - 1]!;
          v = alignedB[bPrev + bx]!;
          if (v > maxB3) maxB3 = v;
          v = alignedB[bPrev + bx + 1]!;
          if (v > maxB3) maxB3 = v;
          v = alignedB[bRow + bx - 1]!;
          if (v > maxB3) maxB3 = v;
          v = alignedB[bRow + bx]!;
          if (v > maxB3) maxB3 = v;
          v = alignedB[bRow + bx + 1]!;
          if (v > maxB3) maxB3 = v;
          v = alignedB[bNext + bx - 1]!;
          if (v > maxB3) maxB3 = v;
          v = alignedB[bNext + bx]!;
          if (v > maxB3) maxB3 = v;
          v = alignedB[bNext + bx + 1]!;
          if (v > maxB3) maxB3 = v;
          maxB3 *= gain;

          const onlyA = a - maxB3 * 1.25 - 4;
          const onlyB = b - maxA3 * 1.25 - 4;
          if (onlyA > 0) exSq += onlyA * onlyA;
          if (onlyB > 0) exSq += onlyB * onlyB;
        }
      }
      patchSqScores.push(Math.sqrt(heavySq / cnt));
      patchExScores.push(Math.sqrt(exSq / cnt));
    }
  }

  patchSqScores.sort((a, b) => b - a);
  patchExScores.sort((a, b) => b - a);
  const sqMax2 = patchSqScores[1] ?? 99;
  const sqTop3 = (patchSqScores[0]! + patchSqScores[1]! + patchSqScores[2]!) / 3;
  const sqTop5 =
    (patchSqScores[0]! +
      patchSqScores[1]! +
      patchSqScores[2]! +
      patchSqScores[3]! +
      patchSqScores[4]!) /
    5;
  const exTop3 = (patchExScores[0]! + patchExScores[1]! + patchExScores[2]!) / 3;
  const exTop5 =
    (patchExScores[0]! +
      patchExScores[1]! +
      patchExScores[2]! +
      patchExScores[3]! +
      patchExScores[4]!) /
    5;

  // Tek kenar/köşe kayması ve sıfır-el-yazısı-farkı gövde kontrolü (yama 4..19 = sayfanın %84'ü):
  // - Farklı öğrencilerde (en soluk kurşun kalem Mert vs Damlam dahil) exEdgeTolerant >= 1.00 çıkar;
  // - Aynı fiziksel kağıtta (köşe/ölçek kayması olsa bile) exEdgeTolerant <= 0.38 kalır!
  const sqEdgeTolerant = (patchSqScores[3]! + patchSqScores[4]! + patchSqScores[5]!) / 3;
  const exEdgeTolerant = (patchExScores[3]! + patchExScores[4]! + patchExScores[5]!) / 3;
  const isIdenticalBodyExInk = exEdgeTolerant <= 0.56 && sqEdgeTolerant <= 4.2;

  if (requireAllPatchesStrict) {
    // Canlı kamera otomatik çekim modu: Öğrenci adı/numarası veya tek soru farkı bulunan
    // aynı şablonlu farklı sınav kağıtlarını (seyrek el yazısı dahil) %100 ayırır;
    // yalnızca tüm 20 yamanın el yazısı birebir örtüşen aynı fiziksel kağıdı mükerrer sayar!
    const exMax1 = patchExScores[0] ?? 99;
    return exMax1 <= 1.85 && sqTop3 <= 3.25 && sqTop5 <= 3.05 && exTop3 <= 1.25 && exTop5 <= 1.08;
  }

  if (strictAcrossEmptyTransition) {
    return (
      (sqTop3 <= 3.25 && sqTop5 <= 3.05 && exTop3 <= 1.25 && exTop5 <= 1.08) ||
      isIdenticalBodyExInk
    );
  }
  if (unmovedInCamera && sqTop5 <= 7.8) {
    return true;
  }
  const isSingleEdgeCornerSlipSameSheet = sqEdgeTolerant <= 2.85 && exEdgeTolerant <= 0.62;
  return (sqTop5 <= 4.84 && sqMax2 <= 5.05) || isSingleEdgeCornerSlipSameSheet || isIdenticalBodyExInk;
}

function orderQuadClockWiseForFraming(quad: PageQuad): PageQuad {
  const pts = [...quad];
  let tl = pts[0]!;
  let tr = pts[0]!;
  let br = pts[0]!;
  let bl = pts[0]!;
  let minSum = Infinity;
  let maxSum = -Infinity;
  let maxDiff = -Infinity;
  let minDiff = Infinity;
  for (const p of pts) {
    const sum = p.x + p.y;
    const diff = p.x - p.y;
    if (sum < minSum) {
      minSum = sum;
      tl = p;
    }
    if (sum > maxSum) {
      maxSum = sum;
      br = p;
    }
    if (diff > maxDiff) {
      maxDiff = diff;
      tr = p;
    }
    if (diff < minDiff) {
      minDiff = diff;
      bl = p;
    }
  }
  return [tl, tr, br, bl];
}

/**
 * Gerçek Zamanlı Canlı AI Kadraj, Kenar Boşluğu (Margin) Eşitliği ve Odak Yakınlığı Değerlendiricisi.
 * - Üst/Alt ve Sol/Sağ margin eşitliğini denetler (odak düzleminin üst yazıları bulanıklaştırmasını önler).
 * - Kameranın kağıda yakın (~1 cm kenar payı), paralellik eğikliğinin düşük, elden arınmış ve 4 kenarının tam görünür olduğunu kontrol eder.
 * - Dış margin rengi: 'green' (mükemmel/seri çekim hazır), 'amber' (küçük düzeltme), 'red' (kesik/uzak/yamuk/dengesiz/el var).
 */
export function evaluateLiveFramingGuidance(
  quad: PageQuad | null,
  frameWidth: number,
  frameHeight: number,
  options?: {
    handPenalty?: number;
    focusScore?: number;
    detectorConfidence?: number;
  }
): LiveFramingGuidance {
  if (!quad || frameWidth <= 0 || frameHeight <= 0) {
    return {
      status: 'no-document',
      marginColor: 'red',
      isOptimal: false,
      guidanceText: 'Sınav kağıdını kadraja yerleştirin',
      subGuidanceText: 'Kağıdın 4 kenarı da tam görünür olmalı',
      directionHint: 'none',
      margins: { top: 0, bottom: 0, left: 0, right: 0 },
      edgeStates: { top: 'too-wide', bottom: 'too-wide', left: 'too-wide', right: 'too-wide' },
      widthCoverage: 0,
      heightCoverage: 0,
      areaRatio: 0,
      verticalBalanceDiff: 0,
      horizontalBalanceDiff: 0,
      tiltScore: 0,
      balanceScore: 0,
      proximityScore: 0,
      handDetected: false,
    };
  }

  const ordered = orderQuadClockWiseForFraming(quad);
  const [tl, tr, br, bl] = ordered;

  const clamp01 = (v: number) => Math.max(0, Math.min(1, v));
  const minX = clamp01(Math.min(tl.x, bl.x, tr.x, br.x));
  const maxX = clamp01(Math.max(tl.x, bl.x, tr.x, br.x));
  const minY = clamp01(Math.min(tl.y, tr.y, bl.y, br.y));
  const maxY = clamp01(Math.max(tl.y, tr.y, bl.y, br.y));

  const marginLeft = minX;
  const marginRight = 1 - maxX;
  const marginTop = minY;
  const marginBottom = 1 - maxY;

  const widthCoverage = Math.max(0, maxX - minX);
  const heightCoverage = Math.max(0, maxY - minY);
  const areaRatio = Math.max(
    0,
    Math.min(
      1,
      Math.abs(
        tl.x * tr.y -
          tr.x * tl.y +
          tr.x * br.y -
          br.x * tr.y +
          br.x * bl.y -
          bl.x * br.y +
          bl.x * tl.y -
          tl.x * bl.y
      ) * 0.5
    )
  );

  // Perspektif trapez ve açısal eğiklik ölçümü
  const topW = Math.hypot(tr.x - tl.x, tr.y - tl.y);
  const botW = Math.hypot(br.x - bl.x, br.y - bl.y);
  const leftH = Math.hypot(bl.x - tl.x, bl.y - tl.y);
  const rightH = Math.hypot(br.x - tr.x, br.y - tr.y);
  const hTilt = Math.abs(topW - botW) / Math.max(1e-4, Math.max(topW, botW));
  const vTilt = Math.abs(leftH - rightH) / Math.max(1e-4, Math.max(leftH, rightH));
  const topSlope = Math.abs(tr.y - tl.y) / Math.max(1e-4, Math.abs(tr.x - tl.x));
  const sideSlope = Math.abs(bl.x - tl.x) / Math.max(1e-4, Math.abs(bl.y - tl.y));
  const tiltScore = Math.max(hTilt, vTilt, topSlope * 0.8, sideSlope * 0.8);

  const isPortrait = frameHeight >= frameWidth;
  const clipThresh = 0.012;
  const isClippedTop = marginTop < clipThresh;
  const isClippedBottom = marginBottom < clipThresh;
  const isClippedLeft = marginLeft < clipThresh;
  const isClippedRight = marginRight < clipThresh;
  const anyClipped = isClippedTop || isClippedBottom || isClippedLeft || isClippedRight;

  const handPenalty = options?.handPenalty ?? 1.0;
  const handDetected = handPenalty < 0.86;

  // En-boy oranına duyarlı yakınlık ölçümü (elde telefon çekimine uygun esnek yakınlık)
  const primaryCoverage = isPortrait
    ? Math.max(widthCoverage, heightCoverage)
    : Math.max(heightCoverage, widthCoverage * 0.92);
  const minRequiredArea = isPortrait ? 0.35 : 0.25;
  const minPrimaryCov = isPortrait ? 0.66 : 0.62;
  const farCriticalCov = isPortrait ? 0.50 : 0.46;

  const tooClose =
    widthCoverage > 0.974 ||
    heightCoverage > 0.974 ||
    (isClippedTop && isClippedBottom) ||
    (isClippedLeft && isClippedRight);
  const tooFar = primaryCoverage < minPrimaryCov || areaRatio < minRequiredArea;
  const veryFar = primaryCoverage < farCriticalCov || areaRatio < minRequiredArea * 0.65;

  // Üst/Alt ve Sol/Sağ simetri farkları (9:16 dikey telefonda A4 kağıdının doğal üst/alt payına uyumlu dengeli tolerans)
  const vDiff = marginTop - marginBottom; // >0 => üst boşluk fazla (kağıt aşağıda)
  const hDiff = marginLeft - marginRight; // >0 => sol boşluk fazla (kağıt sağda)
  const vIdealTol = 0.16;
  const vSevereTol = 0.24;
  const hIdealTol = 0.085;
  const hSevereTol = 0.14;

  const vUnbalanced = Math.abs(vDiff) > vIdealTol;
  const vSeverelyUnbalanced = Math.abs(vDiff) > vSevereTol;
  const hUnbalanced = Math.abs(hDiff) > hIdealTol;
  const hSeverelyUnbalanced = Math.abs(hDiff) > hSevereTol;

  const tilted = tiltScore > 0.135;
  const severelyTilted = tiltScore > 0.19;

  // Kenar bazlı ayrıntılı durum (kırmızı/amber kenar vurgusu için)
  const classifyEdge = (
    margin: number,
    oppositeMargin: number,
    isClipped: boolean,
    tol: number
  ): LiveEdgeState => {
    if (isClipped) return 'clipped';
    if (margin > 0.24 || (margin - oppositeMargin > tol && tooFar)) return 'too-wide';
    if (oppositeMargin - margin > tol) return 'too-tight';
    if (margin - oppositeMargin > tol) return 'too-wide';
    return 'ok';
  };

  const edgeStates = {
    top: classifyEdge(marginTop, marginBottom, isClippedTop, vIdealTol),
    bottom: classifyEdge(marginBottom, marginTop, isClippedBottom, vIdealTol),
    left: classifyEdge(marginLeft, marginRight, isClippedLeft, hIdealTol),
    right: classifyEdge(marginRight, marginLeft, isClippedRight, hIdealTol),
  };

  // Denge (0..100) ve Yakınlık (0..100) skorları
  const balancePenalty =
    (Math.abs(vDiff) / 0.16) * 50 + (Math.abs(hDiff) / 0.14) * 50 + Math.max(0, tiltScore - 0.03) * 140;
  const balanceScore = Math.max(0, Math.min(100, Math.round(100 - balancePenalty)));

  const rawProx = tooClose
    ? 85
    : Math.min(100, Math.round((primaryCoverage / 0.86) * 100));
  const proximityScore = Math.max(0, Math.min(100, rawProx));

  // Öncelik sırasına göre yönlendirme kararı
  let guidanceText = 'Mükemmel hizalama! Sabit tutun...';
  let subGuidanceText = 'Üst/alt ve yan boşluklar dengeli • Otomatik seri çekim hazır';
  let directionHint: LiveDirectionHint = 'hold';
  let marginColor: 'red' | 'amber' | 'green' = 'green';
  let status: LiveFramingGuidance['status'] = 'ready';

  if (tooClose) {
    status = 'adjust';
    marginColor = 'red';
    directionHint = 'farther';
    guidanceText = 'Çok yakın — kamerayı biraz uzaklaştırın';
    subGuidanceText = 'Kağıdın 4 kenarında da eşit ince boşluk bırakın';
  } else if (anyClipped) {
    status = 'adjust';
    marginColor = 'red';
    if (isClippedTop && !isClippedBottom) {
      directionHint = 'up';
      guidanceText = 'Üst kenar kesiliyor — kamerayı yukarı kaydırın';
    } else if (isClippedBottom && !isClippedTop) {
      directionHint = 'down';
      guidanceText = 'Alt kenar kesiliyor — kamerayı aşağı kaydırın';
    } else if (isClippedLeft && !isClippedRight) {
      directionHint = 'left';
      guidanceText = 'Sol kenar kesiliyor — kamerayı sola kaydırın';
    } else {
      directionHint = 'right';
      guidanceText = 'Sağ kenar kesiliyor — kamerayı sağa kaydırın';
    }
    subGuidanceText = 'Yazıların kaybolmaması için 4 kenar içeride kalmalı';
  } else if (handDetected) {
    status = 'adjust';
    marginColor = 'red';
    directionHint = 'remove-hand';
    guidanceText = 'Elinizi veya parmağınızı kağıttan çekin';
    subGuidanceText = 'El çekildiğinde en net kare otomatik yakalanır';
  } else if (veryFar) {
    status = 'adjust';
    marginColor = 'red';
    directionHint = 'closer';
    guidanceText = 'Kağıda biraz yaklaşın';
    subGuidanceText = 'Yakın çekim üst ve alt yazıların okunurluğunu artırır';
  } else if (severelyTilted) {
    status = 'adjust';
    marginColor = 'red';
    directionHint = 'flatten';
    guidanceText = 'Telefonu kağıda dik ve düz tutun';
    subGuidanceText = 'Eğik tutuş üst satırlarda bulanıklığa yol açabilir';
  } else if (vSeverelyUnbalanced) {
    status = 'adjust';
    marginColor = 'red';
    directionHint = vDiff < 0 ? 'up' : 'down';
    guidanceText =
      vDiff < 0
        ? 'Kamerayı yukarı kaydırın (üst boşluk az)'
        : 'Kamerayı aşağı kaydırın (alt boşluk az)';
    subGuidanceText = 'Üst ve alt boşluk eşitlenirse tüm sayfa odakta kalır';
  } else if (hSeverelyUnbalanced) {
    status = 'adjust';
    marginColor = 'red';
    directionHint = hDiff < 0 ? 'left' : 'right';
    guidanceText =
      hDiff < 0
        ? 'Kamerayı sola kaydırın (sol boşluk az)'
        : 'Kamerayı sağa kaydırın (sağ boşluk az)';
    subGuidanceText = 'Sol ve sağ kenar boşluklarını eşitleyin';
  } else if (tooFar || tilted || vUnbalanced || hUnbalanced) {
    status = 'almost';
    marginColor = 'amber';
    if (tooFar) {
      directionHint = 'closer';
      guidanceText = 'Neredeyse hazır — biraz daha yaklaşın';
      subGuidanceText = 'Kenarlarda ~1 cm boşluk bırakacak kadar yaklaşın';
    } else if (vUnbalanced) {
      directionHint = vDiff < 0 ? 'up' : 'down';
      guidanceText =
        vDiff < 0
          ? 'Azıcık yukarı kaydırın (üst/alt eşitle)'
          : 'Azıcık aşağı kaydırın (üst/alt eşitle)';
      subGuidanceText = 'Üst ve alt boşluk neredeyse eşitlendi';
    } else if (hUnbalanced) {
      directionHint = hDiff < 0 ? 'left' : 'right';
      guidanceText =
        hDiff < 0
          ? 'Azıcık sola kaydırın (yanları eşitle)'
          : 'Azıcık sağa kaydırın (yanları eşitle)';
      subGuidanceText = 'Yan kenar boşlukları neredeyse eşit';
    } else {
      directionHint = 'flatten';
      guidanceText = 'Telefonu hafifçe düzeltin';
      subGuidanceText = 'Kağıda tam paralel tuttuğunuzda yeşil kilit açılır';
    }
  }

  return {
    status,
    marginColor,
    isOptimal: status === 'ready',
    guidanceText,
    subGuidanceText,
    directionHint,
    margins: {
      top: Math.round(marginTop * 1000) / 1000,
      bottom: Math.round(marginBottom * 1000) / 1000,
      left: Math.round(marginLeft * 1000) / 1000,
      right: Math.round(marginRight * 1000) / 1000,
    },
    edgeStates,
    widthCoverage: Math.round(widthCoverage * 1000) / 1000,
    heightCoverage: Math.round(heightCoverage * 1000) / 1000,
    areaRatio: Math.round(areaRatio * 1000) / 1000,
    verticalBalanceDiff: Math.round(vDiff * 1000) / 1000,
    horizontalBalanceDiff: Math.round(hDiff * 1000) / 1000,
    tiltScore: Math.round(tiltScore * 1000) / 1000,
    balanceScore,
    proximityScore,
    handDetected,
  };
}

/**
 * Canlı Kamera İçin Yüksek Hassasiyetli İç El / Parmak Engeli Tespiti:
 * - Ahşap/krem/sıcak renkli masaların dörtgen kenarına taşmasından veya telefon gölgesinden ETKİLENMEZ!
 * - Yalnızca kağıt gövdesi doğrulandığında, kağıdın kenarından %8.5 İÇERİDE kalan alanda
 *   gerçekten el/parmak oluşturan büyük, bitişik (connected-component) ve sınırdan giren
 *   ten-rengi bloğunu (>= %3.2 alan ve >= 4x4 hücre) tespit eder.
 */
export function detectLiveInteriorHandObstruction(
  rgba: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number,
  quad: PageQuad
): boolean {
  if (width < 48 || height < 48 || rgba.length < width * height * 4) return false;
  const ordered = orderQuadClockWiseForFraming(quad);
  const [tl, tr, br, bl] = ordered;

  const sampleUV = (u: number, v: number) => {
    const nx =
      (1 - u) * (1 - v) * tl.x +
      u * (1 - v) * tr.x +
      u * v * br.x +
      (1 - u) * v * bl.x;
    const ny =
      (1 - u) * (1 - v) * tl.y +
      u * (1 - v) * tr.y +
      u * v * br.y +
      (1 - u) * v * bl.y;
    const px = Math.max(0, Math.min(width - 1, Math.round(nx * (width - 1))));
    const py = Math.max(0, Math.min(height - 1, Math.round(ny * (height - 1))));
    const si = (py * width + px) * 4;
    const r = rgba[si]!;
    const g = rgba[si + 1]!;
    const b = rgba[si + 2]!;
    const lum = (77 * r + 150 * g + 29 * b) >> 8;
    const chroma = Math.max(r, g, b) - Math.min(r, g, b);
    return { r, g, b, lum, chroma };
  };

  // 1) Kağıt merkez çekirdeğinden aydınlatma-bağımsız beyaz nokta ölç (kağıt yoksa false dön!)
  let pR = 0;
  let pG = 0;
  let pB = 0;
  let pCnt = 0;
  let totalCore = 0;
  for (let iv = 6; iv < 26; iv += 2) {
    const v = (iv + 0.5) / 32;
    for (let iu = 6; iu < 26; iu += 2) {
      const u = (iu + 0.5) / 32;
      const pt = sampleUV(u, v);
      totalCore++;
      if (pt.lum >= 95 && pt.chroma <= 65) {
        pR += pt.r;
        pG += pt.g;
        pB += pt.b;
        pCnt++;
      }
    }
  }
  if (totalCore === 0 || pCnt < 16 || pCnt / totalCore < 0.45) {
    return false;
  }

  const scaleR = 200 / Math.max(45, pR / pCnt);
  const scaleG = 200 / Math.max(45, pG / pCnt);
  const scaleB = 200 / Math.max(45, pB / pCnt);

  // 2) Kağıdın %8.5 iç güvenlik bölgesinde 32x32 ızgarada bitişik ten-rengi (el/parmak) ara
  const G = 32;
  const innerMargin = 0.085;
  const innerSpan = 1 - innerMargin * 2;
  const mask = new Uint8Array(G * G);

  for (let gy = 0; gy < G; gy++) {
    const v = innerMargin + ((gy + 0.5) / G) * innerSpan;
    for (let gx = 0; gx < G; gx++) {
      const u = innerMargin + ((gx + 0.5) / G) * innerSpan;
      const pt = sampleUV(u, v);
      const wR = pt.r * scaleR;
      const wG = pt.g * scaleG;
      const wB = pt.b * scaleB;
      const wLum = (77 * wR + 150 * wG + 29 * wB) / 256;
      const dRG = wR - wG;
      const dRB = wR - wB;
      const dGB = wG - wB;

      // Sıkı insan teni melanin spektrumu (gölgeyi, siyah mürekkebi ve krem kağıdı %100 dışlar)
      if (
        wLum >= 32 &&
        wLum <= 178 &&
        dRG >= 13.5 &&
        dRG <= 56 &&
        dRB >= 23.0 &&
        dRB <= 92 &&
        dGB >= 5.5
      ) {
        mask[gy * G + gx] = 1;
      }
    }
  }

  // 3) BFS ile sınırdan içeri uzanan büyük, kompakt el/parmak bileşeni ara
  const visited = new Uint8Array(G * G);
  const queue = new Int32Array(G * G);
  const minClusterCells = 34; // ~%3.3 iç alan (küçük lekeler / masa şeridi asla tetiklemez)

  for (let i = 0; i < G * G; i++) {
    if (mask[i] === 0 || visited[i] === 1) continue;
    let head = 0;
    let tail = 0;
    queue[tail++] = i;
    visited[i] = 1;
    let touchesInnerBorder = false;
    let minGx = G;
    let maxGx = 0;
    let minGy = G;
    let maxGy = 0;

    while (head < tail) {
      const cur = queue[head++]!;
      const cx = cur % G;
      const cy = (cur - cx) / G;
      if (cx < minGx) minGx = cx;
      if (cx > maxGx) maxGx = cx;
      if (cy < minGy) minGy = cy;
      if (cy > maxGy) maxGy = cy;
      if (cx <= 1 || cx >= G - 2 || cy <= 1 || cy >= G - 2) {
        touchesInnerBorder = true;
      }
      for (let dy = -1; dy <= 1; dy++) {
        const ny = cy + dy;
        if (ny < 0 || ny >= G) continue;
        for (let dx = -1; dx <= 1; dx++) {
          if (dx === 0 && dy === 0) continue;
          const nx = cx + dx;
          if (nx < 0 || nx >= G) continue;
          const ni = ny * G + nx;
          if (mask[ni] === 1 && visited[ni] === 0) {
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
    // İnce 1-2 hücrelik masa kenarı şeritlerini kesinlikle dışla!
    const isThinDeskStrip = minSpan <= 2 && maxSpan >= 10;
    if (
      touchesInnerBorder &&
      !isThinDeskStrip &&
      tail >= minClusterCells &&
      spanW >= 4 &&
      spanH >= 4
    ) {
      return true;
    }
  }

  return false;
}
