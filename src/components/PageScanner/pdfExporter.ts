import { jsPDF } from 'jspdf';
import type { StorageAdapter } from './storageAdapter';
import type { ExtractedPageItem } from './types';

export interface PdfExportProgress {
  currentPage: number;
  totalPages: number;
}

/**
 * Diskteki (OPFS / IndexedDB / Bellek) düzeltilmiş JPEG sayfaları tek tek akış halinde okuyup
 * her sayfanın kendi doğal en-boy oranını (A4, A5, kare not veya koparılmış özel defter yaprağı)
 * milimetresi milimetresine koruyarak çok sayfalı PDF üretir.
 *
 * SınavMatik AI kuralı gereği `jspdf` (^4.2.1) kullanılır ve kareler sırayla belleğe alınıp bırakılır.
 */
export async function buildNaturalAspectPdf(
  pages: ExtractedPageItem[],
  storage: StorageAdapter,
  onProgress?: (progress: PdfExportProgress) => void
): Promise<Blob> {
  if (pages.length === 0) {
    throw new Error('PDF oluşturmak için en az 1 yakalanmış sayfa gereklidir.');
  }

  const first = pages[0]!;
  const firstOrientation = first.naturalWidthMm > first.naturalHeightMm ? 'l' : 'p';

  const doc = new jsPDF({
    orientation: firstOrientation,
    unit: 'mm',
    format: [first.naturalWidthMm, first.naturalHeightMm],
    compress: true,
  });

  for (let i = 0; i < pages.length; i++) {
    const item = pages[i]!;
    onProgress?.({ currentPage: i + 1, totalPages: pages.length });

    if (i > 0) {
      const orientation = item.naturalWidthMm > item.naturalHeightMm ? 'l' : 'p';
      doc.addPage([item.naturalWidthMm, item.naturalHeightMm], orientation);
    }

    const blob =
      (await storage.getBlob(item.storageKey)) ??
      (await storage.getBlob(item.aiStorageKey));

    if (!blob) {
      continue;
    }

    const buffer = await blob.arrayBuffer();
    const bytes = new Uint8Array(buffer);

    const pageWidthMm = doc.internal.pageSize.getWidth();
    const pageHeightMm = doc.internal.pageSize.getHeight();

    // Sayfanın doğal oranı korunduğu için tam sayfa yerleşir; mikro yuvarlama farklarına karşı oran kilitli ortala
    const imgRatio = item.widthPx / Math.max(1, item.heightPx);
    const pageRatio = pageWidthMm / Math.max(1, pageHeightMm);

    let drawW = pageWidthMm;
    let drawH = pageHeightMm;
    let offsetX = 0;
    let offsetY = 0;

    if (Math.abs(imgRatio - pageRatio) > 0.005) {
      if (imgRatio > pageRatio) {
        drawW = pageWidthMm;
        drawH = pageWidthMm / imgRatio;
        offsetY = (pageHeightMm - drawH) * 0.5;
      } else {
        drawH = pageHeightMm;
        drawW = pageHeightMm * imgRatio;
        offsetX = (pageWidthMm - drawW) * 0.5;
      }
    }

    doc.addImage(bytes, 'JPEG', offsetX, offsetY, drawW, drawH, undefined, 'NONE');

    // Tarayıcı UI iş parçacığının donmaması için her 4 sayfada bir mikro-görev molası ver
    if (i % 4 === 3) {
      await new Promise<void>((resolve) => globalThis.setTimeout(resolve, 0));
    }
  }

  return doc.output('blob');
}

/**
 * Sıfır Ekstra Kütüphaneli (Saf TypeScript) ZIP (STORE) Arşiv Üreticisi.
 * JPEG dosyaları zaten sıkıştırılmış olduğundan STORE (method=0) ile sıfır CPU maliyetiyle
 * standart uyumlu .zip Blob üretir.
 */
export async function buildPagesZipBlob(
  pages: ExtractedPageItem[],
  storage: StorageAdapter
): Promise<Blob> {
  const localParts: BlobPart[] = [];
  const centralParts: BlobPart[] = [];
  let offset = 0;
  let entryCount = 0;

  const encoder = new TextEncoder();

  for (let i = 0; i < pages.length; i++) {
    const page = pages[i]!;
    const blob =
      (await storage.getBlob(page.storageKey)) ??
      (await storage.getBlob(page.aiStorageKey));
    if (!blob) continue;

    const data = new Uint8Array(await blob.arrayBuffer());
    const paddedNum = String(page.pageNumber).padStart(3, '0');
    const sideSuffix =
      page.side === 'front' ? '_on' : page.side === 'back' ? '_arka' : '';
    const fileNameBytes = encoder.encode(`sayfa_${paddedNum}${sideSuffix}.jpg`);
    const crc = crc32(data);

    // Local File Header (30 bayt + dosya adı)
    const localHeader = new ArrayBuffer(30 + fileNameBytes.length);
    const lv = new DataView(localHeader);
    lv.setUint32(0, 0x04034b50, true); // imza
    lv.setUint16(4, 20, true); // sürüm 2.0
    lv.setUint16(6, 0x0800, true); // UTF-8 bayrağı
    lv.setUint16(8, 0, true); // STORE (0)
    lv.setUint16(10, 0, true);
    lv.setUint16(12, 0, true);
    lv.setUint32(14, crc, true);
    lv.setUint32(18, data.byteLength, true);
    lv.setUint32(22, data.byteLength, true);
    lv.setUint16(26, fileNameBytes.length, true);
    lv.setUint16(28, 0, true);
    new Uint8Array(localHeader, 30).set(fileNameBytes);

    // Central Directory Header (46 bayt + dosya adı)
    const centralHeader = new ArrayBuffer(46 + fileNameBytes.length);
    const cv = new DataView(centralHeader);
    cv.setUint32(0, 0x02014b50, true);
    cv.setUint16(4, 20, true);
    cv.setUint16(6, 20, true);
    cv.setUint16(8, 0x0800, true);
    cv.setUint16(10, 0, true);
    cv.setUint16(12, 0, true);
    cv.setUint16(14, 0, true);
    cv.setUint32(16, crc, true);
    cv.setUint32(20, data.byteLength, true);
    cv.setUint32(24, data.byteLength, true);
    cv.setUint16(28, fileNameBytes.length, true);
    cv.setUint16(30, 0, true);
    cv.setUint16(32, 0, true);
    cv.setUint16(34, 0, true);
    cv.setUint16(36, 0, true);
    cv.setUint32(38, 0, true);
    cv.setUint32(42, offset, true);
    new Uint8Array(centralHeader, 46).set(fileNameBytes);

    localParts.push(localHeader, data);
    centralParts.push(centralHeader);

    offset += localHeader.byteLength + data.byteLength;
    entryCount++;
  }

  let centralSize = 0;
  for (const c of centralParts) {
    centralSize += (c as ArrayBuffer).byteLength;
  }

  const endRecord = new ArrayBuffer(22);
  const ev = new DataView(endRecord);
  ev.setUint32(0, 0x06054b50, true);
  ev.setUint16(4, 0, true);
  ev.setUint16(6, 0, true);
  ev.setUint16(8, entryCount, true);
  ev.setUint16(10, entryCount, true);
  ev.setUint32(12, centralSize, true);
  ev.setUint32(16, offset, true);
  ev.setUint16(20, 0, true);

  return new Blob([...localParts, ...centralParts, endRecord], {
    type: 'application/zip',
  });
}

/**
 * Iframe uyumlu dosya indirme yardımcısı (harici pencere açmadan doğrudan <a download> kullanır).
 */
export function triggerIframeSafeDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  anchor.rel = 'noopener';
  anchor.style.display = 'none';
  document.body.appendChild(anchor);
  anchor.click();
  document.body.removeChild(anchor);
  globalThis.setTimeout(() => {
    URL.revokeObjectURL(url);
  }, 15_000);
}

const CRC32_TABLE: Uint32Array = (() => {
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) {
      c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[n] = c >>> 0;
  }
  return table;
})();

function crc32(bytes: Uint8Array): number {
  let crc = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) {
    crc = CRC32_TABLE[(crc ^ bytes[i]!) & 0xff]! ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
}
