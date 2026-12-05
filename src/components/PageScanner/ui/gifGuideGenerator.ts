import type { ScanPageMode } from '../types';

/**
 * %100 Harici Dosyasız, Saf TypeScript GIF89a Animasyon Üreticisi.
 * Klasör kopyala-yapıştır taşınabilirliğini bozmamak için harici .gif binary dosyası kullanmaz;
 * her çekim modu (Sadece Ön Yüz, Arkalı-Önlü, Yığından Çekme / Karma) için tarayıcıda gerçek
 * çok kareli döngüsel `image/gif` (GIF89a + LZW) animasyonu üretip önbelleğe alır.
 */

const gifUrlCache = new Map<ScanPageMode, string>();

const PALETTE_RGB: ReadonlyArray<[number, number, number]> = [
  [15, 23, 42],     // 0: slate-900 (masa / koyu zemin)
  [30, 41, 59],     // 1: slate-800 (masa dokusu / çerçeve)
  [51, 65, 85],     // 2: slate-700 (gölge / kağıt yığını kenarı)
  [100, 116, 139],  // 3: slate-500 (yardımcı çizgi)
  [148, 163, 184],  // 4: slate-400 (açık gri metin satırı)
  [203, 213, 225],  // 5: slate-300 (yığın alt yaprak)
  [241, 245, 249],  // 6: slate-100 (kağıt gölgesi)
  [255, 255, 255],  // 7: beyaz (kağıt gövdesi)
  [16, 185, 129],   // 8: emerald-500 (AI yeşil kilit çerçevesi)
  [4, 120, 87],     // 9: emerald-700 (AI yeşil rozet arka planı)
  [209, 250, 229],  // 10: emerald-100 (AI lazer parlaması)
  [245, 158, 11],   // 11: amber-500 (hareket / el uyarısı çerçevesi)
  [180, 83, 9],     // 12: amber-700 (hareket rozeti arka planı)
  [239, 68, 68],    // 13: red-500 (el kadrajda çarpı uyarısı)
  [242, 198, 160],  // 14: açık ten rengi (el / parmaklar)
  [214, 158, 114],  // 15: koyu ten gölgesi (el kenarı)
  [30, 58, 138],    // 16: lacivert mürekkep / başlık
  [14, 116, 144],   // 17: cyan-700 (bilgi etiketi)
  [226, 232, 240],  // 18: slate-200 (rozet metin / çerçeve köşesi)
  [71, 85, 105],    // 19: slate-600 (kol / manşet)
];

function buildGifPalette256(): Uint8Array {
  // 32 girişli (2^5 = 32 renk, color table size byte = 4 -> 2^(4+1)=32) kompakt renk tablosu
  const table = new Uint8Array(32 * 3);
  for (let i = 0; i < 32; i++) {
    const c = PALETTE_RGB[i] ?? [0, 0, 0];
    table[i * 3] = c[0];
    table[i * 3 + 1] = c[1];
    table[i * 3 + 2] = c[2];
  }
  return table;
}

/**
 * Standart GIF89a LZW sıkıştırıcı (minCodeSize = 5 -> 32 renk tablosu).
 */
function lzwEncodeIndices(indices: Uint8Array, minCodeSize = 5): Uint8Array {
  const clearCode = 1 << minCodeSize;
  const eoiCode = clearCode + 1;

  const bytes: number[] = [];
  let bitBuf = 0;
  let bitCount = 0;

  const emitCode = (code: number, width: number) => {
    bitBuf |= code << bitCount;
    bitCount += width;
    while (bitCount >= 8) {
      bytes.push(bitBuf & 0xff);
      bitBuf >>= 8;
      bitCount -= 8;
    }
  };

  let codeSize = minCodeSize + 1;
  let nextCode = eoiCode + 1;
  // Anahtar: (prefix << 8) | suffix -> code
  let dict = new Map<number, number>();

  emitCode(clearCode, codeSize);

  if (indices.length === 0) {
    emitCode(eoiCode, codeSize);
  } else {
    let prefix = indices[0]! & 0x1f;
    for (let i = 1; i < indices.length; i++) {
      const k = indices[i]! & 0x1f;
      const key = (prefix << 8) | k;
      const found = dict.get(key);
      if (found !== undefined) {
        prefix = found;
      } else {
        emitCode(prefix, codeSize);
        if (nextCode < 4096) {
          dict.set(key, nextCode++);
          if (nextCode > (1 << codeSize) && codeSize < 12) {
            codeSize++;
          }
        } else {
          emitCode(clearCode, codeSize);
          dict = new Map<number, number>();
          codeSize = minCodeSize + 1;
          nextCode = eoiCode + 1;
        }
        prefix = k;
      }
    }
    emitCode(prefix, codeSize);
    emitCode(eoiCode, codeSize);
  }

  if (bitCount > 0) {
    bytes.push(bitBuf & 0xff);
  }

  // GIF alt-blok paketleme (maksimum 255 bayt/blok + sonlandırıcı 0x00)
  const out: number[] = [minCodeSize];
  let offset = 0;
  while (offset < bytes.length) {
    const chunkLen = Math.min(255, bytes.length - offset);
    out.push(chunkLen);
    for (let j = 0; j < chunkLen; j++) {
      out.push(bytes[offset + j]!);
    }
    offset += chunkLen;
  }
  out.push(0x00);
  return new Uint8Array(out);
}

interface GifFrameSpec {
  pixels: Uint8Array;
  delayCs: number; // 1/100 saniye (ör. 12 = 120ms)
}

function encodeAnimatedGif89a(
  width: number,
  height: number,
  frames: GifFrameSpec[]
): Blob {
  const chunks: Uint8Array[] = [];
  const pushBytes = (...arr: number[]) => chunks.push(new Uint8Array(arr));
  const pushU16LE = (v: number) => pushBytes(v & 0xff, (v >> 8) & 0xff);

  // 1. Header: "GIF89a"
  pushBytes(0x47, 0x49, 0x46, 0x38, 0x39, 0x61);

  // 2. Logical Screen Descriptor (Global Color Table = 32 renk -> packed = 0x80 | (4 << 4) | 4 = 0xc4)
  pushU16LE(width);
  pushU16LE(height);
  pushBytes(0xc4, 0x00, 0x00);

  // 3. Global Color Table (32 * 3 = 96 bayt)
  chunks.push(buildGifPalette256());

  // 4. NETSCAPE2.0 Sonsuz Döngü Uzantısı
  pushBytes(
    0x21, 0xff, 0x0b,
    0x4e, 0x45, 0x54, 0x53, 0x43, 0x41, 0x50, 0x45, 0x32, 0x2e, 0x30,
    0x03, 0x01, 0x00, 0x00, 0x00
  );

  // 5. Kareler
  for (const fr of frames) {
    // Graphic Control Extension
    pushBytes(0x21, 0xf9, 0x04, 0x04);
    pushU16LE(fr.delayCs);
    pushBytes(0x00, 0x00);

    // Image Descriptor
    pushBytes(0x2c);
    pushU16LE(0);
    pushU16LE(0);
    pushU16LE(width);
    pushU16LE(height);
    pushBytes(0x00);

    // LZW Sıkıştırılmış Piksel Verisi
    chunks.push(lzwEncodeIndices(fr.pixels, 5));
  }

  // 6. GIF Sonlandırıcı (0x3B)
  pushBytes(0x3b);

  let totalLen = 0;
  for (const c of chunks) totalLen += c.length;
  const merged = new Uint8Array(totalLen);
  let pos = 0;
  for (const c of chunks) {
    merged.set(c, pos);
    pos += c.length;
  }

  return new Blob([merged], { type: 'image/gif' });
}

/**
 * 2B İndeksli Piksel Tuvali Çizim Yardımcıları (Keskin piksel-sanatı & vektörel şema kalitesi)
 */
class IndexedCanvas {
  public readonly data: Uint8Array;
  public readonly w: number;
  public readonly h: number;

  constructor(w: number, h: number) {
    this.w = w;
    this.h = h;
    this.data = new Uint8Array(w * h);
  }

  public fill(colorIdx: number): void {
    this.data.fill(colorIdx);
  }

  public fillRect(x: number, y: number, rw: number, rh: number, colorIdx: number): void {
    const x0 = Math.max(0, Math.round(x));
    const y0 = Math.max(0, Math.round(y));
    const x1 = Math.min(this.w, Math.round(x + rw));
    const y1 = Math.min(this.h, Math.round(y + rh));
    for (let py = y0; py < y1; py++) {
      const row = py * this.w;
      for (let px = x0; px < x1; px++) {
        this.data[row + px] = colorIdx;
      }
    }
  }

  public strokeRect(
    x: number,
    y: number,
    rw: number,
    rh: number,
    thickness: number,
    colorIdx: number
  ): void {
    this.fillRect(x, y, rw, thickness, colorIdx);
    this.fillRect(x, y + rh - thickness, rw, thickness, colorIdx);
    this.fillRect(x, y, thickness, rh, colorIdx);
    this.fillRect(x + rw - thickness, y, thickness, rh, colorIdx);
  }

  public fillCircle(cx: number, cy: number, r: number, colorIdx: number): void {
    const x0 = Math.max(0, Math.floor(cx - r));
    const x1 = Math.min(this.w - 1, Math.ceil(cx + r));
    const y0 = Math.max(0, Math.floor(cy - r));
    const y1 = Math.min(this.h - 1, Math.ceil(cy + r));
    const rSq = r * r;
    for (let py = y0; py <= y1; py++) {
      const dy = py - cy;
      const row = py * this.w;
      for (let px = x0; px <= x1; px++) {
        const dx = px - cx;
        if (dx * dx + dy * dy <= rSq) {
          this.data[row + px] = colorIdx;
        }
      }
    }
  }

  /**
   * 5x7 kompakt bitmap font ile GIF içine net Türkçe/ASCII durum rozeti yazar.
   */
  public drawText(text: string, startX: number, startY: number, colorIdx: number, scale = 1): void {
    let curX = Math.round(startX);
    const y0 = Math.round(startY);
    const upper = text.toUpperCase();

    for (let i = 0; i < upper.length; i++) {
      const ch = upper[i]!;
      const glyph = TINY_FONT_5X7[ch] ?? TINY_FONT_5X7[' '];
      if (glyph) {
        for (let gy = 0; gy < 7; gy++) {
          const rowBits = glyph[gy]!;
          for (let gx = 0; gx < 5; gx++) {
            if ((rowBits >> (4 - gx)) & 1) {
              this.fillRect(curX + gx * scale, y0 + gy * scale, scale, scale, colorIdx);
            }
          }
        }
      }
      curX += 6 * scale;
    }
  }
}

const TINY_FONT_5X7: Record<string, [number, number, number, number, number, number, number]> = {
  ' ': [0, 0, 0, 0, 0, 0, 0],
  '.': [0, 0, 0, 0, 0, 4, 4],
  ':': [0, 4, 4, 0, 4, 4, 0],
  '-': [0, 0, 0, 14, 0, 0, 0],
  '+': [0, 4, 4, 31, 4, 4, 0],
  '/': [1, 2, 2, 4, 8, 8, 16],
  '1': [4, 12, 4, 4, 4, 4, 14],
  '2': [14, 17, 1, 6, 8, 16, 31],
  '3': [30, 1, 1, 14, 1, 1, 30],
  '4': [2, 6, 10, 18, 31, 2, 2],
  'A': [14, 17, 17, 31, 17, 17, 17],
  'B': [30, 17, 17, 30, 17, 17, 30],
  'C': [14, 17, 16, 16, 16, 17, 14],
  'Ç': [14, 17, 16, 16, 17, 14, 4],
  'D': [28, 18, 17, 17, 17, 18, 28],
  'E': [31, 16, 16, 30, 16, 16, 31],
  'F': [31, 16, 16, 30, 16, 16, 16],
  'G': [14, 17, 16, 23, 17, 17, 15],
  'Ğ': [14, 0, 14, 16, 23, 17, 15],
  'H': [17, 17, 17, 31, 17, 17, 17],
  'I': [14, 4, 4, 4, 4, 4, 14],
  'İ': [4, 0, 14, 4, 4, 4, 14],
  'K': [17, 18, 20, 24, 20, 18, 17],
  'L': [16, 16, 16, 16, 16, 16, 31],
  'M': [17, 27, 21, 21, 17, 17, 17],
  'N': [17, 25, 21, 19, 17, 17, 17],
  'O': [14, 17, 17, 17, 17, 17, 14],
  'Ö': [10, 0, 14, 17, 17, 17, 14],
  'P': [30, 17, 17, 30, 16, 16, 16],
  'R': [30, 17, 17, 30, 20, 18, 17],
  'S': [15, 16, 16, 14, 1, 1, 30],
  'Ş': [15, 16, 14, 1, 30, 4, 8],
  'T': [31, 4, 4, 4, 4, 4, 4],
  'U': [17, 17, 17, 17, 17, 17, 14],
  'Ü': [10, 0, 17, 17, 17, 17, 14],
  'V': [17, 17, 17, 17, 17, 10, 4],
  'Y': [17, 17, 10, 4, 4, 4, 4],
  'Z': [31, 1, 2, 4, 8, 16, 31],
  '!': [4, 4, 4, 4, 4, 0, 4],
};

function drawDeskAndViewfinder(
  ic: IndexedCanvas,
  statusKind: 'idle' | 'hand' | 'locked',
  topBanner: string,
  bottomBanner: string,
  counterText: string
): void {
  // Koyu mat masa zemini + ince ızgara dokusu
  ic.fill(0);
  for (let y = 26; y < ic.h - 24; y += 16) {
    ic.fillRect(10, y, ic.w - 20, 1, 1);
  }
  for (let x = 16; x < ic.w - 16; x += 20) {
    ic.fillRect(x, 26, 1, ic.h - 50, 1);
  }

  // Üst durum bandı
  const headerBg = statusKind === 'locked' ? 9 : statusKind === 'hand' ? 12 : 1;
  ic.fillRect(0, 0, ic.w, 22, headerBg);
  ic.drawText(topBanner, 8, 7, 7, 1);

  // Sağ üst yakalanan sayfa sayacı
  const cntW = counterText.length * 6 + 10;
  ic.fillRect(ic.w - cntW - 6, 3, cntW, 16, 0);
  ic.drawText(counterText, ic.w - cntW - 1, 7, 8, 1);

  // Kamera vizör köşe braketleri (kağıdın tam sığması gereken güvenli bölge)
  const brColor = statusKind === 'locked' ? 8 : statusKind === 'hand' ? 11 : 18;
  const vx = 44;
  const vy = 30;
  const vw = ic.w - 88;
  const vh = ic.h - 60;
  const arm = 14;
  const th = 2;

  // Sol-üst
  ic.fillRect(vx, vy, arm, th, brColor);
  ic.fillRect(vx, vy, th, arm, brColor);
  // Sağ-üst
  ic.fillRect(vx + vw - arm, vy, arm, th, brColor);
  ic.fillRect(vx + vw - th, vy, th, arm, brColor);
  // Sol-alt
  ic.fillRect(vx, vy + vh - th, arm, th, brColor);
  ic.fillRect(vx, vy + vh - arm, th, arm, brColor);
  // Sağ-alt
  ic.fillRect(vx + vw - arm, vy + vh - th, arm, th, brColor);
  ic.fillRect(vx + vw - th, vy + vh - arm, th, arm, brColor);

  // Alt rehber şeridi
  ic.fillRect(0, ic.h - 22, ic.w, 22, 1);
  ic.drawText(bottomBanner, 8, ic.h - 14, 18, 1);
}

function drawExamPaper(
  ic: IndexedCanvas,
  cx: number,
  cy: number,
  pw: number,
  ph: number,
  variant: 1 | 2 | 3,
  labelTag: string,
  lockedHighlight: boolean,
  laserYRatio?: number
): void {
  if (pw < 6 || ph < 12) return;
  const x = Math.round(cx - pw / 2);
  const y = Math.round(cy - ph / 2);

  // Gölge + beyaz kağıt gövdesi
  ic.fillRect(x + 3, y + 3, pw, ph, 2);
  ic.fillRect(x, y, pw, ph, 7);
  ic.strokeRect(x, y, pw, ph, lockedHighlight ? 2 : 1, lockedHighlight ? 8 : 5);

  if (pw >= 42) {
    // Üst başlık kutusu
    ic.fillRect(x + 7, y + 7, pw - 14, 11, 6);
    ic.strokeRect(x + 7, y + 7, pw - 14, 11, 1, 4);
    ic.drawText(labelTag, x + 10, y + 9, 16, 1);

    // Yazı / tablo satırları (her sayfada farklı desen ki değişim net görülsün)
    const lineStart = y + 24;
    if (variant === 1) {
      ic.fillRect(x + 8, lineStart, pw - 20, 2, 16);
      ic.fillRect(x + 8, lineStart + 6, pw - 28, 2, 4);
      ic.strokeRect(x + 8, lineStart + 13, pw - 16, 22, 1, 3);
      ic.fillRect(x + 8 + Math.floor((pw - 16) / 2), lineStart + 13, 1, 22, 3);
      ic.fillRect(x + 8, lineStart + 23, pw - 16, 1, 3);
      ic.fillRect(x + 8, lineStart + 41, pw - 18, 2, 16);
      ic.fillRect(x + 8, lineStart + 47, pw - 26, 2, 4);
      ic.fillRect(x + 8, lineStart + 53, pw - 34, 2, 16);
    } else if (variant === 2) {
      ic.fillRect(x + 8, lineStart, pw - 24, 2, 17);
      ic.fillRect(x + 8, lineStart + 6, pw - 16, 2, 4);
      ic.fillRect(x + 8, lineStart + 12, pw - 30, 2, 17);
      ic.strokeRect(x + 10, lineStart + 20, pw - 20, 18, 1, 16);
      ic.fillRect(x + 8, lineStart + 44, pw - 16, 2, 4);
      ic.fillRect(x + 8, lineStart + 50, pw - 22, 2, 16);
    } else {
      ic.fillRect(x + 8, lineStart, pw - 16, 2, 16);
      ic.fillRect(x + 8, lineStart + 7, pw - 32, 2, 16);
      ic.fillRect(x + 8, lineStart + 14, pw - 20, 2, 4);
      ic.fillRect(x + 8, lineStart + 21, pw - 28, 2, 4);
      ic.strokeRect(x + 8, lineStart + 30, pw - 22, 24, 1, 17);
      ic.fillRect(x + 8, lineStart + 58, pw - 18, 2, 16);
    }
  }

  if (lockedHighlight && laserYRatio !== undefined) {
    const ly = Math.round(y + 4 + (ph - 8) * laserYRatio);
    ic.fillRect(x + 2, ly - 1, pw - 4, 3, 8);
    ic.fillRect(x + 2, ly, pw - 4, 1, 10);
    // 4 köşede yeşil kilit noktaları
    ic.fillCircle(x + 1, y + 1, 3, 8);
    ic.fillCircle(x + pw - 2, y + 1, 3, 8);
    ic.fillCircle(x + pw - 2, y + ph - 2, 3, 8);
    ic.fillCircle(x + 1, y + ph - 2, 3, 8);
  }
}

function drawHandHoldingCorner(ic: IndexedCanvas, tipX: number, tipY: number): void {
  // Sağ alttan uzanan el + başparmak + kol manşeti
  const tx = Math.round(tipX);
  const ty = Math.round(tipY);
  // Kol / bilek
  ic.fillRect(tx + 12, ty + 10, 36, 32, 19);
  // El ayası
  ic.fillCircle(tx + 12, ty + 8, 12, 15);
  ic.fillCircle(tx + 10, ty + 7, 10, 14);
  // Kağıt köşesine basan başparmak
  ic.fillCircle(tx, ty, 6, 15);
  ic.fillCircle(tx + 1, ty, 5, 14);
}

function generateSingleSidedFrames(w: number, h: number): GifFrameSpec[] {
  const frames: GifFrameSpec[] = [];
  const centerX = Math.round(w / 2);
  const centerY = Math.round(h / 2) + 2;
  const pw = 86;
  const ph = 112;

  // 1. Sahne başı: Boş koyu zemin (2 kare)
  for (let i = 0; i < 2; i++) {
    const ic = new IndexedCanvas(w, h);
    drawDeskAndViewfinder(
      ic,
      'idle',
      '1. ZEMIN BOS VEYA ILK KAGIT HAZIR',
      'KOYU ZEMIN USTUNDE DIK TUTUN',
      '0 SYF'
    );
    frames.push({ pixels: ic.data, delayCs: 42 });
  }

  // 2. Sayfa 1 el ile kadraja yerleştiriliyor (3 kare)
  const enterOffsets = [85, 34, 0];
  for (const offX of enterOffsets) {
    const ic = new IndexedCanvas(w, h);
    drawDeskAndViewfinder(
      ic,
      'hand',
      '2. KAGIDI ORTALA (EL VARKEN CEKMEZ)',
      'EL KADRAJDAYKEN BEKLER!',
      '0 SYF'
    );
    drawExamPaper(ic, centerX + offX, centerY, pw, ph, 1, 'SAYFA 1', false);
    drawHandHoldingCorner(ic, centerX + offX + pw / 2 - 4, centerY + ph / 2 - 8);
    frames.push({ pixels: ic.data, delayCs: 24 });
  }

  // 3. El kadrajdan tamamen çekilir -> 1 sn sabit -> Yeşil AI Kilit! (4 kare)
  const laserPositions = [0.22, 0.55, 0.85, undefined];
  for (let s = 0; s < laserPositions.length; s++) {
    const ic = new IndexedCanvas(w, h);
    drawDeskAndViewfinder(
      ic,
      'locked',
      '3. ELI CEK VE 1 SN BEKLE: YAKALANDI!',
      '4 KENAR TAM GORUNUR VE ELSIZ!',
      '1 SYF'
    );
    drawExamPaper(
      ic,
      centerX,
      centerY,
      pw,
      ph,
      1,
      'SAYFA 1',
      true,
      laserPositions[s]
    );
    frames.push({ pixels: ic.data, delayCs: s === 3 ? 55 : 22 });
  }

  // 4. Sayfa 1 kaldırılır -> Kısa boş zemin -> Sayfa 2 konur (3 kare)
  {
    const ic = new IndexedCanvas(w, h);
    drawDeskAndViewfinder(
      ic,
      'hand',
      '4. KAGIDI AL -> YENI KAGIDI KOY',
      'BOS ZEMIN GECISI YENI SAYFA DEMEK',
      '1 SYF'
    );
    frames.push({ pixels: ic.data, delayCs: 32 });
  }
  {
    const ic = new IndexedCanvas(w, h);
    drawDeskAndViewfinder(
      ic,
      'hand',
      '4. YENI KAGIDI KOY VE ELINI CEK',
      'PARMAKLARI KADRAJDAN CEKIN',
      '1 SYF'
    );
    drawExamPaper(ic, centerX + 12, centerY, pw, ph, 2, 'SAYFA 2', false);
    drawHandHoldingCorner(ic, centerX + 12 + pw / 2 - 4, centerY + ph / 2 - 8);
    frames.push({ pixels: ic.data, delayCs: 28 });
  }

  // 5. Sayfa 2 el çekildikten sonra kilitlenir (3 kare)
  for (const lp of [0.3, 0.75, undefined]) {
    const ic = new IndexedCanvas(w, h);
    drawDeskAndViewfinder(
      ic,
      'locked',
      '5. EL CEKILDI -> SAYFA 2 YAKALANDI!',
      'HER KAGIT ICIN TEKRARLAYIN',
      '2 SYF'
    );
    drawExamPaper(ic, centerX, centerY, pw, ph, 2, 'SAYFA 2', true, lp);
    frames.push({ pixels: ic.data, delayCs: lp === undefined ? 65 : 22 });
  }

  return frames;
}

function generateDoubleSidedFrames(w: number, h: number): GifFrameSpec[] {
  const frames: GifFrameSpec[] = [];
  const centerX = Math.round(w / 2);
  const centerY = Math.round(h / 2) + 2;
  const pw = 86;
  const ph = 112;

  // 1. Yaprak 1 Ön Yüz konur (el çekilir)
  {
    const ic = new IndexedCanvas(w, h);
    drawDeskAndViewfinder(
      ic,
      'hand',
      '1. YAPRAK 1 ON YUZU ORTALA',
      'ONCE ON YUZU GOSTERIP ELI CEKIN',
      '0 SYF'
    );
    drawExamPaper(ic, centerX, centerY, pw, ph, 1, '1.ON YUZ', false);
    drawHandHoldingCorner(ic, centerX + pw / 2 - 4, centerY + ph / 2 - 8);
    frames.push({ pixels: ic.data, delayCs: 32 });
  }

  // 2. Yaprak 1 Ön Yüz kilitlenir (3 kare)
  for (const lp of [0.28, 0.72, undefined]) {
    const ic = new IndexedCanvas(w, h);
    drawDeskAndViewfinder(
      ic,
      'locked',
      '2. ELI CEK 1 SN: YAPRAK 1 ON ALINDI!',
      'SIMDI AYNI KAGIDI TERS CEVIRIN',
      '1.ON'
    );
    drawExamPaper(ic, centerX, centerY, pw, ph, 1, '1.ON YUZ', true, lp);
    frames.push({ pixels: ic.data, delayCs: lp === undefined ? 52 : 22 });
  }

  // 3. Kağıt 3B yatay çevirme animasyonu (genişlik daralır -> açılır) (4 kare)
  const flipWidths = [56, 16, 52, 86];
  for (let i = 0; i < flipWidths.length; i++) {
    const fw = flipWidths[i]!;
    const ic = new IndexedCanvas(w, h);
    drawDeskAndViewfinder(
      ic,
      'hand',
      '3. AYNI KAGIDI ARKAYA CEVIR...',
      'CEVIRME SIRASINDA BULANIK ALMAZ',
      '1.ON'
    );
    drawExamPaper(
      ic,
      centerX,
      centerY,
      fw,
      ph,
      i < 2 ? 1 : 2,
      '1.ARKA',
      false
    );
    drawHandHoldingCorner(ic, centerX + fw / 2 - 2, centerY + 18);
    frames.push({ pixels: ic.data, delayCs: 22 });
  }

  // 4. El çekilir -> Yaprak 1 Arka kilitlenir! (3 kare)
  for (const lp of [0.32, 0.78, undefined]) {
    const ic = new IndexedCanvas(w, h);
    drawDeskAndViewfinder(
      ic,
      'locked',
      '4. ELI CEK 1 SN: YAPRAK 1 ARKA ALINDI!',
      'ARKA BOSSA OTOMATIK ATLANIR!',
      '1.ARKA'
    );
    drawExamPaper(ic, centerX, centerY, pw, ph, 2, '1.ARKA', true, lp);
    frames.push({ pixels: ic.data, delayCs: lp === undefined ? 68 : 22 });
  }

  return frames;
}

function generateAutoStackFrames(w: number, h: number): GifFrameSpec[] {
  const frames: GifFrameSpec[] = [];
  const centerX = Math.round(w / 2);
  const centerY = Math.round(h / 2) + 2;
  const pw = 86;
  const ph = 112;

  const drawUnderStack = (ic: IndexedCanvas, count: number) => {
    for (let k = count; k >= 1; k--) {
      const ox = centerX - pw / 2 + k * 3;
      const oy = centerY - ph / 2 + k * 2;
      ic.fillRect(ox, oy, pw, ph, 5);
      ic.strokeRect(ox, oy, pw, ph, 1, 3);
    }
  };

  // 1. Başlangıçta yığın masada hazır, el dışarıda -> Sayfa 1 hemen kilitlenir! (3 kare)
  for (const lp of [0.25, 0.72, undefined]) {
    const ic = new IndexedCanvas(w, h);
    drawDeskAndViewfinder(
      ic,
      'locked',
      '1. YIGIN HAZIR -> 1. SAYFA ALINDI!',
      'USTTEKI KAGITTA EL YOKKEN 1 SN BEKLE',
      '1 SYF'
    );
    drawUnderStack(ic, 2);
    drawExamPaper(ic, centerX, centerY, pw, ph, 1, 'UST SYF 1', true, lp);
    frames.push({ pixels: ic.data, delayCs: lp === undefined ? 52 : 22 });
  }

  // 2. El sağdan girip üstteki Sayfa 1'i yana çekip alır, alttan Sayfa 2 çıkar! (4 kare)
  const slideOffsets = [8, 42, 92, 145];
  for (const dx of slideOffsets) {
    const ic = new IndexedCanvas(w, h);
    drawDeskAndViewfinder(
      ic,
      'hand',
      '2. USTTEKI KAGIDI CEKIP AL...',
      'ALTTAKI YENI KAGIT ORTAYA CIKIYOR...',
      '1 SYF'
    );
    drawUnderStack(ic, 1);
    // Alttaki yeni kağıt (Sayfa 2) sabit duruyor!
    drawExamPaper(ic, centerX, centerY, pw, ph, 2, 'ALT SYF 2', false);
    // Üstteki kağıt sağa doğru kayarak çıkıyor
    if (centerX + dx - pw / 2 < w) {
      drawExamPaper(ic, centerX + dx, centerY - 3, pw, ph, 1, 'UST SYF 1', false);
      drawHandHoldingCorner(ic, Math.min(w - 18, centerX + dx + pw / 2 - 8), centerY + 24);
    }
    frames.push({ pixels: ic.data, delayCs: 22 });
  }

  // 3. El çekildi -> Alttaki Sayfa 2 (boş zemin görmeden!) mürekkep farkıyla yakalandı! (3 kare)
  for (const lp of [0.3, 0.76, undefined]) {
    const ic = new IndexedCanvas(w, h);
    drawDeskAndViewfinder(
      ic,
      'locked',
      '3. ELI CEK 1 SN -> 2. SAYFA ALINDI!',
      'YENI YAZIYI OTOMATIK AYIRT EDER!',
      '2 SYF'
    );
    drawUnderStack(ic, 1);
    drawExamPaper(ic, centerX, centerY, pw, ph, 2, 'ALT SYF 2', true, lp);
    frames.push({ pixels: ic.data, delayCs: lp === undefined ? 65 : 22 });
  }

  return frames;
}

/**
 * İstenen çekim moduna ait gerçek döngüsel `image/gif` URL'sini üretir ve önbellekten döndürür.
 */
export function getScanModeGuideGifUrl(mode: ScanPageMode): string {
  const cached = gifUrlCache.get(mode);
  if (cached) return cached;

  const width = 264;
  const height = 186;
  const frames =
    mode === 'single-sided'
      ? generateSingleSidedFrames(width, height)
      : mode === 'double-sided'
        ? generateDoubleSidedFrames(width, height)
        : generateAutoStackFrames(width, height);

  const gifBlob = encodeAnimatedGif89a(width, height, frames);
  const url = URL.createObjectURL(gifBlob);
  gifUrlCache.set(mode, url);
  return url;
}
