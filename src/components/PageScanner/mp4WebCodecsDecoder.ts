import type { PageQuad } from './types';

export interface ParsedMp4VideoTrack {
  codec: string;
  codedWidth: number;
  codedHeight: number;
  displayWidth: number;
  displayHeight: number;
  rotationDeg: 0 | 90 | 180 | 270;
  timescale: number;
  durationSec: number;
  description: Uint8Array;
  sampleCount: number;
  sizes: Uint32Array;
  offsets: Float64Array;
  ptsSec: Float64Array;
  isKey: Uint8Array;
  hardwareAcceleration: HardwareAcceleration;
}

interface Mp4Box {
  typ: string;
  pos: number;
  ds: number;
  de: number;
}

function u32(b: Uint8Array, o: number): number {
  return ((b[o]! << 24) | (b[o + 1]! << 16) | (b[o + 2]! << 8) | b[o + 3]!) >>> 0;
}

function i32(b: Uint8Array, o: number): number {
  return (b[o]! << 24) | (b[o + 1]! << 16) | (b[o + 2]! << 8) | b[o + 3]!;
}

function u64(b: Uint8Array, o: number): number {
  return u32(b, o) * 4294967296 + u32(b, o + 4);
}

function str4(b: Uint8Array, o: number): string {
  return String.fromCharCode(b[o]!, b[o + 1]!, b[o + 2]!, b[o + 3]!);
}

function hex2(v: number): string {
  return v.toString(16).toUpperCase().padStart(2, '0');
}

function parseBoxes(buf: Uint8Array, start: number, end: number): Mp4Box[] {
  const res: Mp4Box[] = [];
  let p = start;
  while (p + 8 <= end) {
    let sz = u32(buf, p);
    let hlen = 8;
    const typ = str4(buf, p + 4);
    if (sz === 1) {
      if (p + 16 > end) break;
      sz = u64(buf, p + 8);
      hlen = 16;
    } else if (sz === 0) {
      sz = end - p;
    }
    if (sz < hlen) break;
    const de = Math.min(end, p + sz);
    res.push({ typ, pos: p, ds: p + hlen, de });
    p += sz;
  }
  return res;
}

function buildHevcCodecString(fourcc: string, desc: Uint8Array): string {
  if (desc.length < 13) return fourcc;
  const b1 = desc[1]!;
  const pspace = ['', 'A', 'B', 'C'][(b1 >> 6) & 3]!;
  const tier = (b1 >> 5) & 1 ? 'H' : 'L';
  const prof = b1 & 0x1f;
  const compat = u32(desc, 2);
  let rev = 0;
  for (let bi = 0; bi < 32; bi++) {
    rev = rev * 2 + ((compat >>> bi) & 1);
  }
  const level = desc[12]!;
  let lastNonZero = 11;
  while (lastNonZero > 6 && desc[lastNonZero] === 0) {
    lastNonZero--;
  }
  const constraints: string[] = [];
  for (let c = 6; c <= lastNonZero; c++) {
    constraints.push(desc[c]!.toString(16).toUpperCase());
  }
  return `${fourcc}.${pspace}${prof}.${rev.toString(16).toUpperCase()}.${tier}${level}.${constraints.join('.')}`;
}

function buildAvcCodecString(fourcc: string, desc: Uint8Array): string {
  if (desc.length < 4) return fourcc;
  return `${fourcc}.${hex2(desc[1]!)}${hex2(desc[2]!)}${hex2(desc[3]!)}`;
}

async function readFileRange(file: File, offset: number, length: number): Promise<Uint8Array> {
  const safeEnd = Math.min(file.size, offset + length);
  if (safeEnd <= offset) return new Uint8Array(0);
  const buf = await file.slice(offset, safeEnd).arrayBuffer();
  return new Uint8Array(buf);
}

/**
 * Sıfır harici kütüphane ile akışlı MP4 üst-veri (`moov`) ayrıştırıcısı ve
 * WebCodecs `VideoDecoder` donanım desteği denetimi.
 * 2.5 GB'lık 4K MP4 dosyalarının yalnızca ~250 KB'lık `moov` kutusunu okur;
 * desteklenmeyen kapsayıcı veya kodeklerde güvenle `null` döner.
 */
export async function probeMp4ForWebCodecs(
  file: File
): Promise<ParsedMp4VideoTrack | null> {
  if (typeof VideoDecoder === 'undefined' || typeof EncodedVideoChunk === 'undefined') {
    return null;
  }
  if (file.size < 64) return null;

  try {
    // 1) Üst düzey kutular içinde `moov` kutusunu bul (başta veya sonda olabilir)
    let pos = 0;
    let moovOff = -1;
    let moovSize = 0;
    let guard = 0;
    while (pos + 8 <= file.size && guard < 128) {
      guard++;
      const hdr = await readFileRange(file, pos, 16);
      if (hdr.length < 8) break;
      let sz = u32(hdr, 0);
      const typ = str4(hdr, 4);
      if (sz === 1) {
        if (hdr.length < 16) break;
        sz = u64(hdr, 8);
      } else if (sz === 0) {
        sz = file.size - pos;
      }
      if (sz < 8) break;
      if (typ === 'moov') {
        moovOff = pos;
        moovSize = sz;
        break;
      }
      pos += sz;
    }

    if (moovOff < 0 || moovSize < 32 || moovSize > 64 * 1024 * 1024) {
      return null;
    }

    const moov = await readFileRange(file, moovOff, moovSize);
    const moovHdrLen = u32(moov, 0) === 1 ? 16 : 8;
    const topMoovBoxes = parseBoxes(moov, moovHdrLen, moov.length);

    for (const tr of topMoovBoxes) {
      if (tr.typ !== 'trak') continue;
      const tMap = new Map(parseBoxes(moov, tr.ds, tr.de).map((b) => [b.typ, b]));
      const mdia = tMap.get('mdia');
      if (!mdia) continue;
      const mMap = new Map(parseBoxes(moov, mdia.ds, mdia.de).map((b) => [b.typ, b]));
      const hdlr = mMap.get('hdlr');
      const mdhd = mMap.get('mdhd');
      const minf = mMap.get('minf');
      if (!hdlr || !mdhd || !minf || hdlr.ds + 12 > hdlr.de) continue;
      if (str4(moov, hdlr.ds + 8) !== 'vide') continue;

      const mdVer = moov[mdhd.ds]!;
      const timescale =
        mdVer === 1 ? u32(moov, mdhd.ds + 20) : u32(moov, mdhd.ds + 12);
      if (timescale <= 0) continue;

      // tkhd dönüşüm matrisinden telefon dikey çekim döndürmesini (0/90/180/270) oku
      let rotationDeg: 0 | 90 | 180 | 270 = 0;
      const tkhd = tMap.get('tkhd');
      if (tkhd) {
        const tv = moov[tkhd.ds]!;
        const matOff = tkhd.ds + (tv === 1 ? 52 : 40);
        if (matOff + 36 <= tkhd.de) {
          const a = i32(moov, matOff) / 65536;
          const b = i32(moov, matOff + 4) / 65536;
          const c = i32(moov, matOff + 12) / 65536;
          const d = i32(moov, matOff + 16) / 65536;
          if (Math.abs(b - 1) < 0.15 && Math.abs(c + 1) < 0.15) rotationDeg = 90;
          else if (Math.abs(a + 1) < 0.15 && Math.abs(d + 1) < 0.15) rotationDeg = 180;
          else if (Math.abs(b + 1) < 0.15 && Math.abs(c - 1) < 0.15) rotationDeg = 270;
        }
      }

      const minfMap = new Map(parseBoxes(moov, minf.ds, minf.de).map((b) => [b.typ, b]));
      const stblBox = minfMap.get('stbl');
      if (!stblBox) continue;
      const stbl = new Map(parseBoxes(moov, stblBox.ds, stblBox.de).map((b) => [b.typ, b]));

      const stsd = stbl.get('stsd');
      const stsz = stbl.get('stsz');
      const stts = stbl.get('stts');
      const stsc = stbl.get('stsc');
      const co64 = stbl.get('co64');
      const stco = stbl.get('stco');
      if (!stsd || !stsz || !stts || !stsc || (!co64 && !stco)) continue;

      const ePos = stsd.ds + 8;
      if (ePos + 86 > stsd.de) continue;
      const eSz = u32(moov, ePos);
      const fourcc = str4(moov, ePos + 4);
      const codedWidth = (moov[ePos + 32]! << 8) | moov[ePos + 33]!;
      const codedHeight = (moov[ePos + 34]! << 8) | moov[ePos + 35]!;
      if (codedWidth <= 0 || codedHeight <= 0) continue;

      const subBoxes = parseBoxes(moov, ePos + 86, Math.min(stsd.de, ePos + eSz));
      let description: Uint8Array | null = null;
      let codec = '';

      for (const sb of subBoxes) {
        if ((fourcc === 'hvc1' || fourcc === 'hev1') && sb.typ === 'hvcC') {
          description = moov.slice(sb.ds, sb.de);
          codec = buildHevcCodecString(fourcc, description);
          break;
        }
        if ((fourcc === 'avc1' || fourcc === 'avc3') && sb.typ === 'avcC') {
          description = moov.slice(sb.ds, sb.de);
          codec = buildAvcCodecString(fourcc, description);
          break;
        }
      }
      if (!description || !codec) continue;

      const fixedSz = u32(moov, stsz.ds + 4);
      const sampleCount = u32(moov, stsz.ds + 8);
      if (sampleCount < 4) continue;
      const sizes = new Uint32Array(sampleCount);
      for (let i = 0; i < sampleCount; i++) {
        sizes[i] = fixedSz || u32(moov, stsz.ds + 12 + i * 4);
      }

      // DTS (stts) + Composition Offset (ctts) -> kesin saniye bazlı PTS
      const sttsCnt = u32(moov, stts.ds + 4);
      const rawPts = new Float64Array(sampleCount);
      let si = 0;
      let curDts = 0;
      for (let i = 0; i < sttsCnt; i++) {
        const cnt = u32(moov, stts.ds + 8 + i * 8);
        const delta = u32(moov, stts.ds + 12 + i * 8);
        for (let j = 0; j < cnt && si < sampleCount; j++) {
          rawPts[si++] = curDts;
          curDts += delta;
        }
      }

      const ctts = stbl.get('ctts');
      if (ctts) {
        const cVer = moov[ctts.ds]!;
        const cCnt = u32(moov, ctts.ds + 4);
        let ci = 0;
        for (let i = 0; i < cCnt; i++) {
          const cnt = u32(moov, ctts.ds + 8 + i * 8);
          const off =
            cVer === 1
              ? i32(moov, ctts.ds + 12 + i * 8)
              : u32(moov, ctts.ds + 12 + i * 8);
          for (let j = 0; j < cnt && ci < sampleCount; j++) {
            rawPts[ci] = rawPts[ci]! + off;
            ci++;
          }
        }
      }

      let minPts = Infinity;
      let maxPts = 0;
      for (let i = 0; i < sampleCount; i++) {
        const v = rawPts[i]!;
        if (v < minPts) minPts = v;
        if (v > maxPts) maxPts = v;
      }
      const ptsSec = new Float64Array(sampleCount);
      for (let i = 0; i < sampleCount; i++) {
        ptsSec[i] = Math.max(0, (rawPts[i]! - minPts) / timescale);
      }
      const durationSec = Math.max(0.1, (maxPts - minPts) / timescale);

      // Chunk ofsetleri (co64 / stco) -> her örneğin dosya içi bayt ofseti
      const chunkOffs: number[] = [];
      if (co64) {
        const n = u32(moov, co64.ds + 4);
        for (let i = 0; i < n; i++) chunkOffs.push(u64(moov, co64.ds + 8 + i * 8));
      } else if (stco) {
        const n = u32(moov, stco.ds + 4);
        for (let i = 0; i < n; i++) chunkOffs.push(u32(moov, stco.ds + 8 + i * 4));
      }

      const offsets = new Float64Array(sampleCount);
      const scCnt = u32(moov, stsc.ds + 4);
      let sIdx = 0;
      for (let i = 0; i < scCnt; i++) {
        const firstChunk = u32(moov, stsc.ds + 8 + i * 12) - 1;
        const spc = u32(moov, stsc.ds + 12 + i * 12);
        const nextChunk =
          i + 1 < scCnt
            ? u32(moov, stsc.ds + 8 + (i + 1) * 12) - 1
            : chunkOffs.length;
        for (let ch = firstChunk; ch < nextChunk && sIdx < sampleCount; ch++) {
          let off = chunkOffs[ch] ?? 0;
          for (let k = 0; k < spc && sIdx < sampleCount; k++) {
            offsets[sIdx] = off;
            off += sizes[sIdx]!;
            sIdx++;
          }
        }
      }

      const isKey = new Uint8Array(sampleCount);
      const stss = stbl.get('stss');
      if (stss) {
        const kCnt = u32(moov, stss.ds + 4);
        for (let i = 0; i < kCnt; i++) {
          const ki = u32(moov, stss.ds + 8 + i * 4) - 1;
          if (ki >= 0 && ki < sampleCount) isKey[ki] = 1;
        }
      } else {
        isKey.fill(1);
      }

      let hwPref: HardwareAcceleration | null = null;
      for (const pref of ['prefer-hardware', 'no-preference'] as const) {
        const sup = await VideoDecoder.isConfigSupported({
          codec,
          codedWidth,
          codedHeight,
          description,
          hardwareAcceleration: pref,
        });
        if (sup.supported) {
          hwPref = pref;
          break;
        }
      }
      if (!hwPref) return null;

      const swapDims = rotationDeg === 90 || rotationDeg === 270;
      return {
        codec,
        codedWidth,
        codedHeight,
        displayWidth: swapDims ? codedHeight : codedWidth,
        displayHeight: swapDims ? codedWidth : codedHeight,
        rotationDeg,
        timescale,
        durationSec,
        description,
        sampleCount,
        sizes,
        offsets,
        ptsSec,
        isKey,
        hardwareAcceleration: hwPref,
      };
    }
  } catch {
    return null;
  }
  return null;
}

/**
 * `VideoFrame` (veya tuval) karesini MP4 `tkhd` döndürme açısına göre dik konumda hedef tuvale çizer.
 */
export function drawRotatedVideoFrame(
  ctx: CanvasRenderingContext2D,
  frame: VideoFrame | HTMLCanvasElement,
  rotationDeg: 0 | 90 | 180 | 270,
  dstW: number,
  dstH: number
): void {
  // Bazı mobil WebCodecs çözücüleri VideoFrame çıktısını zaten tkhd açısıyla döndürülmüş verir;
  // en-boy oranı hedef tuvalle zaten uyuşuyorsa çift 90° döndürmeyi önle!
  let effectiveRot: 0 | 90 | 180 | 270 = rotationDeg;
  if (
    typeof VideoFrame !== 'undefined' &&
    frame instanceof VideoFrame &&
    (rotationDeg === 90 || rotationDeg === 270)
  ) {
    const fw = frame.displayWidth || frame.codedWidth || 0;
    const fh = frame.displayHeight || frame.codedHeight || 0;
    if (fw > 0 && fh > 0 && dstW > 0 && dstH > 0) {
      const sameOrientation = (fw >= fh) === (dstW >= dstH);
      if (sameOrientation) {
        effectiveRot = 0;
      }
    }
  }

  if (effectiveRot === 0) {
    ctx.drawImage(frame, 0, 0, dstW, dstH);
    return;
  }
  ctx.save();
  if (effectiveRot === 90) {
    ctx.translate(dstW, 0);
    ctx.rotate(Math.PI * 0.5);
    ctx.drawImage(frame, 0, 0, dstH, dstW);
  } else if (effectiveRot === 180) {
    ctx.translate(dstW, dstH);
    ctx.rotate(Math.PI);
    ctx.drawImage(frame, 0, 0, dstW, dstH);
  } else {
    ctx.translate(0, dstH);
    ctx.rotate(-Math.PI * 0.5);
    ctx.drawImage(frame, 0, 0, dstH, dstW);
  }
  ctx.restore();
}

/**
 * Doğal 4K kaynak kareden kağıt dörtgeni içindeki 3 yatay kuşağı (ÜST / ORTA / ALT)
 * perspektif daralmasını takip ederek yüksek çözünürlüklü 960x600 şerit tuvaline kırpar.
 * Böylece 4K kağıdın üst başlık ve soru yazıları 4x küçültme bulanıklığı olmadan ~1:1 netlikte ölçülür!
 */
export function drawNativeQuadStrips(
  ctx: CanvasRenderingContext2D,
  source: VideoFrame | HTMLCanvasElement,
  rotationDeg: 0 | 90 | 180 | 270,
  quad: PageQuad,
  stripW: number,
  stripH: number
): boolean {
  const tl = quad[0];
  const tr = quad[1];
  const br = quad[2];
  const bl = quad[3];

  const yTop = (tl.y + tr.y) * 0.5;
  const yBot = (bl.y + br.y) * 0.5;
  const ySpan = yBot - yTop;
  if (ySpan < 0.14) return false;

  const bands: ReadonlyArray<[number, number]> = [
    [0.065, 0.345], // ÜST kuşak (Öğrenci Ad-Soyad, başlık, 1. ve 2. soru)
    [0.375, 0.625], // ORTA kuşak
    [0.655, 0.935], // ALT kuşak
  ];

  for (let b = 0; b < 3; b++) {
    const [v0, v1] = bands[b]!;
    const vMid = (v0 + v1) * 0.5;
    const xLeftRaw = tl.x + (bl.x - tl.x) * vMid;
    const xRightRaw = tr.x + (br.x - tr.x) * vMid;
    const xSpan = xRightRaw - xLeftRaw;
    if (xSpan < 0.12) return false;

    const nx0 = Math.max(0, Math.min(0.96, xLeftRaw + xSpan * 0.07));
    const nx1 = Math.max(nx0 + 0.04, Math.min(1, xRightRaw - xSpan * 0.07));
    const ny0 = Math.max(0, Math.min(0.96, yTop + ySpan * v0));
    const ny1 = Math.max(ny0 + 0.03, Math.min(1, yTop + ySpan * v1));

    const nw = nx1 - nx0;
    const nh = ny1 - ny0;
    const dy = b * stripH;

    ctx.save();
    ctx.beginPath();
    ctx.rect(0, dy, stripW, stripH);
    ctx.clip();
    const fullW = stripW / nw;
    const fullH = stripH / nh;
    ctx.translate(-nx0 * fullW, dy - ny0 * fullH);
    drawRotatedVideoFrame(ctx, source, rotationDeg, fullW, fullH);
    ctx.restore();
  }
  return true;
}

/**
 * MP4 video akışını %100 deterministik PTS sırasıyla donanım `VideoDecoder` üzerinden çözer.
 * Duvar saati/oynatma hızı kullanmadığı için her çalıştırmada birebir aynı kareleri ve
 * birebir aynı sayfa sayısını üretir; 4K HEVC'de >250 FPS donanım hızına ulaşır.
 */
export async function decodeMp4Deterministically(
  file: File,
  track: ParsedMp4VideoTrack,
  shouldAbort: () => boolean,
  onFrame: (frame: VideoFrame, ptsSec: number, frameIdx: number) => Promise<void> | void
): Promise<boolean> {
  const decodedQueue: VideoFrame[] = [];
  let decodeError: Error | null = null;
  let wakeupResolve: (() => void) | null = null;

  const notifyConsumer = () => {
    if (wakeupResolve) {
      const fn = wakeupResolve;
      wakeupResolve = null;
      fn();
    }
  };

  const decoder = new VideoDecoder({
    output: (vf: VideoFrame) => {
      decodedQueue.push(vf);
      notifyConsumer();
    },
    error: (err: DOMException) => {
      decodeError = new Error(err.message || 'WebCodecs VideoDecoder hatası');
      notifyConsumer();
    },
  });

  let frameIdx = 0;

  const drainDecodedQueue = async (): Promise<void> => {
    while (decodedQueue.length > 0) {
      const vf = decodedQueue.shift()!;
      const ptsSec = Math.max(0, vf.timestamp / 1_000_000);
      const curIdx = frameIdx++;
      try {
        if (!shouldAbort() && !decodeError) {
          await onFrame(vf, ptsSec, curIdx);
        }
      } finally {
        vf.close();
      }
    }
  };

  try {
    decoder.configure({
      codec: track.codec,
      codedWidth: track.codedWidth,
      codedHeight: track.codedHeight,
      description: track.description,
      hardwareAcceleration: track.hardwareAcceleration,
    });

    const N = track.sampleCount;
    const MAX_BATCH_BYTES = 8 * 1024 * 1024;
    let i = 0;

    while (i < N && !shouldAbort() && !decodeError) {
      const startOff = track.offsets[i]!;
      let endOff = startOff + track.sizes[i]!;
      let batchEnd = i;
      while (batchEnd + 1 < N) {
        const nxtOff = track.offsets[batchEnd + 1]!;
        const nxtEnd = nxtOff + track.sizes[batchEnd + 1]!;
        if (nxtOff < startOff || nxtEnd - startOff > MAX_BATCH_BYTES) break;
        batchEnd++;
        if (nxtEnd > endOff) endOff = nxtEnd;
      }

      const chunkBuf = await readFileRange(file, startOff, endOff - startOff);

      for (let k = i; k <= batchEnd && !shouldAbort() && !decodeError; k++) {
        // Mobil Android MediaCodec donanım çözücülerinin kısıtlı 4K yüzey havuzunu (4-8 tampon)
        // taşırmadan masaüstünde tam hızı korumak için sıkı geri-basınç uygula
        while (
          (decoder.decodeQueueSize >= 6 || decodedQueue.length >= 3) &&
          !shouldAbort() &&
          !decodeError
        ) {
          if (decodedQueue.length > 0) {
            await drainDecodedQueue();
          } else {
            await new Promise<void>((resolve) => {
              wakeupResolve = resolve;
              globalThis.setTimeout(notifyConsumer, 4);
            });
          }
        }
        if (shouldAbort() || decodeError) break;

        const rel = track.offsets[k]! - startOff;
        const sz = track.sizes[k]!;
        if (rel < 0 || rel + sz > chunkBuf.length) continue;

        decoder.decode(
          new EncodedVideoChunk({
            type: track.isKey[k] ? 'key' : 'delta',
            timestamp: Math.round(track.ptsSec[k]! * 1_000_000),
            data: chunkBuf.subarray(rel, rel + sz),
          })
        );

        if (decodedQueue.length >= 2) {
          await drainDecodedQueue();
        }
      }
      i = batchEnd + 1;
    }

    if (!shouldAbort() && !decodeError) {
      const flushPromise = decoder.flush();
      let flushDone = false;
      void flushPromise.then(
        () => {
          flushDone = true;
          notifyConsumer();
        },
        (err) => {
          decodeError = err instanceof Error ? err : new Error(String(err));
          flushDone = true;
          notifyConsumer();
        }
      );

      while (!flushDone || decodedQueue.length > 0) {
        if (decodedQueue.length > 0) {
          await drainDecodedQueue();
        } else if (!flushDone) {
          await new Promise<void>((resolve) => {
            wakeupResolve = resolve;
            globalThis.setTimeout(notifyConsumer, 8);
          });
        }
        if (shouldAbort()) break;
      }
    }

    if (decodeError) {
      return false;
    }
    return frameIdx > 0;
  } catch {
    return false;
  } finally {
    while (decodedQueue.length > 0) {
      decodedQueue.shift()?.close();
    }
    try {
      if (decoder.state !== 'closed') {
        decoder.close();
      }
    } catch {
      // yoksay
    }
  }
}
