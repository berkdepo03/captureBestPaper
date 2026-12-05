import { PAGE_SCANNER_CONFIG } from './config';
import type { ModelCacheBackendType } from './types';

const MODEL_IDB_NAME = `${PAGE_SCANNER_CONFIG.cacheNamespace}-idb`;
const MODEL_IDB_STORE = 'onnx_weights';

const memoryModelCache = new Map<string, ArrayBuffer>();

export interface ModelFetchResult {
  buffer: ArrayBuffer;
  fromCache: boolean;
  backend: ModelCacheBackendType;
}

/**
 * Sıfır Binary Dosya Mimarisi için Uzak Model İndirici ve Önbellekleyici.
 * Modelleri ilk açılışta Hugging Face / GitHub Releases üzerinden çekip
 * 1) Cache API -> 2) IndexedDB -> 3) Bellek katmanına kaydeder.
 * Sonraki açılışlarda internet harcamadan doğrudan yerel önbellekten okur.
 */
export async function fetchAndCacheModel(
  modelId: string,
  url: string,
  expectedApproxBytes: number,
  onProgress?: (loadedBytes: number, totalBytes: number) => void
): Promise<ModelFetchResult> {
  // 0. Bellek önbelleği kontrolü
  const memHit = memoryModelCache.get(modelId);
  if (memHit && memHit.byteLength > 65_536) {
    onProgress?.(memHit.byteLength, memHit.byteLength);
    return { buffer: memHit.slice(0), fromCache: true, backend: 'memory' };
  }

  // 1. Cache API kontrolü
  if (typeof caches !== 'undefined') {
    try {
      const cache = await caches.open(PAGE_SCANNER_CONFIG.cacheNamespace);
      const cachedResp = await cache.match(url);
      if (cachedResp && cachedResp.ok) {
        const buf = await cachedResp.arrayBuffer();
        if (isValidOnnxBuffer(buf)) {
          memoryModelCache.set(modelId, buf);
          onProgress?.(buf.byteLength, buf.byteLength);
          return { buffer: buf.slice(0), fromCache: true, backend: 'cache-api' };
        }
      }
    } catch {
      // Cache API iframe içinde kısıtlı olabilir, IndexedDB'ye geç
    }
  }

  // 2. IndexedDB kontrolü
  const idbHit = await readModelFromIdb(modelId);
  if (idbHit && isValidOnnxBuffer(idbHit)) {
    memoryModelCache.set(modelId, idbHit);
    onProgress?.(idbHit.byteLength, idbHit.byteLength);
    return { buffer: idbHit.slice(0), fromCache: true, backend: 'indexeddb' };
  }

  // 3. Uzak URL'den akışlı indirme
  const response = await fetch(url, {
    method: 'GET',
    mode: 'cors',
    credentials: 'omit',
  });

  if (!response.ok) {
    throw new Error(`Model indirilemedi (${modelId}): HTTP ${response.status}`);
  }

  const contentLengthHeader = response.headers.get('content-length');
  const totalBytes = contentLengthHeader
    ? parseInt(contentLengthHeader, 10) || expectedApproxBytes
    : expectedApproxBytes;

  let fullBuffer: ArrayBuffer;

  if (response.body && typeof response.body.getReader === 'function') {
    const reader = response.body.getReader();
    const chunks: Uint8Array[] = [];
    let loadedBytes = 0;

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (value) {
        chunks.push(value);
        loadedBytes += value.byteLength;
        onProgress?.(loadedBytes, Math.max(loadedBytes, totalBytes));
      }
    }

    const merged = new Uint8Array(loadedBytes);
    let offset = 0;
    for (const chunk of chunks) {
      merged.set(chunk, offset);
      offset += chunk.byteLength;
    }
    fullBuffer = merged.buffer;
  } else {
    fullBuffer = await response.arrayBuffer();
    onProgress?.(fullBuffer.byteLength, fullBuffer.byteLength);
  }

  if (!isValidOnnxBuffer(fullBuffer)) {
    throw new Error(`İndirilen model dosyası geçersiz (${modelId}).`);
  }

  memoryModelCache.set(modelId, fullBuffer);

  // Kalıcı önbelleğe kaydet: Önce Cache API, olmazsa IndexedDB
  let savedBackend: ModelCacheBackendType = 'memory';

  if (typeof caches !== 'undefined') {
    try {
      const cache = await caches.open(PAGE_SCANNER_CONFIG.cacheNamespace);
      await cache.put(
        url,
        new Response(fullBuffer.slice(0), {
          headers: {
            'Content-Type': 'application/octet-stream',
            'Content-Length': String(fullBuffer.byteLength),
          },
        })
      );
      savedBackend = 'cache-api';
    } catch {
      // Cache API yazılamadıysa IndexedDB dene
    }
  }

  if (savedBackend === 'memory') {
    const wroteIdb = await writeModelToIdb(modelId, fullBuffer);
    if (wroteIdb) {
      savedBackend = 'indexeddb';
    }
  }

  return {
    buffer: fullBuffer.slice(0),
    fromCache: false,
    backend: savedBackend,
  };
}

function isValidOnnxBuffer(buffer: ArrayBuffer): boolean {
  if (buffer.byteLength < 100_000) return false;
  const head = new Uint8Array(buffer, 0, 16);
  // HTML hata sayfası ("<!DOCTYPE" veya "<html") dönmediğinden emin ol
  if (head[0] === 0x3c && (head[1] === 0x21 || head[1] === 0x68 || head[1] === 0x48)) {
    return false;
  }
  return true;
}

function openModelIdb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === 'undefined') {
      reject(new Error('IndexedDB mevcut değil'));
      return;
    }
    const req = indexedDB.open(MODEL_IDB_NAME, 1);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(MODEL_IDB_STORE)) {
        db.createObjectStore(MODEL_IDB_STORE);
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error('Model IDB açılamadı'));
  });
}

async function readModelFromIdb(modelId: string): Promise<ArrayBuffer | null> {
  try {
    const db = await openModelIdb();
    return await new Promise<ArrayBuffer | null>((resolve) => {
      const tx = db.transaction(MODEL_IDB_STORE, 'readonly');
      const req = tx.objectStore(MODEL_IDB_STORE).get(modelId);
      req.onsuccess = () => {
        db.close();
        const res = req.result as unknown;
        if (res instanceof ArrayBuffer) {
          resolve(res);
        } else if (res instanceof Blob) {
          res.arrayBuffer().then(resolve).catch(() => resolve(null));
        } else {
          resolve(null);
        }
      };
      req.onerror = () => {
        db.close();
        resolve(null);
      };
    });
  } catch {
    return null;
  }
}

async function writeModelToIdb(modelId: string, buffer: ArrayBuffer): Promise<boolean> {
  try {
    const db = await openModelIdb();
    return await new Promise<boolean>((resolve) => {
      const tx = db.transaction(MODEL_IDB_STORE, 'readwrite');
      tx.objectStore(MODEL_IDB_STORE).put(buffer.slice(0), modelId);
      tx.oncomplete = () => {
        db.close();
        resolve(true);
      };
      tx.onerror = () => {
        db.close();
        resolve(false);
      };
    });
  } catch {
    return false;
  }
}
