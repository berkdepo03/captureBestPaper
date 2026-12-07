import { PAGE_SCANNER_CONFIG } from './config';
import type { StorageBackendType } from './types';

const IDB_NAME = `${PAGE_SCANNER_CONFIG.storageNamespace}-idb`;
const IDB_STORE = 'page_blobs';
const ACTIVE_MANIFEST_IDB_KEY = '__pagescanner_active_manifest__';
const ACTIVE_MANIFEST_OPFS_FILE = '__active_session_manifest.json';

/**
 * 3 Kademeli Bellek & Disk Yöneticisi (StorageAdapter):
 * 1. Tercih: OPFS (Origin Private File System) - 50-100 adet 4K JPEG kareyi RAM şişirmeden diske yazar.
 * 2. Tercih: IndexedDB - Iframe içinde OPFS kısıtlıysa otomatik devreye girer.
 * 3. Tercih: Bellek içi sıkıştırılmış JPEG Blob referans haritası.
 * Kota aşımı (QuotaExceededError) yaşanmaması için web anahtar-değer deposu asla kullanılmaz.
 */
export class StorageAdapter {
  private backend: StorageBackendType = 'memory';
  private initialized = false;
  private sessionId: string;

  private opfsSessionDir: FileSystemDirectoryHandle | null = null;
  private opfsRootDir: FileSystemDirectoryHandle | null = null;
  private idbDatabase: IDBDatabase | null = null;
  private readonly memoryStore = new Map<string, Blob>();
  private readonly memoryPrefs = new Map<string, string>();
  private manifestWriteQueue: Promise<void> = Promise.resolve();

  constructor(sessionId?: string) {
    this.sessionId =
      sessionId ?? `scan_${Date.now()}_${Math.random().toString(36).slice(2, 9)}`;
  }

  public getBackendType(): StorageBackendType {
    return this.backend;
  }

  public getSessionId(): string {
    return this.sessionId;
  }

  public async init(): Promise<StorageBackendType> {
    if (this.initialized) {
      return this.backend;
    }

    // 1. Tercih: OPFS (Origin Private File System)
    if (
      typeof navigator !== 'undefined' &&
      navigator.storage &&
      typeof navigator.storage.getDirectory === 'function'
    ) {
      try {
        const root = await navigator.storage.getDirectory();
        const nsDir = await root.getDirectoryHandle(
          PAGE_SCANNER_CONFIG.storageNamespace,
          { create: true }
        );
        const sessionDir = await nsDir.getDirectoryHandle(this.sessionId, {
          create: true,
        });
        // Yazma testi (bazı sandbox iframe'lerde getDirectory başarılı olup createWritable hata fırlatabilir)
        const probeHandle = await sessionDir.getFileHandle('_probe.bin', {
          create: true,
        });
        if ('createWritable' in probeHandle && typeof probeHandle.createWritable === 'function') {
          const writable = await probeHandle.createWritable();
          await writable.write(new Uint8Array([1]));
          await writable.close();
          await sessionDir.removeEntry('_probe.bin');
          this.opfsRootDir = nsDir;
          this.opfsSessionDir = sessionDir;
          this.backend = 'opfs';
          this.initialized = true;
          return this.backend;
        }
      } catch {
        // OPFS engelli veya createWritable desteklenmiyor (örn. eski iOS ana thread); 2. tercihe düş
      }
    }

    // 2. Tercih: IndexedDB
    if (typeof indexedDB !== 'undefined') {
      try {
        this.idbDatabase = await this.openIndexedDb();
        await this.idbPut(`${this.sessionId}__probe`, new Blob([new Uint8Array([1])]));
        await this.idbDelete(`${this.sessionId}__probe`);
        this.backend = 'indexeddb';
        this.initialized = true;
        return this.backend;
      } catch {
        // IndexedDB engelli; 3. tercihe düş
      }
    }

    // 3. Tercih: Sıkıştırılmış JPEG Blob Referans Haritası
    this.backend = 'memory';
    this.initialized = true;
    return this.backend;
  }

  public async putBlob(key: string, blob: Blob): Promise<void> {
    await this.init();
    const safeKey = this.sanitizeKey(key);

    if (this.backend === 'opfs' && this.opfsSessionDir) {
      try {
        const fileHandle = await this.opfsSessionDir.getFileHandle(safeKey, {
          create: true,
        });
        const writable = await fileHandle.createWritable();
        await writable.write(blob);
        await writable.close();
        return;
      } catch {
        // Çalışma anında kota veya izin hatası olursa IndexedDB / belleğe düş
        this.backend = this.idbDatabase ? 'indexeddb' : 'memory';
      }
    }

    if (this.backend === 'indexeddb' && this.idbDatabase) {
      try {
        await this.idbPut(`${this.sessionId}__${safeKey}`, blob);
        return;
      } catch {
        this.backend = 'memory';
      }
    }

    this.memoryStore.set(safeKey, blob);
  }

  public async getBlob(key: string): Promise<Blob | null> {
    await this.init();
    const safeKey = this.sanitizeKey(key);

    if (this.opfsSessionDir) {
      try {
        const fileHandle = await this.opfsSessionDir.getFileHandle(safeKey);
        const file = await fileHandle.getFile();
        return file;
      } catch {
        // Diğer katmanlarda ara
      }
    }

    if (this.idbDatabase) {
      try {
        const found = await this.idbGet(`${this.sessionId}__${safeKey}`);
        if (found) return found;
      } catch {
        // Bellekte ara
      }
    }

    return this.memoryStore.get(safeKey) ?? null;
  }

  public async deleteBlob(key: string): Promise<void> {
    await this.init();
    const safeKey = this.sanitizeKey(key);

    if (this.opfsSessionDir) {
      try {
        await this.opfsSessionDir.removeEntry(safeKey);
      } catch {
        // Yoksay
      }
    }

    if (this.idbDatabase) {
      try {
        await this.idbDelete(`${this.sessionId}__${safeKey}`);
      } catch {
        // Yoksay
      }
    }

    this.memoryStore.delete(safeKey);
  }

  public async clearSession(): Promise<void> {
    this.memoryStore.clear();

    if (this.opfsRootDir) {
      try {
        await this.opfsRootDir.removeEntry(this.sessionId, { recursive: true });
        this.opfsSessionDir = await this.opfsRootDir.getDirectoryHandle(
          this.sessionId,
          { create: true }
        );
      } catch {
        // Yoksay
      }
    }

    if (this.idbDatabase) {
      try {
        await this.idbClearPrefix(`${this.sessionId}__`);
      } catch {
        // Yoksay
      }
    }
    await this.clearSessionManifest();
  }

  /**
   * "Kaldığımız yerden devam" özelliği: Sayfa yenileme sonrası önceki oturum kimliğine bağlanır.
   */
  public async adoptSessionId(targetSessionId: string): Promise<void> {
    await this.init();
    if (!targetSessionId || targetSessionId === this.sessionId) return;
    this.sessionId = this.sanitizeKey(targetSessionId);
    if (this.opfsRootDir) {
      try {
        this.opfsSessionDir = await this.opfsRootDir.getDirectoryHandle(
          this.sessionId,
          { create: true }
        );
      } catch {
        // IndexedDB fallback kalır
      }
    }
  }

  public saveSessionManifest(manifestJson: string): Promise<void> {
    const task = this.manifestWriteQueue
      .catch(() => undefined)
      .then(async () => {
        await this.init();
        const blob = new Blob([manifestJson], { type: 'application/json' });
        if (this.opfsRootDir) {
          try {
            const fh = await this.opfsRootDir.getFileHandle(ACTIVE_MANIFEST_OPFS_FILE, {
              create: true,
            });
            const wr = await fh.createWritable();
            await wr.write(blob);
            await wr.close();
          } catch {
            // IndexedDB'ye yazmaya devam et
          }
        }
        if (this.idbDatabase) {
          try {
            await this.idbPut(ACTIVE_MANIFEST_IDB_KEY, blob);
          } catch {
            // Yoksay
          }
        }
      });
    this.manifestWriteQueue = task;
    return task;
  }

  public async loadSessionManifest(): Promise<string | null> {
    await this.init();
    if (this.opfsRootDir) {
      try {
        const fh = await this.opfsRootDir.getFileHandle(ACTIVE_MANIFEST_OPFS_FILE);
        const file = await fh.getFile();
        return await file.text();
      } catch {
        // IndexedDB dene
      }
    }
    if (this.idbDatabase) {
      try {
        const blob = await this.idbGet(ACTIVE_MANIFEST_IDB_KEY);
        if (blob) return await blob.text();
      } catch {
        // Yoksay
      }
    }
    return null;
  }

  public clearSessionManifest(): Promise<void> {
    const task = this.manifestWriteQueue
      .catch(() => undefined)
      .then(async () => {
        if (this.opfsRootDir) {
          try {
            await this.opfsRootDir.removeEntry(ACTIVE_MANIFEST_OPFS_FILE);
          } catch {
            // Yoksay
          }
        }
        if (this.idbDatabase) {
          try {
            await this.idbDelete(ACTIVE_MANIFEST_IDB_KEY);
          } catch {
            // Yoksay
          }
        }
      });
    this.manifestWriteQueue = task;
    return task;
  }

  /**
   * Kullanıcı arayüz tercihlerini (örn. "Bir daha gösterme") oturum temizliğinden
   * bağımsız şekilde OPFS / IndexedDB / bellek üzerinde kalıcı olarak saklar.
   */
  public async savePreference(key: string, value: string): Promise<void> {
    await this.init();
    const safeKey = this.sanitizeKey(key);
    this.memoryPrefs.set(safeKey, value);
    const blob = new Blob([value], { type: 'text/plain;charset=utf-8' });
    if (this.opfsRootDir) {
      try {
        const fh = await this.opfsRootDir.getFileHandle(`__pref_${safeKey}.txt`, {
          create: true,
        });
        const wr = await fh.createWritable();
        await wr.write(blob);
        await wr.close();
      } catch {
        // IndexedDB'ye yazmaya devam et
      }
    }
    if (this.idbDatabase) {
      try {
        await this.idbPut(`__pagescanner_pref_${safeKey}`, blob);
      } catch {
        // Bellek kopyası korunur
      }
    }
  }

  public async loadPreference(key: string): Promise<string | null> {
    await this.init();
    const safeKey = this.sanitizeKey(key);
    if (this.opfsRootDir) {
      try {
        const fh = await this.opfsRootDir.getFileHandle(`__pref_${safeKey}.txt`);
        const file = await fh.getFile();
        const text = await file.text();
        this.memoryPrefs.set(safeKey, text);
        return text;
      } catch {
        // IndexedDB dene
      }
    }
    if (this.idbDatabase) {
      try {
        const blob = await this.idbGet(`__pagescanner_pref_${safeKey}`);
        if (blob) {
          const text = await blob.text();
          this.memoryPrefs.set(safeKey, text);
          return text;
        }
      } catch {
        // Bellekten oku
      }
    }
    return this.memoryPrefs.get(safeKey) ?? null;
  }

  public async dispose(): Promise<void> {
    // Oturum verileri "kaldığımız yerden devam" için OPFS/IndexedDB üzerinde korunur;
    // yalnızca bellek referansları ve veritabanı bağlantısı kapatılır (clearAllPages açıkça siler).
    this.memoryStore.clear();
    if (this.idbDatabase) {
      this.idbDatabase.close();
      this.idbDatabase = null;
    }
    this.opfsSessionDir = null;
    this.opfsRootDir = null;
    this.initialized = false;
  }

  private sanitizeKey(key: string): string {
    return key.replace(/[^a-zA-Z0-9._-]/g, '_');
  }

  private openIndexedDb(): Promise<IDBDatabase> {
    return new Promise((resolve, reject) => {
      const req = indexedDB.open(IDB_NAME, 1);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(IDB_STORE)) {
          db.createObjectStore(IDB_STORE);
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error ?? new Error('IndexedDB açılamadı'));
    });
  }

  private idbPut(key: string, value: Blob): Promise<void> {
    return new Promise((resolve, reject) => {
      if (!this.idbDatabase) {
        reject(new Error('IDB hazır değil'));
        return;
      }
      const tx = this.idbDatabase.transaction(IDB_STORE, 'readwrite');
      tx.objectStore(IDB_STORE).put(value, key);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error('IDB yazma hatası'));
    });
  }

  private idbGet(key: string): Promise<Blob | null> {
    return new Promise((resolve, reject) => {
      if (!this.idbDatabase) {
        resolve(null);
        return;
      }
      const tx = this.idbDatabase.transaction(IDB_STORE, 'readonly');
      const req = tx.objectStore(IDB_STORE).get(key);
      req.onsuccess = () => {
        const res = req.result as unknown;
        resolve(res instanceof Blob ? res : null);
      };
      req.onerror = () => reject(req.error ?? new Error('IDB okuma hatası'));
    });
  }

  private idbDelete(key: string): Promise<void> {
    return new Promise((resolve, reject) => {
      if (!this.idbDatabase) {
        resolve();
        return;
      }
      const tx = this.idbDatabase.transaction(IDB_STORE, 'readwrite');
      tx.objectStore(IDB_STORE).delete(key);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error('IDB silme hatası'));
    });
  }

  private idbClearPrefix(prefix: string): Promise<void> {
    return new Promise((resolve, reject) => {
      if (!this.idbDatabase) {
        resolve();
        return;
      }
      const tx = this.idbDatabase.transaction(IDB_STORE, 'readwrite');
      const store = tx.objectStore(IDB_STORE);
      const cursorReq = store.openKeyCursor();
      cursorReq.onsuccess = () => {
        const cursor = cursorReq.result;
        if (cursor) {
          if (typeof cursor.key === 'string' && cursor.key.startsWith(prefix)) {
            store.delete(cursor.key);
          }
          cursor.continue();
        }
      };
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error('IDB temizleme hatası'));
    });
  }
}
