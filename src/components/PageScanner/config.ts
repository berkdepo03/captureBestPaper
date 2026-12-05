import type { ScannerPipelineSettings } from './types';

/**
 * Merkezi yapılandırma dosyası (Sıfır Binary Dosya Mimarisi).
 * Tüm WASM çalışma zamanı dosyaları ve .onnx ağırlıkları CORS uyumlu resmi CDN / Hugging Face
 * adreslerinden çekilir ve tarayıcının Cache API / IndexedDB deposunda önbelleklenir.
 */
export const PAGE_SCANNER_CONFIG = {
  version: '1.1.0',
  cacheNamespace: 'sinavmatik-page-scanner-models-v1',
  storageNamespace: 'sinavmatik-page-scanner-pages-v1',

  /**
   * ONNX Runtime Web resmi CDN yolları (Sıfır yerel .wasm dosyası).
   */
  ortCdn: {
    version: '1.31.1',
    primaryBaseUrl: 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/',
    fallbackBaseUrl: 'https://unpkg.com/onnxruntime-web@1.31.1/dist/',
    scriptFilename: 'ort.min.js',
  },

  /**
   * Doğrulanmış açık kaynaklı (Apache 2.0) Hugging Face .onnx model bağlantıları.
   * Tümü Access-Control-Allow-Origin: * başlığıyla doğrudan istemciden indirilebilir.
   */
  models: {
    /**
     * Birincil Köşe Dedektörü: DocAligner PP-LCNet100 + BiFPN Corner Heatmap Regressor (4.77 MB)
     * Girdi: [1, 3, 256, 256] BGR [0..1] -> Çıktı: [1, 4, H, W] (TL, TR, BR, BL ısı haritası)
     * Koparılmış defter tırtıklarından etkilenmeden 4 global köşeyi bulur.
     */
    docAlignerCorner: {
      id: 'docaligner-lcnet100-256-v1',
      url: 'https://huggingface.co/7rplus/pagescan-weights/resolve/main/lcnet100_h_e_bifpn_256_fp32.onnx',
      inputSize: 256,
      expectedApproxBytes: 4_767_987,
      minConfidence: 0.2,
    },

    /**
     * Birincil Belge Varlık & Kutu Dedektörü: YOLO11 Telefon Belge Dedektörü (11.0 MB)
     * Girdi: [1, 3, 960, 960] RGB Letterbox (pad=114) [0..1] -> Çıktı: [1, 5, N] (cx, cy, w, h, conf)
     * Beyaz/krem çarşaf veya masa örtüsü üzerinde bile boş zemini %100 eler ve kağıt sınırlarını kilitler.
     */
    yoloDocV1: {
      id: 'yolo-doc-v1-obb',
      url: 'https://huggingface.co/7rplus/pagescan-weights/resolve/main/yolo_doc_v1.onnx',
      inputSize: 960,
      expectedApproxBytes: 11_534_336,
      minConfidence: 0.32,
    },

    /**
     * Sayfa Yönü Sınıflandırıcı: PaddleOCR PP-LCNet_x1_0_doc_ori (6.79 MB)
     * Girdi: [1, 3, 224, 224] RGB ImageNet normalize -> Çıktı: [1, 4] ('0', '90', '180', '270')
     */
    docOrientation: {
      id: 'pp-lcnet-x1-0-doc-ori-v1',
      url: 'https://huggingface.co/PaddlePaddle/PP-LCNet_x1_0_doc_ori_onnx/resolve/main/inference.onnx',
      inputSize: 224,
      resizeShort: 256,
      expectedApproxBytes: 6_788_069,
      /**
       * Güven skoru bu eşiğin altındaysa (ör. el yazılı tablo veya kısa yazılı sayfa)
       * rastgele döndürmek yerine 0° bırakılır.
       */
      minConfidenceThreshold: 0.84,
      min180ConfidenceThreshold: 0.94,
    },
  },

  /**
   * Düşük çözünürlüklü (320x240) hareket durum makinesi ve video plato parametreleri.
   */
  motion: {
    sampleWidth: 320,
    sampleHeight: 240,
    pixelDiffThreshold: 20,
    /**
     * Canlı kamera için büyük hareket / el girişi veya yığından yaprak çekme eşikleri
     */
    motionTriggerGlobalScore: 10.5,
    motionTriggerCoreRatio: 0.065,
    singleSidedTriggerCoreRatio: 0.048,
    stableGlobalScoreMax: 5.0,
    stableCoreRatioMax: 0.022,
    settlingWindowMsDoubleSided: 400,
    settlingWindowMsSingleSided: 300,
    maxCandidateFrames: 14,
    minCandidateSharpness: 18,
    /**
     * Yerel video taraması için Deterministik Durağan Plato (Plateau) parametreleri:
     * 10 FPS'te her kare gerçekten decode edilir; el köşeden çekildikten sonraki en net kare seçilir.
     */
    videoScanSampleFps: 10,
    plateauStillGlobalMax: 4.5,
    plateauStillActiveRatioMax: 0.022,
    plateauStillCoreRatioMax: 0.016,
    plateauMinFrames: 3,
    sheetTransitionCoreRatio: 0.075,
    sheetAnchorCoreChangedRatio: 0.095,
  },

  /**
   * Görüntü işleme, kalite ve SınavMatik AI sunucu optimizasyon sınırları.
   */
  image: {
    idealCameraWidth: 3840,
    idealCameraHeight: 2160,
    /**
     * Kaynak video karesi kırpma ÖNCESİNDE küçültülmez (4K 3840px'e kadar tam doğal çözünürlük korunur).
     * Kırpılmış ve perspektifi düzeltilmiş çıktı ise 720p/1080p videolarda bile yüksek okunabilirlik için
     * Bicubic Catmull-Rom + keskinleştirme ile en az 2200px uzun kenara (4K'da 3600px'e kadar) üretilir.
     */
    maxSourceCaptureEdgePx: 4096,
    minOutputLongEdgePx: 2400,
    maxProcessLongEdgePx: 3600,
    archivalJpegQuality: 0.96,
    sourceFrameJpegQuality: 0.95,
    /**
     * SınavMatik AI kuralı: Sunucuya gönderilecek düzeltilmiş sayfa kareleri
     * image/jpeg, kalite 0.88, maksimum uzun kenar 1800px olarak optimize edilir.
     */
    aiUploadJpegQuality: 0.88,
    aiUploadMaxLongEdgePx: 1800,
    previewMaxLongEdgePx: 1400,
    previewJpegQuality: 0.91,
    /**
     * Kenar kesilmelerini önlemek için tespit edilen 4 köşenin merkezden dışa genişletme oranları
     */
    edgeMarginRatios: {
      tight: 0.008,
      balanced: 0.025,
      wide: 0.048,
    },
    /**
     * Boş sayfa tespiti için minimum mürekkep/yazı yoğunluğu eşiği
     */
    blankPageInkRatioThreshold: 0.0045,
    /**
     * El gölgesi koruması: Yalnızca kağıt yerinden hiç oynamadığında ve mürekkep imzası
     * neredeyse özdeş olduğunda tekrar kabul edilir (aynı yazılı şablonunu kullanan farklı
     * öğrencilerin kağıtlarını ASLA mükerrer saymaz!).
     */
    exactDuplicateSimilarityThreshold: 0.988,
  },

  defaultSettings: {
    scanMode: 'auto',
    skipBlankPages: false,
    enhancePages: true,
    autoOrientation: true,
    cornerDetectorProfile: 'docaligner-lcnet100',
    edgeMarginPreset: 'balanced',
  } satisfies ScannerPipelineSettings,
} as const;
