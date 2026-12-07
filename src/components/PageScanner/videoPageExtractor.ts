import { PAGE_SCANNER_CONFIG } from './config';
import {
  InlineScannerWorkerHost,
  WORKER_PIPELINE_REVISION,
} from './inlineWorkerFactory';
import { fetchAndCacheModel } from './modelCache';
import {
  decodeMp4Deterministically,
  drawNativeQuadStrips,
  drawRotatedVideoFrame,
  probeMp4ForWebCodecs,
} from './mp4WebCodecsDecoder';
import { StorageAdapter } from './storageAdapter';
import type {
  ExtractedPageItem,
  LiveCameraCapabilities,
  LiveCapturePhase,
  LiveFramingGuidance,
  ModelCacheBackendType,
  ModelLoadStatus,
  MotionState,
  MotionTelemetry,
  OrientationAngle,
  PageQuad,
  PageSideLabel,
  ScannerPipelineSettings,
  ScanPageMode,
} from './types';
import {
  buildInkMap160x224,
  computeCoarseGrid32x24,
  computeCoarseMotionMetrics,
  computeHighResFocusScore,
  computeLaplacianVariance,
  computeNativeQuadStripsFocusScore,
  computeQuadInkMap48FromSample,
  computeSpatialQuadFocusScore,
  computeStrokeSimilarity,
  detectCornersGeometricFallback,
  detectGalleryPreviewCorners,
  detectLiveInteriorHandObstruction,
  evaluateFrameSuitability,
  evaluateGalleryFrameSuitability,
  evaluateLiveFramingGuidance,
  expandQuadOutward,
  isGalleryWarpedNonPaperSurface,
  isSamePhysicalSheetAligned,
  isSamePhysicalSheetPatch160,
  MotionStateMachine,
  rgbaToGrayscale,
  verifyWarpedPaperSurface,
  VISION_PIPELINE_REVISION,
} from './visionPipeline';

export const SCANNER_ENGINE_REVISION = `${WORKER_PIPELINE_REVISION}|${VISION_PIPELINE_REVISION}|det-v18-gallery-sharp-hand-nodrift`;

export interface VideoScanProgress {
  currentTimeSec: number;
  durationSec: number;
  percent: number;
  capturedPages: number;
}

export interface ExtractorCallbacks {
  onPagesUpdated: (pages: ExtractedPageItem[]) => void;
  onTelemetryUpdated: (telemetry: MotionTelemetry) => void;
  onModelStatusUpdated: (status: ModelLoadStatus) => void;
  onVideoProgress?: (progress: VideoScanProgress) => void;
  onError?: (message: string) => void;
}

interface PlateauCandidateMeta {
  sharpnessScore: number;
  qualityScore: number;
  handPenalty: number;
  contrastDelta: number;
  sourceTimestampSec: number;
  sampleCoarse: Float32Array;
  quadInkMap48?: number[];
}

interface ActiveVideoPlateau {
  startSec: number;
  lastStillSec: number;
  stillFrameCount: number;
  emptySurfaceStreak: number;
  sawInterveningMotion: boolean;
  newSheetStillStreak: number;
  bestQualityScore: number;
  bestCandidate: PlateauCandidateMeta | null;
  backupQualityScore: number;
  backupCandidate: PlateauCandidateMeta | null;
}

interface QueuedPlateauExtraction {
  candidate: PlateauCandidateMeta;
  rgba: Uint8ClampedArray;
  width: number;
  height: number;
  stillFrameCount: number;
  sawEmptyBefore: boolean;
  backup?: {
    candidate: PlateauCandidateMeta;
    rgba: Uint8ClampedArray;
    width: number;
    height: number;
  } | null;
}

export class VideoPageExtractorEngine {
  private readonly storage: StorageAdapter;
  private readonly workerHost: InlineScannerWorkerHost;
  private readonly stateMachine: MotionStateMachine;
  private readonly callbacks: ExtractorCallbacks;

  private settings: ScannerPipelineSettings;
  private pages: ExtractedPageItem[] = [];
  private readonly pageQualityScores = new Map<string, number>();
  private lastCapturedSampleCoarse: Float32Array | null = null;
  private lastCapturedQualityScore = 0;

  private duplexNextSide: 'front' | 'back' = 'front';
  private duplexSheetCounter = 1;
  private skippedBlankCount = 0;
  private skippedDuplicateCount = 0;

  private mediaStream: MediaStream | null = null;
  private liveLoopRafId: number | null = null;
  private liveRunning = false;
  private isVideoScanActive = false;
  private workerBusy = false;
  private abortRequested = false;
  private initPromise: Promise<void> | null = null;

  private sampleCanvas: HTMLCanvasElement | null = null;
  private sampleCtx: CanvasRenderingContext2D | null = null;
  private focusCanvas: HTMLCanvasElement | null = null;
  private focusCtx: CanvasRenderingContext2D | null = null;
  private gpuFocusCanvas: HTMLCanvasElement | null = null;
  private gpuFocusCtx: CanvasRenderingContext2D | null = null;
  private fullCanvas: HTMLCanvasElement | null = null;
  private fullCtx: CanvasRenderingContext2D | null = null;
  private burstCanvases: HTMLCanvasElement[] = [];

  private liveCornersCache: PageQuad | null = null;
  private liveHasDocCache = false;

  private livePaused = false;
  private liveAiModelsLoaded = false;
  private livePhase: LiveCapturePhase = 'idle';
  private liveCornerDetectInFlight = false;
  private liveLastAiCornerMs = 0;
  private liveLastIdleTelemetryPhase: LiveCapturePhase | null = null;
  private liveSmoothedQuad: PageQuad | null = null;
  private liveFraming: LiveFramingGuidance | null = null;
  private liveLockStartMs: number | null = null;
  private liveLockProgress = 0;
  private liveLockStartQuad: PageQuad | null = null;
  private liveLockFocusHistory: number[] = [];
  private liveLockPeakFocus = 0;
  private liveBurstInFlight = false;
  private liveBurstCount = 0;
  private readonly liveBurstTotal = 3;
  private liveFrozenPreviewUrl: string | null = null;
  private liveLastSharpness = 0;
  private liveLastMotionDiff = 0;
  private liveLastMotionRatio = 0;
  private livePrevCoarse: Float32Array | null = null;
  private liveAwaitingNextInkMap48: number[] | null = null;
  private liveAwaitingAnchorQuad: PageQuad | null = null;
  private liveAwaitingReason: 'confirmed' | 'duplicate' = 'confirmed';
  private liveAwaitingDiffStreak = 0;
  private liveAwaitingEmptyStreak = 0;
  private liveLastCaptureNotice: string | null = null;
  private liveNoticeUntilMs = 0;
  private liveLastCaptureTsMs = 0;
  private livePendingReviewPageId: string | null = null;
  private liveAutoCaptureEnabled = true;
  private liveCooldownUntilMs = 0;
  private liveMissedQuadStreak = 0;
  private liveCameraCapabilities: LiveCameraCapabilities | null = null;

  private videoTelemetryOverride: {
    state: MotionState;
    globalDiffScore: number;
    coreMotionRatio: number;
    sharpnessScore: number;
    candidatePoolCount: number;
    settlingProgress: number;
  } | null = null;

  constructor(
    callbacks: ExtractorCallbacks,
    initialSettings?: Partial<ScannerPipelineSettings>
  ) {
    this.callbacks = callbacks;
    this.settings = {
      ...PAGE_SCANNER_CONFIG.defaultSettings,
      ...initialSettings,
    };
    this.storage = new StorageAdapter();
    this.workerHost = new InlineScannerWorkerHost();
    this.stateMachine = new MotionStateMachine();
  }

  public getStorageAdapter(): StorageAdapter {
    return this.storage;
  }

  public getSettings(): ScannerPipelineSettings {
    return { ...this.settings };
  }

  public updateSettings(partial: Partial<ScannerPipelineSettings>): void {
    const prevMode = this.settings.scanMode;
    this.settings = { ...this.settings, ...partial };
    if (partial.scanMode && partial.scanMode !== prevMode) {
      this.relabelPagesInPlace();
      this.callbacks.onPagesUpdated([...this.pages]);
    }
  }

  public getPages(): ExtractedPageItem[] {
    return [...this.pages];
  }

  /**
   * Depolamayı ve uzak .onnx modellerini (YOLO11 Belge Kilit + DocAligner BGR 4-Köşe + Yön)
   * Cache API / IndexedDB yedekli olarak hazırlar, ardından Inline Blob Worker'ı başlatır.
   */
  public initialize(): Promise<void> {
    const p = this.doInitialize();
    this.initPromise = p;
    return p;
  }

  private async doInitialize(): Promise<void> {
    await this.storage.init();

    const profile = this.settings.cornerDetectorProfile;
    this.callbacks.onModelStatusUpdated({
      ready: false,
      loading: true,
      cornerModelLoaded: false,
      orientationModelLoaded: false,
      executionProvider: 'geometric-only',
      crossOriginIsolated: Boolean(globalThis.crossOriginIsolated),
      cacheBackend: 'none',
      downloadProgressPct: 5,
      statusMessage: 'Yapay zeka modelleri önbellekten kontrol ediliyor...',
    });

    let cornerBuf: ArrayBuffer | null = null;
    let yoloBuf: ArrayBuffer | null = null;
    let oriBuf: ArrayBuffer | null = null;
    let cacheBackend: ModelCacheBackendType = 'none';

    if (profile !== 'geometric-only') {
      const docAlignerCfg = PAGE_SCANNER_CONFIG.models.docAlignerCorner;
      const yoloCfg = PAGE_SCANNER_CONFIG.models.yoloDocV1;
      const oriCfg = PAGE_SCANNER_CONFIG.models.docOrientation;

      let loadedDoc = 0;
      let totalDoc: number = docAlignerCfg.expectedApproxBytes;
      let loadedYolo = 0;
      let totalYolo: number = yoloCfg.expectedApproxBytes;
      let loadedOri = 0;
      let totalOri: number = oriCfg.expectedApproxBytes;

      const reportProgress = () => {
        const pct = Math.min(
          95,
          Math.round(
            ((loadedDoc + loadedYolo + loadedOri) /
              Math.max(1, totalDoc + totalYolo + totalOri)) *
              100
          )
        );
        this.callbacks.onModelStatusUpdated({
          ready: false,
          loading: true,
          cornerModelLoaded: false,
          orientationModelLoaded: false,
          executionProvider: 'geometric-only',
          crossOriginIsolated: Boolean(globalThis.crossOriginIsolated),
          cacheBackend,
          downloadProgressPct: pct,
          statusMessage: `ONNX modelleri hazırlanıyor (%${pct})...`,
        });
      };

      const [docRes, yoloRes, oriRes] = await Promise.allSettled([
        fetchAndCacheModel(
          docAlignerCfg.id,
          docAlignerCfg.url,
          docAlignerCfg.expectedApproxBytes,
          (l, t) => {
            loadedDoc = l;
            totalDoc = t;
            reportProgress();
          }
        ),
        fetchAndCacheModel(
          yoloCfg.id,
          yoloCfg.url,
          yoloCfg.expectedApproxBytes,
          (l, t) => {
            loadedYolo = l;
            totalYolo = t;
            reportProgress();
          }
        ),
        fetchAndCacheModel(
          oriCfg.id,
          oriCfg.url,
          oriCfg.expectedApproxBytes,
          (l, t) => {
            loadedOri = l;
            totalOri = t;
            reportProgress();
          }
        ),
      ]);

      if (docRes.status === 'fulfilled') {
        cornerBuf = docRes.value.buffer;
        cacheBackend = docRes.value.backend;
      }
      if (yoloRes.status === 'fulfilled') {
        yoloBuf = yoloRes.value.buffer;
        if (cacheBackend === 'none') {
          cacheBackend = yoloRes.value.backend;
        }
      }
      if (oriRes.status === 'fulfilled') {
        oriBuf = oriRes.value.buffer;
        if (cacheBackend === 'none') {
          cacheBackend = oriRes.value.backend;
        }
      }
    }

    const workerStatus = await this.workerHost.initialize({
      ortCdnPrimary: PAGE_SCANNER_CONFIG.ortCdn.primaryBaseUrl,
      ortCdnFallback: PAGE_SCANNER_CONFIG.ortCdn.fallbackBaseUrl,
      cornerModelBuffer: cornerBuf,
      yoloModelBuffer: yoloBuf,
      cornerProfile: profile,
      orientationModelBuffer: oriBuf,
      orientationConfidenceThreshold:
        PAGE_SCANNER_CONFIG.models.docOrientation.minConfidenceThreshold,
    });

    const modeDesc =
      workerStatus.executionProvider === 'webgpu'
        ? 'WebGPU Hızlandırmalı'
        : workerStatus.executionProvider === 'wasm-mt'
          ? 'Çok Çekirdekli WASM SIMD'
          : workerStatus.executionProvider === 'wasm-st'
            ? 'Tek Çekirdekli WASM SIMD (Iframe Uyumlu)'
            : 'Saf Geometrik Kontur Modu';

    this.liveAiModelsLoaded = Boolean(workerStatus.cornerModelLoaded);

    this.callbacks.onModelStatusUpdated({
      ready: true,
      loading: false,
      cornerModelLoaded: workerStatus.cornerModelLoaded,
      orientationModelLoaded: workerStatus.orientationModelLoaded,
      executionProvider: workerStatus.executionProvider,
      crossOriginIsolated: workerStatus.crossOriginIsolated,
      cacheBackend,
      downloadProgressPct: 100,
      statusMessage: `Hazır • ${modeDesc}`,
    });
  }

  /**
   * Canlı AI Kamera Akışını başlatır (mobil uyumlu, kademeli yüksek çözünürlük,
   * gerçek zamanlı kenar boşluğu simetri denetimi ve otomatik 5-kare seri çekim).
   */
  public async startLiveCamera(videoEl: HTMLVideoElement): Promise<void> {
    this.stopLiveCamera();
    this.videoTelemetryOverride = null;

    if (typeof globalThis.isSecureContext === 'boolean' && !globalThis.isSecureContext) {
      const host = globalThis.location?.hostname || 'bilgisayar-ip';
      throw new Error(
        `Canlı kamera güvenlik nedeniyle yalnızca HTTPS bağlantıda açılır (şu an güvensiz HTTP bağlantıdasınız). Telefonda https://${host}:5443 adresini açın veya "Galeriden Video Seç" sekmesini kullanın.`
      );
    }

    if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== 'function') {
      const inIframe =
        typeof globalThis.window !== 'undefined' && globalThis.window.self !== globalThis.window.top;
      throw new Error(
        inIframe
          ? 'Bu iframe ortamında kamera izni ("camera" Permissions-Policy) kısıtlı. Sayfayı yeni sekmede HTTPS üzerinden açın veya "Galeriden Video Seç" modunu kullanın.'
          : 'Bu tarayıcıda canlı kamera API desteği bulunamadı. Güncel Chrome veya Safari ile HTTPS adresinden açın.'
      );
    }

    const constraintChain: MediaStreamConstraints[] = [
      {
        video: {
          facingMode: { ideal: 'environment' },
          width: { ideal: 2560, min: 1280 },
          height: { ideal: 1440, min: 720 },
          frameRate: { ideal: 30 },
        },
        audio: false,
      },
      {
        video: {
          facingMode: { ideal: 'environment' },
          width: { ideal: 1920, min: 1280 },
          height: { ideal: 1080, min: 720 },
          frameRate: { ideal: 30 },
        },
        audio: false,
      },
      {
        video: {
          facingMode: { ideal: 'environment' },
          width: { ideal: 1920 },
          height: { ideal: 1080 },
        },
        audio: false,
      },
      {
        video: {
          facingMode: { ideal: 'environment' },
          width: { ideal: 1280 },
          height: { ideal: 720 },
        },
        audio: false,
      },
      {
        video: { facingMode: { ideal: 'environment' } },
        audio: false,
      },
      {
        video: true,
        audio: false,
      },
    ];

    let stream: MediaStream | null = null;
    let lastErr: unknown = null;
    for (const constraints of constraintChain) {
      try {
        stream = await navigator.mediaDevices.getUserMedia(constraints);
        break;
      } catch (err) {
        lastErr = err;
        const errName = err instanceof DOMException ? err.name : '';
        if (errName === 'NotAllowedError' || errName === 'PermissionDeniedError' || errName === 'SecurityError') {
          break;
        }
      }
    }

    if (!stream) {
      const errName = lastErr instanceof DOMException ? lastErr.name : '';
      if (errName === 'NotAllowedError' || errName === 'PermissionDeniedError') {
        throw new Error(
          'Kamera izni reddedildi. Tarayıcı adres çubuğundaki kilit/kamera simgesinden bu siteye kamera izni verip tekrar deneyin.'
        );
      }
      if (errName === 'NotFoundError' || errName === 'DevicesNotFoundError') {
        throw new Error('Cihazda kullanılabilir arka veya ön kamera bulunamadı.');
      }
      if (errName === 'NotReadableError' || errName === 'TrackStartError') {
        throw new Error(
          'Kamera şu anda başka bir uygulama veya sekme tarafından kullanılıyor. Diğer kamera uygulamalarını kapatıp tekrar deneyin.'
        );
      }
      throw new Error(
        lastErr instanceof Error
          ? `Kamera başlatılamadı: ${lastErr.message}`
          : 'Kamera akışı başlatılamadı.'
      );
    }

    const videoTrack = stream.getVideoTracks()[0];
    let hasTorch = false;
    let facingMode = 'environment';
    if (videoTrack) {
      if (typeof videoTrack.getCapabilities === 'function') {
        try {
          const caps = videoTrack.getCapabilities() as Record<string, unknown>;
          hasTorch = Boolean(caps.torch);
          if (Array.isArray(caps.focusMode) && caps.focusMode.includes('continuous')) {
            await videoTrack.applyConstraints({
              advanced: [{ focusMode: 'continuous' } as MediaTrackConstraintSet],
            });
          }
        } catch {
          // Desteklenmeyen odak/fener kısıtlarını yoksay
        }
      }
      if (typeof videoTrack.getSettings === 'function') {
        const ts = videoTrack.getSettings();
        if (ts.facingMode) facingMode = ts.facingMode;
      }
    }

    this.mediaStream = stream;
    videoEl.srcObject = stream;
    videoEl.muted = true;
    videoEl.playsInline = true;
    videoEl.setAttribute('playsinline', 'true');
    videoEl.setAttribute('muted', 'true');
    await videoEl.play();

    const actualSettings = videoTrack?.getSettings?.();
    this.liveCameraCapabilities = {
      hasTorch,
      torchOn: false,
      resolutionWidth: videoEl.videoWidth || actualSettings?.width || 0,
      resolutionHeight: videoEl.videoHeight || actualSettings?.height || 0,
      cameraPaused: false,
      facingMode,
    };

    this.stateMachine.reset();
    this.liveRunning = true;
    this.livePaused = false;
    this.workerBusy = false;
    this.livePhase = 'searching';
    this.liveCornerDetectInFlight = false;
    this.liveLastAiCornerMs = 0;
    this.liveLastIdleTelemetryPhase = null;
    this.liveSmoothedQuad = null;
    this.liveFraming = evaluateLiveFramingGuidance(null, 0, 0);
    this.liveLockStartMs = null;
    this.liveLockProgress = 0;
    this.liveLockStartQuad = null;
    this.liveLockFocusHistory = [];
    this.liveLockPeakFocus = 0;
    this.liveBurstInFlight = false;
    this.liveBurstCount = 0;
    this.liveFrozenPreviewUrl = null;
    this.livePrevCoarse = null;
    this.liveAwaitingNextInkMap48 = null;
    this.liveAwaitingAnchorQuad = null;
    this.liveAwaitingReason = 'confirmed';
    this.liveAwaitingDiffStreak = 0;
    this.liveAwaitingEmptyStreak = 0;
    this.livePendingReviewPageId = null;
    this.liveCooldownUntilMs = performance.now() + 500;
    this.liveMissedQuadStreak = 0;
    this.liveLastCaptureNotice =
      this.pages.length > 0
        ? `Kaldığınız yerden devam (${this.pages.length} sayfa hazır) — Sıradaki kağıdı yerleştirin`
        : null;
    this.liveNoticeUntilMs = this.pages.length > 0 ? performance.now() + 3500 : 0;

    let lastStepTime = 0;
    const minIntervalMs = 115;

    const tick = (nowMs: number) => {
      if (!this.liveRunning) return;
      this.liveLoopRafId = globalThis.requestAnimationFrame(tick);

      if (nowMs - lastStepTime < minIntervalMs) return;
      lastStepTime = nowMs;

      if (videoEl.readyState < 2 || videoEl.videoWidth === 0 || videoEl.videoHeight === 0) {
        return;
      }

      if (
        this.liveCameraCapabilities &&
        (this.liveCameraCapabilities.resolutionWidth !== videoEl.videoWidth ||
          this.liveCameraCapabilities.resolutionHeight !== videoEl.videoHeight)
      ) {
        this.liveCameraCapabilities = {
          ...this.liveCameraCapabilities,
          resolutionWidth: videoEl.videoWidth,
          resolutionHeight: videoEl.videoHeight,
        };
      }

      // Kullanıcı çekilen fotoğrafı tam ekranda onaylıyorken ('Tamam' / 'Yeniden Çek') kamera analizi tamamen durur
      // ve gereksiz React yeniden çizimleri önlenir (akıcı zoom/pan için).
      if (this.livePendingReviewPageId || this.livePhase === 'reviewing') {
        if (this.livePhase !== 'reviewing' || this.liveLastIdleTelemetryPhase !== 'reviewing') {
          this.livePhase = 'reviewing';
          this.liveLastIdleTelemetryPhase = 'reviewing';
          this.emitTelemetry();
        }
        return;
      }

      if (this.livePaused) {
        if (this.livePhase !== 'paused' || this.liveLastIdleTelemetryPhase !== 'paused') {
          this.livePhase = 'paused';
          this.liveLastIdleTelemetryPhase = 'paused';
          this.emitTelemetry();
        }
        return;
      }

      if (this.liveBurstInFlight) {
        return;
      }

      this.liveLastIdleTelemetryPhase = null;

      // KRİTİK: İki aşamalı GPU->CPU 480px en-boy oranı korumalı örnekleyici (eski kararlı 480px AI çözünürlüğü + GPU hızı!)
      const sample = this.sampleAnalysisFrame(videoEl, undefined, undefined, 480);
      if (!sample) return;

      const curCoarse = computeCoarseGrid32x24(sample.gray, sample.width, sample.height);
      let meanDiff = 0;
      let coreRatio = 0;
      if (this.livePrevCoarse) {
        const m = computeCoarseMotionMetrics(curCoarse, this.livePrevCoarse);
        meanDiff = m.coarseMeanDiff;
        coreRatio = m.coarseCoreActiveRatio;
      }
      this.livePrevCoarse = curCoarse;
      this.liveLastMotionDiff = meanDiff;
      this.liveLastMotionRatio = coreRatio;
      this.liveLastSharpness = computeLaplacianVariance(sample.gray, sample.width, sample.height);

      // Asenkron Tam YOLO11 + DocAligner AI Köşe Tespiti (ayrı Worker iş parçacığında, UI'ı bloklamadan %100 kesin!)
      if (!this.liveCornerDetectInFlight && !this.workerBusy && nowMs - this.liveLastAiCornerMs >= 160) {
        this.liveCornerDetectInFlight = true;
        this.liveLastAiCornerMs = nowMs;
        const copy = new Uint8ClampedArray(sample.rgba);
        void this.workerHost
          .detectCornersOnly(copy.buffer as ArrayBuffer, sample.width, sample.height)
          .then((det) => {
            if (!this.liveRunning || this.livePendingReviewPageId) return;
            this.updateLiveQuadCache(det.hasDocument, det.cornersNormalized);
          })
          .catch(() => {
            // Hata olursa geometrik yedek aktif kalır
          })
          .finally(() => {
            this.liveCornerDetectInFlight = false;
          });
      }

      // KRİTİK: ONNX AI modelleri (YOLO11 + DocAligner) yüklüyse ana iş parçacığında geometrik yedeği ASLA çalıştırma!
      // Aksi hâlde AI "kağıt yok" dediğinde geometrik yedek boş beyaz masa/çarşafı sahte mavi kağıt olarak boyar!
      if (!this.liveAiModelsLoaded && !this.liveCornerDetectInFlight) {
        const previewGeo = detectCornersGeometricFallback(
          sample.rgba,
          sample.width,
          sample.height
        );
        if (previewGeo.hasDocument) {
          this.updateLiveQuadCache(true, previewGeo.cornersNormalized);
        } else {
          this.updateLiveQuadCache(false, null);
        }
      }

      const activeQuad = this.liveHasDocCache ? this.liveSmoothedQuad : null;
      let handPenalty = 1.0;
      if (activeQuad) {
        const hasRealInteriorHand = detectLiveInteriorHandObstruction(
          sample.rgba,
          sample.width,
          sample.height,
          activeQuad
        );
        handPenalty = hasRealInteriorHand ? 0.5 : 1.0;
      }

      this.liveFraming = evaluateLiveFramingGuidance(
        activeQuad,
        videoEl.videoWidth,
        videoEl.videoHeight,
        { handPenalty }
      );

      if (
        this.livePhase === 'searching' &&
        this.liveLastCaptureNotice &&
        this.liveNoticeUntilMs > 0 &&
        nowMs >= this.liveNoticeUntilMs
      ) {
        this.liveLastCaptureNotice = null;
        this.liveNoticeUntilMs = 0;
      }

      // Onay ('Tamam') veya 'Yeniden Çek' sonrası kısa yerleşim beklemesi
      if (nowMs < this.liveCooldownUntilMs) {
        this.liveLockStartMs = null;
        this.liveLockStartQuad = null;
        this.liveLockFocusHistory = [];
        this.liveLockPeakFocus = 0;
        this.liveLockProgress = 0;
        this.emitTelemetry();
        return;
      }

      // Aynı kağıdı tekrar yakalamayı önleyen "Yeni Sınav Kağıdını Yerleştirin" kilidi
      if (this.livePhase === 'awaiting-next') {
        const bigMotion = meanDiff >= 11.5 && coreRatio >= 0.22;
        if (bigMotion) {
          this.liveAwaitingEmptyStreak = 0;
          this.liveAwaitingDiffStreak = 0;
          this.livePhase = 'searching';
          this.liveLastCaptureNotice = null;
        } else if (!activeQuad) {
          this.liveAwaitingEmptyStreak++;
          this.liveAwaitingDiffStreak = 0;
          if (this.liveAwaitingEmptyStreak >= 4) {
            this.livePhase = 'searching';
            this.liveLastCaptureNotice = null;
          }
        } else {
          this.liveAwaitingEmptyStreak = 0;
          // Yalnızca "Tamam" sonrası kilit modunda (trİpod üzerinde onay ekranındayken yeni kağıt konduysa)
          // yakalama anındaki sabit dörtgenle (köşe titreme aliasing'i olmadan) yeni kağıt algılaması yap;
          // "Bu kağıt zaten onaylanmış" mükerrer kilidinde ise kağıt fiziksel olarak hareket etmeden veya
          // kaldırılmadan kilidi ASLA kırma (sonsuz yeniden çekim döngüsünü %100 önler!).
          if (
            this.liveAwaitingReason === 'confirmed' &&
            this.liveAwaitingNextInkMap48
          ) {
            const sampleQuad = this.liveAwaitingAnchorQuad ?? activeQuad;
            const curMap48 = computeQuadInkMap48FromSample(
              sample.gray,
              sample.width,
              sample.height,
              sampleQuad
            );
            const stillSame = isSamePhysicalSheetAligned(
              curMap48,
              this.liveAwaitingNextInkMap48,
              false,
              true
            );
            if (!stillSame) {
              this.liveAwaitingDiffStreak++;
              if (this.liveAwaitingDiffStreak >= 4) {
                this.livePhase = 'searching';
                this.liveLastCaptureNotice = null;
                this.liveAwaitingDiffStreak = 0;
              }
            } else {
              this.liveAwaitingDiffStreak = 0;
            }
          }
        }
        this.emitTelemetry();
        return;
      }

      // Yeşil Mükemmel Kadraj Kilidi -> Mobil kamera otomatik odağının (CAF) tam oturması için
      // 1050 ms sıkı durağanlık + odak kararlılığı (AF convergence) + köşe kayma koruması sonrası 3-kare seri çekim!
      const LIVE_LOCK_BASE_MS = 1050;
      const LIVE_LOCK_AF_MAX_MS = 1650;
      const isSteady = meanDiff <= 2.6 && coreRatio <= 0.05;
      let quadDrifted = false;
      if (activeQuad && this.liveLockStartQuad) {
        for (let ci = 0; ci < 4; ci++) {
          const dx = Math.abs(activeQuad[ci]!.x - this.liveLockStartQuad[ci]!.x);
          const dy = Math.abs(activeQuad[ci]!.y - this.liveLockStartQuad[ci]!.y);
          if (dx > 0.026 || dy > 0.026) {
            quadDrifted = true;
            break;
          }
        }
      }

      if (
        this.liveAutoCaptureEnabled &&
        this.liveFraming.isOptimal &&
        Boolean(activeQuad) &&
        isSteady &&
        !quadDrifted &&
        !this.workerBusy
      ) {
        this.livePhase = 'locking';
        if (this.liveLockStartMs === null) {
          this.liveLockStartMs = nowMs;
          this.liveLockStartQuad = activeQuad;
          this.liveLockFocusHistory = [];
          this.liveLockPeakFocus = 0;
        }

        // Kağıt içi odak keskinliğinin oturmasını takip et (lens hala netleştiriyorsa erken çekimi tut)
        const lockSpatial = computeSpatialQuadFocusScore(
          sample.rgba,
          sample.width,
          sample.height,
          activeQuad!
        );
        const curFocus =
          lockSpatial.compositeScore > 0
            ? lockSpatial.compositeScore * 100
            : this.liveLastSharpness;
        if (curFocus > 0) {
          this.liveLockFocusHistory.push(curFocus);
          if (this.liveLockFocusHistory.length > 5) {
            this.liveLockFocusHistory.shift();
          }
          if (curFocus > this.liveLockPeakFocus) {
            this.liveLockPeakFocus = curFocus;
          } else if (
            this.liveLockPeakFocus > 0 &&
            curFocus < this.liveLockPeakFocus * 0.78 &&
            nowMs - this.liveLockStartMs < LIVE_LOCK_AF_MAX_MS - 300
          ) {
            // Odak anlık bozulduysa (lens yeniden odaklanıyor) zamanlayıcıyı hafifçe geri çek
            this.liveLockStartMs = Math.max(this.liveLockStartMs, nowMs - 450);
          }
        }

        const elapsedMs = nowMs - this.liveLockStartMs;
        let afStillSettling = false;
        const fhLen = this.liveLockFocusHistory.length;
        if (fhLen >= 3) {
          const fLatest = this.liveLockFocusHistory[fhLen - 1]!;
          const fPrev1 = this.liveLockFocusHistory[fhLen - 2]!;
          const fPrev2 = this.liveLockFocusHistory[fhLen - 3]!;
          const climbingFast = fPrev2 > 0 && fLatest > fPrev2 * 1.1;
          const oscillating =
            fPrev1 > 0 && Math.abs(fLatest - fPrev1) / fPrev1 > 0.14;
          afStillSettling = climbingFast || oscillating;
        }

        if (elapsedMs < LIVE_LOCK_BASE_MS) {
          this.liveLockProgress = Math.min(0.92, (elapsedMs / LIVE_LOCK_BASE_MS) * 0.92);
        } else if (afStillSettling && elapsedMs < LIVE_LOCK_AF_MAX_MS) {
          // Odak hâlâ netleşiyorsa +600 ms'ye kadar bekleyip netliğin oturmasını sağla
          this.liveLockProgress = Math.min(
            0.96,
            0.92 + ((elapsedMs - LIVE_LOCK_BASE_MS) / (LIVE_LOCK_AF_MAX_MS - LIVE_LOCK_BASE_MS)) * 0.04
          );
        } else {
          this.liveLockStartMs = null;
          this.liveLockStartQuad = null;
          this.liveLockFocusHistory = [];
          this.liveLockPeakFocus = 0;
          this.liveLockProgress = 1;
          void this.executeLiveBurstCapture(videoEl, false);
        }
      } else {
        this.livePhase = 'searching';
        this.liveLockStartMs = null;
        this.liveLockStartQuad = null;
        this.liveLockFocusHistory = [];
        this.liveLockPeakFocus = 0;
        this.liveLockProgress = 0;
      }

      this.emitTelemetry();
    };

    this.liveLoopRafId = globalThis.requestAnimationFrame(tick);
  }

  private updateLiveQuadCache(hasDoc: boolean, nextQuad: PageQuad | null): void {
    if (!hasDoc || !nextQuad) {
      this.liveMissedQuadStreak++;
      // Tek karelik odak dalgalanmasında mavi dörtgeni titretmemek için yalnızca 1 ardışık kaçırmaya kadar koru
      if (this.liveMissedQuadStreak < 2 && this.liveSmoothedQuad) {
        return;
      }
      this.liveHasDocCache = false;
      this.liveCornersCache = null;
      this.liveSmoothedQuad = null;
      return;
    }
    this.liveMissedQuadStreak = 0;
    this.liveHasDocCache = true;
    if (!this.liveSmoothedQuad) {
      this.liveSmoothedQuad = nextQuad;
      this.liveCornersCache = nextQuad;
      return;
    }
    let maxCornerJump = 0;
    for (let i = 0; i < 4; i++) {
      const dx = Math.abs(nextQuad[i]!.x - this.liveSmoothedQuad[i]!.x);
      const dy = Math.abs(nextQuad[i]!.y - this.liveSmoothedQuad[i]!.y);
      if (dx > maxCornerJump) maxCornerJump = dx;
      if (dy > maxCornerJump) maxCornerJump = dy;
    }
    if (maxCornerJump > 0.14) {
      this.liveSmoothedQuad = nextQuad;
    } else {
      const alpha = 0.48;
      this.liveSmoothedQuad = [
        {
          x: this.liveSmoothedQuad[0].x * (1 - alpha) + nextQuad[0].x * alpha,
          y: this.liveSmoothedQuad[0].y * (1 - alpha) + nextQuad[0].y * alpha,
        },
        {
          x: this.liveSmoothedQuad[1].x * (1 - alpha) + nextQuad[1].x * alpha,
          y: this.liveSmoothedQuad[1].y * (1 - alpha) + nextQuad[1].y * alpha,
        },
        {
          x: this.liveSmoothedQuad[2].x * (1 - alpha) + nextQuad[2].x * alpha,
          y: this.liveSmoothedQuad[2].y * (1 - alpha) + nextQuad[2].y * alpha,
        },
        {
          x: this.liveSmoothedQuad[3].x * (1 - alpha) + nextQuad[3].x * alpha,
          y: this.liveSmoothedQuad[3].y * (1 - alpha) + nextQuad[3].y * alpha,
        },
      ];
    }
    this.liveCornersCache = this.liveSmoothedQuad;
  }

  /**
   * Kadraj yeşil onaylandığında veya manuel çekime basıldığında hızlı 3 kare GPU-destekli seri fotoğraf yakalar.
   * 3. kare alındığı ANDA vizör dondurulur ve "Çekim Alındı — telefonu hareket ettirebilirsiniz" bildirimi verilir;
   * ardından en keskin TEK kare arka planda hızlıca düzleştirilip onay ekranına gönderilir.
   */
  private async executeLiveBurstCapture(
    videoEl: HTMLVideoElement,
    forceManual: boolean
  ): Promise<boolean> {
    if (this.liveBurstInFlight || this.workerBusy) return false;
    if (videoEl.videoWidth === 0 || videoEl.videoHeight === 0) return false;

    this.liveBurstInFlight = true;
    this.workerBusy = true;
    this.livePhase = 'bursting';
    this.liveBurstCount = 0;
    this.liveFrozenPreviewUrl = null;
    this.emitTelemetry();

    const vw = videoEl.videoWidth;
    const vh = videoEl.videoHeight;
    const maxLiveEdge = PAGE_SCANNER_CONFIG.image.maxSourceCaptureEdgePx;
    const capScale = Math.min(1, maxLiveEdge / Math.max(1, Math.max(vw, vh)));
    const cw = Math.max(64, Math.round(vw * capScale));
    const ch = Math.max(64, Math.round(vh * capScale));
    const totalBurst = this.liveBurstTotal;
    const maxBurstSlots = totalBurst + 1; // +1 opsiyonel geç-odak (late-AF) doğrulama karesi

    while (this.burstCanvases.length < maxBurstSlots) {
      this.burstCanvases.push(document.createElement('canvas'));
    }

    // 1:1 doğal çözünürlüklü üst/orta/alt GPU odak şeritleri (480px bulanıklık körlüğünü %100 önler, sadece ~5 ms sürer!)
    const STRIP_W = 720;
    const STRIP_H = 150;
    const gpuStripCanvas = document.createElement('canvas');
    gpuStripCanvas.width = STRIP_W;
    gpuStripCanvas.height = STRIP_H * 3;
    const gpuStripCtx = gpuStripCanvas.getContext('2d', { alpha: false });
    const stripCanvas = document.createElement('canvas');
    stripCanvas.width = STRIP_W;
    stripCanvas.height = STRIP_H * 3;
    const stripCtx = stripCanvas.getContext('2d', { willReadFrequently: true });

    interface LiveBurstCandidateMeta {
      canvasIdx: number;
      sharpnessScore: number;
      sourceTimestampSec: number;
      sampleCoarse: Float32Array;
      qualityScore: number;
      motionPenalty: number;
      quadInkMap48?: number[];
    }
    const burstState: { bestMeta: LiveBurstCandidateMeta | null } = {
      bestMeta: null,
    };

    let prevBurstCoarse: Float32Array | null = null;
    let steadyBurstFrames = 0;
    const frameSharpnessScores: number[] = [];

    try {
      const fallbackQuad: PageQuad = this.liveSmoothedQuad ?? [
        { x: 0.06, y: 0.06 },
        { x: 0.94, y: 0.06 },
        { x: 0.94, y: 0.94 },
        { x: 0.06, y: 0.94 },
      ];

      // Manuel deklanşöre dokunulduğunda oluşan kısa parmak darbesi titreşiminin sönmesi için 160 ms bekle:
      if (forceManual) {
        await new Promise<void>((r) => globalThis.setTimeout(r, 160));
      }

      const captureAndScoreSlot = (slotIdx: number): number => {
        const bCanvas = this.burstCanvases[slotIdx]!;
        if (bCanvas.width !== cw || bCanvas.height !== ch) {
          bCanvas.width = cw;
          bCanvas.height = ch;
        }
        const bCtx = bCanvas.getContext('2d', { willReadFrequently: true });
        if (!bCtx) return 0;

        // 1) Anlık donanım GPU tam-çözünürlük yakalama (~2 ms)
        bCtx.drawImage(videoEl, 0, 0, cw, ch);
        // 2) Gerçek 1:1 doğal piksel şerit netliği (üst/orta/alt yazı kenar keskinliği) + 480px el/hareket ölçümü
        let nativeSharpScore = 0;
        if (gpuStripCtx && stripCtx) {
          const okStrip = drawNativeQuadStrips(
            gpuStripCtx,
            bCanvas,
            0,
            fallbackQuad,
            STRIP_W,
            STRIP_H
          );
          if (okStrip) {
            stripCtx.drawImage(gpuStripCanvas, 0, 0);
            const sImg = stripCtx.getImageData(0, 0, STRIP_W, STRIP_H * 3);
            const nSp = computeNativeQuadStripsFocusScore(sImg.data, STRIP_W, STRIP_H);
            if (nSp.compositeScore > 0) {
              nativeSharpScore = nSp.compositeScore * 100;
            }
          }
        }
        const sample = this.sampleAnalysisFrame(bCanvas, cw, ch, 480);
        if (!sample) return 0;

        const curCoarse = computeCoarseGrid32x24(sample.gray, sample.width, sample.height);
        let motionPenalty = 1.0;
        if (prevBurstCoarse) {
          const bm = computeCoarseMotionMetrics(curCoarse, prevBurstCoarse);
          if (bm.coarseMeanDiff > 3.5 || bm.coarseCoreActiveRatio > 0.075) {
            motionPenalty = 0.35;
          } else {
            steadyBurstFrames++;
          }
        } else {
          steadyBurstFrames++;
        }
        prevBurstCoarse = curCoarse;

        const suit = evaluateFrameSuitability(
          sample.rgba,
          sample.width,
          sample.height,
          fallbackQuad,
          24
        );
        let sharpScore = nativeSharpScore;
        if (sharpScore <= 0) {
          const spatial = computeSpatialQuadFocusScore(
            sample.rgba,
            sample.width,
            sample.height,
            fallbackQuad
          );
          sharpScore =
            spatial.compositeScore > 0
              ? spatial.topScore * 0.45 + spatial.botScore * 0.30 + spatial.midScore * 0.25
              : computeLaplacianVariance(sample.gray, sample.width, sample.height);
        }
        const qual =
          sharpScore *
          suit.handPenalty *
          motionPenalty *
          (suit.isSeverelyClipped ? 0.1 : 1.0);

        if (!burstState.bestMeta || qual > burstState.bestMeta.qualityScore) {
          burstState.bestMeta = {
            canvasIdx: slotIdx,
            sharpnessScore: sharpScore,
            sourceTimestampSec: Math.round((Date.now() % 1000000) / 10) / 100,
            sampleCoarse: curCoarse,
            qualityScore: qual,
            motionPenalty,
            quadInkMap48: computeQuadInkMap48FromSample(
              sample.gray,
              sample.width,
              sample.height,
              fallbackQuad
            ),
          };
        }
        return sharpScore;
      };

      const interBurstDelayMs = forceManual ? 240 : 360;
      for (let i = 0; i < totalBurst; i++) {
        if (!this.liveRunning && !forceManual) break;
        const sc = captureAndScoreSlot(i);
        frameSharpnessScores.push(sc);
        this.liveBurstCount = i + 1;
        this.emitTelemetry();
        if (i < totalBurst - 1) {
          await new Promise<void>((r) => globalThis.setTimeout(r, interBurstDelayMs));
        }
      }

      // Geç-odak (Late-AF) Koruması: 3. kare 1. kareden >%18 daha keskin çıktıysa lens tam o anda netleşmiştir;
      // 260 ms sonra 1 ek doğrulama karesi alıp odak tepe noktasını kaçırmayı önle!
      if (
        !forceManual &&
        this.liveRunning &&
        frameSharpnessScores.length >= totalBurst &&
        frameSharpnessScores[0]! > 0 &&
        frameSharpnessScores[totalBurst - 1]! > frameSharpnessScores[0]! * 1.18
      ) {
        await new Promise<void>((r) => globalThis.setTimeout(r, 260));
        if (this.liveRunning) {
          captureAndScoreSlot(totalBurst);
        }
      }

      const bestMeta = burstState.bestMeta;
      // Otomatik çekim sırasında telefon sallandıysa veya kazanan kare hareketliyse bulanık çekim üretmeden iptal et!
      if (
        !bestMeta ||
        (!forceManual && (steadyBurstFrames < 2 || bestMeta.motionPenalty < 1.0))
      ) {
        this.livePrevCoarse = null;
        this.liveCooldownUntilMs = performance.now() + 700;
        this.livePhase = this.liveRunning ? 'searching' : 'idle';
        if (!forceManual) {
          this.liveLastCaptureNotice = 'Hareket algılandı — net çekim için telefonu sabit tutun';
          this.liveNoticeUntilMs = performance.now() + 2400;
        }
        this.emitTelemetry();
        return false;
      }

      const winningCanvas = this.burstCanvases[bestMeta.canvasIdx]!;
      const winningCtx = winningCanvas.getContext('2d', { willReadFrequently: true });
      if (!winningCtx) {
        this.livePhase = this.liveRunning ? 'searching' : 'idle';
        this.emitTelemetry();
        return false;
      }

      // KRİTİK UX: 3. kare tamamlandığı ANDA kamera çekimi %100 BİTTİ!
      // Vizörü hemen kazanan karede dondur, deklanşör sesi/flaşını şimdi çal ve
      // kullanıcıya "Telefonu hareket ettirebilirsiniz" mesajını anında göster!
      this.liveFrozenPreviewUrl = createQuickFrozenDataUrl(winningCanvas, cw, ch, 640);
      this.livePhase = 'processing';
      this.liveLastCaptureTsMs = Date.now();
      this.emitTelemetry();

      // Tarayıcının donmuş kareyi ve yeşil "Telefonu hareket ettirebilirsiniz" kartını
      // piksel okumadan önce ekrana çizmesi için 1 kare nefes ver:
      await new Promise<void>((r) => globalThis.requestAnimationFrame(() => r()));

      const winningImgData = winningCtx.getImageData(0, 0, cw, ch);
      const origBlobPromise = canvasToJpegBlob(
        winningCanvas,
        PAGE_SCANNER_CONFIG.image.sourceFrameJpegQuality
      );

      const bestCandidate = {
        rgba: winningImgData.data,
        width: cw,
        height: ch,
        sharpnessScore: bestMeta.sharpnessScore,
        sourceTimestampSec: bestMeta.sourceTimestampSec,
        sampleCoarse: bestMeta.sampleCoarse,
        qualityScore: bestMeta.qualityScore,
        quadInkMap48: bestMeta.quadInkMap48,
      };

      const prevCount = this.pages.length;
      const prevDup = this.skippedDuplicateCount;
      // KRİTİK: Asla [0.04..0.96] ham kamera karesine düşme!
      // Her zaman tam YOLO11 + ROI DocAligner kağıt ayıklaması ve tüm 5 kağıt/el koruyucusu çalışır!
      // Canlı kamerada `isLiveCamera: true` ile onaylı sayfaların üzerine yazma tamamen kapalıdır ve
      // mükerrer kontrolü yalnızca bir önceki onaylı sayfaya karşı tüm-20-yama sıkı el yazısı eşleşmesiyle yapılır!
      const ok = await this.handleCandidateCapture(bestCandidate, {
        forceManualCapture: forceManual,
        sawEmptySceneTransition: true,
        qualityScore: bestCandidate.qualityScore,
        preEncodedOrigBlobPromise: origBlobPromise,
        isLiveCamera: true,
      });

      if (ok && this.pages.length > prevCount) {
        const added = this.pages[this.pages.length - 1]!;
        this.liveAwaitingNextInkMap48 =
          bestCandidate.quadInkMap48 ?? added.denseInkMap48 ?? null;
        this.liveAwaitingAnchorQuad = [
          { ...fallbackQuad[0] },
          { ...fallbackQuad[1] },
          { ...fallbackQuad[2] },
          { ...fallbackQuad[3] },
        ];
        this.liveAwaitingReason = 'confirmed';
        this.liveAwaitingDiffStreak = 0;
        this.liveAwaitingEmptyStreak = 0;
        this.liveNoticeUntilMs = 0;
        // Çekimden sonra otomatik sıradakine GEÇMEZ; kullanıcı tam ekranda 'Tamam' veya 'Yeniden Çek' der!
        this.liveFrozenPreviewUrl = null;
        this.livePendingReviewPageId = added.id;
        this.livePhase = this.liveRunning ? 'reviewing' : 'idle';
        this.liveLastCaptureNotice = `${added.label} yakalandı — Onaylayın veya yeniden çekin`;
        this.emitTelemetry();
        return true;
      }

      if (this.skippedDuplicateCount > prevDup) {
        this.liveFrozenPreviewUrl = null;
        this.livePrevCoarse = null;
        this.liveAwaitingNextInkMap48 = bestCandidate.quadInkMap48 ?? null;
        this.liveAwaitingAnchorQuad = [
          { ...fallbackQuad[0] },
          { ...fallbackQuad[1] },
          { ...fallbackQuad[2] },
          { ...fallbackQuad[3] },
        ];
        this.liveAwaitingReason = 'duplicate';
        this.liveAwaitingDiffStreak = 0;
        this.liveAwaitingEmptyStreak = 0;
        this.liveCooldownUntilMs = performance.now() + 1400;
        this.livePhase = this.liveRunning ? 'awaiting-next' : 'idle';
        this.liveLastCaptureNotice =
          'Bu kağıt zaten onaylanmış — Yeni kağıt koyun veya alttan manuel çekin';
        this.liveNoticeUntilMs = 0;
        this.emitTelemetry();
        return false;
      }

      this.liveFrozenPreviewUrl = null;
      this.livePrevCoarse = null;
      this.liveCooldownUntilMs = performance.now() + 900;
      this.livePhase = this.liveRunning ? 'searching' : 'idle';
      this.liveLockStartMs = null;
      this.liveLockProgress = 0;
      this.liveLastCaptureNotice =
        'Kağıt net ayrıştırılamadı — 4 kenar görünür olsun ve tekrar deneyin';
      this.liveNoticeUntilMs = performance.now() + 2600;
      this.emitTelemetry();
      return false;
    } finally {
      gpuStripCanvas.width = 0;
      gpuStripCanvas.height = 0;
      stripCanvas.width = 0;
      stripCanvas.height = 0;
      this.liveBurstInFlight = false;
      this.workerBusy = false;
      this.livePrevCoarse = null;
      this.liveLockStartMs = null;
      this.liveLockStartQuad = null;
      this.liveLockFocusHistory = [];
      this.liveLockPeakFocus = 0;
      this.liveLockProgress = 0;
      this.liveFrozenPreviewUrl = null;
      this.emitTelemetry();
    }
  }

  /**
   * Tam ekran önizlemede kullanıcı "Tamam (Sonraki Kağıt)" dediğinde sayfayı kesinleştirir
   * ve aynı kağıdı tekrar çekmemek için kısa soğuma + yeni kağıt bekleme moduna geçer.
   */
  public confirmPendingLiveCapture(): void {
    this.livePendingReviewPageId = null;
    this.liveLastIdleTelemetryPhase = null;
    this.livePrevCoarse = null;
    this.liveAwaitingReason = 'confirmed';
    this.liveAwaitingDiffStreak = 0;
    this.liveAwaitingEmptyStreak = 0;
    this.liveLockStartMs = null;
    this.liveLockProgress = 0;
    this.liveNoticeUntilMs = 0;
    this.liveCooldownUntilMs = performance.now() + 1100;
    this.livePhase = this.liveRunning ? 'awaiting-next' : 'idle';
    this.liveLastCaptureNotice = 'Onaylandı ✓ Yeni sınav kağıdını yerleştirin';
    this.emitTelemetry();
  }

  /**
   * Tam ekran önizlemede kullanıcı "Yeniden Çek" dediğinde son çekilen sayfayı siler
   * ve aynı kağıdı hemen yeniden çekebilmek için duplikat kilidini sıfırlar.
   */
  public async rejectPendingLiveCapture(): Promise<void> {
    const pageId = this.livePendingReviewPageId;
    this.livePendingReviewPageId = null;
    this.liveLastIdleTelemetryPhase = null;
    if (pageId) {
      await this.deletePage(pageId);
    }
    this.livePrevCoarse = null;
    this.liveAwaitingNextInkMap48 = null;
    this.liveAwaitingAnchorQuad = null;
    this.liveAwaitingReason = 'confirmed';
    this.lastCapturedSampleCoarse = null;
    this.liveAwaitingDiffStreak = 0;
    this.liveAwaitingEmptyStreak = 0;
    this.liveLockStartMs = null;
    this.liveLockProgress = 0;
    this.liveCooldownUntilMs = performance.now() + 700;
    this.livePhase = this.liveRunning ? 'searching' : 'idle';
    this.liveLastCaptureNotice = 'Önceki çekim silindi — Kağıdı yeniden çekin';
    this.liveNoticeUntilMs = performance.now() + 2400;
    this.emitTelemetry();
  }

  public setLiveAutoCaptureEnabled(enabled: boolean): void {
    this.liveAutoCaptureEnabled = enabled;
    if (!enabled) {
      this.liveLockStartMs = null;
      this.liveLockProgress = 0;
      if (this.livePhase === 'locking') {
        this.livePhase = 'searching';
      }
    }
    this.emitTelemetry();
  }

  public pauseLiveCamera(): void {
    if (!this.liveRunning) return;
    this.livePaused = true;
    this.livePhase = 'paused';
    this.liveLockStartMs = null;
    this.liveLockProgress = 0;
    if (this.liveCameraCapabilities) {
      this.liveCameraCapabilities = {
        ...this.liveCameraCapabilities,
        cameraPaused: true,
      };
    }
    this.emitTelemetry();
  }

  public resumeLiveCamera(): void {
    if (!this.liveRunning) return;
    this.livePaused = false;
    this.liveLastIdleTelemetryPhase = null;
    this.livePrevCoarse = null;
    this.livePhase = 'searching';
    this.liveLockStartMs = null;
    this.liveLockProgress = 0;
    if (this.liveCameraCapabilities) {
      this.liveCameraCapabilities = {
        ...this.liveCameraCapabilities,
        cameraPaused: false,
      };
    }
    this.emitTelemetry();
  }

  public async setLiveCameraTorch(enabled: boolean): Promise<boolean> {
    const videoTrack = this.mediaStream?.getVideoTracks?.()[0];
    if (!videoTrack || typeof videoTrack.applyConstraints !== 'function') {
      return false;
    }
    try {
      await videoTrack.applyConstraints({
        advanced: [{ torch: enabled } as MediaTrackConstraintSet],
      });
      if (this.liveCameraCapabilities) {
        this.liveCameraCapabilities = {
          ...this.liveCameraCapabilities,
          torchOn: enabled,
        };
      }
      this.emitTelemetry();
      return true;
    } catch {
      return false;
    }
  }

  public stopLiveCamera(): void {
    this.liveRunning = false;
    this.livePaused = false;
    this.livePhase = 'idle';
    this.liveLastIdleTelemetryPhase = null;
    this.livePendingReviewPageId = null;
    this.liveFrozenPreviewUrl = null;
    this.liveFraming = null;
    this.liveLockStartMs = null;
    this.liveLockProgress = 0;
    this.liveLockStartQuad = null;
    this.liveLockFocusHistory = [];
    this.liveLockPeakFocus = 0;
    this.liveBurstInFlight = false;
    this.liveCameraCapabilities = null;
    if (this.liveLoopRafId !== null) {
      globalThis.cancelAnimationFrame(this.liveLoopRafId);
      this.liveLoopRafId = null;
    }
    if (this.mediaStream) {
      for (const track of this.mediaStream.getTracks()) {
        track.stop();
      }
      this.mediaStream = null;
    }
    this.releaseScratchCanvases();
    this.emitTelemetry();
  }

  public abortActiveScan(): void {
    this.abortRequested = true;
    this.stopLiveCamera();
  }

  /**
   * Canlı kamerada veya duraklatılmış videoda o anki kareyi beklemeden manuel seri çekimle yakalar.
   */
  public async captureSingleElementNow(
    sourceEl: HTMLVideoElement
  ): Promise<boolean> {
    if (sourceEl.videoWidth === 0 || sourceEl.videoHeight === 0) {
      return false;
    }
    if (this.mediaStream) {
      return this.executeLiveBurstCapture(sourceEl, true);
    }
    const sample = this.sampleLowResFrame(sourceEl);
    const full = this.captureFullResRgba(sourceEl);
    if (!sample || !full) return false;

    const sharpness = computeLaplacianVariance(
      sample.gray,
      sample.width,
      sample.height
    );

    return this.handleCandidateCapture(
      {
        rgba: full.rgba,
        width: full.width,
        height: full.height,
        sharpnessScore: sharpness,
        sourceTimestampSec: sourceEl.currentTime || 0,
        sampleCoarse: computeCoarseGrid32x24(sample.gray, sample.width, sample.height),
      },
      {
        forceManualCapture: true,
        sawEmptySceneTransition: true,
        qualityScore: sharpness,
      }
    );
  }

  /**
   * Galeriden seçilen yerel bir video dosyasını Deterministik Durağan Plato (Stationary Plateau)
   * analiziyle tarar:
   * - Her kare gerçekten decode edilene kadar beklenir (donmuş karelerden sahte durağanlık üretmez).
   * - Yaprağın durağan kaldığı platonun TAMAMINI izler; elin köşeden çekildiği ve otomatik odaklanmanın
   *   en keskin olduğu kareyi seçer (ilk 0.3 saniyedeki el-köşede kareyi erken yakalamaz!).
   * - Boş krem/beyaz çarşaf duraksamalarını ve kenardan yarım sokulan yığınları %100 eler.
   */
  public async extractPagesFromVideoFile(
    file: File,
    previewVideoEl?: HTMLVideoElement | null
  ): Promise<ExtractedPageItem[]> {
    this.stopLiveCamera();
    this.isVideoScanActive = true;
    this.abortRequested = false;
    this.stateMachine.reset();
    this.videoTelemetryOverride = null;

    if (this.initPromise) {
      try {
        await this.initPromise;
      } catch {
        // Model başlatma hatası olsa da yedek mod devam eder
      }
    }

    const objectUrl = URL.createObjectURL(file);
    const video = previewVideoEl ?? document.createElement('video');
    video.muted = true;
    video.playsInline = true;
    video.preload = 'auto';
    video.src = objectUrl;
    video.load();

    // KRİTİK: Windows Chrome/Edge MediaFoundation HEVC çözücüsü duraklatılmış/arka plandaki
    // <video> elemanlarında `play()` çağrılana kadar `loadedmetadata` olayını askıya alabilir!
    // Sessiz `play()` çağrısını hemen başlatıp üst veri gelir gelmez `pause()` yapıyoruz.
    // Geç çözülen promise'in sonraki `canUseFastSequential` oynatmasını kesmemesi için bayrakla koru.
    let metadataPhaseDone = false;
    const initialPlayPromise = video.play();
    void initialPlayPromise
      .then(() => {
        if (!metadataPhaseDone) {
          video.pause();
        }
      })
      .catch(() => {
        // Otomatik oynatma kısıtı varsa yoksay
      });

    try {
      if (video.readyState < 1) {
        await new Promise<void>((resolve, reject) => {
          const timeoutId = globalThis.setTimeout(() => {
            cleanup();
            if (video.readyState >= 1) resolve();
            else reject(new Error('Video üst verisi okunurken zaman aşımı oluştu.'));
          }, 20_000);
          const onMeta = () => {
            cleanup();
            resolve();
          };
          const onErr = () => {
            cleanup();
            reject(
              new Error(
                'Video tarayıcı tarafından açılamadı (HEVC/H.265 codec desteği eksik olabilir). Lütfen Google Chrome veya Microsoft Edge kullanın.'
              )
            );
          };
          const cleanup = () => {
            globalThis.clearTimeout(timeoutId);
            video.removeEventListener('loadedmetadata', onMeta);
            video.removeEventListener('loadeddata', onMeta);
            video.removeEventListener('error', onErr);
          };
          video.addEventListener('loadedmetadata', onMeta);
          video.addEventListener('loadeddata', onMeta);
          video.addEventListener('error', onErr);
        });
      }

      metadataPhaseDone = true;
      video.pause();

      const duration =
        Number.isFinite(video.duration) && video.duration > 0 ? video.duration : 0;
      if (duration <= 0) {
        throw new Error('Video süresi okunamadı.');
      }

      this.callbacks.onVideoProgress?.({
        currentTimeSec: 0,
        durationSec: duration,
        percent: 0,
        capturedPages: this.pages.length,
      });

      const cfg = PAGE_SCANNER_CONFIG.motion;
      const vw = video.videoWidth;
      const vh = video.videoHeight;
      const maxVideoEdge = Math.max(vw, vh);
      // <=1080p tüm videolarda %100 deterministik sabit zaman ızgaralı ileri seek kullanılır (her taramada birebir aynı sonuç!).
      // Yalnızca >1080p (4K) videolarda GOP yeniden-çözme darboğazını önlemek için kesintisiz (pause/play'siz) 2.0x akış kullanılır.
      const isUltraHighResVideo = maxVideoEdge > 1920;

      // Tek-Kare Tutarlı GPU Boru Hattı (Sıfır Kare Kayması / Frame Drift!):
      // Her örneklenen kare ÖNCE tek seferde `stagingCanvas` üzerine dondurulur; 480px analiz,
      // 960px bölgesel netlik (Üst/Orta/Alt + Sol/Sağ) ve kazanan kare kopyası %100 AYNI kareden okunur!
      // Böylece 4K 1.5x akışta puanlanan net kare yerine 50ms sonraki hareketli/elli karenin yakalanması %100 engellenir.
      const maxCapEdge = PAGE_SCANNER_CONFIG.image.maxSourceCaptureEdgePx;
      const capScale = Math.min(1, maxCapEdge / Math.max(1, maxVideoEdge));
      const capW = Math.max(1, Math.round(vw * capScale));
      const capH = Math.max(1, Math.round(vh * capScale));

      const stagingCanvas = document.createElement('canvas');
      stagingCanvas.width = capW;
      stagingCanvas.height = capH;
      const stagingCtx = stagingCanvas.getContext('2d', { alpha: false });

      const winningCanvas = document.createElement('canvas');
      winningCanvas.width = capW;
      winningCanvas.height = capH;
      const winningCtx = winningCanvas.getContext('2d', { willReadFrequently: true });
      let hasWinningFrameOnGpu = false;
      let winningVideoFrame: VideoFrame | null = null;

      // Birincil plato karesi işçi (worker) doğrulamasından geçemezse aynı platonun geç-oturmuş
      // en net yedek karesiyle otomatik kurtarma için (ek WebCodecs VideoFrame tutmadan!)
      const backupWinningCanvas = document.createElement('canvas');
      backupWinningCanvas.width = capW;
      backupWinningCanvas.height = capH;
      const backupWinningCtx = backupWinningCanvas.getContext('2d', {
        willReadFrequently: true,
      });
      let hasBackupFrameOnGpu = false;

      const clearWinningVideoFrame = (): void => {
        if (winningVideoFrame) {
          winningVideoFrame.close();
          winningVideoFrame = null;
        }
        hasBackupFrameOnGpu = false;
      };

      const maxProbeEdge = 960;
      const probeScale = Math.min(1, maxProbeEdge / Math.max(1, Math.max(capW, capH)));
      const probeW = Math.max(64, Math.round(capW * probeScale));
      const probeH = Math.max(64, Math.round(capH * probeScale));
      const probeCanvas = document.createElement('canvas');
      probeCanvas.width = probeW;
      probeCanvas.height = probeH;
      const probeCtx = probeCanvas.getContext('2d', { willReadFrequently: true });
      if (probeCtx) {
        probeCtx.imageSmoothingEnabled = true;
        probeCtx.imageSmoothingQuality = 'high';
      }

      // 4K kağıt üst/orta/alt kuşaklarını donanım GPU üzerinde kırpıp 720x450 boyutuna küçülttükten sonra
      // yalnızca 1.2 MB CPU geri-okuma yapan iki aşamalı şerit boru hattı (~10x daha hızlı, sıfır keskinlik kaybı!)
      const STRIP_W = 720;
      const STRIP_H = 150;
      const gpuStripCanvas = document.createElement('canvas');
      gpuStripCanvas.width = STRIP_W;
      gpuStripCanvas.height = STRIP_H * 3;
      const gpuStripCtx = gpuStripCanvas.getContext('2d', { alpha: false });

      const stripCanvas = document.createElement('canvas');
      stripCanvas.width = STRIP_W;
      stripCanvas.height = STRIP_H * 3;
      const stripCtx = stripCanvas.getContext('2d', { willReadFrequently: true });

      const measureSpatialProbeFocus = (
        quad: PageQuad,
        activeVf?: VideoFrame | null,
        rotDeg: 0 | 90 | 180 | 270 = 0
      ): number => {
        const src: VideoFrame | HTMLCanvasElement | null = activeVf ?? stagingCanvas;
        if (gpuStripCtx && stripCtx && src) {
          const ok = drawNativeQuadStrips(gpuStripCtx, src, rotDeg, quad, STRIP_W, STRIP_H);
          if (ok) {
            stripCtx.drawImage(gpuStripCanvas, 0, 0);
            const sImg = stripCtx.getImageData(0, 0, STRIP_W, STRIP_H * 3);
            const sp = computeNativeQuadStripsFocusScore(sImg.data, STRIP_W, STRIP_H);
            if (sp.compositeScore > 0) {
              return sp.compositeScore * 100;
            }
          }
        }
        if (!probeCtx) return 0;
        if (activeVf) {
          drawRotatedVideoFrame(probeCtx, activeVf, rotDeg, probeW, probeH);
        } else if (stagingCtx) {
          probeCtx.drawImage(stagingCanvas, 0, 0, probeW, probeH);
        } else {
          return 0;
        }
        const pImg = probeCtx.getImageData(0, 0, probeW, probeH);
        const sp = computeSpatialQuadFocusScore(pImg.data, probeW, probeH, quad);
        return sp.compositeScore > 0 ? sp.compositeScore * 100 : 0;
      };

      const snapshotWinningFrame = (activeVf?: VideoFrame | null): void => {
        if (!winningCtx) return;
        if (activeVf) {
          if (winningVideoFrame) {
            winningVideoFrame.close();
          }
          winningVideoFrame = activeVf.clone();
          hasWinningFrameOnGpu = true;
          return;
        }
        if (isUltraHighResVideo) {
          winningCtx.drawImage(stagingCanvas, 0, 0, capW, capH);
        } else {
          winningCtx.drawImage(video, 0, 0, capW, capH);
        }
        hasWinningFrameOnGpu = true;
      };

      const snapshotBackupFrame = (
        activeVf?: VideoFrame | null,
        rotDeg: 0 | 90 | 180 | 270 = 0
      ): void => {
        if (!backupWinningCtx) return;
        if (activeVf) {
          if (stagingCtx) {
            drawRotatedVideoFrame(stagingCtx, activeVf, rotDeg, capW, capH);
            backupWinningCtx.drawImage(stagingCanvas, 0, 0);
          } else {
            drawRotatedVideoFrame(backupWinningCtx, activeVf, rotDeg, capW, capH);
          }
          hasBackupFrameOnGpu = true;
          return;
        }
        if (isUltraHighResVideo) {
          backupWinningCtx.drawImage(stagingCanvas, 0, 0, capW, capH);
        } else {
          backupWinningCtx.drawImage(video, 0, 0, capW, capH);
        }
        hasBackupFrameOnGpu = true;
      };

      let prevCoarse: Float32Array | null = null;
      let prevPrevCoarse: Float32Array | null = null;
      let lastDecodedMediaTime = -1;
      let plateau: ActiveVideoPlateau | null = null;
      let sawEmptySinceLastPlateau = this.pages.length === 0;
      let sawEmptySinceLastSavedPage = this.pages.length === 0;
      let globalEmptyStreak = 0;
      let lastCoarseQuad: PageQuad | null = null;
      let lastCoarseWasCleanStill = false;
      let lastCoarseHoldNewSheet = false;
      let lastCoarseContrastDelta = 24;
      let activeWcRotationDeg: 0 | 90 | 180 | 270 = 0;
      let usingVariableRvfc = false;
      let totalDecodedVideoFrames = 0;
      let lastProgressEmitPct = -1;
      let lastProgressEmitPages = -1;
      let lastProgressEmitState = '';
      const livePendingExtractions: QueuedPlateauExtraction[] = [];

      const isPlateauMature = (pl: ActiveVideoPlateau): boolean => {
        const spanSec = pl.lastStillSec - pl.startSec;
        if (isUltraHighResVideo) {
          if (pl.startSec <= 2.0) {
            return pl.stillFrameCount >= 2 && spanSec >= 0.22;
          }
          if (usingVariableRvfc) {
            // Mobil/yavaş <video> rVFC akışında seyrek örneklenen uzun platoları kaçırma
            return (
              (pl.stillFrameCount >= 3 && spanSec >= 0.28) ||
              (pl.stillFrameCount >= 2 && spanSec >= 0.45)
            );
          }
          if (pl.startSec <= 14.0) {
            return pl.stillFrameCount >= 3 && spanSec >= 0.28;
          }
          return pl.stillFrameCount >= 4 && spanSec >= 0.34;
        }
        if (this.settings.scanMode === 'double-sided') {
          return pl.stillFrameCount >= 3 || (pl.stillFrameCount >= 2 && spanSec >= 0.28);
        }
        if (this.settings.scanMode === 'single-sided') {
          return pl.stillFrameCount >= 3 || (pl.stillFrameCount >= 2 && spanSec >= 0.22);
        }
        return pl.stillFrameCount >= 3 || (pl.stillFrameCount >= 2 && spanSec >= 0.24);
      };

      const enqueueFinishedPlateau = (
        pl: ActiveVideoPlateau | null,
        forceEndFlush = false
      ): void => {
        if (!pl || (!forceEndFlush && !isPlateauMature(pl))) {
          if (winningVideoFrame) {
            winningVideoFrame.close();
            winningVideoFrame = null;
          }
          hasWinningFrameOnGpu = false;
          hasBackupFrameOnGpu = false;
          return;
        }
        const primaryCand = pl.bestCandidate;

        if (
          !primaryCand ||
          !winningCtx ||
          !hasWinningFrameOnGpu ||
          (isUltraHighResVideo && !sawEmptySinceLastPlateau && primaryCand.handPenalty < 0.65)
        ) {
          if (winningVideoFrame) {
            winningVideoFrame.close();
            winningVideoFrame = null;
          }
          hasWinningFrameOnGpu = false;
          hasBackupFrameOnGpu = false;
          return;
        }
        if (winningVideoFrame) {
          if (stagingCtx) {
            drawRotatedVideoFrame(
              stagingCtx,
              winningVideoFrame,
              activeWcRotationDeg,
              capW,
              capH
            );
            winningCtx.drawImage(stagingCanvas, 0, 0);
          } else {
            drawRotatedVideoFrame(
              winningCtx,
              winningVideoFrame,
              activeWcRotationDeg,
              capW,
              capH
            );
          }
          winningVideoFrame.close();
          winningVideoFrame = null;
        }
        const imgData = winningCtx.getImageData(0, 0, capW, capH);
        hasWinningFrameOnGpu = false;

        let backupPayload: QueuedPlateauExtraction['backup'] = null;
        if (
          pl.backupCandidate &&
          pl.backupCandidate.handPenalty >= 0.85 &&
          backupWinningCtx &&
          hasBackupFrameOnGpu &&
          Math.abs(pl.backupCandidate.sourceTimestampSec - primaryCand.sourceTimestampSec) >= 0.4
        ) {
          const backupImg = backupWinningCtx.getImageData(0, 0, capW, capH);
          backupPayload = {
            candidate: pl.backupCandidate,
            rgba: backupImg.data,
            width: capW,
            height: capH,
          };
        }
        hasBackupFrameOnGpu = false;

        livePendingExtractions.push({
          candidate: primaryCand,
          rgba: imgData.data,
          width: capW,
          height: capH,
          stillFrameCount: pl.stillFrameCount,
          sawEmptyBefore: sawEmptySinceLastPlateau,
          backup: backupPayload,
        });
        sawEmptySinceLastPlateau = false;
      };

      const processSingleQueuedExtraction = async (
        item: QueuedPlateauExtraction,
        currentVideoSec: number
      ): Promise<void> => {
        if (item.sawEmptyBefore) {
          sawEmptySinceLastSavedPage = true;
        }

        this.videoTelemetryOverride = {
          state: 'CAPTURING',
          globalDiffScore: 0,
          coreMotionRatio: 0,
          sharpnessScore: item.candidate.sharpnessScore,
          candidatePoolCount: item.stillFrameCount,
          settlingProgress: 1,
        };
        this.emitTelemetry();

        const dupBefore = this.skippedDuplicateCount;
        const pagesBefore = this.pages.length;

        let outcome = await this.handleCandidateCapture(
          {
            rgba: item.rgba,
            width: item.width,
            height: item.height,
            sharpnessScore: item.candidate.sharpnessScore,
            sourceTimestampSec: item.candidate.sourceTimestampSec,
            sampleCoarse: item.candidate.sampleCoarse,
            contrastDelta: item.candidate.contrastDelta,
          },
          {
            forceManualCapture: false,
            sawEmptySceneTransition: sawEmptySinceLastSavedPage,
            qualityScore: item.candidate.qualityScore,
            isGalleryVideo: true,
          }
        );

        // Birincil kare mükerrer olduğu için değil, yapay zeka belge doğrulamasından geçemediği için
        // reddedildiyse aynı durağan platonun elsiz ve net yedek karesiyle tek seferlik kurtarma dene!
        if (
          !outcome &&
          !this.abortRequested &&
          item.backup &&
          this.skippedDuplicateCount === dupBefore &&
          this.pages.length === pagesBefore
        ) {
          outcome = await this.handleCandidateCapture(
            {
              rgba: item.backup.rgba,
              width: item.backup.width,
              height: item.backup.height,
              sharpnessScore: item.backup.candidate.sharpnessScore,
              sourceTimestampSec: item.backup.candidate.sourceTimestampSec,
              sampleCoarse: item.backup.candidate.sampleCoarse,
              contrastDelta: item.backup.candidate.contrastDelta,
            },
            {
              forceManualCapture: false,
              sawEmptySceneTransition: sawEmptySinceLastSavedPage,
              qualityScore: item.backup.candidate.qualityScore,
              isGalleryVideo: true,
            }
          );
        }

        if (outcome) {
          sawEmptySinceLastSavedPage = false;
        } else if (item.sawEmptyBefore) {
          sawEmptySinceLastSavedPage = true;
        }

        this.callbacks.onVideoProgress?.({
          currentTimeSec: currentVideoSec,
          durationSec: duration,
          percent: Math.min(99, Math.round((currentVideoSec / duration) * 99)),
          capturedPages: this.pages.length,
        });
      };

      const drainLiveExtractions = async (currentVideoSec: number): Promise<void> => {
        while (livePendingExtractions.length > 0 && !this.abortRequested) {
          const item = livePendingExtractions.shift()!;
          await processSingleQueuedExtraction(item, currentVideoSec);
        }
      };

      const processSampledVideoFrame = (
        actualTime: number,
        activeVf?: VideoFrame | null,
        rotDeg: 0 | 90 | 180 | 270 = 0
      ): void => {
        let sample: {
          rgba: Uint8ClampedArray;
          gray: Uint8Array;
          width: number;
          height: number;
        } | null;
        if (activeVf) {
          sample = this.sampleAnalysisFrameFromVideoFrame(activeVf, rotDeg, vw, vh);
        } else if (isUltraHighResVideo && stagingCtx) {
          // SIFIR KARE KAYMASI (0.00 ms Frame Drift):
          // Canlı oynayan <video> karesini ANALİZDEN ÖNCE GPU->GPU blit (<1ms) ile `stagingCanvas`'a dondur;
          // ardından iki aşamalı GPU->CPU küçültme (0.5 MB) ile aynı dondurulmuş kareden puanla ve yakala!
          stagingCtx.drawImage(video, 0, 0, capW, capH);
          sample = this.sampleAnalysisFrame(stagingCanvas, capW, capH);
        } else {
          sample = this.sampleAnalysisFrame(video, vw, vh);
        }
        if (!sample) return;
        totalDecodedVideoFrames++;
        lastCoarseWasCleanStill = false;
        lastCoarseHoldNewSheet = false;

        const geoPreview = detectGalleryPreviewCorners(
          sample.rgba,
          sample.width,
          sample.height
        );

        const hasPlausibleSheet = geoPreview.hasDocument;
        this.liveHasDocCache = hasPlausibleSheet;
        this.liveCornersCache = geoPreview.hasDocument
          ? geoPreview.cornersNormalized
          : null;

        const sharpness = computeLaplacianVariance(
          sample.gray,
          sample.width,
          sample.height
        );
        const currCoarse = computeCoarseGrid32x24(
          sample.gray,
          sample.width,
          sample.height
        );

        // Boş masa / siyah timsah derisi / çiçekli örtü / krem çarşaf geçişini kesintisiz takip et:
        // Yalnızca merkezde gerçek yazılı kağıt kalmadığında "boş zemin görüldü" say (el kamerası sarsıntısında
        // aynı kağıt hala masadayken kenara değdi diye sahte boş-masa geçişi üretme!).
        // Kısa-devre optimizasyonu: hasPlausibleSheet zaten true iken verifyWarpedPaperSurface sonucu kullanılmaz (~18 sn kazanç!).
        const hasPaperSurface = hasPlausibleSheet
          ? true
          : verifyWarpedPaperSurface(sample.rgba, sample.width, sample.height, false);
        const trulyNoSheetInCenter =
          !hasPlausibleSheet &&
          (!hasPaperSurface ||
            ((geoPreview.contrastDelta ?? 0) < 42 &&
              (geoPreview.fineStrokeDensity ?? 0) < 0.0025));

        const minEmptyFramesForTransition = isUltraHighResVideo ? 4 : 2;
        if (trulyNoSheetInCenter) {
          globalEmptyStreak++;
          if (globalEmptyStreak >= minEmptyFramesForTransition) {
            sawEmptySinceLastPlateau = true;
          }
        } else if (hasPlausibleSheet || (hasPaperSurface && (geoPreview.contrastDelta ?? 0) >= 48)) {
          globalEmptyStreak = 0;
        }

        if (!prevCoarse) {
          prevCoarse = currCoarse;
          if (hasPlausibleSheet) {
            // Video başladığı anda (0.0s) kağıt zaten masada hazırsa ilk kareyi de platoya dahil et!
            const initFocus = computeHighResFocusScore(
              sample.rgba,
              sample.width,
              sample.height
            );
            const focusMetric = initFocus > 0 ? initFocus : sharpness;
            const suit = geoPreview.hasDocument
              ? evaluateGalleryFrameSuitability(
                  sample.rgba,
                  sample.width,
                  sample.height,
                  geoPreview.cornersNormalized,
                  geoPreview.contrastDelta ?? 24,
                  isUltraHighResVideo
                )
              : null;

            if (!suit || (suit.hasPaperBody && !suit.isSeverelyClipped)) {
              const spatialRank =
                isUltraHighResVideo && geoPreview.hasDocument
                  ? measureSpatialProbeFocus(geoPreview.cornersNormalized, activeVf, rotDeg)
                  : 0;
              const focusRankMetric = spatialRank > 0 ? spatialRank : focusMetric;
              const handPen = suit ? suit.handPenalty : 0.75;
              const contW = suit ? suit.containmentWeight : 0.85;
              const areaW = suit ? suit.areaWeight : 0.9;
              const initScore = focusRankMetric * 0.72 * handPen * contW * areaW;
              plateau = {
                startSec: actualTime,
                lastStillSec: actualTime,
                stillFrameCount: 1,
                emptySurfaceStreak: 0,
                sawInterveningMotion: false,
                newSheetStillStreak: 0,
                bestQualityScore: initScore,
                bestCandidate:
                  sharpness >= cfg.minCandidateSharpness
                    ? {
                        sharpnessScore: Math.round(focusMetric * 10) / 10,
                        qualityScore: initScore,
                        handPenalty: handPen,
                        contrastDelta: geoPreview.contrastDelta ?? 24,
                        sourceTimestampSec: actualTime,
                        sampleCoarse: currCoarse.slice(),
                        quadInkMap48: geoPreview.hasDocument
                          ? computeQuadInkMap48FromSample(
                              sample.gray,
                              sample.width,
                              sample.height,
                              geoPreview.cornersNormalized
                            )
                          : undefined,
                      }
                    : null,
                backupQualityScore: -1,
                backupCandidate: null,
              };
              if (plateau.bestCandidate) {
                snapshotWinningFrame(activeVf);
              }
            }
          }

          this.videoTelemetryOverride = {
            state: 'WAITING_FOR_SHEET',
            globalDiffScore: 0,
            coreMotionRatio: 0,
            sharpnessScore: sharpness,
            candidatePoolCount: plateau ? plateau.stillFrameCount : 0,
            settlingProgress: 0,
          };
          this.emitTelemetry();
          return;
        }

        const coarseStep = computeCoarseMotionMetrics(currCoarse, prevCoarse);
        if (coarseStep.coarseMeanDiff === 0 && actualTime < duration - 0.03) {
          return;
        }
        const twoStep = prevPrevCoarse
          ? computeCoarseMotionMetrics(currCoarse, prevPrevCoarse)
          : coarseStep;
        prevPrevCoarse = prevCoarse;
        prevCoarse = currCoarse;

        const isStillStep =
          coarseStep.coarseMeanDiff <= 3.1 &&
          coarseStep.coarseActiveRatio <= 0.045 &&
          coarseStep.coarseCoreActiveRatio <= 0.032;

        if (plateau && (trulyNoSheetInCenter || (!hasPlausibleSheet && !isStillStep))) {
          plateau.emptySurfaceStreak++;
        } else if (plateau && (hasPlausibleSheet || isStillStep)) {
          plateau.emptySurfaceStreak = 0;
        }

        const isCoreSceneTransition =
          coarseStep.coarseCoreActiveRatio >= 0.22 ||
          coarseStep.coarseMeanDiff >= 9.2 ||
          (coarseStep.coarseActiveRatio >= 0.24 && coarseStep.coarseCoreActiveRatio >= 0.11) ||
          (twoStep.coarseCoreActiveRatio >= 0.32 &&
            (coarseStep.coarseCoreActiveRatio >= 0.1 || coarseStep.coarseMeanDiff >= 4.2)) ||
          Boolean(plateau && plateau.emptySurfaceStreak >= 2);

        if (isCoreSceneTransition) {
          if (plateau) {
            const finishedPlateau = plateau;
            plateau = null;
            enqueueFinishedPlateau(finishedPlateau);
          }
          if (!hasPlausibleSheet && globalEmptyStreak >= 2) {
            sawEmptySinceLastPlateau = true;
          }
          this.videoTelemetryOverride = {
            state: 'MOTION_DETECTED',
            globalDiffScore: coarseStep.coarseMeanDiff,
            coreMotionRatio: coarseStep.coarseCoreActiveRatio,
            sharpnessScore: sharpness,
            candidatePoolCount: 0,
            settlingProgress: 0,
          };
        } else {
          const isWholeFrameStill =
            coarseStep.coarseMeanDiff <= 3.1 &&
            coarseStep.coarseActiveRatio <= 0.045 &&
            coarseStep.coarseCoreActiveRatio <= 0.032;

          if (isWholeFrameStill) {
            if (!plateau) {
              plateau = {
                startSec: actualTime,
                lastStillSec: actualTime,
                stillFrameCount: 0,
                emptySurfaceStreak: 0,
                sawInterveningMotion: false,
                newSheetStillStreak: 0,
                bestQualityScore: -1,
                bestCandidate: null,
                backupQualityScore: -1,
                backupCandidate: null,
              };
            }

            const suit =
              hasPlausibleSheet && geoPreview.hasDocument
                ? evaluateGalleryFrameSuitability(
                    sample.rgba,
                    sample.width,
                    sample.height,
                    geoPreview.cornersNormalized,
                    geoPreview.contrastDelta ?? 24,
                    isUltraHighResVideo
                  )
                : null;

            const currQuadInk48 =
              hasPlausibleSheet && geoPreview.hasDocument
                ? computeQuadInkMap48FromSample(
                    sample.gray,
                    sample.width,
                    sample.height,
                    geoPreview.cornersNormalized
                  )
                : undefined;

            // Yığından Çekme (Kağıt Destesinden Üstteki Kağıdı Kaydırma) Kontrolü:
            // Sabit tek kağıdın odaklanırken kutu titremesiyle iki platoya bölünmesini önlemek için
            // yalnızca gerçek anlamlı sahne değişiminde (veya Yığından Çekme modunda) bölünmeye izin ver!
            let holdCandidateUpdateForTentativeNewSheet = false;
            if (
              isPlateauMature(plateau) &&
              plateau.sawInterveningMotion &&
              plateau.bestCandidate &&
              plateau.bestCandidate.handPenalty >= 0.85 &&
              plateau.bestCandidate.quadInkMap48 &&
              currQuadInk48 &&
              sharpness >= cfg.minCandidateSharpness &&
              (!suit ||
                (suit.hasPaperBody &&
                  !suit.isSeverelyClipped &&
                  !suit.hasInteriorHand &&
                  suit.handPenalty >= 0.85))
            ) {
              const coarseDeltaBest = computeCoarseMotionMetrics(
                currCoarse,
                plateau.bestCandidate.sampleCoarse
              );
              // Aynı kağıtta yalnızca odaklama / geometrik kutu titremesiyle sahte yığın bölünmesini engelle
              const isStaticRefocusJitter =
                actualTime - plateau.bestCandidate.sourceTimestampSec < 1.6 &&
                coarseDeltaBest.coarseMeanDiff < 2.3 &&
                coarseDeltaBest.coarseCoreActiveRatio < 0.018;
              const allowStackPullSplit =
                this.settings.scanMode === 'auto' ||
                coarseDeltaBest.coarseMeanDiff >= 3.2 ||
                coarseDeltaBest.coarseCoreActiveRatio >= 0.045;
              const sameOnStack =
                isStaticRefocusJitter ||
                !allowStackPullSplit ||
                isSamePhysicalSheetAligned(
                  currQuadInk48,
                  plateau.bestCandidate.quadInkMap48,
                  false,
                  true
                );
              if (!sameOnStack) {
                plateau.newSheetStillStreak++;
                if (plateau.newSheetStillStreak >= 3) {
                  const finishedPlateau = plateau;
                  enqueueFinishedPlateau(finishedPlateau);
                  plateau = {
                    startSec: Math.max(0, actualTime - 0.2),
                    lastStillSec: actualTime,
                    stillFrameCount: 2,
                    emptySurfaceStreak: 0,
                    sawInterveningMotion: false,
                    newSheetStillStreak: 0,
                    bestQualityScore: -1,
                    bestCandidate: null,
                    backupQualityScore: -1,
                    backupCandidate: null,
                  };
                } else {
                  holdCandidateUpdateForTentativeNewSheet = true;
                }
              } else {
                plateau.newSheetStillStreak = 0;
              }
            }

            plateau.stillFrameCount++;
            plateau.lastStillSec = actualTime;
            lastCoarseHoldNewSheet = holdCandidateUpdateForTentativeNewSheet;

            if (
              !holdCandidateUpdateForTentativeNewSheet &&
              hasPlausibleSheet &&
              sharpness >= cfg.minCandidateSharpness &&
              (!suit || (suit.hasPaperBody && !suit.isSeverelyClipped))
            ) {
              const hiFocus = computeHighResFocusScore(
                sample.rgba,
                sample.width,
                sample.height
              );
              const focusMetric = hiFocus > 0 ? hiFocus : sharpness;
              const minAllowedFocus = isUltraHighResVideo ? 5450 : 880;
              if (hiFocus === 0 || hiFocus >= minAllowedFocus) {
                const handPen = suit ? suit.handPenalty : 0.75;
                const contW = suit ? suit.containmentWeight : 0.85;
                const areaW = suit ? suit.areaWeight : 0.9;
                const hasIntHand = suit ? suit.hasInteriorHand : false;

                if (geoPreview.hasDocument && handPen >= 0.9 && !hasIntHand) {
                  lastCoarseQuad = geoPreview.cornersNormalized;
                  lastCoarseContrastDelta = geoPreview.contrastDelta ?? 24;
                  lastCoarseWasCleanStill = true;
                }

                // Hız optimizasyonu: Mevcut temiz kazananın %78'inden daha düşük genel netlikli kaba karelerde
                // pahalı 4K GPU şerit geri-okumasını atla (gerçek 1:1 keskinlik tepelerini asla kaçırma!)
                const skipRedundant4kStripRead =
                  isUltraHighResVideo &&
                  Boolean(
                    plateau.bestCandidate &&
                      plateau.bestCandidate.handPenalty >= 0.92 &&
                      handPen >= 0.92 &&
                      !hasIntHand &&
                      hiFocus < plateau.bestCandidate.sharpnessScore * 0.78
                  );

                if (!skipRedundant4kStripRead) {
                  const spatialRank =
                    isUltraHighResVideo && geoPreview.hasDocument
                      ? measureSpatialProbeFocus(geoPreview.cornersNormalized, activeVf, rotDeg)
                      : 0;
                  const focusRankMetric = spatialRank > 0 ? spatialRank : focusMetric;

                  const settlingWeight =
                    plateau.stillFrameCount >= 4
                      ? 1.0
                      : plateau.stillFrameCount === 3
                        ? 0.96
                        : plateau.stillFrameCount === 2
                          ? 0.88
                          : 0.72;
                  // 4K'da gerçek 1:1 optik şerit keskinliği (spatialRank) zaten hareket bulanıklığını doğrudan düşürdüğü için
                  // elde çekimdeki mikro-kaymaları ağır cezalandırıp daha bulanık karelere düşmeyi engelle!
                  const stillnessWeight = isUltraHighResVideo
                    ? 1 /
                      (1 +
                        0.08 * Math.max(0, coarseStep.coarseMeanDiff - 1.8) +
                        4.0 * Math.max(0, coarseStep.coarseCoreActiveRatio - 0.012))
                    : 1 /
                      (1 +
                        0.45 * coarseStep.coarseMeanDiff +
                        8.0 * coarseStep.coarseCoreActiveRatio);

                  const qualityScore =
                    focusRankMetric *
                    settlingWeight *
                    stillnessWeight *
                    handPen *
                    contW *
                    areaW;

                  const candMeta: PlateauCandidateMeta = {
                    sharpnessScore: Math.round(focusMetric * 10) / 10,
                    qualityScore,
                    handPenalty: handPen,
                    contrastDelta: geoPreview.contrastDelta ?? 24,
                    sourceTimestampSec: actualTime,
                    sampleCoarse: currCoarse.slice(),
                    quadInkMap48: currQuadInk48,
                  };

                  if (qualityScore > plateau.bestQualityScore) {
                    plateau.bestQualityScore = qualityScore;
                    plateau.bestCandidate = candMeta;
                    snapshotWinningFrame(activeVf);
                    plateau.sawInterveningMotion = false;
                    plateau.newSheetStillStreak = 0;
                  } else if (
                    plateau.bestCandidate &&
                    plateau.stillFrameCount >= 4 &&
                    handPen >= 0.85 &&
                    !hasIntHand &&
                    Math.abs(actualTime - plateau.bestCandidate.sourceTimestampSec) >= 0.45
                  ) {
                    const backupScore = qualityScore;
                    if (backupScore > plateau.backupQualityScore) {
                      plateau.backupQualityScore = backupScore;
                      plateau.backupCandidate = candMeta;
                      snapshotBackupFrame(activeVf, rotDeg);
                    }
                  }
                }
              }
            }

            this.videoTelemetryOverride = {
              state: isPlateauMature(plateau) ? 'PAGE_STABLE' : 'SETTLING',
              globalDiffScore: coarseStep.coarseMeanDiff,
              coreMotionRatio: coarseStep.coarseCoreActiveRatio,
              sharpnessScore: sharpness,
              candidatePoolCount: plateau.stillFrameCount,
              settlingProgress: Math.min(1, plateau.stillFrameCount / cfg.plateauMinFrames),
            };
          } else {
            if (plateau) {
              plateau.sawInterveningMotion = true;
              plateau.newSheetStillStreak = 0;
            }
            this.videoTelemetryOverride = {
              state: plateau ? 'SETTLING' : 'MOTION_DETECTED',
              globalDiffScore: coarseStep.coarseMeanDiff,
              coreMotionRatio: coarseStep.coarseCoreActiveRatio,
              sharpnessScore: sharpness,
              candidatePoolCount: plateau ? plateau.stillFrameCount : 0,
              settlingProgress: plateau
                ? Math.min(1, plateau.stillFrameCount / cfg.plateauMinFrames)
                : 0,
            };
          }
        }

        const scanPhasePct = Math.min(99, Math.round((actualTime / duration) * 99));
        const curUiState = this.videoTelemetryOverride?.state ?? '';
        const shouldEmitUi =
          !isUltraHighResVideo ||
          scanPhasePct !== lastProgressEmitPct ||
          this.pages.length !== lastProgressEmitPages ||
          curUiState !== lastProgressEmitState;
        if (shouldEmitUi) {
          lastProgressEmitPct = scanPhasePct;
          lastProgressEmitPages = this.pages.length;
          lastProgressEmitState = curUiState;
          this.emitTelemetry();
          this.callbacks.onVideoProgress?.({
            currentTimeSec: actualTime,
            durationSec: duration,
            percent: scanPhasePct,
            capturedPages: this.pages.length,
          });
        }
      };

      // 30 FPS Mikro-Tepe Odak Seçici (Yalnızca 4K WebCodecs durağan platoları içinde):
      // 0.10s kaba örnekleme noktaları arasındaki ara 30 FPS karelerinde de (el/hareket girmediği sürece)
      // 960x600 doğal ÜST/ORTA/ALT şerit keskinliğini ölçer; elde titreşimin sıfır olduğu ve üst tarafın
      // en net odaklandığı gerçek tepe kareyi %100 deterministik yakalar!
      const tryMicroPeakRefinement = (
        actualTime: number,
        vf: VideoFrame,
        rotDeg: 0 | 90 | 180 | 270
      ): void => {
        if (
          !plateau ||
          plateau.stillFrameCount < 2 ||
          plateau.newSheetStillStreak > 0 ||
          !lastCoarseWasCleanStill ||
          lastCoarseHoldNewSheet ||
          !lastCoarseQuad ||
          !prevCoarse
        ) {
          return;
        }
        const microSample = this.sampleAnalysisFrameFromVideoFrame(vf, rotDeg, vw, vh);
        if (!microSample) return;
        const microCoarse = computeCoarseGrid32x24(
          microSample.gray,
          microSample.width,
          microSample.height
        );
        const microStep = computeCoarseMotionMetrics(microCoarse, prevCoarse);
        if (
          microStep.coarseMeanDiff > 2.55 ||
          microStep.coarseActiveRatio > 0.036 ||
          microStep.coarseCoreActiveRatio > 0.02
        ) {
          return;
        }
        const hiFocus = computeHighResFocusScore(
          microSample.rgba,
          microSample.width,
          microSample.height
        );
        if (hiFocus < 5450) return;
        // Hızlı ön eleme: Mevcut temiz kazananın %82'sinden düşük genel netlikteki ara karelerde
        // pahalı 720x450 GPU şerit okumasını atla (gerçek 1:1 tepe keskinliğini kaçırmadan hızlandır)
        if (
          plateau.bestCandidate &&
          plateau.bestCandidate.handPenalty >= 0.92 &&
          hiFocus < plateau.bestCandidate.sharpnessScore * 0.82
        ) {
          return;
        }

        const microSuit = evaluateGalleryFrameSuitability(
          microSample.rgba,
          microSample.width,
          microSample.height,
          lastCoarseQuad,
          lastCoarseContrastDelta,
          true
        );
        if (
          !microSuit.hasPaperBody ||
          microSuit.isSeverelyClipped ||
          microSuit.hasInteriorHand ||
          microSuit.handPenalty < 0.92
        ) {
          return;
        }

        const spatialRank = measureSpatialProbeFocus(lastCoarseQuad, vf, rotDeg);
        if (spatialRank <= 0) return;

        const settlingWeight =
          plateau.stillFrameCount >= 4
            ? 1.0
            : plateau.stillFrameCount === 3
              ? 0.96
              : plateau.stillFrameCount === 2
                ? 0.88
                : 0.72;
        const stillnessWeight =
          1 /
          (1 +
            0.08 * Math.max(0, microStep.coarseMeanDiff - 1.8) +
            4.0 * Math.max(0, microStep.coarseCoreActiveRatio - 0.012));
        const qualityScore =
          spatialRank *
          settlingWeight *
          stillnessWeight *
          microSuit.handPenalty *
          microSuit.containmentWeight *
          microSuit.areaWeight;

        if (qualityScore > plateau.bestQualityScore) {
          plateau.bestQualityScore = qualityScore;
          plateau.bestCandidate = {
            sharpnessScore: Math.round(hiFocus * 10) / 10,
            qualityScore,
            handPenalty: microSuit.handPenalty,
            contrastDelta: lastCoarseContrastDelta,
            sourceTimestampSec: actualTime,
            sampleCoarse: microCoarse.slice(),
            quadInkMap48: computeQuadInkMap48FromSample(
              microSample.gray,
              microSample.width,
              microSample.height,
              lastCoarseQuad
            ),
          };
          snapshotWinningFrame(vf);
        }
      };

      // 1) 4K MP4 için %100 Deterministik Donanım WebCodecs Akışı (Sıfır Kare Kaybı, Sıfır Pause/Play Takılması!):
      // Duvar saati/oynatma hızı kullanmadan tüm kareleri kesin PTS sırasıyla donanım çözücüde (>250 FPS)
      // okuyup arka plan worker'ı ile çakıştırmalı (FIFO) işler -> her çalıştırmada birebir aynı sayfa sayısı!
      let scanPositionSec = 0;
      let drainChain: Promise<void> = Promise.resolve();
      let usedDeterministicWebCodecs = false;

      if (isUltraHighResVideo && !this.abortRequested) {
        const wcTrack = await probeMp4ForWebCodecs(file);
        if (
          wcTrack &&
          wcTrack.displayWidth === vw &&
          wcTrack.displayHeight === vh &&
          !this.abortRequested
        ) {
          activeWcRotationDeg = wcTrack.rotationDeg;
          const coarseStepSec = 0.1;
          let lastCoarseBucket = -1;
          let inFlightExtractions = 0;
          let wcExtractionChain: Promise<void> = Promise.resolve();

          const scheduleWcExtractions = (curSec: number): void => {
            while (livePendingExtractions.length > 0) {
              const item = livePendingExtractions.shift()!;
              inFlightExtractions++;
              wcExtractionChain = wcExtractionChain.then(async () => {
                try {
                  if (!this.abortRequested) {
                    await processSingleQueuedExtraction(item, curSec);
                  }
                } finally {
                  inFlightExtractions = Math.max(0, inFlightExtractions - 1);
                }
              });
            }
          };

          const wcOk = await decodeMp4Deterministically(
            file,
            wcTrack,
            () => this.abortRequested,
            async (vf, ptsSec, frameIdx) => {
              const bucket = Math.floor((ptsSec + 1e-4) / coarseStepSec);
              if (bucket > lastCoarseBucket) {
                lastCoarseBucket = bucket;
                lastDecodedMediaTime = ptsSec;
                scanPositionSec = ptsSec;
                processSampledVideoFrame(ptsSec, vf, wcTrack.rotationDeg);
                if (livePendingExtractions.length > 0) {
                  scheduleWcExtractions(ptsSec);
                }
              } else if ((frameIdx & 1) === 0) {
                // Deterministik 15 FPS ara-kare mikro-tepe taraması (0.10s kaba + çift kareler ≈ 20 FPS etkin tarama!)
                tryMicroPeakRefinement(ptsSec, vf, wcTrack.rotationDeg);
              }
              // Bellek güvenliği: Worker kuyruğunda en fazla 3 adet 4K kare beklesin
              while (inFlightExtractions >= 3 && !this.abortRequested) {
                await new Promise<void>((r) => globalThis.setTimeout(r, 8));
              }
            }
          );

          if (wcOk) {
            usedDeterministicWebCodecs = true;
            if (!this.abortRequested && plateau) {
              enqueueFinishedPlateau(plateau, true);
              plateau = null;
              scheduleWcExtractions(duration);
            }
            await wcExtractionChain;
          } else {
            // Yedek <video> yoluna geçerken WebCodecs yarıda kesildiyse (lastDecodedMediaTime > 0.5)
            // videoyu 0.0s'den yeniden tarayıp mükerrer sayfa üretme; kaldığı saniyeden devam et!
            await wcExtractionChain;
            clearWinningVideoFrame();
            hasWinningFrameOnGpu = false;
            prevCoarse = null;
            prevPrevCoarse = null;
            if (lastDecodedMediaTime <= 0.5) {
              lastDecodedMediaTime = -1;
            }
            plateau = null;
            sawEmptySinceLastPlateau = this.pages.length === 0;
            globalEmptyStreak = 0;
            activeWcRotationDeg = 0;
          }
        }
      }

      // 2) WebCodecs desteklenmeyen 4K biçimler (ör. WebM/MOV veya mobil donanım kısıtı) için <video> rVFC yedeği:
      const canUseFastSequential =
        !usedDeterministicWebCodecs &&
        isUltraHighResVideo &&
        typeof (video as HTMLVideoElement & { requestVideoFrameCallback?: unknown })
          .requestVideoFrameCallback === 'function';

      if (canUseFastSequential) {
        usingVariableRvfc = true;
        if (lastDecodedMediaTime > 0.5) {
          await seekVideoToTime(video, Math.min(duration - 0.05, lastDecodedMediaTime));
        } else {
          // Kayıt başladığı anda (0.0s .. 1.0s) masada hazır duran ilk kağıdı (ör. Kenan SÜNBÜL)
          // 4K video oynatıcı ısınırken kaçırmamak için ilk saniyeyi deterministik adımlarla örnekle:
          const warmupTimes = [0.04, 0.22, 0.4, 0.58, 0.76, 0.94].filter(
            (ts) => ts < duration - 0.05
          );
          for (const ts of warmupTimes) {
            if (this.abortRequested) break;
            const ok = await seekVideoToTime(video, ts);
            if (ok && !this.abortRequested) {
              lastDecodedMediaTime = video.currentTime;
              scanPositionSec = lastDecodedMediaTime;
              processSampledVideoFrame(lastDecodedMediaTime);
              if (livePendingExtractions.length > 0) {
                await drainLiveExtractions(lastDecodedMediaTime);
              }
            }
          }
        }

        if (!this.abortRequested) {
          const isMobileDevice =
            typeof navigator !== 'undefined' &&
            /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent || '');
          let adaptiveRate = isMobileDevice ? 1.0 : 1.25;
          let wideGapStreak = 0;
          const minSampleIntervalSec = 0.11;
          let lastSampledBucket =
            lastDecodedMediaTime >= 0
              ? Math.floor(lastDecodedMediaTime / minSampleIntervalSec)
              : -1;

          await new Promise<void>((resolve) => {
            let finished = false;
            let extractingNow = false;
            let rvfcHandle: number | null = null;
            let stallTimer: ReturnType<typeof globalThis.setTimeout> | null = null;

            const scheduleRvfc = () => {
              rvfcHandle = (
                video as HTMLVideoElement & {
                  requestVideoFrameCallback: (
                    cb: (now: number, m: { mediaTime: number }) => void
                  ) => number;
                }
              ).requestVideoFrameCallback(onRvfc);
            };

            const resetStallTimer = () => {
              if (stallTimer !== null) globalThis.clearTimeout(stallTimer);
              stallTimer = globalThis.setTimeout(() => {
                if (!extractingNow) {
                  done();
                }
              }, 6000);
            };

            const done = () => {
              if (finished) return;
              finished = true;
              if (stallTimer !== null) globalThis.clearTimeout(stallTimer);
              if (
                rvfcHandle !== null &&
                typeof (
                  video as HTMLVideoElement & {
                    cancelVideoFrameCallback?: (h: number) => void;
                  }
                ).cancelVideoFrameCallback === 'function'
              ) {
                (
                  video as HTMLVideoElement & {
                    cancelVideoFrameCallback: (h: number) => void;
                  }
                ).cancelVideoFrameCallback(rvfcHandle);
              }
              video.removeEventListener('ended', onEnded);
              video.removeEventListener('error', done);
              video.pause();
              video.playbackRate = 1.0;
              resolve();
            };

            const onEnded = () => {
              if (!extractingNow) done();
            };

            const onRvfc = (_now: number, meta: { mediaTime: number }) => {
              if (finished || this.abortRequested) {
                done();
                return;
              }
              resetStallTimer();
              const mt = meta.mediaTime;
              const bucket = Math.floor(mt / minSampleIntervalSec);
              if (
                bucket > lastSampledBucket &&
                mt - lastDecodedMediaTime >= minSampleIntervalSec * 0.75
              ) {
                const gapSec = lastDecodedMediaTime >= 0 ? mt - lastDecodedMediaTime : 0;
                if (gapSec > 0.26 && gapSec < 2.5) {
                  wideGapStreak++;
                  if (wideGapStreak >= 2 && adaptiveRate > 0.85) {
                    adaptiveRate = 0.85;
                    video.playbackRate = adaptiveRate;
                  }
                } else {
                  wideGapStreak = 0;
                }
                lastSampledBucket = bucket;
                lastDecodedMediaTime = mt;
                scanPositionSec = mt;
                processSampledVideoFrame(mt);
              }

              if (livePendingExtractions.length > 0) {
                extractingNow = true;
                if (stallTimer !== null) globalThis.clearTimeout(stallTimer);
                video.pause();
                drainChain = drainChain.then(async () => {
                  await drainLiveExtractions(mt);
                  extractingNow = false;
                  if (finished || this.abortRequested || mt >= duration - 0.08 || video.ended) {
                    done();
                    return;
                  }
                  video.playbackRate = adaptiveRate;
                  resetStallTimer();
                  scheduleRvfc();
                  video.play().catch(() => {
                    done();
                  });
                });
                return;
              }

              if (mt >= duration - 0.08 || video.ended) {
                done();
                return;
              }
              scheduleRvfc();
            };

            video.addEventListener('ended', onEnded);
            video.addEventListener('error', done, { once: true });
            video.playbackRate = adaptiveRate;
            resetStallTimer();
            scheduleRvfc();
            video.play().catch(() => {
              done();
            });
          });

          await drainChain;
        }
      }

      // Kalan kısım varsa veya <=1080p videodaysak %100 deterministik ileri adımlarla canlı ayıkla:
      // Uzun (>90 sn) videolarda geçiş/hareket anlarında ve plato kazananı zaten kesinleştiğinde
      // adım boyunu deterministik olarak büyütüp durağanlaşma başlangıcında hassas 0.115 sn'ye düşürerek
      // her taramada %100 BİREBİR AYNI sonucu korurken GOP seek süresini hızlandırır!
      const baseStepSec = maxVideoEdge > 1920 ? 0.16 : 1 / cfg.videoScanSampleFps;
      const resumeStartSec =
        lastDecodedMediaTime >= 0 ? lastDecodedMediaTime + baseStepSec : 0;

      if (!usedDeterministicWebCodecs && !this.abortRequested && resumeStartSec <= duration - 0.04) {
        let t = resumeStartSec;
        while (t <= duration + 0.001) {
          if (this.abortRequested) break;
          const targetTime = Math.min(duration, Math.round(t * 1000) / 1000);
          const seekOk = await seekVideoToTime(video, targetTime);
          if (seekOk && !video.seeking && video.readyState >= 2) {
            const actualTime = video.currentTime;
            if (
              !(
                lastDecodedMediaTime >= 0 &&
                Math.abs(actualTime - lastDecodedMediaTime) < 0.015 &&
                targetTime < duration - 0.02
              )
            ) {
              lastDecodedMediaTime = actualTime;
              scanPositionSec = actualTime;
              processSampledVideoFrame(actualTime);
              if (livePendingExtractions.length > 0) {
                await drainLiveExtractions(actualTime);
              }
            }
          }

          if (targetTime >= duration - 0.001) break;
          t += baseStepSec;
        }
      }

      void scanPositionSec;

      // Videonun sonundaki durağan yaprak platosunu tamamla (kayıt durdurulmadan önceki son kağıdı kaçırma!)
      if (!this.abortRequested && plateau) {
        enqueueFinishedPlateau(plateau, true);
        plateau = null;
      }
      if (!this.abortRequested && livePendingExtractions.length > 0) {
        await drainLiveExtractions(duration);
      }

      clearWinningVideoFrame();
      stagingCanvas.width = 0;
      stagingCanvas.height = 0;
      winningCanvas.width = 0;
      winningCanvas.height = 0;
      backupWinningCanvas.width = 0;
      backupWinningCanvas.height = 0;
      probeCanvas.width = 0;
      probeCanvas.height = 0;
      gpuStripCanvas.width = 0;
      gpuStripCanvas.height = 0;
      stripCanvas.width = 0;
      stripCanvas.height = 0;

      this.videoTelemetryOverride = null;
      this.emitTelemetry();

      if (!this.abortRequested && totalDecodedVideoFrames === 0) {
        throw new Error(
          'Video kareleri tarayıcıda çözülemedi (HEVC/H.265 donanım çözücüsü bu cihazda desteklenmiyor olabilir). Lütfen Chrome/Edge donanım hızlandırmasını açın veya videoyu MP4 (H.264) biçiminde kaydedin.'
        );
      }

      this.callbacks.onVideoProgress?.({
        currentTimeSec: duration,
        durationSec: duration,
        percent: 100,
        capturedPages: this.pages.length,
      });

      return [...this.pages];
    } finally {
      this.isVideoScanActive = false;
      this.videoTelemetryOverride = null;
      video.pause();
      video.removeAttribute('src');
      video.load();
      URL.revokeObjectURL(objectUrl);
      this.releaseScratchCanvases();
    }
  }

  /**
   * Kamera veya harici video dosyası olmadan boru hattını doğrudan test etmek için
   * sentetik video akışı çalıştırır.
   */
  public async runSyntheticTestStream(): Promise<ExtractedPageItem[]> {
    this.stopLiveCamera();
    this.abortRequested = false;
    this.stateMachine.reset();
    this.videoTelemetryOverride = null;

    const simW = 1280;
    const simH = 960;
    const canvas = document.createElement('canvas');
    canvas.width = simW;
    canvas.height = simH;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) throw new Error('Test tuvali oluşturulamadı.');

    const scenes: Array<{
      kind: 'sheet' | 'hand' | 'empty-desk';
      durationMs: number;
      title?: string;
      lines?: string[];
      quad?: PageQuad;
      isGrid?: boolean;
      tornLeft?: boolean;
    }> = [
      {
        kind: 'sheet',
        durationMs: 650,
        title: 'SINAVMATİK AI - MATEMATİK 1. YAZILI (ÖN YÜZ)',
        lines: [
          'Ad Soyad: Zeynep Kaya   Sınıf: 10-A   No: 418',
          'Soru 1) f(x) = 3x² - 12x + 7 parabolünün tepe noktasını bulunuz.',
          'Çözüm: r = -b / 2a = 12 / 6 = 2',
          '       k = f(2) = 3(4) - 24 + 7 = -5  => T(2, -5)',
          'Soru 2) Δ = b² - 4ac = 144 - 84 = 60 > 0 (İki reel kök vardır)',
        ],
        quad: [
          { x: 0.19, y: 0.08 },
          { x: 0.82, y: 0.11 },
          { x: 0.86, y: 0.91 },
          { x: 0.15, y: 0.89 },
        ],
      },
      { kind: 'hand', durationMs: 250 },
      {
        kind: 'sheet',
        durationMs: 650,
        title: 'KOPARILMIŞ KARELİ DEFTER YAPRAĞI (ARKA YÜZ)',
        lines: [
          'Soru 3 Çözüm Devamı (Kareli Yaprak):',
          '∫ (4x³ - 6x + 2) dx = x⁴ - 3x² + 2x + C',
          'Belirli integral [0 -> 2]: 16 - 12 + 4 = 8 birim kare.',
        ],
        quad: [
          { x: 0.22, y: 0.12 },
          { x: 0.79, y: 0.09 },
          { x: 0.81, y: 0.88 },
          { x: 0.18, y: 0.90 },
        ],
        isGrid: true,
        tornLeft: true,
      },
      { kind: 'hand', durationMs: 200 },
      { kind: 'empty-desk', durationMs: 550 },
      { kind: 'hand', durationMs: 200 },
      {
        kind: 'sheet',
        durationMs: 650,
        title: 'A5 KISA ÇALIŞMA NOTU (DOĞAL EN-BOY ORANI)',
        lines: [
          'Fizik Özeti - Newton Hareket Yasaları',
          '1. Eylemsizlik Prensibi: ΣF = 0 ise v = sabit',
          '2. Temel Yasa: F_net = m · a',
          '3. Etki - Tepki: F_12 = -F_21',
        ],
        quad: [
          { x: 0.24, y: 0.18 },
          { x: 0.77, y: 0.20 },
          { x: 0.79, y: 0.81 },
          { x: 0.22, y: 0.79 },
        ],
      },
    ];

    const totalSimMs = scenes.reduce((acc, s) => acc + s.durationMs, 0);
    let simClockMs = 0;
    const dtMs = 50;

    for (const scene of scenes) {
      if (this.abortRequested) break;
      const steps = Math.max(1, Math.round(scene.durationMs / dtMs));
      for (let s = 0; s < steps; s++) {
        if (this.abortRequested) break;
        simClockMs += dtMs;

        renderSyntheticScene(ctx, simW, simH, scene, s / steps);

        const sample = this.sampleFromCanvas(canvas);
        if (!sample) continue;

        const geoPreview = detectCornersGeometricFallback(
          sample.rgba,
          sample.width,
          sample.height
        );
        this.liveHasDocCache = geoPreview.hasDocument;
        this.liveCornersCache = geoPreview.hasDocument
          ? geoPreview.cornersNormalized
          : null;

        const candidate = this.stateMachine.stepFrame(
          sample.gray,
          sample.width,
          sample.height,
          simClockMs,
          simClockMs / 1000,
          this.settings.scanMode,
          () => {
            const imgData = ctx.getImageData(0, 0, simW, simH);
            return { rgba: imgData.data, width: simW, height: simH };
          }
        );

        if (candidate) {
          await this.handleCandidateCapture(candidate, {
            forceManualCapture: false,
            sawEmptySceneTransition: scene.kind === 'sheet',
            qualityScore: candidate.sharpnessScore,
          });
        }

        this.emitTelemetry();
        this.callbacks.onVideoProgress?.({
          currentTimeSec: simClockMs / 1000,
          durationSec: totalSimMs / 1000,
          percent: Math.min(100, Math.round((simClockMs / totalSimMs) * 100)),
          capturedPages: this.pages.length,
        });
      }
    }

    canvas.width = 0;
    canvas.height = 0;
    this.releaseScratchCanvases();
    return [...this.pages];
  }

  public async reprocessExistingPage(
    pageId: string,
    options: {
      cornersNormalized?: PageQuad;
      allowAutoDeskew?: boolean;
      rotateDelta?: OrientationAngle;
      enhancePages?: boolean;
    }
  ): Promise<void> {
    const idx = this.pages.findIndex((p) => p.id === pageId);
    if (idx < 0) return;
    const existing = this.pages[idx]!;

    const origBlob = await this.storage.getBlob(existing.originalStorageKey);
    if (!origBlob) {
      this.callbacks.onError?.('Orijinal kaynak kare depodan okunamadı.');
      return;
    }

    const decoded = await decodeBlobToRgba(origBlob);
    const nextEnhance = options.enhancePages ?? existing.enhanced;
    const nextCorners = options.cornersNormalized ?? existing.cornersNormalized;
    const nextRotation = (((existing.orientationAngle + (options.rotateDelta ?? 0)) %
      360) as OrientationAngle);

    const res = await this.workerHost.processFrame({
      requestId: `reproc_${pageId}_${Date.now()}`,
      rgbaBuffer: decoded.rgba.buffer as ArrayBuffer,
      width: decoded.width,
      height: decoded.height,
      enhancePages: nextEnhance,
      autoOrientation: false,
      overrideCornersNormalized: nextCorners,
      skipAutoDeskew: Boolean(options.cornersNormalized && !options.allowAutoDeskew),
      additionalRotation: nextRotation,
    });

    if (!res.warpedRgbaBuffer) return;

    const warpedRgba = new Uint8ClampedArray(res.warpedRgbaBuffer);
    const encoded = await encodePageOutputs(
      warpedRgba,
      res.warpedWidth,
      res.warpedHeight
    );

    await this.storage.putBlob(existing.storageKey, encoded.archivalBlob);
    await this.storage.putBlob(existing.aiStorageKey, encoded.aiBlob);

    URL.revokeObjectURL(existing.previewUrl);
    const previewUrl = URL.createObjectURL(encoded.previewBlob);

    this.pages[idx] = {
      ...existing,
      previewUrl,
      widthPx: res.warpedWidth,
      heightPx: res.warpedHeight,
      aspectRatio: res.warpedWidth / Math.max(1, res.warpedHeight),
      naturalWidthMm: res.naturalWidthMm,
      naturalHeightMm: res.naturalHeightMm,
      paperFormatLabel: res.paperFormatLabel,
      cornersNormalized: nextCorners,
      orientationAngle: nextRotation,
      enhanced: nextEnhance,
      inkCoverageRatio: res.inkCoverageRatio,
      isBlankCandidate: res.isBlankPage,
      strokeSignature: res.strokeSignature,
      denseInkMap48: res.denseInkMap48,
      inkMap160x224: !res.isBlankPage
        ? buildInkMap160x224(warpedRgba, res.warpedWidth, res.warpedHeight)
        : undefined,
    };

    this.callbacks.onPagesUpdated([...this.pages]);
    await this.persistSessionManifest();
  }

  public async getOriginalFrameUrl(pageId: string): Promise<string | null> {
    const found = this.pages.find((p) => p.id === pageId);
    if (!found) return null;
    const blob = await this.storage.getBlob(found.originalStorageKey);
    return blob ? URL.createObjectURL(blob) : null;
  }

  public async getArchivalPageUrl(pageId: string): Promise<string | null> {
    const found = this.pages.find((p) => p.id === pageId);
    if (!found) return null;
    const blob = await this.storage.getBlob(found.storageKey);
    return blob ? URL.createObjectURL(blob) : null;
  }

  public async expandPageMargins(
    pageId: string,
    ratio = 0.035
  ): Promise<void> {
    const found = this.pages.find((p) => p.id === pageId);
    if (!found) return;
    const expanded = expandQuadOutward(found.cornersNormalized, ratio);
    await this.reprocessExistingPage(pageId, {
      cornersNormalized: expanded,
      allowAutoDeskew: true,
    });
  }

  public async deletePage(pageId: string): Promise<void> {
    const idx = this.pages.findIndex((p) => p.id === pageId);
    if (idx < 0) return;
    const removed = this.pages[idx]!;

    URL.revokeObjectURL(removed.previewUrl);
    await Promise.all([
      this.storage.deleteBlob(removed.storageKey),
      this.storage.deleteBlob(removed.aiStorageKey),
      this.storage.deleteBlob(removed.originalStorageKey),
    ]);

    this.pageQualityScores.delete(removed.id);
    this.pages.splice(idx, 1);
    this.relabelPagesInPlace();
    this.callbacks.onPagesUpdated([...this.pages]);
    await this.persistSessionManifest();
    this.emitTelemetry();
  }

  public movePage(pageId: string, direction: 'up' | 'down'): void {
    const idx = this.pages.findIndex((p) => p.id === pageId);
    if (idx < 0) return;
    const targetIdx = direction === 'up' ? idx - 1 : idx + 1;
    if (targetIdx < 0 || targetIdx >= this.pages.length) return;

    const tmp = this.pages[idx]!;
    this.pages[idx] = this.pages[targetIdx]!;
    this.pages[targetIdx] = tmp;

    this.relabelPagesInPlace();
    this.callbacks.onPagesUpdated([...this.pages]);
    void this.persistSessionManifest();
  }

  public reverseAllPages(): void {
    if (this.pages.length < 2) return;
    this.pages.reverse();
    this.relabelPagesInPlace();
    this.callbacks.onPagesUpdated([...this.pages]);
    void this.persistSessionManifest();
    this.emitTelemetry();
  }

  public async clearAllPages(): Promise<void> {
    for (const p of this.pages) {
      URL.revokeObjectURL(p.previewUrl);
    }
    this.pages = [];
    this.pageQualityScores.clear();
    this.lastCapturedSampleCoarse = null;
    this.lastCapturedQualityScore = 0;
    this.liveAwaitingNextInkMap48 = null;
    this.liveLastCaptureNotice = null;
    this.duplexNextSide = 'front';
    this.duplexSheetCounter = 1;
    this.skippedBlankCount = 0;
    this.skippedDuplicateCount = 0;
    this.stateMachine.reset();
    await this.storage.clearSession();
    this.callbacks.onPagesUpdated([]);
    this.emitTelemetry();
  }

  /**
   * "Kaldığımız yerden devam": OPFS/IndexedDB oturum manifestinden önceki çekilen sayfaları geri yükler.
   */
  public async restoreSavedSession(): Promise<number> {
    if (this.isVideoScanActive || this.pages.length > 0) {
      return 0;
    }
    try {
      const raw = await this.storage.loadSessionManifest();
      if (!raw) return 0;
      const parsed = JSON.parse(raw) as {
        sessionId?: string;
        duplexNextSide?: 'front' | 'back';
        duplexSheetCounter?: number;
        pages?: Array<Omit<ExtractedPageItem, 'previewUrl' | 'aiOptimizedBlob' | 'inkMap160x224'>>;
      };
      if (!parsed.sessionId || !Array.isArray(parsed.pages) || parsed.pages.length === 0) {
        return 0;
      }

      await this.storage.adoptSessionId(parsed.sessionId);
      const restored: ExtractedPageItem[] = [];
      for (const meta of parsed.pages) {
        const blob =
          (await this.storage.getBlob(meta.aiStorageKey)) ??
          (await this.storage.getBlob(meta.storageKey));
        if (!blob) continue;
        restored.push({
          ...meta,
          previewUrl: URL.createObjectURL(blob),
        });
      }

      if (restored.length === 0) return 0;

      for (const old of this.pages) {
        URL.revokeObjectURL(old.previewUrl);
      }
      this.pages = restored;
      this.relabelPagesInPlace();
      if (parsed.duplexNextSide) this.duplexNextSide = parsed.duplexNextSide;
      if (parsed.duplexSheetCounter) this.duplexSheetCounter = parsed.duplexSheetCounter;
      this.callbacks.onPagesUpdated([...this.pages]);
      this.emitTelemetry();
      return restored.length;
    } catch {
      return 0;
    }
  }

  private async persistSessionManifest(): Promise<void> {
    try {
      if (this.pages.length === 0) {
        await this.storage.clearSessionManifest();
        return;
      }
      const serializablePages = this.pages.map((p) => {
        const { previewUrl: _url, aiOptimizedBlob: _blob, inkMap160x224: _map, ...rest } = p;
        return rest;
      });
      await this.storage.saveSessionManifest(
        JSON.stringify({
          sessionId: this.storage.getSessionId(),
          duplexNextSide: this.duplexNextSide,
          duplexSheetCounter: this.duplexSheetCounter,
          savedAt: Date.now(),
          pages: serializablePages,
        })
      );
    } catch {
      // Kalıcı kayıt başarısız olsa da taramayı kesme
    }
  }

  public async materializeExportBlobs(): Promise<{
    archivalBlobs: Blob[];
    enrichedPages: ExtractedPageItem[];
  }> {
    const archivalBlobs: Blob[] = [];
    const enrichedPages: ExtractedPageItem[] = [];

    for (const p of this.pages) {
      const arch = await this.storage.getBlob(p.storageKey);
      const ai = await this.storage.getBlob(p.aiStorageKey);
      if (arch) archivalBlobs.push(arch);
      enrichedPages.push({
        ...p,
        aiOptimizedBlob: ai ?? arch ?? undefined,
      });
    }

    return { archivalBlobs, enrichedPages };
  }

  public async dispose(): Promise<void> {
    this.stopLiveCamera();
    for (const p of this.pages) {
      URL.revokeObjectURL(p.previewUrl);
    }
    this.pages = [];
    this.workerHost.dispose();
    await this.storage.dispose();
  }

  private async handleCandidateCapture(
    candidate: {
      rgba: Uint8ClampedArray;
      width: number;
      height: number;
      sharpnessScore: number;
      sourceTimestampSec: number;
      sampleCoarse?: Float32Array;
      contrastDelta?: number;
    },
    opts: {
      forceManualCapture: boolean;
      sawEmptySceneTransition: boolean;
      qualityScore: number;
      overrideCornersNormalized?: PageQuad;
      manualAllowSoftGuards?: boolean;
      fastLiveMode?: boolean;
      maxOutputLongEdge?: number;
      liveHintCorners?: PageQuad;
      preEncodedOrigBlobPromise?: Promise<Blob>;
      isGalleryVideo?: boolean;
      isLiveCamera?: boolean;
    }
  ): Promise<boolean> {
    const origBlobPromise =
      opts.preEncodedOrigBlobPromise ??
      encodeRgbaToJpegBlob(
        candidate.rgba,
        candidate.width,
        candidate.height,
        PAGE_SCANNER_CONFIG.image.sourceFrameJpegQuality
      );

    const marginPreset = this.settings.edgeMarginPreset ?? 'balanced';
    const outwardMarginRatio =
      PAGE_SCANNER_CONFIG.image.edgeMarginRatios[marginPreset];

    const workerPromise = this.workerHost.processFrame({
      requestId: `frame_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
      rgbaBuffer: candidate.rgba.buffer as ArrayBuffer,
      width: candidate.width,
      height: candidate.height,
      enhancePages: this.settings.enhancePages,
      autoOrientation: this.settings.autoOrientation,
      outwardMarginRatio,
      overrideCornersNormalized: opts.overrideCornersNormalized,
      manualAllowSoftGuards: opts.manualAllowSoftGuards,
      fastLiveMode: opts.fastLiveMode,
      maxOutputLongEdge: opts.maxOutputLongEdge,
      liveHintCorners: opts.liveHintCorners,
    });

    const [origBlob, res] = await Promise.all([origBlobPromise, workerPromise]);

    this.stateMachine.notifyCaptureComplete(res.hasDocument);
    this.liveHasDocCache = res.hasDocument;
    this.liveCornersCache = res.hasDocument ? res.cornersNormalized : null;

    if (!res.hasDocument || !res.warpedRgbaBuffer) {
      this.emitTelemetry();
      return false;
    }

    // Çoklu Sayfa & Yakınlaştırma/Kaydırma Mükerrer Koruması (Son 2 Sayfa):
    // - Boş zemin görülmediyse (sawEmptySceneTransition === false; ör. el kamerasının yaklaştırılması veya
    //   kenardan taşan kağıdın ortaya çekilmesi): ölçek+kaydırma toleranslı 48x48 eşleşmeyle aynı kağıdı tanır.
    // - Boş zemin görüldüyse bile (kağıt kaldırılıp aynı kağıt düzeltilerek geri konduysa): sıkı kimlik
    //   eşleşmesi ile mükerrer eklemek yerine daha net/elsiz kareyle yerinde günceller!
    const detectorFidelity = res.detectorUsed === 'onnx-yolo-obb' ? 0.62 : 1.0;
    const effectiveCaptureQuality = opts.qualityScore * detectorFidelity;
    const warpedRgba = new Uint8ClampedArray(res.warpedRgbaBuffer);

    // Yalnızca "Galeriden Video Seç" boru hattı için: Yapay zeka (YOLO/DocAligner) belge bulamayıp
    // geometrik yedeğe düştüğünde siyah/parlak masa yansıması (ör. timsah desenli masa) kağıt
    // sanılmışsa üst/alt koyu şerit ve gövde beyazlığı kontrolüyle reddet!
    if (
      opts.isGalleryVideo &&
      !opts.forceManualCapture &&
      res.detectorUsed === 'geometric-fallback' &&
      isGalleryWarpedNonPaperSurface(warpedRgba, res.warpedWidth, res.warpedHeight)
    ) {
      this.emitTelemetry();
      return false;
    }

    const currInkMap160 = !res.isBlankPage
      ? buildInkMap160x224(warpedRgba, res.warpedWidth, res.warpedHeight)
      : undefined;

    if (!opts.forceManualCapture && this.pages.length > 0) {
      if (opts.isLiveCamera) {
        // CANLI KAMERA GÜVENLİ MÜKERRER KORUMASI:
        // 1) Yalnızca bir önceki onaylı sayfaya (son sayfa) karşı kontrol yapar — önceki öğrencilerle asla çakışmaz.
        // 2) Onaylanmış bir sayfanın üzerine ASLA yazmaz (replacePageAtIndex çağrılmaz -> sayfa kaybı / sayaç uyuşmazlığı %0!).
        // 3) Yalnızca yüksek çözünürlüklü 160x224 tüm-20-yama sıkı el yazısı eşleşmesiyle gerçek aynı fiziksel kağıdı engeller.
        const prevPage = this.pages[this.pages.length - 1]!;
        const isExactSameLiveSheet =
          !res.isBlankPage &&
          !prevPage.isBlankCandidate &&
          Boolean(currInkMap160) &&
          Boolean(prevPage.inkMap160x224) &&
          isSamePhysicalSheetPatch160(
            currInkMap160,
            prevPage.inkMap160x224,
            true,
            false,
            true
          );

        if (isExactSameLiveSheet) {
          this.skippedDuplicateCount++;
          this.emitTelemetry();
          return false;
        }
      } else {
        const lookbackDepth = opts.isGalleryVideo ? 24 : 5;
        const minCheckIdx = Math.max(0, this.pages.length - lookbackDepth);
        for (let k = this.pages.length - 1; k >= minCheckIdx; k--) {
          const existingPage = this.pages[k]!;
          const isImmediatePrev = k === this.pages.length - 1;
          const strictIdentity = !isImmediatePrev || opts.sawEmptySceneTransition;

          const unmovedInCamera =
            isImmediatePrev &&
            !opts.sawEmptySceneTransition &&
            candidate.sampleCoarse &&
            this.lastCapturedSampleCoarse
              ? computeCoarseMotionMetrics(
                  candidate.sampleCoarse,
                  this.lastCapturedSampleCoarse
                ).coarseCoreActiveRatio < 0.06
              : false;

          const strokeSim = computeStrokeSimilarity(
            res.strokeSignature,
            existingPage.strokeSignature
          );

          const useCameraReframeTolerance =
            isImmediatePrev ||
            res.detectorUsed === 'onnx-yolo-obb' ||
            existingPage.detectorUsed === 'onnx-yolo-obb';

          const isHighMtfPair =
            Math.max(candidate.sharpnessScore, existingPage.sharpnessScore) >= 3000;

          const sameAlignedSheet =
            !res.isBlankPage && !existingPage.isBlankCandidate
              ? isHighMtfPair && currInkMap160 && existingPage.inkMap160x224
                ? isSamePhysicalSheetPatch160(
                    currInkMap160,
                    existingPage.inkMap160x224,
                    strictIdentity,
                    unmovedInCamera
                  )
                : isSamePhysicalSheetAligned(
                    res.denseInkMap48,
                    existingPage.denseInkMap48,
                    strictIdentity,
                    useCameraReframeTolerance
                  )
              : unmovedInCamera && res.isBlankPage && existingPage.isBlankCandidate;

          if (
            sameAlignedSheet ||
            (!res.denseInkMap48 &&
              unmovedInCamera &&
              strokeSim >= PAGE_SCANNER_CONFIG.image.exactDuplicateSimilarityThreshold)
          ) {
            const prevQual =
              this.pageQualityScores.get(existingPage.id) ?? this.lastCapturedQualityScore;
            if (effectiveCaptureQuality > prevQual * 1.01) {
              await this.replacePageAtIndex(
                k,
                res,
                origBlob,
                candidate,
                effectiveCaptureQuality,
                currInkMap160
              );
              return true;
            }
            this.skippedDuplicateCount++;
            this.emitTelemetry();
            return false;
          }
        }
      }
    }

    const encoded = await encodePageOutputs(
      warpedRgba,
      res.warpedWidth,
      res.warpedHeight
    );

    const id = `page_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
    const storageKey = `${id}_archival.jpg`;
    const aiStorageKey = `${id}_ai1800.jpg`;
    const originalStorageKey = `${id}_source.jpg`;

    await Promise.all([
      this.storage.putBlob(storageKey, encoded.archivalBlob),
      this.storage.putBlob(aiStorageKey, encoded.aiBlob),
      this.storage.putBlob(originalStorageKey, origBlob),
    ]);

    const previewUrl = URL.createObjectURL(encoded.previewBlob);
    const numbering = this.nextPageNumbering(this.pages.length + 1);

    const newItem: ExtractedPageItem = {
      id,
      pageNumber: this.pages.length + 1,
      sheetNumber: numbering.sheetNumber,
      side: numbering.side,
      label: numbering.label,
      storageKey,
      aiStorageKey,
      originalStorageKey,
      previewUrl,
      widthPx: res.warpedWidth,
      heightPx: res.warpedHeight,
      aspectRatio: res.warpedWidth / Math.max(1, res.warpedHeight),
      naturalWidthMm: res.naturalWidthMm,
      naturalHeightMm: res.naturalHeightMm,
      paperFormatLabel: res.paperFormatLabel,
      cornersNormalized: res.cornersNormalized,
      cornerConfidence: res.cornerConfidence,
      detectorUsed: res.detectorUsed,
      orientationAngle: res.orientationAngle,
      orientationConfidence: res.orientationConfidence,
      sharpnessScore: Math.round(candidate.sharpnessScore * 10) / 10,
      inkCoverageRatio: res.inkCoverageRatio,
      isBlankCandidate: res.isBlankPage,
      enhanced: this.settings.enhancePages,
      sourceTimestampSec: Math.round(candidate.sourceTimestampSec * 100) / 100,
      strokeSignature: res.strokeSignature,
      denseInkMap48: res.denseInkMap48,
      inkMap160x224: currInkMap160,
    };

    this.pageQualityScores.set(id, effectiveCaptureQuality);
    this.lastCapturedQualityScore = effectiveCaptureQuality;
    if (candidate.sampleCoarse) {
      this.lastCapturedSampleCoarse = candidate.sampleCoarse.slice();
    }
    this.pages.push(newItem);
    this.callbacks.onPagesUpdated([...this.pages]);
    await this.persistSessionManifest();
    this.emitTelemetry();
    return true;
  }

  private async replacePageAtIndex(
    targetIdx: number,
    res: Awaited<ReturnType<InlineScannerWorkerHost['processFrame']>>,
    origBlob: Blob,
    candidate: {
      sharpnessScore: number;
      sourceTimestampSec: number;
      sampleCoarse?: Float32Array;
    },
    qualityScore: number,
    currInkMap160?: Float32Array
  ): Promise<void> {
    if (targetIdx < 0 || targetIdx >= this.pages.length || !res.warpedRgbaBuffer) return;
    const prev = this.pages[targetIdx]!;

    const warpedRgba = new Uint8ClampedArray(res.warpedRgbaBuffer);
    const nextInkMap160 =
      currInkMap160 ??
      (!res.isBlankPage
        ? buildInkMap160x224(warpedRgba, res.warpedWidth, res.warpedHeight)
        : undefined);
    const encoded = await encodePageOutputs(
      warpedRgba,
      res.warpedWidth,
      res.warpedHeight
    );

    await Promise.all([
      this.storage.putBlob(prev.storageKey, encoded.archivalBlob),
      this.storage.putBlob(prev.aiStorageKey, encoded.aiBlob),
      this.storage.putBlob(prev.originalStorageKey, origBlob),
    ]);

    URL.revokeObjectURL(prev.previewUrl);
    const previewUrl = URL.createObjectURL(encoded.previewBlob);

    this.pages[targetIdx] = {
      ...prev,
      previewUrl,
      widthPx: res.warpedWidth,
      heightPx: res.warpedHeight,
      aspectRatio: res.warpedWidth / Math.max(1, res.warpedHeight),
      naturalWidthMm: res.naturalWidthMm,
      naturalHeightMm: res.naturalHeightMm,
      paperFormatLabel: res.paperFormatLabel,
      cornersNormalized: res.cornersNormalized,
      cornerConfidence: res.cornerConfidence,
      detectorUsed: res.detectorUsed,
      orientationAngle: res.orientationAngle,
      orientationConfidence: res.orientationConfidence,
      sharpnessScore: Math.round(candidate.sharpnessScore * 10) / 10,
      inkCoverageRatio: res.inkCoverageRatio,
      isBlankCandidate: res.isBlankPage,
      sourceTimestampSec: Math.round(candidate.sourceTimestampSec * 100) / 100,
      strokeSignature: res.strokeSignature,
      denseInkMap48: res.denseInkMap48,
      inkMap160x224: nextInkMap160,
    };

    this.pageQualityScores.set(prev.id, qualityScore);
    if (targetIdx === this.pages.length - 1) {
      this.lastCapturedQualityScore = qualityScore;
      if (candidate.sampleCoarse) {
        this.lastCapturedSampleCoarse = candidate.sampleCoarse.slice();
      }
    }
    this.callbacks.onPagesUpdated([...this.pages]);
    void this.persistSessionManifest();
    this.emitTelemetry();
  }

  private nextPageNumbering(pageNum: number): {
    sheetNumber: number;
    side: PageSideLabel;
    label: string;
  } {
    if (this.settings.scanMode === 'single-sided') {
      return {
        sheetNumber: pageNum,
        side: 'single',
        label: `Sayfa ${pageNum} (Ön)`,
      };
    }

    if (this.settings.scanMode === 'double-sided') {
      const sheet = this.duplexSheetCounter;
      const side = this.duplexNextSide;
      if (this.duplexNextSide === 'front') {
        this.duplexNextSide = 'back';
      } else {
        this.duplexNextSide = 'front';
        this.duplexSheetCounter++;
      }
      return {
        sheetNumber: sheet,
        side,
        label: `Yaprak ${sheet} • ${side === 'front' ? 'Ön' : 'Arka'}`,
      };
    }

    return {
      sheetNumber: pageNum,
      side: 'single',
      label: `Sayfa ${pageNum}`,
    };
  }

  private relabelPagesInPlace(): void {
    const mode: ScanPageMode = this.settings.scanMode;
    for (let i = 0; i < this.pages.length; i++) {
      const pageNum = i + 1;
      const cur = this.pages[i]!;
      if (mode === 'single-sided') {
        this.pages[i] = {
          ...cur,
          pageNumber: pageNum,
          sheetNumber: pageNum,
          side: 'single',
          label: `Sayfa ${pageNum} (Ön)`,
        };
      } else if (mode === 'double-sided') {
        const sheetNum = Math.floor(i / 2) + 1;
        const side: PageSideLabel = i % 2 === 0 ? 'front' : 'back';
        this.pages[i] = {
          ...cur,
          pageNumber: pageNum,
          sheetNumber: sheetNum,
          side,
          label: `Yaprak ${sheetNum} • ${side === 'front' ? 'Ön' : 'Arka'}`,
        };
      } else {
        this.pages[i] = {
          ...cur,
          pageNumber: pageNum,
          sheetNumber: pageNum,
          side: 'single',
          label: `Sayfa ${pageNum}`,
        };
      }
    }
    this.duplexSheetCounter = Math.floor(this.pages.length / 2) + 1;
    this.duplexNextSide = this.pages.length % 2 === 0 ? 'front' : 'back';
  }

  /**
   * Video dosyasından tek geçişte en-boy oranını koruyarak (~270x480) hem hareket/plato
   * hem el girişi hem de optik odak puanını ölçen birleşik analiz örnekleyicisi.
   * 4K kareleri iki ayrı tuvale çizme yükünü yarıya indirir ve dikey video oranını bozmaz.
   */
  private sampleAnalysisFrame(
    sourceEl: HTMLVideoElement | HTMLCanvasElement,
    srcW?: number,
    srcH?: number,
    maxAnalysisEdge = 480
  ): {
    rgba: Uint8ClampedArray;
    gray: Uint8Array;
    width: number;
    height: number;
  } | null {
    const vw =
      srcW ??
      (sourceEl instanceof HTMLVideoElement ? sourceEl.videoWidth : sourceEl.width);
    const vh =
      srcH ??
      (sourceEl instanceof HTMLVideoElement ? sourceEl.videoHeight : sourceEl.height);
    if (vw === 0 || vh === 0) return null;

    const scale = Math.min(1, maxAnalysisEdge / Math.max(vw, vh));
    const aw = Math.max(64, Math.round(vw * scale));
    const ah = Math.max(64, Math.round(vh * scale));

    if (!this.focusCanvas) {
      this.focusCanvas = document.createElement('canvas');
      this.focusCtx = this.focusCanvas.getContext('2d', {
        willReadFrequently: true,
      });
    }
    if (!this.focusCtx || !this.focusCanvas) return null;

    if (this.focusCanvas.width !== aw || this.focusCanvas.height !== ah) {
      this.focusCanvas.width = aw;
      this.focusCanvas.height = ah;
    }

    // İki aşamalı GPU->CPU küçültme: Canlı <video> dokusunu veya 4K dondurulmuş `stagingCanvas`
    // tuvalini GPU üzerinde önce küçük tuvale çizerek tam kare 33 MB CPU geri-okuma darboğazını
    // ortadan kaldırır (sıfır kare kayması + ~60x düşük bellek okuma)!
    if (
      sourceEl instanceof HTMLVideoElement ||
      Math.max(vw, vh) > maxAnalysisEdge * 1.5
    ) {
      if (!this.gpuFocusCanvas) {
        this.gpuFocusCanvas = document.createElement('canvas');
        this.gpuFocusCtx = this.gpuFocusCanvas.getContext('2d', { alpha: false });
      }
      if (this.gpuFocusCanvas && this.gpuFocusCtx) {
        if (this.gpuFocusCanvas.width !== aw || this.gpuFocusCanvas.height !== ah) {
          this.gpuFocusCanvas.width = aw;
          this.gpuFocusCanvas.height = ah;
        }
        this.gpuFocusCtx.drawImage(sourceEl, 0, 0, aw, ah);
        this.focusCtx.drawImage(this.gpuFocusCanvas, 0, 0);
      } else {
        this.focusCtx.drawImage(sourceEl, 0, 0, aw, ah);
      }
    } else {
      this.focusCtx.drawImage(sourceEl, 0, 0, aw, ah);
    }

    const imgData = this.focusCtx.getImageData(0, 0, aw, ah);
    const gray = rgbaToGrayscale(imgData.data, aw * ah);
    return { rgba: imgData.data, gray, width: aw, height: ah };
  }

  private sampleAnalysisFrameFromVideoFrame(
    frame: VideoFrame,
    rotationDeg: 0 | 90 | 180 | 270,
    displayW: number,
    displayH: number
  ): {
    rgba: Uint8ClampedArray;
    gray: Uint8Array;
    width: number;
    height: number;
  } | null {
    if (displayW === 0 || displayH === 0) return null;
    const maxAnalysisEdge = 480;
    const scale = Math.min(1, maxAnalysisEdge / Math.max(displayW, displayH));
    const aw = Math.max(64, Math.round(displayW * scale));
    const ah = Math.max(64, Math.round(displayH * scale));

    if (!this.gpuFocusCanvas) {
      this.gpuFocusCanvas = document.createElement('canvas');
      this.gpuFocusCtx = this.gpuFocusCanvas.getContext('2d', { alpha: false });
    }
    if (!this.focusCanvas) {
      this.focusCanvas = document.createElement('canvas');
      this.focusCtx = this.focusCanvas.getContext('2d', {
        willReadFrequently: true,
      });
    }
    if (!this.focusCtx || !this.focusCanvas) return null;

    if (this.focusCanvas.width !== aw || this.focusCanvas.height !== ah) {
      this.focusCanvas.width = aw;
      this.focusCanvas.height = ah;
    }

    if (this.gpuFocusCanvas && this.gpuFocusCtx) {
      if (this.gpuFocusCanvas.width !== aw || this.gpuFocusCanvas.height !== ah) {
        this.gpuFocusCanvas.width = aw;
        this.gpuFocusCanvas.height = ah;
      }
      // İki aşamalı GPU->CPU küçültme: 4K VideoFrame GPU üzerinde 270x480'e döndürülüp küçültülür,
      // ardından CPU'ya 33 MB yerine yalnızca 0.5 MB geri okunur (~3x-4x daha hızlı!)
      drawRotatedVideoFrame(this.gpuFocusCtx, frame, rotationDeg, aw, ah);
      this.focusCtx.drawImage(this.gpuFocusCanvas, 0, 0);
    } else {
      drawRotatedVideoFrame(this.focusCtx, frame, rotationDeg, aw, ah);
    }
    const imgData = this.focusCtx.getImageData(0, 0, aw, ah);
    const gray = rgbaToGrayscale(imgData.data, aw * ah);
    return { rgba: imgData.data, gray, width: aw, height: ah };
  }

  private sampleLowResFrame(videoEl: HTMLVideoElement): {
    rgba: Uint8ClampedArray;
    gray: Uint8Array;
    width: number;
    height: number;
  } | null {
    const sw = PAGE_SCANNER_CONFIG.motion.sampleWidth;
    const sh = PAGE_SCANNER_CONFIG.motion.sampleHeight;
    if (!this.sampleCanvas) {
      this.sampleCanvas = document.createElement('canvas');
      this.sampleCanvas.width = sw;
      this.sampleCanvas.height = sh;
      this.sampleCtx = this.sampleCanvas.getContext('2d', {
        willReadFrequently: true,
      });
    }
    if (!this.sampleCtx) return null;
    this.sampleCtx.drawImage(videoEl, 0, 0, sw, sh);
    const imgData = this.sampleCtx.getImageData(0, 0, sw, sh);
    const gray = rgbaToGrayscale(imgData.data, sw * sh);
    return { rgba: imgData.data, gray, width: sw, height: sh };
  }

  private sampleFromCanvas(srcCanvas: HTMLCanvasElement): {
    rgba: Uint8ClampedArray;
    gray: Uint8Array;
    width: number;
    height: number;
  } | null {
    const sw = PAGE_SCANNER_CONFIG.motion.sampleWidth;
    const sh = PAGE_SCANNER_CONFIG.motion.sampleHeight;
    if (!this.sampleCanvas) {
      this.sampleCanvas = document.createElement('canvas');
      this.sampleCanvas.width = sw;
      this.sampleCanvas.height = sh;
      this.sampleCtx = this.sampleCanvas.getContext('2d', {
        willReadFrequently: true,
      });
    }
    if (!this.sampleCtx) return null;
    this.sampleCtx.drawImage(srcCanvas, 0, 0, sw, sh);
    const imgData = this.sampleCtx.getImageData(0, 0, sw, sh);
    const gray = rgbaToGrayscale(imgData.data, sw * sh);
    return { rgba: imgData.data, gray, width: sw, height: sh };
  }

  private captureFullResRgba(videoEl: HTMLVideoElement): {
    rgba: Uint8ClampedArray;
    width: number;
    height: number;
  } | null {
    const vw = videoEl.videoWidth;
    const vh = videoEl.videoHeight;
    if (vw === 0 || vh === 0) return null;

    const maxEdge = PAGE_SCANNER_CONFIG.image.maxSourceCaptureEdgePx;
    const scale = Math.min(1, maxEdge / Math.max(vw, vh));
    const cw = Math.max(64, Math.round(vw * scale));
    const ch = Math.max(64, Math.round(vh * scale));

    if (!this.fullCanvas) {
      this.fullCanvas = document.createElement('canvas');
      this.fullCtx = this.fullCanvas.getContext('2d', {
        willReadFrequently: true,
      });
    }
    if (!this.fullCtx || !this.fullCanvas) return null;

    if (this.fullCanvas.width !== cw || this.fullCanvas.height !== ch) {
      this.fullCanvas.width = cw;
      this.fullCanvas.height = ch;
    }

    this.fullCtx.drawImage(videoEl, 0, 0, cw, ch);
    const imgData = this.fullCtx.getImageData(0, 0, cw, ch);
    return { rgba: imgData.data, width: cw, height: ch };
  }

  private releaseScratchCanvases(): void {
    if (this.sampleCanvas) {
      this.sampleCanvas.width = 0;
      this.sampleCanvas.height = 0;
      this.sampleCanvas = null;
      this.sampleCtx = null;
    }
    if (this.focusCanvas) {
      this.focusCanvas.width = 0;
      this.focusCanvas.height = 0;
      this.focusCanvas = null;
      this.focusCtx = null;
    }
    if (this.gpuFocusCanvas) {
      this.gpuFocusCanvas.width = 0;
      this.gpuFocusCanvas.height = 0;
      this.gpuFocusCanvas = null;
      this.gpuFocusCtx = null;
    }
    if (this.fullCanvas) {
      this.fullCanvas.width = 0;
      this.fullCanvas.height = 0;
      this.fullCanvas = null;
      this.fullCtx = null;
    }
    for (const c of this.burstCanvases) {
      c.width = 0;
      c.height = 0;
    }
    this.burstCanvases = [];
  }

  private emitTelemetry(): void {
    const baseSnap =
      this.videoTelemetryOverride ??
      this.stateMachine.getSnapshot(this.settings.scanMode);

    const liveActive = this.liveRunning && !this.videoTelemetryOverride;
    const mappedState = liveActive
      ? this.livePhase === 'locking'
        ? 'SETTLING'
        : this.livePhase === 'bursting' || this.livePhase === 'processing'
          ? 'CAPTURING'
          : this.livePhase === 'awaiting-next'
            ? 'PAGE_STABLE'
            : 'WAITING_FOR_SHEET'
      : baseSnap.state;

    this.callbacks.onTelemetryUpdated({
      ...baseSnap,
      state: mappedState,
      globalDiffScore: liveActive ? this.liveLastMotionDiff : baseSnap.globalDiffScore,
      coreMotionRatio: liveActive ? this.liveLastMotionRatio : baseSnap.coreMotionRatio,
      sharpnessScore: liveActive ? this.liveLastSharpness : baseSnap.sharpnessScore,
      settlingProgress: liveActive ? this.liveLockProgress : baseSnap.settlingProgress,
      liveCornersNormalized: this.liveCornersCache,
      hasDocumentInView: this.liveHasDocCache,
      capturedCount: this.pages.length,
      skippedBlankCount: this.skippedBlankCount,
      skippedDuplicateCount: this.skippedDuplicateCount,
      framing: liveActive ? this.liveFraming : null,
      livePhase: liveActive ? this.livePhase : 'idle',
      liveLockProgress: liveActive ? this.liveLockProgress : 0,
      liveBurstCount: this.liveBurstCount,
      liveBurstTotal: this.liveBurstTotal,
      lastCaptureNotice: this.liveLastCaptureNotice,
      lastCaptureTimestampMs: this.liveLastCaptureTsMs,
      pendingReviewPageId: this.livePendingReviewPageId,
      liveAutoCaptureEnabled: this.liveAutoCaptureEnabled,
      liveFrozenPreviewUrl: liveActive ? this.liveFrozenPreviewUrl : null,
      cameraCapabilities: this.liveCameraCapabilities,
    });
  }
}

/**
 * Tarayıcı H.264/HEVC donanım çözücüsünün hedef zamana gerçekten ulaşmasını bekler.
 * 450 ms'lik erken zaman aşımı hatası giderilmiştir; `seeking === false` ve `readyState >= 2` doğrulanır.
 */
async function seekVideoToTime(
  video: HTMLVideoElement,
  targetSec: number
): Promise<boolean> {
  if (
    !video.seeking &&
    Math.abs(video.currentTime - targetSec) < 0.008 &&
    video.readyState >= 2
  ) {
    return true;
  }

  const effectiveTarget =
    video.readyState < 2 && targetSec === 0 ? 0.001 : targetSec;

  const seekCompleted = await new Promise<boolean>((resolve) => {
    let settled = false;
    const finish = (ok: boolean) => {
      if (settled) return;
      settled = true;
      video.removeEventListener('seeked', onSeeked);
      video.removeEventListener('error', onError);
      globalThis.clearTimeout(timer);
      resolve(ok);
    };
    const onSeeked = () => finish(true);
    const onError = () => finish(false);
    const timer = globalThis.setTimeout(() => finish(!video.seeking), 4000);

    video.addEventListener('seeked', onSeeked, { once: true });
    video.addEventListener('error', onError, { once: true });
    try {
      video.currentTime = effectiveTarget;
    } catch {
      finish(false);
    }
  });

  if (!seekCompleted) return false;

  if (video.readyState < 2) {
    await new Promise<void>((resolve) => {
      const done = () => {
        globalThis.clearTimeout(tId);
        resolve();
      };
      const tId = globalThis.setTimeout(done, 500);
      video.addEventListener('canplay', done, { once: true });
    });
  }

  return !video.seeking && video.readyState >= 2;
}

async function encodeRgbaToJpegBlob(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  quality: number
): Promise<Blob> {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    canvas.width = 0;
    canvas.height = 0;
    throw new Error('2D tuval bağlamı oluşturulamadı.');
  }

  const clampedCopy = new Uint8ClampedArray(rgba.byteLength);
  clampedCopy.set(rgba);
  const imgData = new ImageData(clampedCopy, width, height);
  ctx.putImageData(imgData, 0, 0);

  const blob = await canvasToJpegBlob(canvas, quality);
  canvas.width = 0;
  canvas.height = 0;
  return blob;
}

async function encodePageOutputs(
  rgba: Uint8ClampedArray,
  width: number,
  height: number
): Promise<{
  archivalBlob: Blob;
  aiBlob: Blob;
  previewBlob: Blob;
}> {
  const srcCanvas = document.createElement('canvas');
  srcCanvas.width = width;
  srcCanvas.height = height;
  const srcCtx = srcCanvas.getContext('2d');
  if (!srcCtx) {
    srcCanvas.width = 0;
    srcCanvas.height = 0;
    throw new Error('2D tuval bağlamı alınamadı.');
  }

  const clampedCopy = new Uint8ClampedArray(rgba.byteLength);
  clampedCopy.set(rgba);
  srcCtx.putImageData(new ImageData(clampedCopy, width, height), 0, 0);

  try {
    const [archivalBlob, aiBlob, previewBlob] = await Promise.all([
      canvasToJpegBlob(
        srcCanvas,
        PAGE_SCANNER_CONFIG.image.archivalJpegQuality
      ),
      resizeCanvasToJpegBlob(
        srcCanvas,
        width,
        height,
        PAGE_SCANNER_CONFIG.image.aiUploadMaxLongEdgePx,
        PAGE_SCANNER_CONFIG.image.aiUploadJpegQuality
      ),
      resizeCanvasToJpegBlob(
        srcCanvas,
        width,
        height,
        PAGE_SCANNER_CONFIG.image.previewMaxLongEdgePx,
        PAGE_SCANNER_CONFIG.image.previewJpegQuality
      ),
    ]);

    return { archivalBlob, aiBlob, previewBlob };
  } finally {
    srcCanvas.width = 0;
    srcCanvas.height = 0;
  }
}

function createQuickFrozenDataUrl(
  srcCanvas: HTMLCanvasElement,
  srcW: number,
  srcH: number,
  maxLongEdge = 640
): string | null {
  try {
    const scale = Math.min(1, maxLongEdge / Math.max(1, Math.max(srcW, srcH)));
    const dw = Math.max(64, Math.round(srcW * scale));
    const dh = Math.max(64, Math.round(srcH * scale));
    const tmp = document.createElement('canvas');
    tmp.width = dw;
    tmp.height = dh;
    const ctx = tmp.getContext('2d', { alpha: false });
    if (!ctx) return null;
    ctx.drawImage(srcCanvas, 0, 0, dw, dh);
    const url = tmp.toDataURL('image/jpeg', 0.72);
    tmp.width = 0;
    tmp.height = 0;
    return url;
  } catch {
    return null;
  }
}

async function resizeCanvasToJpegBlob(
  srcCanvas: HTMLCanvasElement,
  srcW: number,
  srcH: number,
  maxLongEdge: number,
  quality: number
): Promise<Blob> {
  const scale = Math.min(1, maxLongEdge / Math.max(srcW, srcH));
  const dw = Math.max(32, Math.round(srcW * scale));
  const dh = Math.max(32, Math.round(srcH * scale));

  const dst = document.createElement('canvas');
  dst.width = dw;
  dst.height = dh;
  const ctx = dst.getContext('2d');
  if (!ctx) {
    dst.width = 0;
    dst.height = 0;
    throw new Error('Ölçekleme tuvali oluşturulamadı.');
  }
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(srcCanvas, 0, 0, dw, dh);
  const blob = await canvasToJpegBlob(dst, quality);
  dst.width = 0;
  dst.height = 0;
  return blob;
}

function canvasToJpegBlob(
  canvas: HTMLCanvasElement,
  quality: number
): Promise<Blob> {
  return new Promise<Blob>((resolve, reject) => {
    canvas.toBlob(
      (b) => {
        if (b) resolve(b);
        else reject(new Error('JPEG kodlama başarısız oldu.'));
      },
      'image/jpeg',
      quality
    );
  });
}

async function decodeBlobToRgba(blob: Blob): Promise<{
  rgba: Uint8ClampedArray;
  width: number;
  height: number;
}> {
  if (typeof createImageBitmap === 'function') {
    const bmp = await createImageBitmap(blob);
    const canvas = document.createElement('canvas');
    canvas.width = bmp.width;
    canvas.height = bmp.height;
    const ctx = canvas.getContext('2d');
    if (!ctx) {
      bmp.close();
      canvas.width = 0;
      canvas.height = 0;
      throw new Error('Tuval açılamadı.');
    }
    ctx.drawImage(bmp, 0, 0);
    const width = bmp.width;
    const height = bmp.height;
    bmp.close();
    const data = ctx.getImageData(0, 0, width, height).data;
    canvas.width = 0;
    canvas.height = 0;
    return { rgba: data, width, height };
  }

  const url = URL.createObjectURL(blob);
  try {
    const img = await new Promise<HTMLImageElement>((resolve, reject) => {
      const el = new Image();
      el.onload = () => resolve(el);
      el.onerror = () => reject(new Error('Görsel okunamadı.'));
      el.src = url;
    });
    const canvas = document.createElement('canvas');
    canvas.width = img.naturalWidth;
    canvas.height = img.naturalHeight;
    const ctx = canvas.getContext('2d')!;
    ctx.drawImage(img, 0, 0);
    const data = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
    const w = canvas.width;
    const h = canvas.height;
    canvas.width = 0;
    canvas.height = 0;
    return { rgba: data, width: w, height: h };
  } finally {
    URL.revokeObjectURL(url);
  }
}

function renderSyntheticScene(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  scene: {
    kind: 'sheet' | 'hand' | 'empty-desk';
    title?: string;
    lines?: string[];
    quad?: PageQuad;
    isGrid?: boolean;
    tornLeft?: boolean;
  },
  progress: number
): void {
  ctx.fillStyle = '#293241';
  ctx.fillRect(0, 0, w, h);

  if (scene.kind === 'empty-desk') {
    return;
  }

  if (scene.kind === 'hand') {
    const hx = w * (0.15 + progress * 0.65);
    ctx.fillStyle = '#cbd5e1';
    ctx.beginPath();
    ctx.moveTo(hx, h * 0.12);
    ctx.lineTo(hx + w * 0.42, h * 0.22);
    ctx.lineTo(hx + w * 0.36, h * 0.88);
    ctx.lineTo(hx - w * 0.05, h * 0.78);
    ctx.closePath();
    ctx.fill();
    return;
  }

  const quad = scene.quad ?? [
    { x: 0.2, y: 0.1 },
    { x: 0.8, y: 0.1 },
    { x: 0.82, y: 0.9 },
    { x: 0.18, y: 0.9 },
  ];

  ctx.save();
  ctx.beginPath();
  ctx.moveTo(quad[0].x * w, quad[0].y * h);
  ctx.lineTo(quad[1].x * w, quad[1].y * h);
  ctx.lineTo(quad[2].x * w, quad[2].y * h);
  if (scene.tornLeft) {
    const steps = 18;
    for (let i = 0; i <= steps; i++) {
      const t = i / steps;
      const bx = quad[3].x * w + (quad[0].x * w - quad[3].x * w) * t;
      const by = quad[3].y * h + (quad[0].y * h - quad[3].y * h) * t;
      const jag = i % 2 === 0 ? -5 : 5;
      ctx.lineTo(bx + jag, by);
    }
  } else {
    ctx.lineTo(quad[3].x * w, quad[3].y * h);
  }
  ctx.closePath();
  ctx.fillStyle = '#f1f5f9';
  ctx.fill();
  ctx.clip();

  ctx.fillStyle = 'rgba(15, 23, 42, 0.14)';
  ctx.beginPath();
  ctx.ellipse(w * 0.62, h * 0.68, w * 0.26, h * 0.22, -0.3, 0, Math.PI * 2);
  ctx.fill();

  const leftX = Math.min(quad[0].x, quad[3].x) * w + 48;
  const rightX = Math.max(quad[1].x, quad[2].x) * w - 36;
  const topY = Math.min(quad[0].y, quad[1].y) * h + 52;
  const botY = Math.max(quad[2].y, quad[3].y) * h - 36;

  if (scene.isGrid) {
    ctx.strokeStyle = '#cbd5e1';
    ctx.lineWidth = 1;
    for (let gx = leftX - 24; gx < rightX + 24; gx += 22) {
      ctx.beginPath();
      ctx.moveTo(gx, topY - 30);
      ctx.lineTo(gx, botY + 20);
      ctx.stroke();
    }
    for (let gy = topY - 30; gy < botY + 20; gy += 22) {
      ctx.beginPath();
      ctx.moveTo(leftX - 24, gy);
      ctx.lineTo(rightX + 24, gy);
      ctx.stroke();
    }
  }

  ctx.fillStyle = '#0f172a';
  ctx.font = 'bold 21px sans-serif';
  if (scene.title) {
    ctx.fillText(scene.title, leftX, topY + 18);
  }

  ctx.strokeStyle = '#334155';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(leftX, topY + 32);
  ctx.lineTo(rightX - 16, topY + 32);
  ctx.stroke();

  ctx.fillStyle = '#1e3a8a';
  ctx.font = '20px serif';
  const lines = scene.lines ?? [];
  for (let i = 0; i < lines.length; i++) {
    ctx.fillText(lines[i]!, leftX, topY + 76 + i * 48);
  }

  ctx.restore();
}
