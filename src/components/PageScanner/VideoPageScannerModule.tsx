import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  Camera,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Files,
  FileText,
  Film,
  HelpCircle,
  History,
  Layers,
  Lock,
  Sparkles,
  X,
} from 'lucide-react';
import { PAGE_SCANNER_CHANGELOG, PAGE_SCANNER_CONFIG } from './config';
import {
  buildNaturalAspectPdf,
  buildPagesZipBlob,
  triggerIframeSafeDownload,
} from './pdfExporter';
import type {
  ExtractedPageItem,
  ModelLoadStatus,
  MotionTelemetry,
  OrientationAngle,
  PageQuad,
  ScannerPipelineSettings,
  ScanPageMode,
  StorageBackendType,
  VideoPageScannerProps,
} from './types';
import { CornerRefineModal } from './ui/CornerRefineModal';
import { LiveCaptureStage } from './ui/LiveCaptureStage';
import { PageReviewGallery } from './ui/PageReviewGallery';
import { MODE_GUIDE_DETAILS, ScanModeGuidePanel } from './ui/ScanModeGuidePanel';
import { ScannerHeaderBar } from './ui/ScannerHeaderBar';
import {
  SCANNER_ENGINE_REVISION,
  VideoPageExtractorEngine,
  type VideoScanProgress,
} from './videoPageExtractor';

const HIDE_LIVE_GUIDE_PREF_KEY = 'hide_live_camera_guide';

const INITIAL_TELEMETRY: MotionTelemetry = {
  state: 'IDLE',
  globalDiffScore: 0,
  coreMotionRatio: 0,
  sharpnessScore: 0,
  candidatePoolCount: 0,
  settlingProgress: 0,
  liveCornersNormalized: null,
  hasDocumentInView: false,
  capturedCount: 0,
  skippedBlankCount: 0,
  skippedDuplicateCount: 0,
};

const INITIAL_MODEL_STATUS: ModelLoadStatus = {
  ready: false,
  loading: true,
  cornerModelLoaded: false,
  orientationModelLoaded: false,
  executionProvider: 'geometric-only',
  crossOriginIsolated: false,
  cacheBackend: 'none',
  downloadProgressPct: 0,
  statusMessage: 'Modül başlatılıyor...',
};

/**
 * Taşınabilir Ana Bileşen: VideoPageScannerModule
 * Google AI Studio ve SınavMatik AI projelerine tek klasör (`src/components/PageScanner/`)
 * kopyala-yapıştır ile entegre edilebilir; %100 tarayıcı/istemci içi çalışır.
 */
export const VideoPageScannerModule: React.FC<VideoPageScannerProps> = ({
  onScanComplete,
  onPagesExtracted,
  initialScanMode = PAGE_SCANNER_CONFIG.defaultSettings.scanMode,
  initialSkipBlankPages = PAGE_SCANNER_CONFIG.defaultSettings.skipBlankPages,
  initialEnhancePages = PAGE_SCANNER_CONFIG.defaultSettings.enhancePages,
  className = '',
}) => {
  const engineRef = useRef<VideoPageExtractorEngine | null>(null);
  const cameraVideoRef = useRef<HTMLVideoElement | null>(null);
  const filePreviewVideoRef = useRef<HTMLVideoElement | null>(null);
  const gallerySectionRef = useRef<HTMLDivElement | null>(null);

  // Öğretmen sınav kağıdının türünü (Yığından / Tek Yüz / Arkalı-Önlü) bilinçli olarak seçmeden
  // Canlı AI Çekim veya Galeriden Video Seç alanları açılmaz.
  const [hasSelectedScanMode, setHasSelectedScanMode] = useState(false);
  // Canlı Çekim varsayılan ve birincil (soldaki) sekmedir; Galeriden Video Seç sağdadır.
  const [sourceTab, setSourceTab] = useState<'camera' | 'video'>('camera');
  const [settings, setSettings] = useState<ScannerPipelineSettings>({
    ...PAGE_SCANNER_CONFIG.defaultSettings,
    scanMode: initialScanMode,
    skipBlankPages: initialSkipBlankPages,
    enhancePages: initialEnhancePages,
  });

  const [pages, setPages] = useState<ExtractedPageItem[]>([]);
  const [telemetry, setTelemetry] = useState<MotionTelemetry>(INITIAL_TELEMETRY);
  const [modelStatus, setModelStatus] =
    useState<ModelLoadStatus>(INITIAL_MODEL_STATUS);
  const [storageBackend, setStorageBackend] =
    useState<StorageBackendType>('memory');

  const [isLiveCameraActive, setIsLiveCameraActive] = useState(false);
  const [isLiveCameraPaused, setIsLiveCameraPaused] = useState(false);
  const [showModeGuideOnPage, setShowModeGuideOnPage] = useState(false);
  const [showChangelogPanel, setShowChangelogPanel] = useState(false);
  const [showLiveGuideModal, setShowLiveGuideModal] = useState(false);
  const [hideLiveGuideForever, setHideLiveGuideForever] = useState(false);
  const hideLiveGuideRef = useRef(false);
  const [isProcessingVideo, setIsProcessingVideo] = useState(false);
  const [videoProgress, setVideoProgress] =
    useState<VideoScanProgress | null>(null);

  const [isExporting, setIsExporting] = useState(false);
  const [exportStatusText, setExportStatusText] = useState<string | null>(null);
  const [restoredCountNotice, setRestoredCountNotice] = useState<number>(0);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const [modalState, setModalState] = useState<{
    pageId: string;
    initialTab: 'preview' | 'corners';
  } | null>(null);

  useEffect(() => {
    const engine = new VideoPageExtractorEngine(
      {
        onPagesUpdated: (nextPages) => setPages(nextPages),
        onTelemetryUpdated: (nextTel) => setTelemetry(nextTel),
        onModelStatusUpdated: (nextStatus) => setModelStatus(nextStatus),
        onVideoProgress: (prog) => setVideoProgress(prog),
        onError: (msg) => setErrorMessage(msg),
      },
      {
        scanMode: initialScanMode,
        skipBlankPages: initialSkipBlankPages,
        enhancePages: initialEnhancePages,
      }
    );

    engineRef.current = engine;

    void engine
      .initialize()
      .then(async () => {
        setStorageBackend(engine.getStorageAdapter().getBackendType());
        const hidePref = await engine
          .getStorageAdapter()
          .loadPreference(HIDE_LIVE_GUIDE_PREF_KEY);
        const hidden = hidePref === '1';
        hideLiveGuideRef.current = hidden;
        setHideLiveGuideForever(hidden);
        const restored = await engine.restoreSavedSession();
        if (restored > 0) {
          setRestoredCountNotice(restored);
        }
      })
      .catch((err: unknown) => {
        setErrorMessage(
          err instanceof Error ? err.message : 'Modül başlatılırken hata oluştu.'
        );
      });

    return () => {
      engineRef.current = null;
      void engine.dispose();
    };
  }, [initialEnhancePages, initialScanMode, initialSkipBlankPages, SCANNER_ENGINE_REVISION]);

  const handleUpdateSettings = useCallback(
    (partial: Partial<ScannerPipelineSettings>) => {
      setSettings((prev) => {
        const merged = { ...prev, ...partial };
        engineRef.current?.updateSettings(merged);
        return merged;
      });
    },
    []
  );

  const handleSelectScanMode = useCallback(
    (mode: ScanPageMode) => {
      setHasSelectedScanMode(true);
      handleUpdateSettings({ scanMode: mode });
    },
    [handleUpdateSettings]
  );

  const handleStartCamera = useCallback(async (): Promise<boolean> => {
    const engine = engineRef.current;
    const videoEl = cameraVideoRef.current;
    if (!engine || !videoEl) return false;

    setErrorMessage(null);
    setRestoredCountNotice(0);
    try {
      await engine.startLiveCamera(videoEl);
      setIsLiveCameraActive(true);
      if (!hideLiveGuideRef.current) {
        engine.pauseLiveCamera();
        setIsLiveCameraPaused(true);
        setShowLiveGuideModal(true);
      } else {
        setIsLiveCameraPaused(false);
        setShowLiveGuideModal(false);
      }
      return true;
    } catch (err: unknown) {
      setIsLiveCameraActive(false);
      setIsLiveCameraPaused(false);
      setShowLiveGuideModal(false);
      setErrorMessage(
        err instanceof Error
          ? err.message
          : 'Kamera izni alınamadı. Dilerseniz "Galeriden Video Seç" sekmesini kullanabilirsiniz.'
      );
      return false;
    }
  }, []);

  const handleStopCamera = useCallback(() => {
    engineRef.current?.stopLiveCamera();
    setIsLiveCameraActive(false);
    setIsLiveCameraPaused(false);
    setShowLiveGuideModal(false);
    if ((engineRef.current?.getPages().length ?? 0) > 0) {
      globalThis.setTimeout(() => {
        gallerySectionRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });
      }, 120);
    }
  }, []);

  const handleDismissLiveGuide = useCallback((dontShowAgain: boolean) => {
    hideLiveGuideRef.current = dontShowAgain;
    setHideLiveGuideForever(dontShowAgain);
    setShowLiveGuideModal(false);
    void engineRef.current
      ?.getStorageAdapter()
      .savePreference(HIDE_LIVE_GUIDE_PREF_KEY, dontShowAgain ? '1' : '0');
    engineRef.current?.resumeLiveCamera();
    setIsLiveCameraPaused(false);
  }, []);

  const handleOpenLiveGuide = useCallback(() => {
    engineRef.current?.pauseLiveCamera();
    setIsLiveCameraPaused(true);
    setShowLiveGuideModal(true);
  }, []);

  const handlePauseCamera = useCallback(() => {
    engineRef.current?.pauseLiveCamera();
    setIsLiveCameraPaused(true);
  }, []);

  const handleResumeCamera = useCallback(() => {
    engineRef.current?.resumeLiveCamera();
    setIsLiveCameraPaused(false);
  }, []);

  const handleToggleTorch = useCallback((enabled: boolean) => {
    void engineRef.current?.setLiveCameraTorch(enabled);
  }, []);

  const handleToggleAutoCapture = useCallback((enabled: boolean) => {
    engineRef.current?.setLiveAutoCaptureEnabled(enabled);
  }, []);

  const handleConfirmPendingCapture = useCallback(() => {
    engineRef.current?.confirmPendingLiveCapture();
  }, []);

  const handleRejectPendingCapture = useCallback(() => {
    void engineRef.current?.rejectPendingLiveCapture();
  }, []);

  const handleRotatePendingCapture = useCallback((pageId: string) => {
    void engineRef.current?.reprocessExistingPage(pageId, { rotateDelta: 90 });
  }, []);

  const handleManualCapture = useCallback(async () => {
    const engine = engineRef.current;
    const videoEl = cameraVideoRef.current;
    if (!engine || !videoEl) return;
    await engine.captureSingleElementNow(videoEl);
  }, []);

  const handleSelectVideoFile = useCallback(async (file: File) => {
    const engine = engineRef.current;
    if (!engine) return;

    setErrorMessage(null);
    setExportStatusText(null);
    setIsProcessingVideo(true);
    setVideoProgress({
      currentTimeSec: 0,
      durationSec: 1,
      percent: 0,
      capturedPages: engine.getPages().length,
    });

    try {
      await engine.extractPagesFromVideoFile(file, filePreviewVideoRef.current);
    } catch (err: unknown) {
      setErrorMessage(
        err instanceof Error ? err.message : 'Video işlenirken hata oluştu.'
      );
    } finally {
      setIsProcessingVideo(false);
    }
  }, []);

  const handleRunSyntheticDemo = useCallback(async () => {
    const engine = engineRef.current;
    if (!engine) return;

    setErrorMessage(null);
    setExportStatusText(null);
    setIsProcessingVideo(true);

    try {
      await engine.runSyntheticTestStream();
    } catch (err: unknown) {
      setErrorMessage(
        err instanceof Error ? err.message : 'Örnek akış çalıştırılamadı.'
      );
    } finally {
      setIsProcessingVideo(false);
    }
  }, []);

  const handleAbortVideoScan = useCallback(() => {
    engineRef.current?.abortActiveScan();
    setIsProcessingVideo(false);
  }, []);

  const handleExportPdfAndEmit = useCallback(
    async (downloadFile: boolean, reverseOrder = false) => {
      const engine = engineRef.current;
      if (!engine || pages.length === 0) return;

      setIsExporting(true);
      setErrorMessage(null);
      setExportStatusText(
        reverseOrder
          ? 'Ters sırayla doğal oranlı PDF oluşturuluyor...'
          : 'Çekilen sırayla doğal oranlı PDF oluşturuluyor...'
      );

      try {
        const orderedPages = reverseOrder ? [...pages].reverse() : pages;
        const pdfBlob = await buildNaturalAspectPdf(
          orderedPages,
          engine.getStorageAdapter(),
          (prog) => {
            setExportStatusText(
              `PDF sayfası işleniyor: ${prog.currentPage} / ${prog.totalPages}...`
            );
          }
        );

        const { archivalBlobs, enrichedPages } =
          await engine.materializeExportBlobs();
        const orderedArchival = reverseOrder ? [...archivalBlobs].reverse() : archivalBlobs;
        const orderedEnriched = reverseOrder ? [...enrichedPages].reverse() : enrichedPages;

        if (downloadFile) {
          const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-');
          const fileName = reverseOrder
            ? `taranan-belgeler-ters-${stamp}.pdf`
            : `taranan-belgeler-${stamp}.pdf`;
          triggerIframeSafeDownload(pdfBlob, fileName);
        }

        onPagesExtracted?.(orderedEnriched, pdfBlob);
        onScanComplete?.({
          pdfBlob,
          pageBlobs: orderedArchival,
          pageCount: orderedEnriched.length,
          pages: orderedEnriched,
        });

        setExportStatusText(
          downloadFile
            ? `${reverseOrder ? 'Ters sırayla' : 'Çekilen sırayla'} PDF indirildi (${orderedEnriched.length} sayfa, ${(
                pdfBlob.size /
                (1024 * 1024)
              ).toFixed(2)} MB).`
            : `${orderedEnriched.length} sayfa ve PDF (${(
                pdfBlob.size /
                (1024 * 1024)
              ).toFixed(2)} MB) ana uygulamaya aktarıldı.`
        );
      } catch (err: unknown) {
        setErrorMessage(
          err instanceof Error ? err.message : 'PDF oluşturulamadı.'
        );
        setExportStatusText(null);
      } finally {
        setIsExporting(false);
      }
    },
    [onPagesExtracted, onScanComplete, pages]
  );

  const handleExportZip = useCallback(async () => {
    const engine = engineRef.current;
    if (!engine || pages.length === 0) return;

    setIsExporting(true);
    setErrorMessage(null);
    setExportStatusText('JPEG sayfaları ZIP arşivine paketleniyor...');

    try {
      const zipBlob = await buildPagesZipBlob(pages, engine.getStorageAdapter());
      const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-');
      triggerIframeSafeDownload(zipBlob, `taranan-sayfalar-${stamp}.zip`);
      setExportStatusText(
        `${pages.length} adet JPEG görseli ZIP olarak indirildi (${(
          zipBlob.size /
          (1024 * 1024)
        ).toFixed(2)} MB).`
      );
    } catch (err: unknown) {
      setErrorMessage(
        err instanceof Error ? err.message : 'ZIP arşivi oluşturulamadı.'
      );
      setExportStatusText(null);
    } finally {
      setIsExporting(false);
    }
  }, [pages]);

  const handleApplyModalChanges = useCallback(
    async (
      pageId: string,
      options: {
        cornersNormalized?: PageQuad;
        allowAutoDeskew?: boolean;
        rotateDelta?: OrientationAngle;
        enhancePages?: boolean;
      }
    ) => {
      await engineRef.current?.reprocessExistingPage(pageId, options);
    },
    []
  );

  const loadOriginalUrl = useCallback(async (pageId: string) => {
    return (await engineRef.current?.getOriginalFrameUrl(pageId)) ?? null;
  }, []);

  const loadArchivalUrl = useCallback(async (pageId: string) => {
    return (await engineRef.current?.getArchivalPageUrl(pageId)) ?? null;
  }, []);

  const displayPages = [...pages].reverse();
  const activeModalIndex = modalState
    ? displayPages.findIndex((p) => p.id === modalState.pageId)
    : -1;
  const activeModalPage = activeModalIndex >= 0 ? displayPages[activeModalIndex] ?? null : null;

  const handleNavigateModalPage = useCallback(
    (delta: -1 | 1) => {
      setModalState((prev) => {
        if (!prev) return null;
        const visualOrder = [...pages].reverse();
        const curIdx = visualOrder.findIndex((p) => p.id === prev.pageId);
        if (curIdx < 0) return prev;
        const nextIdx = curIdx + delta;
        if (nextIdx < 0 || nextIdx >= visualOrder.length) return prev;
        const nextPage = visualOrder[nextIdx];
        return nextPage ? { ...prev, pageId: nextPage.id } : prev;
      });
    },
    [pages]
  );

  const pendingReviewPage = telemetry.pendingReviewPageId
    ? pages.find((p) => p.id === telemetry.pendingReviewPageId) ?? null
    : null;

  const handleTabSwitch = (tab: 'camera' | 'video') => {
    if (tab !== 'camera' && isLiveCameraActive) {
      handleStopCamera();
    }
    setSourceTab(tab);
  };

  return (
    <div className={`space-y-4 ${className}`}>
      {/* EN ÜST: Başlık ve Sürüm Bilgisi */}
      <section className="bg-white border border-slate-300 rounded-xl p-3.5 sm:p-4 shadow-sm space-y-2.5">
        <div className="flex flex-col sm:flex-row sm:items-start sm:justify-between gap-2.5">
          <div>
            <div className="flex items-center gap-2 flex-wrap">
              <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-xs font-bold bg-emerald-700 text-white">
                <Sparkles className="w-3.5 h-3.5" />
                %100 Cihaz İçi Yapay Zeka
              </span>
              <span
                data-testid="scanner-version-badge"
                className="inline-flex items-center px-2 py-0.5 rounded-full text-[11px] font-extrabold bg-slate-900 text-emerald-300 border border-slate-700"
              >
                v{PAGE_SCANNER_CONFIG.version}
              </span>
              <h1 className="text-base sm:text-lg font-extrabold text-slate-900">
                Sınav Kağıdı Akıllı Tarama Modülü
              </h1>
            </div>
            <p className="text-xs sm:text-sm text-slate-700 mt-1 leading-relaxed">
              Önce <strong className="text-slate-900">1. Adım</strong>da sınav kağıtlarınızın
              çekim akışı modunu belirleyin; ardından{' '}
              <strong className="text-slate-900">Canlı Çekim</strong> veya{' '}
              <strong className="text-slate-900">Galeriden Video Seç</strong> ile taramaya
              başlayın.
            </p>
          </div>

          <button
            type="button"
            data-testid="toggle-changelog-btn"
            onClick={() => setShowChangelogPanel((prev) => !prev)}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-bold bg-slate-100 hover:bg-slate-200 border border-slate-300 text-slate-800 cursor-pointer shrink-0 self-start"
          >
            <History className="w-3.5 h-3.5 text-emerald-700" />
            <span>Sürüm Notları (v{PAGE_SCANNER_CONFIG.version})</span>
            {showChangelogPanel ? (
              <ChevronUp className="w-3.5 h-3.5" />
            ) : (
              <ChevronDown className="w-3.5 h-3.5" />
            )}
          </button>
        </div>

        {/* En Son Sürüm Kısa Özeti */}
        {PAGE_SCANNER_CHANGELOG[0] && (
          <div className="text-[11px] sm:text-xs text-slate-700 bg-slate-50 border border-slate-200 rounded-lg px-3 py-1.5 flex flex-wrap items-center gap-x-2 gap-y-0.5">
            <span className="font-extrabold text-emerald-800">
              Son Güncelleme v{PAGE_SCANNER_CHANGELOG[0].version} ({PAGE_SCANNER_CHANGELOG[0].date}):
            </span>
            <span>{PAGE_SCANNER_CHANGELOG[0].summary}</span>
          </div>
        )}

        {/* Açılır Sürüm Geçmişi Paneli */}
        {showChangelogPanel && (
          <div
            data-testid="scanner-changelog-panel"
            className="bg-slate-50 border border-slate-300 rounded-xl p-3 space-y-2.5"
          >
            <div className="flex items-center justify-between gap-2 border-b border-slate-200 pb-2">
              <h2 className="text-xs font-extrabold uppercase tracking-wide text-slate-900">
                Güncelleme Geçmişi &amp; Sürüm Notları
              </h2>
              <button
                type="button"
                onClick={() => setShowChangelogPanel(false)}
                className="p-1 rounded bg-slate-200 hover:bg-slate-300 text-slate-800 cursor-pointer"
                aria-label="Sürüm notlarını kapat"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
            <div className="space-y-2.5 max-h-64 overflow-y-auto pr-1">
              {PAGE_SCANNER_CHANGELOG.map((rel, idx) => (
                <div
                  key={rel.version}
                  className={`rounded-lg border p-2.5 space-y-1.5 ${
                    idx === 0
                      ? 'bg-white border-emerald-400'
                      : 'bg-white border-slate-200'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2 flex-wrap">
                    <div className="flex items-center gap-1.5">
                      <span
                        className={`inline-flex items-center px-2 py-0.5 rounded text-[11px] font-extrabold ${
                          idx === 0
                            ? 'bg-emerald-700 text-white'
                            : 'bg-slate-800 text-white'
                        }`}
                      >
                        v{rel.version}
                      </span>
                      {idx === 0 && (
                        <span className="inline-flex items-center px-1.5 py-0.5 rounded bg-emerald-100 text-emerald-900 text-[10px] font-bold">
                          Güncel
                        </span>
                      )}
                    </div>
                    <span className="text-[11px] font-semibold text-slate-600">
                      {rel.date}
                    </span>
                  </div>
                  <p className="text-xs font-bold text-slate-900">{rel.summary}</p>
                  <ul className="list-disc pl-4 space-y-0.5 text-[11px] text-slate-700 leading-relaxed">
                    {rel.changes.map((line, ci) => (
                      <li key={ci}>{line}</li>
                    ))}
                  </ul>
                </div>
              ))}
            </div>
          </div>
        )}
      </section>

      {restoredCountNotice > 0 && (
        <div className="bg-emerald-50 border border-emerald-300 rounded-xl px-4 py-2.5 flex items-center justify-between gap-3">
          <div className="flex items-center gap-2 text-emerald-950 text-xs sm:text-sm font-semibold">
            <CheckCircle2 className="w-4 h-4 text-emerald-700 shrink-0" />
            <span>
              Önceki oturumdan <strong>{restoredCountNotice} sayfa</strong> geri yüklendi —
              Sayfa {restoredCountNotice + 1} ile kaldığınız yerden devam edebilirsiniz.
            </span>
          </div>
          <button
            type="button"
            onClick={() => setRestoredCountNotice(0)}
            className="p-1 rounded bg-emerald-700 text-white cursor-pointer"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      )}

      {errorMessage && (
        <div className="bg-rose-50 border border-rose-300 rounded-xl px-4 py-3 flex items-start justify-between gap-3">
          <div className="flex items-start gap-2.5 text-rose-950 text-sm font-medium">
            <AlertCircle className="w-5 h-5 text-rose-700 shrink-0 mt-0.5" />
            <span>{errorMessage}</span>
          </div>
          <button
            type="button"
            onClick={() => setErrorMessage(null)}
            className="p-1 rounded bg-rose-700 text-white cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>
      )}

      {/* 1. ADIM (ZORUNLU): KAĞIT ÇEKİM AKIŞI MODU */}
      <section
        data-testid="scan-mode-selector-top"
        className={`rounded-xl p-3.5 sm:p-4 shadow-sm space-y-3 transition-colors ${
          hasSelectedScanMode
            ? 'bg-white border border-slate-300'
            : 'bg-amber-50 border-2 border-amber-500'
        }`}
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <div className="flex items-center gap-2 flex-wrap">
              <span
                className={`inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-[11px] font-extrabold uppercase tracking-wide ${
                  hasSelectedScanMode
                    ? 'bg-emerald-700 text-white'
                    : 'bg-amber-600 text-white'
                }`}
              >
                {hasSelectedScanMode ? (
                  <>
                    <CheckCircle2 className="w-3.5 h-3.5" />
                    1. Adım Tamamlandı
                  </>
                ) : (
                  '1. Adım • Zorunlu Seçim'
                )}
              </span>
              <h2 className="text-xs sm:text-sm font-extrabold uppercase tracking-wide text-slate-900">
                Kağıt Çekim Akışı Modunu Seçin
              </h2>
            </div>
            <p className="text-xs text-slate-700 mt-1">
              {hasSelectedScanMode
                ? 'Canlı çekim, sayfa etiketleme, kamera GIF rehberi ve video tarama seçtiğiniz moda göre çalışır.'
                : 'Canlı AI çekim veya galeriden video yükleme alanını açmak için önce sınav kağıtlarınızın nasıl olduğunu aşağıdan belirleyin.'}
            </p>
          </div>
          <button
            type="button"
            onClick={() => setShowModeGuideOnPage((prev) => !prev)}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-bold bg-emerald-700 hover:bg-emerald-800 text-white cursor-pointer shrink-0"
          >
            <HelpCircle className="w-3.5 h-3.5" />
            {showModeGuideOnPage ? 'GIF Rehberini Gizle' : 'Nasıl Çekilmeli? (GIF Rehberi)'}
            {showModeGuideOnPage ? (
              <ChevronUp className="w-3.5 h-3.5" />
            ) : (
              <ChevronDown className="w-3.5 h-3.5" />
            )}
          </button>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5">
          {(
            [
              { value: 'auto', icon: <Layers className="w-4 h-4 shrink-0" /> },
              { value: 'single-sided', icon: <FileText className="w-4 h-4 shrink-0" /> },
              { value: 'double-sided', icon: <Files className="w-4 h-4 shrink-0" /> },
            ] as Array<{ value: ScanPageMode; icon: React.ReactNode }>
          ).map((item) => {
            const detail = MODE_GUIDE_DETAILS[item.value];
            const active = hasSelectedScanMode && settings.scanMode === item.value;
            return (
              <button
                key={item.value}
                type="button"
                disabled={isProcessingVideo}
                onClick={() => handleSelectScanMode(item.value)}
                className={`flex flex-col items-start justify-between p-3 rounded-lg border-2 text-left transition-colors cursor-pointer disabled:cursor-not-allowed ${
                  active
                    ? 'bg-slate-900 border-slate-900 text-white shadow-sm'
                    : hasSelectedScanMode
                      ? 'bg-slate-50 border-slate-300 text-slate-900 hover:bg-slate-100'
                      : 'bg-white border-amber-400 text-slate-900 hover:bg-amber-100 hover:border-amber-600 shadow-sm'
                }`}
              >
                <div className="w-full space-y-1">
                  <div className="flex items-center justify-between gap-2">
                    <span className="inline-flex items-center gap-1.5 text-xs font-extrabold">
                      {item.icon}
                      {detail.shortTitle}
                    </span>
                    {active && (
                      <span className="inline-flex items-center px-1.5 py-0.5 rounded bg-emerald-600 text-white text-[10px] font-bold shrink-0">
                        Seçili
                      </span>
                    )}
                  </div>
                  <span
                    className={`block text-xs ${
                      active ? 'text-slate-200' : 'text-slate-700'
                    }`}
                  >
                    {detail.shortHint}
                  </span>
                </div>
                {!hasSelectedScanMode && (
                  <span className="mt-2 inline-flex items-center px-2 py-0.5 rounded bg-amber-100 text-amber-950 text-[11px] font-bold">
                    Seçmek için dokunun →
                  </span>
                )}
              </button>
            );
          })}
        </div>

        {showModeGuideOnPage && (
          <ScanModeGuidePanel
            activeMode={settings.scanMode}
            disabled={isProcessingVideo}
            onSelectMode={handleSelectScanMode}
          />
        )}
      </section>

      {/* 2. ADIM: MOD SEÇİLENE KADAR CANLI ÇEKİM VE GALERİDEN VİDEO ALANLARI KİLİTLİDİR */}
      {!hasSelectedScanMode ? (
        <section
          data-testid="scan-mode-required-gate"
          className="bg-slate-100 border-2 border-dashed border-slate-400 rounded-xl p-6 sm:p-8 text-center space-y-3"
        >
          <div className="w-12 h-12 rounded-2xl bg-slate-900 text-amber-400 flex items-center justify-center mx-auto shadow">
            <Lock className="w-6 h-6" />
          </div>
          <div className="space-y-1 max-w-lg mx-auto">
            <h3 className="text-sm sm:text-base font-extrabold text-slate-900">
              2. Adım: Canlı AI Çekim ve Galeriden Video Yükleme Alanı
            </h3>
            <p className="text-xs sm:text-sm text-slate-700 leading-relaxed">
              Lütfen önce yukarıdaki <strong className="text-slate-900">1. Adım</strong>dan sınav
              kağıtlarınızın nasıl olduğunu seçin (
              <strong className="text-slate-900">Yığından Çekme</strong>,{' '}
              <strong className="text-slate-900">Sadece Ön Yüz</strong> veya{' '}
              <strong className="text-slate-900">Arkalı-Önlü</strong>). Seçim yaptığınızda hem{' '}
              <strong className="text-slate-900">Tam Ekran Canlı AI Çekim</strong> hem de{' '}
              <strong className="text-slate-900">Galeriden Video Seç</strong> alanları otomatik
              olarak açılacaktır.
            </p>
          </div>
        </section>
      ) : (
        <>
          {/* 2. ADIM SEKMELERİ: Canlı Çekim (Solda) & Galeriden Video Seç (Sağda) */}
          <section className="bg-white border border-slate-300 rounded-xl p-3.5 sm:p-4 shadow-sm space-y-2.5">
            <div className="flex items-center justify-between gap-2 flex-wrap">
              <h2 className="text-xs sm:text-sm font-extrabold uppercase tracking-wide text-slate-900">
                2. Adım: Tarama Yöntemini Seçin
              </h2>
              <span className="text-xs font-semibold text-emerald-800">
                Aktif Akış: <strong>{MODE_GUIDE_DETAILS[settings.scanMode].shortTitle}</strong>
              </span>
            </div>

            <div className="grid grid-cols-2 gap-2.5" role="tablist" aria-label="Tarama kaynağı seçimi">
              {/* SOLDA (Birincil, Varsayılan Aktif): Canlı Çekim */}
              <button
                type="button"
                role="tab"
                aria-selected={sourceTab === 'camera'}
                disabled={isProcessingVideo}
                onClick={() => handleTabSwitch('camera')}
                className={`flex flex-col sm:flex-row items-start sm:items-center justify-between gap-2 px-3.5 py-3 rounded-xl border-2 text-left transition-colors cursor-pointer disabled:cursor-not-allowed ${
                  sourceTab === 'camera'
                    ? 'bg-slate-900 border-slate-900 text-white shadow-sm'
                    : 'bg-slate-50 border-slate-300 text-slate-900 hover:bg-slate-100'
                }`}
              >
                <div className="flex items-center gap-2.5">
                  <Camera className="w-5 h-5 shrink-0" />
                  <div>
                    <div className="text-sm font-extrabold">Canlı Çekim</div>
                    <div
                      className={`text-xs ${
                        sourceTab === 'camera' ? 'text-slate-200' : 'text-slate-700'
                      }`}
                    >
                      AI eşit kenar + anlık seri net kare
                    </div>
                  </div>
                </div>
                <span
                  className={`inline-flex items-center px-2 py-0.5 rounded-md text-[11px] font-bold shrink-0 ${
                    sourceTab === 'camera'
                      ? 'bg-emerald-600 text-white'
                      : 'bg-emerald-100 text-emerald-900'
                  }`}
                >
                  Önerilen
                </span>
              </button>

              {/* SAĞDA (İkincil): Galeriden Video Seç */}
              <button
                type="button"
                role="tab"
                aria-selected={sourceTab === 'video'}
                disabled={isProcessingVideo}
                onClick={() => handleTabSwitch('video')}
                className={`flex flex-col sm:flex-row items-start sm:items-center justify-between gap-2 px-3.5 py-3 rounded-xl border-2 text-left transition-colors cursor-pointer disabled:cursor-not-allowed ${
                  sourceTab === 'video'
                    ? 'bg-slate-900 border-slate-900 text-white shadow-sm'
                    : 'bg-slate-50 border-slate-300 text-slate-900 hover:bg-slate-100'
                }`}
              >
                <div className="flex items-center gap-2.5">
                  <Film className="w-5 h-5 shrink-0" />
                  <div>
                    <div className="text-sm font-extrabold">Galeriden Video Seç</div>
                    <div
                      className={`text-xs ${
                        sourceTab === 'video' ? 'text-slate-200' : 'text-slate-700'
                      }`}
                    >
                      Kayıtlı MP4 / MOV dosyası ayıkla
                    </div>
                  </div>
                </div>
              </button>
            </div>
          </section>

          {sourceTab === 'video' && pages.length > 0 && !isProcessingVideo && (
            <div className="bg-amber-50 border border-amber-300 rounded-xl px-4 py-2.5 flex items-center justify-between gap-3 flex-wrap text-xs text-amber-950">
              <span>
                Galeride halihazırda <strong>{pages.length} sayfa</strong> bulunuyor. Yeni seçeceğiniz
                videonun sayfaları bu listeye eklenir; sıfırdan taramak için önce galeriyi temizleyin.
              </span>
              <button
                type="button"
                onClick={() => {
                  void engineRef.current?.clearAllPages();
                  setRestoredCountNotice(0);
                }}
                className="px-2.5 py-1 rounded-lg bg-amber-900 text-white font-bold hover:bg-amber-800 transition-colors cursor-pointer shrink-0"
              >
                Mevcut {pages.length} Sayfayı Temizle
              </button>
            </div>
          )}

          {/* CANLI VİZÖR VEYA VİDEO SEÇİM ALANI */}
          <LiveCaptureStage
            sourceTab={sourceTab}
            scanMode={settings.scanMode}
            isLiveCameraActive={isLiveCameraActive}
            isLiveCameraPaused={isLiveCameraPaused}
            showLiveGuideModal={showLiveGuideModal}
            hideLiveGuideForever={hideLiveGuideForever}
            pageCount={pages.length}
            pendingReviewPage={pendingReviewPage}
            loadArchivalUrl={loadArchivalUrl}
            isProcessingVideo={isProcessingVideo}
            videoProgress={videoProgress}
            telemetry={telemetry}
            cameraVideoRef={cameraVideoRef}
            filePreviewVideoRef={filePreviewVideoRef}
            onStartCamera={handleStartCamera}
            onStopCamera={handleStopCamera}
            onPauseCamera={handlePauseCamera}
            onResumeCamera={handleResumeCamera}
            onDismissLiveGuide={handleDismissLiveGuide}
            onOpenLiveGuide={handleOpenLiveGuide}
            onToggleTorch={handleToggleTorch}
            onToggleAutoCapture={handleToggleAutoCapture}
            onManualCapture={handleManualCapture}
            onConfirmPendingCapture={handleConfirmPendingCapture}
            onRejectPendingCapture={handleRejectPendingCapture}
            onRotatePendingCapture={handleRotatePendingCapture}
            onSelectVideoFile={handleSelectVideoFile}
            onAbortVideoScan={handleAbortVideoScan}
            onRunSyntheticDemo={handleRunSyntheticDemo}
          />
        </>
      )}

      {/* TARAMA AYARLARI VE YAPAY ZEKA DURUMU */}
      <ScannerHeaderBar
        settings={settings}
        modelStatus={modelStatus}
        storageBackend={storageBackend}
        disabled={isProcessingVideo}
        onUpdateSettings={handleUpdateSettings}
      />

      {/* YAKALANAN SAYFALAR & DIŞA AKTARIM */}
      <div ref={gallerySectionRef}>
        <PageReviewGallery
        pages={pages}
        isExporting={isExporting}
        exportStatusText={exportStatusText}
        loadArchivalUrl={loadArchivalUrl}
        onInspectPage={(page, initialTab) =>
          setModalState({ pageId: page.id, initialTab })
        }
        onExpandMargins={(pageId) => {
          void engineRef.current?.expandPageMargins(pageId, 0.035);
        }}
        onRotate90={(pageId) => {
          void engineRef.current?.reprocessExistingPage(pageId, {
            rotateDelta: 90,
          });
        }}
        onMovePage={(pageId, dir) => engineRef.current?.movePage(pageId, dir)}
        onReverseOrder={() => {
          engineRef.current?.reverseAllPages();
          setExportStatusText('Sayfa sırası tersine çevrildi.');
        }}
        onDeletePage={(pageId) => {
          void engineRef.current?.deletePage(pageId);
        }}
        onClearAll={() => {
          void engineRef.current?.clearAllPages();
          setExportStatusText(null);
          setRestoredCountNotice(0);
        }}
        onExportPdfAndEmit={(download, reverseOrder) => {
          void handleExportPdfAndEmit(download, reverseOrder);
        }}
        onExportZip={() => {
          void handleExportZip();
        }}
      />
      </div>

      {activeModalPage && (
        <CornerRefineModal
          page={activeModalPage}
          pageIndex={activeModalIndex}
          totalPages={pages.length}
          onNavigatePage={handleNavigateModalPage}
          initialTab={modalState?.initialTab ?? 'preview'}
          loadOriginalFrameUrl={loadOriginalUrl}
          loadArchivalPageUrl={loadArchivalUrl}
          onApplyChanges={handleApplyModalChanges}
          onClose={() => setModalState(null)}
        />
      )}
    </div>
  );
};

export default VideoPageScannerModule;
