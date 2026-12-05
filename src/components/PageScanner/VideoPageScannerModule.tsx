import React, { useCallback, useEffect, useRef, useState } from 'react';
import { AlertCircle, Camera, CheckCircle2, Film, Sparkles, X } from 'lucide-react';
import { PAGE_SCANNER_CONFIG } from './config';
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
  StorageBackendType,
  VideoPageScannerProps,
} from './types';
import { CornerRefineModal } from './ui/CornerRefineModal';
import { LiveCaptureStage } from './ui/LiveCaptureStage';
import { PageReviewGallery } from './ui/PageReviewGallery';
import { ScannerHeaderBar } from './ui/ScannerHeaderBar';
import {
  SCANNER_ENGINE_REVISION,
  VideoPageExtractorEngine,
  type VideoScanProgress,
} from './videoPageExtractor';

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

  const handleStartCamera = useCallback(async () => {
    const engine = engineRef.current;
    const videoEl = cameraVideoRef.current;
    if (!engine || !videoEl) return;

    setErrorMessage(null);
    setRestoredCountNotice(0);
    try {
      await engine.startLiveCamera(videoEl);
      setIsLiveCameraActive(true);
      setIsLiveCameraPaused(false);
    } catch (err: unknown) {
      setIsLiveCameraActive(false);
      setIsLiveCameraPaused(false);
      setErrorMessage(
        err instanceof Error
          ? err.message
          : 'Kamera izni alınamadı. Dilerseniz "Galeriden Video Seç" sekmesini kullanabilirsiniz.'
      );
    }
  }, []);

  const handleStopCamera = useCallback(() => {
    engineRef.current?.stopLiveCamera();
    setIsLiveCameraActive(false);
    setIsLiveCameraPaused(false);
    if ((engineRef.current?.getPages().length ?? 0) > 0) {
      globalThis.setTimeout(() => {
        gallerySectionRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });
      }, 120);
    }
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
      {/* EN ÜST: Açıklamalı Tarama Yöntemi Başlığı & Ana Sekmeler (Solda Canlı Çekim, Sağda Video) */}
      <section className="bg-white border border-slate-300 rounded-xl p-3.5 sm:p-4 shadow-sm space-y-3">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
          <div>
            <div className="flex items-center gap-2 flex-wrap">
              <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-xs font-bold bg-emerald-700 text-white">
                <Sparkles className="w-3.5 h-3.5" />
                %100 Cihaz İçi Yapay Zeka
              </span>
              <h1 className="text-base sm:text-lg font-extrabold text-slate-900">
                Sınav Kağıdı Akıllı Tarama Yöntemi
              </h1>
            </div>
            <p className="text-xs sm:text-sm text-slate-700 mt-1 leading-relaxed">
              Video kaydı bulanıklığı ve zaman kaybı yaşamadan{' '}
              <strong className="text-slate-900">Canlı Çekim</strong> ile tek seferde en net
              kareleri otomatik yakalayın veya hazırdaki bir videodan{' '}
              <strong className="text-slate-900">Galeriden Video Seç</strong> ile sayfaları
              ayıklayın. Her iki modda da kaldığınız yerden devam edebilirsiniz.
            </p>
          </div>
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

      {/* CANLI VİZÖR VEYA VİDEO SEÇİM ALANI */}
      <LiveCaptureStage
        sourceTab={sourceTab}
        isLiveCameraActive={isLiveCameraActive}
        isLiveCameraPaused={isLiveCameraPaused}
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

      {/* TARAMA AYARLARI VE YAPAY ZEKA DURUMU */}
      <ScannerHeaderBar
        settings={settings}
        modelStatus={modelStatus}
        storageBackend={storageBackend}
        disabled={isProcessingVideo}
        defaultShowGuide={false}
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
