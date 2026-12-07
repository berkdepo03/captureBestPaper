import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  ArrowDown,
  ArrowLeft,
  ArrowRight,
  ArrowUp,
  Camera,
  CameraOff,
  Check,
  CheckCircle2,
  Flashlight,
  FlashlightOff,
  Hand,
  HelpCircle,
  Loader2,
  Maximize2,
  Pause,
  Play,
  RotateCcw,
  RotateCw,
  ScanLine,
  ShieldCheck,
  Sparkles,
  Square,
  Upload,
  Volume2,
  VolumeX,
  X,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import type {
  ExtractedPageItem,
  LiveFramingGuidance,
  MotionTelemetry,
  PageQuad,
  ScanPageMode,
} from '../types';
import type { VideoScanProgress } from '../videoPageExtractor';
import { getScanModeGuideGifUrl } from './gifGuideGenerator';
import { MODE_GUIDE_DETAILS } from './ScanModeGuidePanel';
import { ZoomablePageViewport } from './ZoomablePageViewport';

interface LiveCaptureStageProps {
  sourceTab: 'video' | 'camera';
  scanMode: ScanPageMode;
  isLiveCameraActive: boolean;
  isLiveCameraPaused: boolean;
  showLiveGuideModal: boolean;
  hideLiveGuideForever: boolean;
  pageCount: number;
  pendingReviewPage: ExtractedPageItem | null;
  loadArchivalUrl: (pageId: string) => Promise<string | null>;
  isProcessingVideo: boolean;
  videoProgress: VideoScanProgress | null;
  telemetry: MotionTelemetry;
  cameraVideoRef: React.RefObject<HTMLVideoElement | null>;
  filePreviewVideoRef: React.RefObject<HTMLVideoElement | null>;
  onStartCamera: () => Promise<boolean> | void;
  onStopCamera: () => void;
  onPauseCamera: () => void;
  onResumeCamera: () => void;
  onDismissLiveGuide: (dontShowAgain: boolean) => void;
  onOpenLiveGuide: () => void;
  onToggleTorch: (enabled: boolean) => void;
  onToggleAutoCapture: (enabled: boolean) => void;
  onManualCapture: () => void;
  onConfirmPendingCapture: () => void;
  onRejectPendingCapture: () => void;
  onRotatePendingCapture: (pageId: string) => void;
  onSelectVideoFile: (file: File) => void;
  onAbortVideoScan: () => void;
  onRunSyntheticDemo: () => void;
}

type FullscreenCapableElement = HTMLElement & {
  webkitRequestFullscreen?: () => Promise<void> | void;
  mozRequestFullScreen?: () => Promise<void> | void;
  msRequestFullscreen?: () => Promise<void> | void;
};

type FullscreenCapableDocument = Document & {
  webkitFullscreenElement?: Element | null;
  mozFullScreenElement?: Element | null;
  msFullscreenElement?: Element | null;
  webkitExitFullscreen?: () => Promise<void> | void;
  mozCancelFullScreen?: () => Promise<void> | void;
  msExitFullscreen?: () => Promise<void> | void;
};

function isIosMobileDevice(): boolean {
  if (typeof navigator === 'undefined') return false;
  return /iPhone|iPad|iPod/i.test(navigator.userAgent || '');
}

function getActiveFullscreenElement(): Element | null {
  if (typeof document === 'undefined') return null;
  const doc = document as FullscreenCapableDocument;
  return (
    doc.fullscreenElement ??
    doc.webkitFullscreenElement ??
    doc.mozFullScreenElement ??
    doc.msFullscreenElement ??
    null
  );
}

function canRequestNativeFullscreen(el: HTMLElement | null): boolean {
  if (!el || isIosMobileDevice()) return false;
  const target = el as FullscreenCapableElement;
  return Boolean(
    typeof target.requestFullscreen === 'function' ||
      typeof target.webkitRequestFullscreen === 'function' ||
      typeof target.mozRequestFullScreen === 'function' ||
      typeof target.msRequestFullscreen === 'function'
  );
}

function requestElementFullscreen(el: HTMLElement | null): void {
  if (!el || isIosMobileDevice() || getActiveFullscreenElement()) return;
  const target = el as FullscreenCapableElement;
  try {
    if (typeof target.requestFullscreen === 'function') {
      const p = target.requestFullscreen({ navigationUI: 'hide' });
      if (p && typeof p.catch === 'function') {
        void p.catch(() => {
          try {
            const p2 = target.requestFullscreen();
            if (p2 && typeof p2.catch === 'function') void p2.catch(() => undefined);
          } catch {
            // Desteklenmeyen cihazda CSS tam ekran devrede kalır
          }
        });
      }
      return;
    }
    if (typeof target.webkitRequestFullscreen === 'function') {
      const p = target.webkitRequestFullscreen();
      if (p && typeof p.catch === 'function') void p.catch(() => undefined);
      return;
    }
    if (typeof target.mozRequestFullScreen === 'function') {
      const p = target.mozRequestFullScreen();
      if (p && typeof p.catch === 'function') void p.catch(() => undefined);
      return;
    }
    if (typeof target.msRequestFullscreen === 'function') {
      const p = target.msRequestFullscreen();
      if (p && typeof p.catch === 'function') void p.catch(() => undefined);
    }
  } catch {
    // Bazı tarayıcılar izin isterken reddedebilir; CSS tam ekran katmanı tam kapsamlı çalışır
  }
}

function exitDocumentFullscreen(): void {
  if (typeof document === 'undefined' || !getActiveFullscreenElement()) return;
  const doc = document as FullscreenCapableDocument;
  try {
    if (typeof doc.exitFullscreen === 'function') {
      void doc.exitFullscreen().catch(() => undefined);
    } else if (typeof doc.webkitExitFullscreen === 'function') {
      void doc.webkitExitFullscreen();
    } else if (typeof doc.mozCancelFullScreen === 'function') {
      void doc.mozCancelFullScreen();
    } else if (typeof doc.msExitFullscreen === 'function') {
      void doc.msExitFullscreen();
    }
  } catch {
    // Yoksay
  }
}

function playShutterTone(): void {
  try {
    const AudioCtx =
      globalThis.AudioContext ||
      (globalThis as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtx) return;
    const ctx = new AudioCtx();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(1046.5, ctx.currentTime);
    osc.frequency.exponentialRampToValueAtTime(1318.5, ctx.currentTime + 0.08);
    gain.gain.setValueAtTime(0.08, ctx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.14);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start();
    osc.stop(ctx.currentTime + 0.15);
    globalThis.setTimeout(() => {
      void ctx.close().catch(() => undefined);
    }, 250);
  } catch {
    // Ses izni yoksa sessiz devam et
  }
}

function buildSuggestedHttpsUrl(): string | null {
  if (typeof globalThis.location === 'undefined') return null;
  const { protocol, hostname, host, port, pathname, search, hash } = globalThis.location;
  if (protocol === 'https:' || !hostname) return null;
  const isPrivateLan =
    /^192\.168\./.test(hostname) ||
    /^10\./.test(hostname) ||
    /^172\.(1[6-9]|2\d|3[0-1])\./.test(hostname) ||
    hostname.endsWith('.local');
  const isDevPort =
    port === '5173' ||
    port === '5174' ||
    port === '5175' ||
    port === '4173' ||
    port === '3000';
  if (isPrivateLan && isDevPort) {
    return `https://${hostname}:5443${pathname}${search}${hash}`;
  }
  return `https://${host}${pathname}${search}${hash}`;
}

export const LiveCaptureStage: React.FC<LiveCaptureStageProps> = ({
  sourceTab,
  scanMode,
  isLiveCameraActive,
  isLiveCameraPaused,
  showLiveGuideModal,
  hideLiveGuideForever,
  pageCount,
  pendingReviewPage,
  loadArchivalUrl,
  isProcessingVideo,
  videoProgress,
  telemetry,
  cameraVideoRef,
  filePreviewVideoRef,
  onStartCamera,
  onStopCamera,
  onPauseCamera,
  onResumeCamera,
  onDismissLiveGuide,
  onOpenLiveGuide,
  onToggleTorch,
  onToggleAutoCapture,
  onManualCapture,
  onConfirmPendingCapture,
  onRejectPendingCapture,
  onRotatePendingCapture,
  onSelectVideoFile,
  onAbortVideoScan,
  onRunSyntheticDemo,
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const fullscreenShellRef = useRef<HTMLDivElement | null>(null);
  const lastFlashTsRef = useRef<number>(0);
  const [shutterFlash, setShutterFlash] = useState(false);
  const [soundEnabled, setSoundEnabled] = useState(true);
  const [reviewHighResUrl, setReviewHighResUrl] = useState<string | null>(null);
  const [reviewInspected, setReviewInspected] = useState(false);
  const [confirmRetakeOpen, setConfirmRetakeOpen] = useState(false);
  const [isNativeFullscreen, setIsNativeFullscreen] = useState(false);
  const [viewportHeightPx, setViewportHeightPx] = useState<number | null>(null);
  const [dontShowGuideChecked, setDontShowGuideChecked] = useState<boolean>(hideLiveGuideForever);

  const activeModeGifUrl = useMemo(() => getScanModeGuideGifUrl(scanMode), [scanMode]);
  const activeModeDetail = MODE_GUIDE_DETAILS[scanMode];

  useEffect(() => {
    setDontShowGuideChecked(hideLiveGuideForever);
  }, [hideLiveGuideForever, showLiveGuideModal]);

  // Tüm telefonlarda güvenilir tam ekran (doğal Fullscreen + visualViewport + sayfa kaydırma kilidi)
  useEffect(() => {
    const syncNativeFs = () => {
      setIsNativeFullscreen(Boolean(getActiveFullscreenElement()));
    };
    document.addEventListener('fullscreenchange', syncNativeFs);
    document.addEventListener('webkitfullscreenchange', syncNativeFs);

    if (!isLiveCameraActive) {
      exitDocumentFullscreen();
      setViewportHeightPx(null);
      setIsNativeFullscreen(false);
      return () => {
        document.removeEventListener('fullscreenchange', syncNativeFs);
        document.removeEventListener('webkitfullscreenchange', syncNativeFs);
      };
    }

    const prevHtmlOverflow = document.documentElement.style.overflow;
    const prevBodyOverflow = document.body.style.overflow;
    const prevOverscroll = document.body.style.overscrollBehavior;
    document.documentElement.style.overflow = 'hidden';
    document.body.style.overflow = 'hidden';
    document.body.style.overscrollBehavior = 'none';

    const syncViewportHeight = () => {
      const vv = globalThis.window?.visualViewport;
      const h = vv ? Math.round(vv.height) : globalThis.window?.innerHeight ?? null;
      if (h && h > 160) {
        setViewportHeightPx(h);
      }
    };
    syncViewportHeight();
    syncNativeFs();

    if (isIosMobileDevice()) {
      try {
        globalThis.window?.scrollTo(0, 1);
      } catch {
        // Yoksay
      }
    } else if (!getActiveFullscreenElement()) {
      // İlk tıklamada izin penceresi tam ekranı kapattıysa bir kez daha sessizce dene
      requestElementFullscreen(fullscreenShellRef.current);
    }

    const vv = globalThis.window?.visualViewport;
    vv?.addEventListener('resize', syncViewportHeight);
    vv?.addEventListener('scroll', syncViewportHeight);
    globalThis.window?.addEventListener('resize', syncViewportHeight);
    globalThis.window?.addEventListener('orientationchange', syncViewportHeight);

    return () => {
      document.documentElement.style.overflow = prevHtmlOverflow;
      document.body.style.overflow = prevBodyOverflow;
      document.body.style.overscrollBehavior = prevOverscroll;
      document.removeEventListener('fullscreenchange', syncNativeFs);
      document.removeEventListener('webkitfullscreenchange', syncNativeFs);
      vv?.removeEventListener('resize', syncViewportHeight);
      vv?.removeEventListener('scroll', syncViewportHeight);
      globalThis.window?.removeEventListener('resize', syncViewportHeight);
      globalThis.window?.removeEventListener('orientationchange', syncViewportHeight);
    };
  }, [isLiveCameraActive]);

  // Çekim onay ekranı açıldığında yüksek çözünürlüklü arşiv görselini yükle
  useEffect(() => {
    setReviewInspected(false);
    setConfirmRetakeOpen(false);
    if (!pendingReviewPage) {
      setReviewHighResUrl(null);
      return undefined;
    }
    let active = true;
    let createdUrl: string | null = null;
    void loadArchivalUrl(pendingReviewPage.id).then((url) => {
      if (!active) {
        if (url) URL.revokeObjectURL(url);
        return;
      }
      createdUrl = url;
      if (url) setReviewHighResUrl(url);
    });
    return () => {
      active = false;
      if (createdUrl) URL.revokeObjectURL(createdUrl);
    };
  }, [pendingReviewPage, loadArchivalUrl]);

  useEffect(() => {
    const ts = telemetry.lastCaptureTimestampMs ?? 0;
    if (ts > 0 && ts !== lastFlashTsRef.current) {
      lastFlashTsRef.current = ts;
      setShutterFlash(true);
      if (soundEnabled) playShutterTone();
      try {
        if (typeof navigator !== 'undefined' && typeof navigator.vibrate === 'function') {
          navigator.vibrate(40);
        }
      } catch {
        // Titreşim desteklenmiyorsa yoksay
      }
      const tId = globalThis.setTimeout(() => setShutterFlash(false), 110);
      return () => globalThis.clearTimeout(tId);
    }
    return undefined;
  }, [telemetry.lastCaptureTimestampMs, soundEnabled]);

  const handleStartCameraClick = () => {
    // KRİTİK: Doğal tam ekran isteğini doğrudan kullanıcının dokunma olayı içinde senkron çağır!
    // (Android Chrome / Samsung / Xiaomi tarayıcıları async getUserMedia sonrası çağrıları engeller.)
    requestElementFullscreen(fullscreenShellRef.current);
    const result = onStartCamera();
    if (result && typeof result.then === 'function') {
      void result.then((started) => {
        if (started === false) {
          exitDocumentFullscreen();
        }
      });
    }
  };

  const handleEnterNativeFullscreenClick = () => {
    requestElementFullscreen(fullscreenShellRef.current ?? document.documentElement);
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      onSelectVideoFile(file);
      e.target.value = '';
    }
  };

  const stateBadge = getStatePresentation(telemetry);
  const camCaps = telemetry.cameraCapabilities;
  const framing = telemetry.framing ?? null;
  const autoCaptureEnabled = telemetry.liveAutoCaptureEnabled ?? true;
  const livePhase = telemetry.livePhase ?? 'searching';
  const isBusyCapturing = livePhase === 'bursting' || livePhase === 'processing';
  const isInsecureHttp =
    typeof globalThis.isSecureContext === 'boolean' && !globalThis.isSecureContext;
  const suggestedHttpsUrl = isInsecureHttp ? buildSuggestedHttpsUrl() : null;

  const canShowNativeFsButton =
    isLiveCameraActive &&
    !isNativeFullscreen &&
    canRequestNativeFullscreen(fullscreenShellRef.current ?? (typeof document !== 'undefined' ? document.documentElement : null));

  const currentReviewCount = pendingReviewPage
    ? Math.max(pageCount, pendingReviewPage.pageNumber)
    : pageCount;
  const nextCaptureNumber = currentReviewCount + 1;

  return (
    <div
      className={
        isLiveCameraActive
          ? 'bg-white border border-slate-300 rounded-xl shadow-sm'
          : 'bg-white border border-slate-300 rounded-xl overflow-hidden shadow-sm'
      }
    >
      {/* Üst Durum Şeridi (Tam ekran kapalıyken veya video modunda görünür) */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-2.5 bg-slate-100 border-b border-slate-300">
        <div className="flex items-center gap-2 flex-wrap">
          <span
            className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-lg text-xs font-bold ${stateBadge.className}`}
          >
            <Activity className="w-3.5 h-3.5" />
            {stateBadge.label}
          </span>

          {camCaps && isLiveCameraActive && camCaps.resolutionWidth > 0 && (
            <span className="inline-flex items-center px-2.5 py-1 rounded-lg text-xs font-semibold bg-slate-800 text-white">
              {camCaps.resolutionWidth}×{camCaps.resolutionHeight}
            </span>
          )}
        </div>

        <div className="flex items-center gap-2 flex-wrap">
          <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-xs font-semibold bg-white border border-slate-300 text-slate-800">
            Netlik: {Math.round(telemetry.sharpnessScore)}
          </span>
          <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-xs font-bold bg-emerald-700 text-white">
            <CheckCircle2 className="w-3.5 h-3.5" />
            Yakalanan Sayfa: {telemetry.capturedCount}
          </span>
        </div>
      </div>

      {/* Sahne İçeriği */}
      <div className="p-3 sm:p-4">
        {sourceTab === 'camera' ? (
          /* Birincil Sekme: Tam Ekran Mobil Canlı AI Çekim */
          <div className="space-y-3">
            {/*
              TEK KALICI KAMERA KONTEYNERI:
              Kamera kapalıyken kart içinde, kamera açıldığında doğrudan `fixed inset-0 z-50 h-[100dvh] w-screen`
              tam ekran katmanına geçer. Böylece <video> elemanı asla yeniden mount olmaz ve kamera akışı kesilmez!
            */}
            <div
              ref={fullscreenShellRef}
              style={
                isLiveCameraActive
                  ? {
                      height: isNativeFullscreen
                        ? '100%'
                        : viewportHeightPx
                          ? `${viewportHeightPx}px`
                          : '100dvh',
                    }
                  : undefined
              }
              className={
                isLiveCameraActive
                  ? 'fixed inset-0 z-[9999] bg-black flex flex-col justify-between w-screen overflow-hidden select-none touch-none'
                  : 'relative bg-slate-950 rounded-xl overflow-hidden flex items-center justify-center min-h-[290px] sm:min-h-[340px]'
              }
            >
              {/* TAM EKRAN ÜST KONTROL ÇUBUĞU (Kamera açıkken ve onay ekranı yokken) */}
              {isLiveCameraActive && !pendingReviewPage && (
                <div
                  style={{ paddingTop: 'max(0.5rem, env(safe-area-inset-top))' }}
                  className="relative z-10 flex items-center justify-between gap-2 px-3 pb-2.5 bg-slate-950 border-b border-slate-800 shrink-0"
                >
                  <button
                    type="button"
                    onClick={onStopCamera}
                    className="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl bg-rose-700 hover:bg-rose-800 text-white text-xs sm:text-sm font-extrabold shadow cursor-pointer"
                  >
                    <Square className="w-3.5 h-3.5" />
                    Durdur
                  </button>

                  <div className="flex items-center gap-1.5">
                    <span className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-xs font-extrabold bg-emerald-700 text-white">
                      <CheckCircle2 className="w-3.5 h-3.5" />
                      {pageCount} Sayfa
                    </span>
                    {camCaps && camCaps.resolutionWidth > 0 && (
                      <span className="hidden sm:inline-flex items-center px-2 py-1.5 rounded-lg text-[11px] font-bold bg-slate-800 text-slate-100">
                        {camCaps.resolutionWidth}×{camCaps.resolutionHeight}
                      </span>
                    )}
                  </div>

                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      onClick={() => onToggleAutoCapture(!autoCaptureEnabled)}
                      className={`inline-flex items-center gap-1 px-2.5 py-2 rounded-xl text-xs font-bold border cursor-pointer ${
                        autoCaptureEnabled
                          ? 'bg-emerald-800 border-emerald-500 text-white'
                          : 'bg-slate-800 border-slate-600 text-slate-200'
                      }`}
                      title="Yeşil hizalamada otomatik seri çekimi aç/kapat"
                    >
                      <Sparkles className="w-3.5 h-3.5" />
                      {autoCaptureEnabled ? 'Oto' : 'Manuel'}
                    </button>

                    {canShowNativeFsButton && (
                      <button
                        type="button"
                        onClick={handleEnterNativeFullscreenClick}
                        className="p-2 rounded-xl bg-sky-800 border border-sky-500 text-white cursor-pointer"
                        title="Tam ekrana geç"
                        aria-label="Tam ekrana geç"
                      >
                        <Maximize2 className="w-4 h-4" />
                      </button>
                    )}

                    <button
                      type="button"
                      onClick={onOpenLiveGuide}
                      className="p-2 rounded-xl bg-slate-800 border border-slate-600 text-sky-300 cursor-pointer"
                      title="Aktif çekim modu GIF rehberi"
                      aria-label="Çekim modu rehberini aç"
                    >
                      <HelpCircle className="w-4 h-4" />
                    </button>

                    {camCaps?.hasTorch && (
                      <button
                        type="button"
                        onClick={() => onToggleTorch(!camCaps.torchOn)}
                        className={`p-2 rounded-xl border cursor-pointer ${
                          camCaps.torchOn
                            ? 'bg-amber-400 border-amber-500 text-slate-950'
                            : 'bg-slate-800 border-slate-600 text-white'
                        }`}
                        title="Fener / Flaş"
                      >
                        {camCaps.torchOn ? (
                          <Flashlight className="w-4 h-4" />
                        ) : (
                          <FlashlightOff className="w-4 h-4" />
                        )}
                      </button>
                    )}

                    <button
                      type="button"
                      onClick={() => setSoundEnabled((s) => !s)}
                      className="p-2 rounded-xl bg-slate-800 border border-slate-600 text-white cursor-pointer"
                      title={soundEnabled ? 'Sesi kapat' : 'Sesi aç'}
                    >
                      {soundEnabled ? (
                        <Volume2 className="w-4 h-4 text-emerald-400" />
                      ) : (
                        <VolumeX className="w-4 h-4 text-slate-300" />
                      )}
                    </button>
                  </div>
                </div>
              )}

              {/* ORTA CANLI KAMERA VİZÖR ALANI (Tam ekranın tamamını doldurur, sıfır kenar kayması) */}
              <div
                className={
                  isLiveCameraActive
                    ? 'relative flex-1 min-h-0 w-full flex items-center justify-center overflow-hidden bg-black'
                    : 'relative w-full flex items-center justify-center'
                }
              >
                <div
                  className={
                    isLiveCameraActive
                      ? 'relative inline-flex items-center justify-center max-w-full max-h-full'
                      : 'relative inline-block max-w-full'
                  }
                >
                  <video
                    ref={cameraVideoRef}
                    muted
                    playsInline
                    autoPlay
                    className={
                      isLiveCameraActive
                        ? 'block max-w-full max-h-full w-auto h-auto'
                        : 'block max-w-full max-h-[340px] w-auto h-auto'
                    }
                  />

                  {/* Çekim bittiği ANDA donmuş yakalanan kareyi göster (telefon hareket etse de görüntü sabit!) */}
                  {isLiveCameraActive &&
                    !pendingReviewPage &&
                    livePhase === 'processing' &&
                    telemetry.liveFrozenPreviewUrl && (
                      <img
                        src={telemetry.liveFrozenPreviewUrl}
                        alt="Yakalanan donmuş kare"
                        className="absolute inset-0 w-full h-full object-contain bg-black z-10 pointer-events-none"
                      />
                    )}

                  {isLiveCameraActive && !pendingReviewPage && (
                    <LiveCameraAiOverlay
                      corners={telemetry.liveCornersNormalized}
                      framing={framing}
                      livePhase={livePhase}
                      autoCaptureEnabled={autoCaptureEnabled}
                      lockProgress={telemetry.liveLockProgress ?? 0}
                      burstCount={telemetry.liveBurstCount ?? 0}
                      burstTotal={telemetry.liveBurstTotal ?? 3}
                      lastCaptureNotice={telemetry.lastCaptureNotice ?? null}
                      shutterFlash={shutterFlash}
                    />
                  )}
                </div>
              </div>

              {/* TAM EKRAN ALT DEKLANŞÖR & DURAKLAT ÇUBUĞU */}
              {isLiveCameraActive && !pendingReviewPage && (
                <div
                  style={{ paddingBottom: 'max(0.75rem, env(safe-area-inset-bottom))' }}
                  className="relative z-10 px-4 pt-3 bg-slate-950 border-t border-slate-800 flex items-center justify-between gap-3 shrink-0"
                >
                  {/* Sol: Duraklat / Devam Et */}
                  <button
                    type="button"
                    onClick={isLiveCameraPaused ? onResumeCamera : onPauseCamera}
                    className={`inline-flex items-center justify-center gap-1.5 px-3.5 py-2.5 rounded-xl text-xs sm:text-sm font-bold text-white min-w-[104px] cursor-pointer ${
                      isLiveCameraPaused
                        ? 'bg-emerald-700 hover:bg-emerald-800'
                        : 'bg-slate-800 hover:bg-slate-700 border border-slate-600'
                    }`}
                  >
                    {isLiveCameraPaused ? (
                      <>
                        <Play className="w-4 h-4" />
                        Devam Et
                      </>
                    ) : (
                      <>
                        <Pause className="w-4 h-4" />
                        Duraklat
                      </>
                    )}
                  </button>

                  {/* Orta: Büyük Dokunmatik Deklanşör (Hızlı 3 Kare Seri Çekim -> Onay Ekranı) */}
                  <button
                    type="button"
                    onClick={onManualCapture}
                    disabled={isLiveCameraPaused || isBusyCapturing || showLiveGuideModal}
                    aria-label="Fotoğraf Çek (3 Kare Hızlı Seri)"
                    className={`relative w-16 h-16 rounded-full border-4 border-white flex items-center justify-center shadow-lg transition-transform active:scale-95 cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed ${
                      framing?.marginColor === 'green'
                        ? 'bg-emerald-500'
                        : 'bg-sky-600 hover:bg-sky-700'
                    }`}
                  >
                    <Camera className="w-7 h-7 text-white" />
                  </button>

                  {/* Sağ: Durum & Kısa İpucu */}
                  <div className="min-w-[104px] text-right">
                    <div
                      className={`text-xs font-extrabold ${
                        livePhase === 'processing'
                          ? 'text-emerald-300'
                          : framing?.marginColor === 'green'
                            ? 'text-emerald-300'
                            : framing?.marginColor === 'amber'
                              ? 'text-amber-300'
                              : 'text-slate-200'
                      }`}
                    >
                      {livePhase === 'processing'
                        ? 'Çekim Alındı ✓'
                        : livePhase === 'bursting'
                          ? `Kare ${telemetry.liveBurstCount ?? 1}/${telemetry.liveBurstTotal ?? 3}`
                          : livePhase === 'locking'
                            ? 'Odaklanıyor...'
                            : framing?.marginColor === 'green'
                              ? 'Yeşil Hazır'
                              : autoCaptureEnabled
                                ? 'Oto / Manuel'
                                : 'Manuel Çek'}
                    </div>
                    <div className="text-[11px] text-slate-300">
                      {livePhase === 'processing'
                        ? 'Hareket edebilir'
                        : `Netlik: ${Math.round(telemetry.sharpnessScore)}`}
                    </div>
                  </div>
                </div>
              )}

              {/* TAM EKRAN BAŞLANGIÇ GIF BİLGİLENDİRME KARTI (Seçili Modun GIF'i + "Bir Daha Gösterme") */}
              {isLiveCameraActive && showLiveGuideModal && !pendingReviewPage && (
                <div
                  data-testid="live-camera-gif-guide-modal"
                  style={{ backgroundColor: 'rgba(2, 6, 23, 0.92)' }}
                  className="absolute inset-0 z-40 flex items-center justify-center p-3 sm:p-5 overflow-y-auto"
                >
                  <div className="bg-slate-900 border-2 border-emerald-500 rounded-2xl max-w-md w-full p-4 shadow-2xl space-y-3 text-left">
                    <div className="flex items-start justify-between gap-2">
                      <div className="space-y-1">
                        <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-md bg-emerald-700 text-white text-[11px] font-extrabold">
                          <Sparkles className="w-3 h-3" />
                          Seçili Çekim Modu
                        </span>
                        <h3 className="text-base font-extrabold text-white leading-snug">
                          {activeModeDetail.shortTitle}
                        </h3>
                      </div>
                      <button
                        type="button"
                        onClick={() => onDismissLiveGuide(dontShowGuideChecked)}
                        className="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 cursor-pointer shrink-0"
                        aria-label="Rehberi kapat ve çekime başla"
                      >
                        <X className="w-4 h-4" />
                      </button>
                    </div>

                    <div className="rounded-xl overflow-hidden border border-slate-700 bg-slate-950 flex items-center justify-center">
                      <img
                        src={activeModeGifUrl}
                        alt={`${activeModeDetail.shortTitle} animasyonlu çekim rehberi`}
                        className="w-full max-h-[210px] object-contain"
                        style={{ imageRendering: 'pixelated' }}
                      />
                    </div>

                    <ul className="space-y-1.5">
                      {activeModeDetail.liveQuickTips.map((tip, idx) => (
                        <li
                          key={idx}
                          className="flex items-start gap-2 text-xs text-slate-100 leading-relaxed"
                        >
                          <span className="inline-flex items-center justify-center w-4 h-4 rounded-full bg-emerald-600 text-white text-[10px] font-extrabold shrink-0 mt-0.5">
                            {idx + 1}
                          </span>
                          <span>{tip}</span>
                        </li>
                      ))}
                    </ul>

                    <label className="flex items-start gap-2.5 p-2.5 rounded-xl bg-slate-800 border border-slate-700 cursor-pointer select-none">
                      <input
                        type="checkbox"
                        checked={dontShowGuideChecked}
                        onChange={(e) => setDontShowGuideChecked(e.target.checked)}
                        className="mt-0.5 w-4 h-4 accent-emerald-500 rounded cursor-pointer shrink-0"
                      />
                      <span className="text-xs text-slate-100 leading-snug">
                        <strong className="text-white block">Bir daha gösterme</strong>
                        İsterseniz sayfadaki GIF rehberinden veya üstteki <strong>?</strong>{' '}
                        simgesinden tekrar bakabilirsiniz.
                      </span>
                    </label>

                    <button
                      type="button"
                      onClick={() => onDismissLiveGuide(dontShowGuideChecked)}
                      className="w-full inline-flex items-center justify-center gap-2 px-4 py-3 rounded-xl bg-emerald-600 hover:bg-emerald-700 text-white text-sm font-extrabold shadow-lg cursor-pointer"
                    >
                      <Check className="w-4 h-4" />
                      Anladım, Çekime Başla
                    </button>
                  </div>
                </div>
              )}

              {/* TAM EKRAN ÇEKİM ONAY EKRANI ("Tamam" / "Yeniden Çek" / "Durdur" + Çift Dokunma & Pinch Zoom) */}
              {isLiveCameraActive && pendingReviewPage && (
                <div
                  data-testid="live-review-overlay"
                  className="absolute inset-0 z-30 bg-slate-950 flex flex-col justify-between h-full w-full"
                >
                  {/* İnce Onay Üst Barı (Kağıda maksimum alan bırakır) */}
                  <div
                    style={{ paddingTop: 'max(0.375rem, env(safe-area-inset-top))' }}
                    className="flex items-center justify-between gap-2 px-2.5 pb-1.5 bg-slate-900 border-b border-slate-700 shrink-0"
                  >
                    <div className="flex items-center gap-1.5 min-w-0">
                      <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md bg-emerald-700 text-white text-xs font-extrabold shrink-0">
                        <CheckCircle2 className="w-3.5 h-3.5" />
                        {pendingReviewPage.label}
                      </span>
                      <span className="text-[11px] font-semibold text-slate-200 truncate">
                        {pendingReviewPage.widthPx}×{pendingReviewPage.heightPx}px
                      </span>
                    </div>

                    <div className="flex items-center gap-1.5 shrink-0">
                      <button
                        type="button"
                        onClick={() => onRotatePendingCapture(pendingReviewPage.id)}
                        className="inline-flex items-center gap-1 px-2 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-600 text-white text-xs font-bold cursor-pointer"
                        title="90° Döndür"
                      >
                        <RotateCw className="w-3.5 h-3.5" />
                        90°
                      </button>

                      <button
                        type="button"
                        onClick={onStopCamera}
                        className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-slate-800 hover:bg-rose-800 border border-slate-600 text-white text-xs font-bold cursor-pointer"
                        title="Kaydet ve tam ekrandan çık"
                      >
                        <Square className="w-3 h-3" />
                        Durdur
                      </button>
                    </div>
                  </div>

                  {/* Tam Ekran Yakınlaştırılabilir Sınav Kağıdı Önizlemesi + Ortada Bulanıklık Kontrolü Uyarısı */}
                  <div className="relative flex-1 min-h-0 w-full p-1 sm:p-2 overflow-hidden bg-slate-950">
                    <ZoomablePageViewport
                      src={reviewHighResUrl ?? pendingReviewPage.previewUrl}
                      alt={`${pendingReviewPage.label} tam ekran onay önizlemesi`}
                      resetKey={`${pendingReviewPage.id}-${pendingReviewPage.orientationAngle}`}
                      backgroundClassName="bg-slate-950"
                      imageClassName="rounded border border-slate-700 bg-white shadow-2xl"
                      showHintPill={false}
                      onScaleChange={(scale) => {
                        if (scale > 1.05) setReviewInspected(true);
                      }}
                    />

                    {!reviewInspected && (
                      <>
                        <style>{`
                          @keyframes sinavmatikBlurFocusPulse {
                            0%, 42% { filter: blur(0px); transform: scale(1); }
                            56%, 64% { filter: blur(2.4px); transform: scale(0.985); }
                            78%, 86% { filter: blur(0px); transform: scale(1.03); }
                            100% { filter: blur(0px); transform: scale(1); }
                          }
                          .sinavmatik-blur-focus-card {
                            animation: sinavmatikBlurFocusPulse 4.4s ease-in-out infinite;
                            will-change: filter, transform;
                          }
                        `}</style>
                        <div
                          data-testid="blur-check-center-overlay"
                          className="absolute inset-0 z-20 flex items-center justify-center p-4 pointer-events-none"
                        >
                          <div
                            style={{ backgroundColor: 'rgba(29, 78, 216, 0.94)' }}
                            className="sinavmatik-blur-focus-card max-w-md w-full rounded-2xl border-[3px] border-sky-200 px-6 py-5 text-center shadow-2xl space-y-2.5"
                          >
                            <div className="inline-flex items-center justify-center gap-2.5 text-white">
                              <ZoomIn className="w-7 h-7 sm:w-8 sm:h-8 text-sky-200 shrink-0" />
                              <span className="text-2xl sm:text-3xl font-black tracking-tight">
                                Bulanıklık Kontrolü
                              </span>
                            </div>
                            <p className="text-base sm:text-xl font-extrabold text-white leading-snug">
                              Ekrana çift dokunun (%225) — Sol-üst ve çapraz sağ-alt iki köşeye
                              bakmak netliği anlamak için yeterlidir.
                            </p>
                          </div>
                        </div>
                      </>
                    )}
                  </div>

                  {/* Kompakt Alt Onay Düğmeleri: "Yeniden Çek" (Emin misiniz korumalı) vs "Tamam • (N+1). Sayfayı Çek" */}
                  <div
                    style={{ paddingBottom: 'max(0.5rem, env(safe-area-inset-bottom))' }}
                    className="px-2.5 pt-2 bg-slate-900 border-t border-slate-700 shrink-0"
                  >
                    <div className="grid grid-cols-12 gap-2.5 max-w-lg mx-auto">
                      <button
                        type="button"
                        data-testid="live-retake-btn"
                        onClick={() => setConfirmRetakeOpen(true)}
                        className="col-span-5 inline-flex items-center justify-center gap-1.5 px-2.5 py-2.5 rounded-xl bg-rose-700 hover:bg-rose-800 text-white text-xs sm:text-sm font-extrabold shadow cursor-pointer"
                      >
                        <RotateCcw className="w-4 h-4 shrink-0" />
                        <span>Yeniden Çek</span>
                      </button>

                      <button
                        type="button"
                        data-testid="live-confirm-btn"
                        onClick={onConfirmPendingCapture}
                        className="col-span-7 flex flex-col items-center justify-center px-3 py-2 rounded-xl bg-emerald-600 hover:bg-emerald-700 text-white shadow cursor-pointer"
                      >
                        <span className="inline-flex items-center justify-center gap-1.5 text-sm sm:text-base font-extrabold leading-tight">
                          <Check className="w-4 h-4 shrink-0" />
                          <span>Tamam • {nextCaptureNumber}. Sayfayı Çek</span>
                        </span>
                        <span className="text-[11px] font-bold text-emerald-100 leading-tight mt-0.5">
                          Toplam {currentReviewCount} sayfa kaydedildi
                        </span>
                      </button>
                    </div>
                  </div>

                  {/* Yanlışlıkla "Yeniden Çek"e Basmayı Önleyen "Emin misiniz?" Onay Penceresi */}
                  {confirmRetakeOpen && (
                    <div
                      data-testid="live-retake-confirm-modal"
                      style={{ backgroundColor: 'rgba(2, 6, 23, 0.88)' }}
                      className="absolute inset-0 z-40 flex items-center justify-center p-4"
                    >
                      <div className="bg-slate-900 border-2 border-rose-500 rounded-2xl max-w-sm w-full p-5 shadow-2xl space-y-4 text-center">
                        <div className="w-12 h-12 rounded-2xl bg-rose-700 text-white flex items-center justify-center mx-auto shadow">
                          <AlertTriangle className="w-6 h-6" />
                        </div>
                        <div className="space-y-1.5">
                          <h3 className="text-base sm:text-lg font-extrabold text-white">
                            Yeniden Çekmek İstediğinize Emin misiniz?
                          </h3>
                          <p className="text-xs sm:text-sm text-slate-200 leading-relaxed">
                            <strong className="text-white">{pendingReviewPage.label}</strong> çekimi
                            silinecek ve bu sınav kağıdını tekrar çekmeniz gerekecek.
                          </p>
                        </div>
                        <div className="grid grid-cols-2 gap-2.5 pt-1">
                          <button
                            type="button"
                            data-testid="live-retake-cancel-btn"
                            onClick={() => setConfirmRetakeOpen(false)}
                            className="inline-flex items-center justify-center gap-1.5 px-3 py-2.5 rounded-xl bg-slate-700 hover:bg-slate-600 border border-slate-500 text-white text-xs sm:text-sm font-extrabold cursor-pointer"
                          >
                            Vazgeç
                          </button>
                          <button
                            type="button"
                            data-testid="live-retake-confirm-btn"
                            onClick={() => {
                              setConfirmRetakeOpen(false);
                              onRejectPendingCapture();
                            }}
                            className="inline-flex items-center justify-center gap-1.5 px-3 py-2.5 rounded-xl bg-rose-700 hover:bg-rose-800 text-white text-xs sm:text-sm font-extrabold shadow cursor-pointer"
                          >
                            <RotateCcw className="w-4 h-4 shrink-0" />
                            <span>Evet, Yeniden Çek</span>
                          </button>
                        </div>
                      </div>
                    </div>
                  )}
                </div>
              )}

              {/* KAMERA KAPALIYKEN BAŞLANGIÇ EKRANI */}
              {!isLiveCameraActive && (
                <div className="absolute inset-0 flex flex-col items-center justify-center p-5 text-center bg-slate-900">
                  {isInsecureHttp && suggestedHttpsUrl ? (
                    <>
                      <div className="w-12 h-12 rounded-2xl bg-amber-500 text-slate-950 flex items-center justify-center mb-3 shadow">
                        <ShieldCheck className="w-6 h-6" />
                      </div>
                      <p className="text-base font-bold text-white">
                        Mobil Kamera İçin Güvenli (HTTPS) Bağlantı Gerekli
                      </p>
                      <p className="text-xs sm:text-sm text-slate-200 mt-1.5 max-w-md leading-relaxed">
                        Tarayıcı güvenlik kuralı gereği telefon kamerası yalnızca{' '}
                        <strong className="text-white">HTTPS</strong> adresinde açılır.
                        Aşağıdaki düğmeyle güvenli adrese tek dokunuşta geçebilirsiniz.
                      </p>
                      <a
                        href={suggestedHttpsUrl}
                        className="mt-4 inline-flex items-center gap-2 px-5 py-3 rounded-xl bg-emerald-600 hover:bg-emerald-700 text-white text-sm font-bold shadow cursor-pointer"
                      >
                        <ShieldCheck className="w-5 h-5" />
                        Güvenli HTTPS Adresine Geç
                      </a>
                      <p className="text-[11px] text-slate-300 mt-2.5 max-w-sm">
                        İlk açılışta yerel sertifika uyarısı çıkarsa{' '}
                        <strong className="text-white">Gelişmiş → Devam Et</strong> diyerek
                        bir kez onaylamanız yeterlidir.
                      </p>
                    </>
                  ) : (
                    <>
                      <div className="w-12 h-12 rounded-2xl bg-sky-600 text-white flex items-center justify-center mb-3 shadow">
                        <CameraOff className="w-6 h-6" />
                      </div>
                      <p className="text-base font-bold text-white">
                        {pageCount > 0
                          ? `${pageCount} Sayfa Hazır — Kaldığınız Yerden Devam Edebilirsiniz`
                          : 'Tam Ekran Canlı AI Çekime Hazır'}
                      </p>
                      <p className="text-xs sm:text-sm text-slate-200 mt-1.5 max-w-md leading-relaxed">
                        Kamera <strong>tam ekran</strong> açılır. Her çekimden sonra fotoğrafı
                        ekranda kontrol edip <strong>Tamam</strong> veya{' '}
                        <strong>Yeniden Çek</strong> diyerek sıradaki sınav kağıdına geçersiniz.
                      </p>
                      <button
                        type="button"
                        onClick={handleStartCameraClick}
                        className="mt-4 inline-flex items-center gap-2 px-5 py-3.5 rounded-xl bg-emerald-600 hover:bg-emerald-700 text-white text-sm sm:text-base font-extrabold shadow-lg cursor-pointer"
                      >
                        <Camera className="w-5 h-5" />
                        {pageCount > 0
                          ? `Tam Ekran Devam Et (Sayfa ${pageCount + 1})`
                          : 'Tam Ekran Canlı AI Kamerayı Başlat'}
                      </button>
                    </>
                  )}
                </div>
              )}
            </div>

            {/* Kamera Kapalıyken Alt Özet Bilgi Şeridi */}
            {!isLiveCameraActive && (
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-700">
                <span>
                  Onaylı çekim akışı: <strong>Tam ekran çek → Kontrol et → Tamam / Yeniden Çek</strong>.
                </span>
                <span>
                  Mükerrer atlama: <strong>{telemetry.skippedDuplicateCount}</strong>
                </span>
              </div>
            )}
          </div>
        ) : (
          /* İkincil Sekme: Galeriden Video Seç */
          <div className="space-y-4">
            <input
              ref={fileInputRef}
              type="file"
              accept="video/*"
              onChange={handleFileChange}
              className="hidden"
            />

            <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-stretch">
              <div className="lg:col-span-5 flex flex-col justify-between bg-slate-50 border-2 border-dashed border-slate-300 rounded-xl p-5">
                <div className="space-y-2">
                  <div className="w-11 h-11 rounded-lg bg-slate-900 text-white flex items-center justify-center">
                    <Upload className="w-5 h-5" />
                  </div>
                  <h3 className="text-base font-bold text-slate-900">
                    Galeriden Video Dosyası Ayıkla
                  </h3>
                  <p className="text-sm text-slate-700 leading-relaxed">
                    Daha önce telefon veya tabletle çekilmiş 50-80 sayfalık sınav/defter
                    videosunu seçin. İster tek yüzlü ister arkalı-önlü kağıtlarda en net
                    kareler cihaz üzerinde otomatik ayıklanır.
                  </p>
                </div>

                <div className="pt-4 space-y-2.5">
                  {!isProcessingVideo ? (
                    <>
                      <button
                        type="button"
                        onClick={() => fileInputRef.current?.click()}
                        className="w-full inline-flex items-center justify-center gap-2 px-4 py-3 rounded-lg bg-emerald-700 hover:bg-emerald-800 text-white text-sm font-bold cursor-pointer"
                      >
                        <Upload className="w-4 h-4" />
                        Video Dosyası Seç (.mp4, .mov, .webm)
                      </button>

                      <button
                        type="button"
                        onClick={onRunSyntheticDemo}
                        className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded-lg bg-sky-700 hover:bg-sky-800 text-white text-xs font-bold cursor-pointer"
                      >
                        <Play className="w-4 h-4" />
                        Örnek Test Akışı Simüle Et (Kamera/Dosya Olmadan Test)
                      </button>
                    </>
                  ) : (
                    <button
                      type="button"
                      onClick={onAbortVideoScan}
                      className="w-full inline-flex items-center justify-center gap-2 px-4 py-3 rounded-lg bg-rose-700 hover:bg-rose-800 text-white text-sm font-bold cursor-pointer"
                    >
                      <Square className="w-4 h-4" />
                      Taramayı Durdur
                    </button>
                  )}
                </div>
              </div>

              <div className="lg:col-span-7 bg-slate-900 rounded-xl overflow-hidden relative min-h-[280px] flex flex-col justify-center items-center">
                <video
                  ref={filePreviewVideoRef}
                  muted
                  playsInline
                  className="w-full max-h-[360px] object-contain"
                />

                {telemetry.liveCornersNormalized && isProcessingVideo && (
                  <VideoQuadOverlaySvg corners={telemetry.liveCornersNormalized} />
                )}

                {!isProcessingVideo && !videoProgress && (
                  <div className="absolute inset-0 flex flex-col items-center justify-center p-6 text-center bg-slate-900">
                    <ScanLine className="w-10 h-10 text-emerald-400 mb-2" />
                    <p className="text-sm font-semibold text-white">
                      Video seçildiğinde kare-kare durum makinesi ve köşe tespiti burada
                      izlenir
                    </p>
                    <p className="text-xs text-slate-300 mt-1">
                      Video dosyaları tarayıcı dışına yüklenmez; %100 cihaz üzerinde
                      işlenir.
                    </p>
                  </div>
                )}

                {videoProgress && (
                  <div className="w-full bg-slate-800 px-4 py-3 border-t border-slate-700">
                    <div className="flex items-center justify-between text-xs font-semibold text-white mb-1.5">
                      <span>
                        Zaman: {videoProgress.currentTimeSec.toFixed(1)} sn /{' '}
                        {videoProgress.durationSec.toFixed(1)} sn
                      </span>
                      <span>
                        %{videoProgress.percent} • {videoProgress.capturedPages} sayfa
                        yakalandı
                      </span>
                    </div>
                    <div className="w-full h-2.5 bg-slate-700 rounded-full overflow-hidden">
                      <div
                        className="h-full bg-emerald-500 transition-all duration-150"
                        style={{ width: `${videoProgress.percent}%` }}
                      />
                    </div>
                    {isProcessingVideo && (
                      <p className="text-xs text-slate-300 mt-1.5">
                        Donanım video çözücüsünün duraklatılmaması için tarama bitene kadar bu sekmeyi görünür tutun.
                      </p>
                    )}
                  </div>
                )}
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};

interface LiveCameraAiOverlayProps {
  corners: PageQuad | null;
  framing: LiveFramingGuidance | null;
  livePhase: NonNullable<MotionTelemetry['livePhase']>;
  autoCaptureEnabled: boolean;
  lockProgress: number;
  burstCount: number;
  burstTotal: number;
  lastCaptureNotice: string | null;
  shutterFlash: boolean;
}

const LiveCameraAiOverlay: React.FC<LiveCameraAiOverlayProps> = ({
  corners,
  framing,
  livePhase,
  autoCaptureEnabled,
  lockProgress,
  burstCount,
  burstTotal,
  lastCaptureNotice,
  shutterFlash,
}) => {
  const outerMaskFill =
    livePhase === 'awaiting-next'
      ? 'rgba(16, 185, 129, 0.26)'
      : framing?.marginColor === 'green'
        ? 'rgba(16, 185, 129, 0.36)'
        : framing?.marginColor === 'amber'
          ? 'rgba(245, 158, 11, 0.28)'
          : 'rgba(239, 68, 68, 0.34)';

  const outerStroke =
    livePhase === 'awaiting-next' || framing?.marginColor === 'green'
      ? '#10b981'
      : framing?.marginColor === 'amber'
        ? '#f59e0b'
        : '#ef4444';

  const isDuplicateNotice =
    livePhase === 'awaiting-next' &&
    Boolean(lastCaptureNotice && /zaten onaylanmış/i.test(lastCaptureNotice));

  const bannerTone =
    isDuplicateNotice
      ? 'bg-amber-600 border-amber-300 text-white'
      : livePhase === 'awaiting-next' || livePhase === 'processing'
        ? 'bg-emerald-700 border-emerald-300 text-white'
        : livePhase === 'bursting'
          ? 'bg-sky-700 border-sky-300 text-white'
          : livePhase === 'paused'
            ? 'bg-amber-600 border-amber-300 text-white'
            : framing?.marginColor === 'green'
              ? 'bg-emerald-700 border-emerald-300 text-white'
              : framing?.marginColor === 'amber'
                ? 'bg-amber-600 border-amber-300 text-white'
                : 'bg-rose-700 border-rose-300 text-white';

  const headline =
    livePhase === 'paused'
      ? 'Kamera duraklatıldı — Devam Et ile devam edebilirsiniz'
      : livePhase === 'bursting'
        ? `Sabit tutun — en net kare seçiliyor (${burstCount}/${burstTotal})...`
        : livePhase === 'locking'
          ? 'Odak netleşiyor — telefonu sabit tutun...'
          : livePhase === 'processing'
            ? 'Çekim Alındı ✓ Telefonu hareket ettirebilirsiniz'
            : livePhase === 'awaiting-next'
              ? lastCaptureNotice ?? 'Onaylandı ✓ Yeni sınav kağıdını yerleştirin'
              : !autoCaptureEnabled && framing?.isOptimal
                ? 'Mükemmel hizalama! Alttaki çekim düğmesine basın'
                : framing?.guidanceText ?? 'Sınav kağıdını kadraja yerleştirin';

  const ptsString = corners
    ? corners.map((pt) => `${(pt.x * 100).toFixed(2)},${(pt.y * 100).toFixed(2)}`).join(' ')
    : '';

  const evenOddMaskPath = corners
    ? `M 0 0 H 100 V 100 H 0 Z M ${(corners[0].x * 100).toFixed(2)} ${(corners[0].y * 100).toFixed(
        2
      )} L ${(corners[1].x * 100).toFixed(2)} ${(corners[1].y * 100).toFixed(2)} L ${(
        corners[2].x * 100
      ).toFixed(2)} ${(corners[2].y * 100).toFixed(2)} L ${(corners[3].x * 100).toFixed(2)} ${(
        corners[3].y * 100
      ).toFixed(2)} Z`
    : '';

  const renderDirectionIcon = () => {
    switch (framing?.directionHint) {
      case 'up':
        return <ArrowUp className="w-5 h-5 shrink-0" />;
      case 'down':
        return <ArrowDown className="w-5 h-5 shrink-0" />;
      case 'left':
        return <ArrowLeft className="w-5 h-5 shrink-0" />;
      case 'right':
        return <ArrowRight className="w-5 h-5 shrink-0" />;
      case 'closer':
        return <ZoomIn className="w-5 h-5 shrink-0" />;
      case 'farther':
        return <ZoomOut className="w-5 h-5 shrink-0" />;
      case 'remove-hand':
        return <Hand className="w-5 h-5 shrink-0" />;
      case 'hold':
        return <CheckCircle2 className="w-5 h-5 shrink-0" />;
      default:
        return <ScanLine className="w-5 h-5 shrink-0" />;
    }
  };

  const showEdgeArrow =
    livePhase === 'searching' && framing && corners && framing.directionHint !== 'none' && framing.directionHint !== 'hold';

  return (
    <>
      <svg
        viewBox="0 0 100 100"
        preserveAspectRatio="none"
        className="absolute inset-0 w-full h-full pointer-events-none"
      >
        {corners ? (
          <>
            {/* Kağıt Dışı Boşluk (Margin) Alanı Maskesi: Yeşil = İdeal, Kırmızı/Amber = Düzelt */}
            <path d={evenOddMaskPath} fill={outerMaskFill} fillRule="evenodd" />

            {/* İdeal Yakın Margin Rehber Çerçevesi */}
            <rect
              x="5"
              y="6"
              width="90"
              height="88"
              fill="none"
              stroke={outerStroke}
              strokeWidth="0.4"
              strokeDasharray="2 1.6"
            />

            {/* Tespit Edilen Kağıt Alanı (İçi Mavi) */}
            <polygon
              points={ptsString}
              fill="rgba(59, 130, 246, 0.16)"
              stroke="#3b82f6"
              strokeWidth="0.95"
            />

            {/* Kesilen Kenar Parlak Kırmızı Vurgusu */}
            {framing?.edgeStates.top === 'clipped' && (
              <line
                x1={corners[0].x * 100}
                y1={corners[0].y * 100}
                x2={corners[1].x * 100}
                y2={corners[1].y * 100}
                stroke="#ef4444"
                strokeWidth="1.6"
              />
            )}
            {framing?.edgeStates.bottom === 'clipped' && (
              <line
                x1={corners[3].x * 100}
                y1={corners[3].y * 100}
                x2={corners[2].x * 100}
                y2={corners[2].y * 100}
                stroke="#ef4444"
                strokeWidth="1.6"
              />
            )}
            {framing?.edgeStates.left === 'clipped' && (
              <line
                x1={corners[0].x * 100}
                y1={corners[0].y * 100}
                x2={corners[3].x * 100}
                y2={corners[3].y * 100}
                stroke="#ef4444"
                strokeWidth="1.6"
              />
            )}
            {framing?.edgeStates.right === 'clipped' && (
              <line
                x1={corners[1].x * 100}
                y1={corners[1].y * 100}
                x2={corners[2].x * 100}
                y2={corners[2].y * 100}
                stroke="#ef4444"
                strokeWidth="1.6"
              />
            )}

            {/* 4 Mavi Köşe Tutamacı */}
            {corners.map((c, idx) => (
              <circle
                key={idx}
                cx={c.x * 100}
                cy={c.y * 100}
                r="1.6"
                fill="#ffffff"
                stroke="#2563eb"
                strokeWidth="0.75"
              />
            ))}
          </>
        ) : (
          /* Kağıt Yokken Kılavuz Çerçeve */
          <rect
            x="5"
            y="6"
            width="90"
            height="88"
            rx="2"
            fill="rgba(239, 68, 68, 0.12)"
            stroke="#ef4444"
            strokeWidth="0.7"
            strokeDasharray="2.8 2"
          />
        )}
      </svg>

      {/* BÜYÜK KENAR YÖN OKLARI (Telefonu nereye kaydıracağını anında gösterir) */}
      {showEdgeArrow && framing.directionHint === 'up' && (
        <div className="absolute top-16 left-1/2 -translate-x-1/2 pointer-events-none flex items-center gap-1.5 px-4 py-2 rounded-full bg-amber-500 text-slate-950 font-extrabold text-sm shadow-xl animate-bounce">
          <ArrowUp className="w-5 h-5" />
          YUKARI KAYDIR
        </div>
      )}
      {showEdgeArrow && framing.directionHint === 'down' && (
        <div className="absolute bottom-14 left-1/2 -translate-x-1/2 pointer-events-none flex items-center gap-1.5 px-4 py-2 rounded-full bg-amber-500 text-slate-950 font-extrabold text-sm shadow-xl animate-bounce">
          <ArrowDown className="w-5 h-5" />
          AŞAĞI KAYDIR
        </div>
      )}
      {showEdgeArrow && framing.directionHint === 'left' && (
        <div className="absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none flex items-center gap-1 px-3 py-2 rounded-full bg-amber-500 text-slate-950 font-extrabold text-xs sm:text-sm shadow-xl animate-pulse">
          <ArrowLeft className="w-5 h-5" />
          SOLA
        </div>
      )}
      {showEdgeArrow && framing.directionHint === 'right' && (
        <div className="absolute right-3 top-1/2 -translate-y-1/2 pointer-events-none flex items-center gap-1 px-3 py-2 rounded-full bg-amber-500 text-slate-950 font-extrabold text-xs sm:text-sm shadow-xl animate-pulse">
          SAĞA
          <ArrowRight className="w-5 h-5" />
        </div>
      )}
      {showEdgeArrow && (framing.directionHint === 'closer' || framing.directionHint === 'farther') && (
        <div className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 pointer-events-none flex items-center gap-2 px-4 py-2.5 rounded-2xl bg-slate-900 border-2 border-amber-400 text-white font-extrabold text-sm shadow-2xl">
          {framing.directionHint === 'closer' ? (
            <>
              <ZoomIn className="w-5 h-5 text-amber-300" />
              KAĞIDA YAKLAŞIN
            </>
          ) : (
            <>
              <ZoomOut className="w-5 h-5 text-amber-300" />
              BİRAZ UZAKLAŞIN
            </>
          )}
        </div>
      )}

      {/* Üst AI Kadraj Yönlendirme HUD'ı */}
      <div className="absolute top-2.5 inset-x-2.5 z-20 flex flex-col items-center gap-1.5 pointer-events-none">
        <div
          className={`inline-flex items-center gap-2 px-4 py-2 rounded-full border-2 shadow-lg text-xs sm:text-sm font-extrabold text-center ${bannerTone}`}
        >
          {livePhase === 'processing' ? (
            <CheckCircle2 className="w-5 h-5 shrink-0 text-emerald-200" />
          ) : (
            renderDirectionIcon()
          )}
          <span>{headline}</span>
        </div>

        {livePhase === 'searching' && lastCaptureNotice && (
          <div className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-slate-900 border border-amber-400 text-amber-100 text-[11px] sm:text-xs font-bold shadow">
            <span>{lastCaptureNotice}</span>
          </div>
        )}

        {livePhase === 'locking' && (
          <div className="w-48 h-2.5 bg-slate-900 rounded-full overflow-hidden border border-emerald-300 shadow">
            <div
              className="h-full bg-emerald-400 transition-all duration-75"
              style={{ width: `${Math.round(lockProgress * 100)}%` }}
            />
          </div>
        )}

        {livePhase === 'bursting' && (
          <div className="flex items-center gap-1.5 px-3 py-1 rounded-full bg-slate-900 border border-sky-400 shadow">
            {Array.from({ length: burstTotal }).map((_, idx) => (
              <span
                key={idx}
                className={`w-7 h-2 rounded-full transition-colors ${
                  idx < burstCount ? 'bg-emerald-400' : 'bg-slate-600'
                }`}
              />
            ))}
          </div>
        )}
      </div>

      {/* Çekim Tamamlandı — Telefonu Hareket Ettirebilirsiniz Orta Onay Kartı */}
      {livePhase === 'processing' && (
        <div
          data-testid="capture-done-can-move-overlay"
          className="absolute inset-0 z-20 flex items-center justify-center p-5 pointer-events-none"
        >
          <div
            style={{ backgroundColor: 'rgba(6, 95, 70, 0.94)' }}
            className="max-w-sm w-full rounded-2xl border-2 border-emerald-300 px-5 py-4 text-center shadow-2xl space-y-2"
          >
            <div className="inline-flex items-center justify-center gap-2 text-white">
              <CheckCircle2 className="w-7 h-7 text-emerald-200 shrink-0" />
              <span className="text-lg sm:text-xl font-extrabold tracking-tight">
                Çekim Alındı!
              </span>
            </div>
            <p className="text-sm sm:text-base font-extrabold text-emerald-100 leading-snug">
              Telefonu hareket ettirebilirsiniz
            </p>
            <div className="inline-flex items-center justify-center gap-1.5 px-3 py-1 rounded-full bg-slate-900 text-emerald-200 text-xs font-bold">
              <Loader2 className="w-3.5 h-3.5 animate-spin shrink-0" />
              <span>Netlik ve kenar düzeltme hazırlanıyor...</span>
            </div>
          </div>
        </div>
      )}

      {/* Alt Canlı Boşluk Simetrisi Çipleri */}
      {framing && corners && livePhase !== 'processing' && (
        <div className="absolute bottom-2 inset-x-2 flex flex-wrap items-center justify-center gap-1.5 pointer-events-none">
          <span
            className={`px-2.5 py-1 rounded-md text-[11px] font-bold border ${
              Math.abs(framing.verticalBalanceDiff) <= 0.16
                ? 'bg-emerald-900 border-emerald-400 text-emerald-100'
                : 'bg-slate-900 border-rose-400 text-rose-100'
            }`}
          >
            Üst %{Math.round(framing.margins.top * 100)} / Alt %
            {Math.round(framing.margins.bottom * 100)}
          </span>
          <span
            className={`px-2.5 py-1 rounded-md text-[11px] font-bold border ${
              Math.abs(framing.horizontalBalanceDiff) <= 0.085
                ? 'bg-emerald-900 border-emerald-400 text-emerald-100'
                : 'bg-slate-900 border-rose-400 text-rose-100'
            }`}
          >
            Sol %{Math.round(framing.margins.left * 100)} / Sağ %
            {Math.round(framing.margins.right * 100)}
          </span>
          <span
            className={`px-2.5 py-1 rounded-md text-[11px] font-bold border ${
              framing.proximityScore >= 76
                ? 'bg-sky-900 border-sky-400 text-sky-100'
                : 'bg-slate-900 border-amber-400 text-amber-100'
            }`}
          >
            Yakınlık %{framing.proximityScore}
          </span>
          <span
            className={`px-2.5 py-1 rounded-md text-[11px] font-bold border ${
              framing.tiltScore <= 0.135
                ? 'bg-emerald-900 border-emerald-400 text-emerald-100'
                : 'bg-slate-900 border-rose-400 text-rose-100'
            }`}
          >
            {framing.tiltScore <= 0.135 ? 'Açı Düz ✓' : 'Telefonu Düzelt'}
          </span>
        </div>
      )}

      {/* Deklanşör Flaş Efekti (Donmuş karenin üstünde ama yeşil onay kartının ALTINDA kalır!) */}
      {shutterFlash && (
        <div className="absolute inset-0 z-[15] bg-white pointer-events-none transition-opacity duration-100 opacity-65" />
      )}
    </>
  );
};

const VideoQuadOverlaySvg: React.FC<{
  corners: NonNullable<MotionTelemetry['liveCornersNormalized']>;
}> = ({ corners }) => {
  const pts = corners
    .map((pt) => `${(pt.x * 100).toFixed(2)},${(pt.y * 100).toFixed(2)}`)
    .join(' ');

  return (
    <svg
      viewBox="0 0 100 100"
      preserveAspectRatio="none"
      className="absolute inset-0 w-full h-full pointer-events-none"
    >
      <polygon
        points={pts}
        fill="rgba(59, 130, 246, 0.16)"
        stroke="#3b82f6"
        strokeWidth="0.7"
      />
      {corners.map((c, idx) => (
        <circle
          key={idx}
          cx={c.x * 100}
          cy={c.y * 100}
          r="1.4"
          fill="#ffffff"
          stroke="#2563eb"
          strokeWidth="0.6"
        />
      ))}
    </svg>
  );
};

function getStatePresentation(telemetry: MotionTelemetry): {
  label: string;
  className: string;
} {
  if (telemetry.livePhase && telemetry.livePhase !== 'idle') {
    switch (telemetry.livePhase) {
      case 'reviewing':
        return { label: 'ONAY BEKLENİYOR (TAMAM / YENİDEN ÇEK)', className: 'bg-sky-700 text-white' };
      case 'paused':
        return { label: 'DURAKLATILDI', className: 'bg-amber-600 text-white' };
      case 'bursting':
        return {
          label: `HIZLI SERİ ÇEKİM (${telemetry.liveBurstCount ?? 1}/${telemetry.liveBurstTotal ?? 3})`,
          className: 'bg-sky-700 text-white',
        };
      case 'processing':
        return { label: 'ÇEKİM ALINDI ✓ NETLİK HAZIRLANIYOR...', className: 'bg-emerald-700 text-white' };
      case 'locking':
        return {
          label: `YEŞİL KİLİT (%${Math.round((telemetry.liveLockProgress ?? 0) * 100)})`,
          className: 'bg-emerald-700 text-white',
        };
      case 'awaiting-next':
        return { label: 'ONAYLANDI ✓ YENİ KAĞIT BEKLENİYOR', className: 'bg-emerald-800 text-white' };
      default:
        return telemetry.framing?.marginColor === 'amber'
          ? { label: 'HİZALANIYOR', className: 'bg-amber-600 text-white' }
          : { label: 'KAĞIT ARANIYOR / AYARLANIYOR', className: 'bg-slate-800 text-white' };
    }
  }

  switch (telemetry.state) {
    case 'PAGE_STABLE':
      return {
        label: 'SAYFA SABİT (YAKALANDI)',
        className: 'bg-emerald-700 text-white',
      };
    case 'MOTION_DETECTED':
      return {
        label: 'YAPRAK DEĞİŞİYOR / EL HAREKETİ',
        className: 'bg-amber-600 text-white',
      };
    case 'SETTLING':
      return {
        label: `SABİTLENİYOR (%${Math.round(telemetry.settlingProgress * 100)})`,
        className: 'bg-sky-700 text-white',
      };
    case 'CAPTURING':
      return {
        label: 'EN NET KARE İŞLENİYOR...',
        className: 'bg-slate-900 text-white',
      };
    case 'WAITING_FOR_SHEET':
      return {
        label: 'YENİ YAPRAK BEKLENİYOR',
        className: 'bg-slate-800 text-white',
      };
    default:
      return {
        label: 'HAZIR',
        className: 'bg-slate-800 text-white',
      };
  }
}
