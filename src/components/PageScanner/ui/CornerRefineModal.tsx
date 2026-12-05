import React, { useEffect, useRef, useState } from 'react';
import {
  Check,
  ChevronLeft,
  ChevronRight,
  Crop,
  Eye,
  Maximize2,
  Minimize2,
  RotateCw,
  Scan,
  Sparkles,
  X,
} from 'lucide-react';
import type { ExtractedPageItem, OrientationAngle, PageQuad } from '../types';
import { expandQuadOutward } from '../visionPipeline';
import { ZoomablePageViewport } from './ZoomablePageViewport';

interface CornerRefineModalProps {
  page: ExtractedPageItem;
  pageIndex?: number;
  totalPages?: number;
  onNavigatePage?: (delta: -1 | 1) => void;
  initialTab: 'preview' | 'corners';
  loadOriginalFrameUrl: (pageId: string) => Promise<string | null>;
  loadArchivalPageUrl?: (pageId: string) => Promise<string | null>;
  onApplyChanges: (
    pageId: string,
    options: {
      cornersNormalized?: PageQuad;
      allowAutoDeskew?: boolean;
      rotateDelta?: OrientationAngle;
      enhancePages?: boolean;
    }
  ) => Promise<void>;
  onClose: () => void;
}

const CORNER_LABELS = ['Sol-Üst', 'Sağ-Üst', 'Sağ-Alt', 'Sol-Alt'] as const;

/**
 * Kompakt Tam Ekran Sayfa İnceleyici & 4-Köşe Düzenleyici:
 * - İnce üst/alt araç çubukları sayesinde kağıda maksimum ekran alanı ayırır.
 * - Önceki / Sonraki sayfa gezinme düğmeleri (+ klavye ok tuşları) içerir.
 * - Çift dokunma (+%40 / +%95 / sıfırla), iki parmakla yakınlaştırma ve kaydırma destekler.
 */
export const CornerRefineModal: React.FC<CornerRefineModalProps> = ({
  page,
  pageIndex = 0,
  totalPages = 1,
  onNavigatePage,
  initialTab,
  loadOriginalFrameUrl,
  loadArchivalPageUrl,
  onApplyChanges,
  onClose,
}) => {
  const [activeTab, setActiveTab] = useState<'preview' | 'corners'>(initialTab);
  const [sourceUrl, setSourceUrl] = useState<string | null>(null);
  const [archivalUrl, setArchivalUrl] = useState<string | null>(null);
  const [draftCorners, setDraftCorners] = useState<PageQuad>(page.cornersNormalized);
  const [draggingIdx, setDraggingIdx] = useState<number | null>(null);
  const [saving, setSaving] = useState(false);

  const stageRef = useRef<HTMLDivElement | null>(null);

  const hasPrev = Boolean(onNavigatePage && pageIndex > 0);
  const hasNext = Boolean(onNavigatePage && pageIndex < totalPages - 1);

  useEffect(() => {
    setDraftCorners(page.cornersNormalized);
    setArchivalUrl(null);
    setSourceUrl(null);
  }, [page.id, page.cornersNormalized]);

  // Modal açıkken arka plan kaydırmasını kilitle ve klavye kısayollarını dinle
  useEffect(() => {
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        onClose();
      } else if (e.key === 'ArrowLeft' && hasPrev && onNavigatePage) {
        onNavigatePage(-1);
      } else if (e.key === 'ArrowRight' && hasNext && onNavigatePage) {
        onNavigatePage(1);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => {
      document.body.style.overflow = prevOverflow;
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [hasPrev, hasNext, onNavigatePage, onClose]);

  // Tam çözünürlüklü arşiv görselini yükle
  useEffect(() => {
    if (!loadArchivalPageUrl) return;
    let revokedUrl: string | null = null;
    let active = true;

    void loadArchivalPageUrl(page.id).then((url) => {
      if (!active) {
        if (url) URL.revokeObjectURL(url);
        return;
      }
      revokedUrl = url;
      setArchivalUrl(url);
    });

    return () => {
      active = false;
      if (revokedUrl) {
        URL.revokeObjectURL(revokedUrl);
      }
    };
  }, [
    loadArchivalPageUrl,
    page.id,
    page.previewUrl,
    page.widthPx,
    page.heightPx,
    page.enhanced,
    page.orientationAngle,
  ]);

  // 4-köşe sekmesi için kırpılmamış kaynak kareyi yükle
  useEffect(() => {
    let revokedUrl: string | null = null;
    let active = true;
    if (activeTab === 'corners') {
      void loadOriginalFrameUrl(page.id).then((url) => {
        if (!active) {
          if (url) URL.revokeObjectURL(url);
          return;
        }
        revokedUrl = url;
        setSourceUrl(url);
      });
    }
    return () => {
      active = false;
      if (revokedUrl) {
        URL.revokeObjectURL(revokedUrl);
      }
    };
  }, [activeTab, page.id, loadOriginalFrameUrl]);

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (draggingIdx === null || !stageRef.current) return;
    const rect = stageRef.current.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;

    const nx = Math.max(0.001, Math.min(0.999, (e.clientX - rect.left) / rect.width));
    const ny = Math.max(0.001, Math.min(0.999, (e.clientY - rect.top) / rect.height));

    const updated: PageQuad = [
      { ...draftCorners[0] },
      { ...draftCorners[1] },
      { ...draftCorners[2] },
      { ...draftCorners[3] },
    ];
    updated[draggingIdx] = { x: nx, y: ny };
    setDraftCorners(updated);
  };

  const handleSaveCorners = async () => {
    setSaving(true);
    try {
      await onApplyChanges(page.id, { cornersNormalized: draftCorners });
      setActiveTab('preview');
    } finally {
      setSaving(false);
    }
  };

  const handleQuickExpandEdges = async () => {
    setSaving(true);
    try {
      const expanded = expandQuadOutward(page.cornersNormalized, 0.035);
      setDraftCorners(expanded);
      await onApplyChanges(page.id, {
        cornersNormalized: expanded,
        allowAutoDeskew: true,
      });
    } finally {
      setSaving(false);
    }
  };

  const handleDraftScale = (ratio: number) => {
    setDraftCorners((prev) => expandQuadOutward(prev, ratio));
  };

  const handleSelectFullVideoFrame = () => {
    setDraftCorners([
      { x: 0.004, y: 0.004 },
      { x: 0.996, y: 0.004 },
      { x: 0.996, y: 0.996 },
      { x: 0.004, y: 0.996 },
    ]);
  };

  const handleQuickRotate = async () => {
    setSaving(true);
    try {
      await onApplyChanges(page.id, { rotateDelta: 90 });
    } finally {
      setSaving(false);
    }
  };

  const handleToggleEnhance = async () => {
    setSaving(true);
    try {
      await onApplyChanges(page.id, { enhancePages: !page.enhanced });
    } finally {
      setSaving(false);
    }
  };

  const polygonPoints = draftCorners
    .map((p) => `${(p.x * 100).toFixed(2)},${(p.y * 100).toFixed(2)}`)
    .join(' ');

  const displayPreviewSrc = archivalUrl ?? page.previewUrl;

  return (
    <div
      data-testid="page-viewer-modal"
      style={{ backgroundColor: 'rgba(2, 6, 23, 0.92)' }}
      className="fixed inset-0 z-50 flex items-center justify-center sm:p-2"
    >
      <div className="w-full h-[100dvh] sm:h-[96vh] sm:max-w-6xl bg-slate-950 sm:rounded-xl sm:border sm:border-slate-700 shadow-2xl flex flex-col overflow-hidden">
        {/* İNCE ÜST BAR (Mobilde kağıda maksimum alan bırakır) */}
        <div className="px-2.5 py-1.5 bg-slate-900 text-white border-b border-slate-800 flex items-center justify-between gap-2 shrink-0">
          <div className="flex items-center gap-1.5 min-w-0">
            <h3 className="text-xs sm:text-sm font-extrabold truncate">{page.label}</h3>
            {totalPages > 1 && (
              <span className="px-1.5 py-0.5 rounded bg-slate-800 text-slate-200 text-[11px] font-bold shrink-0">
                {pageIndex + 1}/{totalPages}
              </span>
            )}
            <span className="hidden md:inline-flex text-[11px] font-medium px-2 py-0.5 rounded bg-slate-800 text-slate-200">
              {page.widthPx}×{page.heightPx}px • {Math.round(page.naturalWidthMm)}×
              {Math.round(page.naturalHeightMm)}mm
            </span>
          </div>

          <div className="flex items-center gap-1.5 shrink-0">
            <button
              type="button"
              onClick={() => setActiveTab('preview')}
              className={`inline-flex items-center gap-1 px-2 py-1 rounded-md text-[11px] font-bold cursor-pointer ${
                activeTab === 'preview'
                  ? 'bg-emerald-700 text-white'
                  : 'bg-slate-800 text-slate-200 hover:bg-slate-700'
              }`}
            >
              <Eye className="w-3.5 h-3.5" />
              Kağıt
            </button>

            <button
              type="button"
              onClick={() => setActiveTab('corners')}
              className={`inline-flex items-center gap-1 px-2 py-1 rounded-md text-[11px] font-bold cursor-pointer ${
                activeTab === 'corners'
                  ? 'bg-sky-700 text-white'
                  : 'bg-slate-800 text-slate-200 hover:bg-slate-700'
              }`}
            >
              <Crop className="w-3.5 h-3.5" />
              Köşe
            </button>

            <button
              type="button"
              onClick={onClose}
              className="p-1.5 rounded-md bg-rose-700 hover:bg-rose-800 text-white cursor-pointer"
              title="Kapat"
              aria-label="Kapat"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        {/* ANA GENİŞ KAĞIT SAHNESİ (Çift dokunma +%40 + İki parmak yakınlaştırma & kaydırma) */}
        <div className="flex-1 min-h-0 relative overflow-hidden bg-slate-950 flex items-center justify-center">
          {activeTab === 'preview' ? (
            <ZoomablePageViewport
              src={displayPreviewSrc}
              alt={page.label}
              resetKey={`${page.id}-${page.orientationAngle}-${page.enhanced}`}
              backgroundClassName="bg-slate-950"
              imageClassName="bg-white border border-slate-700 shadow-lg"
              onSwipeLeft={hasNext ? () => onNavigatePage?.(1) : undefined}
              onSwipeRight={hasPrev ? () => onNavigatePage?.(-1) : undefined}
            />
          ) : sourceUrl ? (
            <div className="w-full h-full flex items-center justify-center p-2 bg-slate-950 select-none">
              <div
                ref={stageRef}
                onPointerMove={handlePointerMove}
                onPointerUp={() => setDraggingIdx(null)}
                onPointerLeave={() => setDraggingIdx(null)}
                className="relative inline-block max-w-full max-h-full touch-none"
              >
                <img
                  src={sourceUrl}
                  alt="Orijinal Kare"
                  draggable={false}
                  className="max-w-full max-h-[82vh] object-contain block border border-slate-600"
                />

                <svg
                  viewBox="0 0 100 100"
                  preserveAspectRatio="none"
                  className="absolute inset-0 w-full h-full pointer-events-none"
                >
                  <polygon
                    points={polygonPoints}
                    fill="rgba(14, 116, 144, 0.18)"
                    stroke="#38bdf8"
                    strokeWidth="0.7"
                  />
                </svg>

                {draftCorners.map((pt, idx) => (
                  <button
                    key={idx}
                    type="button"
                    onPointerDown={(e) => {
                      e.stopPropagation();
                      (e.currentTarget as HTMLElement).releasePointerCapture?.(e.pointerId);
                      setDraggingIdx(idx);
                    }}
                    style={{
                      left: `${pt.x * 100}%`,
                      top: `${pt.y * 100}%`,
                      transform: 'translate(-50%, -50%)',
                    }}
                    title={CORNER_LABELS[idx]}
                    className="absolute w-7 h-7 rounded-full bg-sky-600 border-2 border-white text-white text-xs font-bold shadow-md flex items-center justify-center cursor-grab active:cursor-grabbing"
                  >
                    {idx + 1}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <p className="text-xs font-semibold text-slate-200">Kaynak kare yükleniyor...</p>
          )}
        </div>

        {/* İNCE ALT ARAÇ & SAYFA GEZİNME ÇUBUĞU (Tek satır kompakt düzen) */}
        <div className="px-2 py-1.5 bg-slate-900 border-t border-slate-800 flex items-center justify-between gap-1.5 shrink-0">
          {/* Sol: Önceki Sayfa */}
          <button
            type="button"
            disabled={!hasPrev}
            onClick={() => onNavigatePage?.(-1)}
            aria-label="Önceki Sayfa"
            className="inline-flex items-center gap-0.5 px-2.5 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 disabled:opacity-35 text-white text-xs font-bold cursor-pointer disabled:cursor-not-allowed shrink-0"
          >
            <ChevronLeft className="w-4 h-4" />
            <span className="hidden xs:inline sm:inline">Önceki</span>
          </button>

          {/* Orta: Kompakt Hızlı İşlem Butonları */}
          <div className="flex items-center justify-center gap-1 overflow-x-auto">
            {activeTab === 'preview' ? (
              <>
                <button
                  type="button"
                  disabled={saving}
                  onClick={handleQuickExpandEdges}
                  title="Kenarları +%3.5 dışa genişlet"
                  className="inline-flex items-center gap-1 px-2 py-1.5 rounded-lg bg-emerald-700 hover:bg-emerald-800 text-white text-[11px] font-bold cursor-pointer disabled:opacity-50 shrink-0"
                >
                  <Maximize2 className="w-3.5 h-3.5" />
                  <span>{saving ? '...' : '+%3.5'}</span>
                </button>
                <button
                  type="button"
                  disabled={saving}
                  onClick={handleQuickRotate}
                  title="90° Döndür"
                  className="inline-flex items-center gap-1 px-2 py-1.5 rounded-lg bg-amber-600 hover:bg-amber-700 text-white text-[11px] font-bold cursor-pointer disabled:opacity-50 shrink-0"
                >
                  <RotateCw className="w-3.5 h-3.5" />
                  <span>90°</span>
                </button>
                <button
                  type="button"
                  disabled={saving}
                  onClick={handleToggleEnhance}
                  title={page.enhanced ? 'Orijinal Tona Dön' : 'Gölge Sil & Beyazlat'}
                  className="inline-flex items-center gap-1 px-2 py-1.5 rounded-lg bg-sky-700 hover:bg-sky-800 text-white text-[11px] font-bold cursor-pointer disabled:opacity-50 shrink-0"
                >
                  <Sparkles className="w-3.5 h-3.5" />
                  <span>{page.enhanced ? 'Orijinal' : 'Beyazlat'}</span>
                </button>
              </>
            ) : (
              <>
                <button
                  type="button"
                  disabled={saving}
                  onClick={() => handleDraftScale(0.035)}
                  className="inline-flex items-center gap-1 px-2 py-1.5 rounded-lg bg-sky-700 hover:bg-sky-800 text-white text-[11px] font-bold cursor-pointer shrink-0"
                >
                  <Maximize2 className="w-3.5 h-3.5" />
                  +%3.5
                </button>
                <button
                  type="button"
                  disabled={saving}
                  onClick={() => handleDraftScale(-0.02)}
                  className="inline-flex items-center gap-1 px-2 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-white text-[11px] font-bold cursor-pointer shrink-0"
                >
                  <Minimize2 className="w-3.5 h-3.5" />
                  -%2
                </button>
                <button
                  type="button"
                  disabled={saving}
                  onClick={handleSelectFullVideoFrame}
                  className="inline-flex items-center gap-1 px-2 py-1.5 rounded-lg bg-amber-600 hover:bg-amber-700 text-white text-[11px] font-bold cursor-pointer shrink-0"
                >
                  <Scan className="w-3.5 h-3.5" />
                  Tam
                </button>
                <button
                  type="button"
                  disabled={saving}
                  onClick={handleSaveCorners}
                  className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-emerald-700 hover:bg-emerald-800 text-white text-[11px] font-bold cursor-pointer shrink-0"
                >
                  <Check className="w-3.5 h-3.5" />
                  {saving ? '...' : 'Uygula'}
                </button>
              </>
            )}
          </div>

          {/* Sağ: Sonraki Sayfa */}
          <button
            type="button"
            disabled={!hasNext}
            onClick={() => onNavigatePage?.(1)}
            aria-label="Sonraki Sayfa"
            className="inline-flex items-center gap-0.5 px-2.5 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 disabled:opacity-35 text-white text-xs font-bold cursor-pointer disabled:cursor-not-allowed shrink-0"
          >
            <span className="hidden xs:inline sm:inline">Sonraki</span>
            <ChevronRight className="w-4 h-4" />
          </button>
        </div>
      </div>
    </div>
  );
};
