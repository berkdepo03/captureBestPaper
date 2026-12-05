import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  Archive,
  ArrowLeft,
  ArrowLeftRight,
  ArrowRight,
  ChevronLeft,
  ChevronRight,
  Crop,
  Download,
  Eye,
  FileOutput,
  Maximize2,
  RotateCw,
  Trash2,
  X,
} from 'lucide-react';
import type { ExtractedPageItem } from '../types';
import { ZoomablePageViewport } from './ZoomablePageViewport';

interface PageReviewGalleryProps {
  pages: ExtractedPageItem[];
  isExporting: boolean;
  exportStatusText: string | null;
  loadArchivalUrl?: (pageId: string) => Promise<string | null>;
  onInspectPage: (page: ExtractedPageItem, initialTab: 'preview' | 'corners') => void;
  onExpandMargins?: (pageId: string) => void;
  onRotate90: (pageId: string) => void;
  onMovePage: (pageId: string, direction: 'up' | 'down') => void;
  onReverseOrder: () => void;
  onDeletePage: (pageId: string) => void;
  onClearAll: () => void;
  onExportPdfAndEmit: (downloadFile: boolean, reverseOrder?: boolean) => void;
  onExportZip: () => void;
}

export const PageReviewGallery: React.FC<PageReviewGalleryProps> = ({
  pages,
  isExporting,
  exportStatusText,
  loadArchivalUrl,
  onInspectPage,
  onExpandMargins,
  onRotate90,
  onMovePage,
  onReverseOrder,
  onDeletePage,
  onClearAll,
  onExportPdfAndEmit,
  onExportZip,
}) => {
  const [confirmClear, setConfirmClear] = useState(false);
  const [pendingDeletePage, setPendingDeletePage] = useState<ExtractedPageItem | null>(null);
  const [deleteHighResUrl, setDeleteHighResUrl] = useState<string | null>(null);
  const stripRef = useRef<HTMLDivElement | null>(null);
  const prevLenRef = useRef<number>(pages.length);

  // Tam ekran silme onayı açıldığında kaydırmayı kilitle + yüksek çözünürlüklü görseli yükle
  useEffect(() => {
    if (!pendingDeletePage) {
      setDeleteHighResUrl(null);
      return undefined;
    }
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setPendingDeletePage(null);
    };
    window.addEventListener('keydown', onKeyDown);

    let active = true;
    let createdUrl: string | null = null;
    if (loadArchivalUrl) {
      void loadArchivalUrl(pendingDeletePage.id).then((url) => {
        if (!active) {
          if (url) URL.revokeObjectURL(url);
          return;
        }
        createdUrl = url;
        if (url) setDeleteHighResUrl(url);
      });
    }

    return () => {
      active = false;
      document.body.style.overflow = prevOverflow;
      window.removeEventListener('keydown', onKeyDown);
      if (createdUrl) URL.revokeObjectURL(createdUrl);
    };
  }, [pendingDeletePage, loadArchivalUrl]);

  // Güncel (en son çekilen) sayfa her zaman en başta (en solda) görünür
  const displayPages = useMemo(() => [...pages].reverse(), [pages]);

  // Yeni sayfa eklendiğinde yatay şeridi otomatik en başa (en yeni sayfaya) kaydır
  useEffect(() => {
    if (pages.length > prevLenRef.current && stripRef.current) {
      stripRef.current.scrollTo({ left: 0, behavior: 'smooth' });
    }
    prevLenRef.current = pages.length;
  }, [pages.length]);

  const scrollStripBy = (dir: -1 | 1) => {
    const el = stripRef.current;
    if (!el) return;
    const step = Math.max(280, Math.round(el.clientWidth * 0.82));
    el.scrollBy({ left: dir * step, behavior: 'smooth' });
  };

  if (pages.length === 0) {
    return (
      <div className="bg-white border border-slate-300 rounded-xl p-8 text-center shadow-sm">
        <p className="text-base font-bold text-slate-900">
          Henüz Ayıklanmış Sayfa Bulunmuyor
        </p>
        <p className="text-sm text-slate-700 mt-1 max-w-xl mx-auto">
          Yukarıdan canlı çekimi başlatın veya galeriden bir video dosyası seçerek
          düzeltilmiş sınav kağıtlarını burada görüntüleyin.
        </p>
      </div>
    );
  }

  return (
    <div className="bg-white border border-slate-300 rounded-xl p-3 sm:p-4 shadow-sm space-y-3.5">
      {/* Üst Başlık ve PDF / Sıralama Düğmeleri */}
      <div className="flex flex-col gap-3 pb-3 border-b border-slate-200">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-base font-bold text-slate-900">
              Ayıklanan ve Perspektifi Düzeltilen Yapraklar ({pages.length} Sayfa)
            </h3>
            <p className="text-xs text-slate-700 mt-0.5">
              En son çekilen sayfa en solda görünür. Sola/sağa kaydırarak inceleyin; tam
              ekran yakınlaştırmak için kağıda dokunun.
            </p>
          </div>

          {pages.length > 1 && (
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => scrollStripBy(-1)}
                aria-label="Sola Kaydır"
                className="p-2 rounded-lg bg-slate-100 hover:bg-slate-200 border border-slate-300 text-slate-900 cursor-pointer"
              >
                <ChevronLeft className="w-4 h-4" />
              </button>
              <button
                type="button"
                onClick={() => scrollStripBy(1)}
                aria-label="Sağa Kaydır"
                className="p-2 rounded-lg bg-slate-100 hover:bg-slate-200 border border-slate-300 text-slate-900 cursor-pointer"
              >
                <ChevronRight className="w-4 h-4" />
              </button>
            </div>
          )}
        </div>

        {/* Eylem Düğmeleri: Çekilen Sırayla PDF, Ters Sırayla PDF, Sırayı Ters Çevir, ZIP, Modül, Temizle */}
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={isExporting}
            onClick={() => onExportPdfAndEmit(true, false)}
            className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg bg-slate-900 hover:bg-slate-800 text-white text-xs font-bold cursor-pointer disabled:cursor-not-allowed"
          >
            <Download className="w-4 h-4" />
            Çekilen Sırayla PDF İndir
          </button>

          <button
            type="button"
            disabled={isExporting}
            onClick={() => onExportPdfAndEmit(true, true)}
            className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg bg-indigo-700 hover:bg-indigo-800 text-white text-xs font-bold cursor-pointer disabled:cursor-not-allowed"
          >
            <Download className="w-4 h-4" />
            Ters Sırayla PDF İndir
          </button>

          <button
            type="button"
            disabled={isExporting || pages.length < 2}
            onClick={onReverseOrder}
            className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg bg-amber-600 hover:bg-amber-700 disabled:bg-slate-300 disabled:text-slate-600 text-white text-xs font-bold cursor-pointer disabled:cursor-not-allowed"
            title="Tüm sayfaların sıralamasını baştan sona tersine çevirir"
          >
            <ArrowLeftRight className="w-4 h-4" />
            Sırayı Ters Çevir
          </button>

          <button
            type="button"
            disabled={isExporting}
            onClick={onExportZip}
            className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg bg-sky-700 hover:bg-sky-800 text-white text-xs font-bold cursor-pointer disabled:cursor-not-allowed"
          >
            <Archive className="w-4 h-4" />
            JPEG ZIP İndir
          </button>

          <button
            type="button"
            disabled={isExporting}
            onClick={() => onExportPdfAndEmit(false, false)}
            className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg bg-emerald-700 hover:bg-emerald-800 text-white text-xs font-bold cursor-pointer disabled:cursor-not-allowed"
          >
            <FileOutput className="w-4 h-4" />
            Modüle Aktar
          </button>

          {!confirmClear ? (
            <button
              type="button"
              disabled={isExporting}
              onClick={() => setConfirmClear(true)}
              className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg bg-rose-700 hover:bg-rose-800 text-white text-xs font-bold cursor-pointer disabled:cursor-not-allowed"
            >
              <Trash2 className="w-4 h-4" />
              Tümünü Temizle
            </button>
          ) : (
            <div className="inline-flex items-center gap-1.5 bg-rose-50 border border-rose-300 px-2.5 py-1.5 rounded-lg">
              <span className="text-xs font-bold text-rose-900">Silinsin mi?</span>
              <button
                type="button"
                onClick={() => {
                  setConfirmClear(false);
                  onClearAll();
                }}
                className="px-2.5 py-1 rounded bg-rose-700 text-white text-xs font-bold cursor-pointer"
              >
                Evet, Sil
              </button>
              <button
                type="button"
                onClick={() => setConfirmClear(false)}
                className="px-2.5 py-1 rounded bg-slate-900 text-white text-xs font-bold cursor-pointer"
              >
                Vazgeç
              </button>
            </div>
          )}
        </div>
      </div>

      {exportStatusText && (
        <div className="px-3.5 py-2.5 rounded-lg bg-sky-50 border border-sky-300 text-xs font-semibold text-sky-950">
          {exportStatusText}
        </div>
      )}

      {/* Yatay Kaydırılabilir Büyük Kağıt Önizleme Şeridi (Ekranın ~%65-70 Yüksekliği, Güncel En Solda) */}
      <div
        ref={stripRef}
        data-testid="horizontal-pages-strip"
        className="flex flex-row gap-3.5 overflow-x-auto snap-x snap-mandatory pb-2.5 scroll-smooth"
      >
        {displayPages.map((page, displayIndex) => {
          const isNewest = displayIndex === 0;
          const canMoveVisualLeft = displayIndex > 0;
          const canMoveVisualRight = displayIndex < displayPages.length - 1;
          return (
            <div
              key={page.id}
              data-testid={`gallery-card-${displayIndex}`}
              data-page-number={page.pageNumber}
              className="w-[86vw] sm:w-[370px] lg:w-[410px] shrink-0 snap-center sm:snap-start border border-slate-300 rounded-xl overflow-hidden bg-slate-50 flex flex-col shadow-sm"
            >
              {/* Kompakt Başlık Bandı */}
              <div className="px-3 py-2 bg-slate-900 text-white flex items-center justify-between gap-2">
                <div className="flex items-center gap-1.5 min-w-0">
                  <span className="text-xs font-extrabold truncate">{page.label}</span>
                  {isNewest && (
                    <span className="px-1.5 py-0.5 rounded bg-emerald-600 text-white text-[10px] font-extrabold shrink-0">
                      Son Çekilen
                    </span>
                  )}
                </div>
                <span className="text-[11px] font-semibold px-2 py-0.5 rounded bg-slate-700 text-white shrink-0">
                  {Math.round(page.naturalWidthMm)}×{Math.round(page.naturalHeightMm)} mm
                </span>
              </div>

              {/* Geniş #FFFFFF Kağıt Önizleme Sahnesi (Mobil ekranın ~%62-70 yüksekliği) */}
              <div
                style={{ backgroundColor: '#FFFFFF' }}
                className="p-2 h-[60vh] min-h-[380px] max-h-[620px] flex items-center justify-center border-b border-slate-200 relative"
              >
                <img
                  src={page.previewUrl}
                  alt={page.label}
                  onClick={() => onInspectPage(page, 'preview')}
                  className="max-h-full max-w-full object-contain border border-slate-200 shadow-xs cursor-pointer"
                />
              </div>

              {/* Tek Satır Teknik Özet */}
              <div className="px-3 py-1.5 text-[11px] text-slate-800 flex items-center justify-between gap-2 bg-white border-b border-slate-200">
                <span className="font-semibold truncate">
                  {page.paperFormatLabel} • {page.widthPx}×{page.heightPx}px
                </span>
                <span className="text-slate-700 shrink-0">Netlik: {page.sharpnessScore}</span>
              </div>

              {/* Alt Eylem Butonları */}
              <div className="px-2.5 py-2 bg-slate-100 flex items-center justify-between gap-1">
                <div className="flex items-center gap-1">
                  <button
                    type="button"
                    title="Büyüt ve İncele"
                    onClick={() => onInspectPage(page, 'preview')}
                    className="inline-flex items-center gap-1 px-2 py-1.5 rounded bg-slate-900 hover:bg-slate-800 text-white text-[11px] font-bold cursor-pointer"
                  >
                    <Eye className="w-3.5 h-3.5" />
                    Tam Ekran
                  </button>
                  <button
                    type="button"
                    title="4 Köşe Perspektif İnce Ayarı"
                    onClick={() => onInspectPage(page, 'corners')}
                    className="p-1.5 rounded bg-sky-700 hover:bg-sky-800 text-white cursor-pointer"
                  >
                    <Crop className="w-3.5 h-3.5" />
                  </button>
                  {onExpandMargins && (
                    <button
                      type="button"
                      title="Kenar Kesilmesini Düzelt: 4 Kenarı Dışa +%3.5 Genişlet"
                      onClick={() => onExpandMargins(page.id)}
                      className="p-1.5 rounded bg-emerald-700 hover:bg-emerald-800 text-white cursor-pointer"
                    >
                      <Maximize2 className="w-3.5 h-3.5" />
                    </button>
                  )}
                  <button
                    type="button"
                    title="90° Saat Yönünde Döndür"
                    onClick={() => onRotate90(page.id)}
                    className="p-1.5 rounded bg-amber-600 hover:bg-amber-700 text-white cursor-pointer"
                  >
                    <RotateCw className="w-3.5 h-3.5" />
                  </button>
                </div>

                <div className="flex items-center gap-1">
                  <button
                    type="button"
                    disabled={!canMoveVisualLeft}
                    title="Sola Taşı"
                    onClick={() => onMovePage(page.id, 'down')}
                    className="p-1.5 rounded bg-white border border-slate-300 text-slate-800 hover:bg-slate-200 disabled:bg-slate-100 disabled:text-slate-400 cursor-pointer disabled:cursor-not-allowed"
                  >
                    <ArrowLeft className="w-3.5 h-3.5" />
                  </button>
                  <button
                    type="button"
                    disabled={!canMoveVisualRight}
                    title="Sağa Taşı"
                    onClick={() => onMovePage(page.id, 'up')}
                    className="p-1.5 rounded bg-white border border-slate-300 text-slate-800 hover:bg-slate-200 disabled:bg-slate-100 disabled:text-slate-400 cursor-pointer disabled:cursor-not-allowed"
                  >
                    <ArrowRight className="w-3.5 h-3.5" />
                  </button>
                  <button
                    type="button"
                    title="Sayfayı Sil"
                    onClick={() => setPendingDeletePage(page)}
                    className="p-1.5 rounded bg-rose-700 hover:bg-rose-800 text-white cursor-pointer"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>
            </div>
          );
        })}
      </div>

      {/* TAM EKRAN SAYFA SİLME ONAY PENCERESİ */}
      {pendingDeletePage && (
        <div
          data-testid="delete-confirm-modal"
          className="fixed inset-0 z-50 bg-slate-950 flex flex-col justify-between h-[100dvh] w-screen overflow-hidden"
        >
          {/* Üst Uyarı Barı */}
          <div className="px-3 py-2 bg-slate-900 border-b border-rose-800 flex items-center justify-between gap-2 shrink-0">
            <div className="flex items-center gap-2 min-w-0">
              <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-rose-700 text-white text-xs font-extrabold shrink-0">
                <AlertTriangle className="w-3.5 h-3.5" />
                Silme Onayı
              </span>
              <span className="text-xs sm:text-sm font-bold text-white truncate">
                {pendingDeletePage.label} ({pendingDeletePage.widthPx}×{pendingDeletePage.heightPx}px)
              </span>
            </div>

            <button
              type="button"
              onClick={() => setPendingDeletePage(null)}
              aria-label="Silmeden Vazgeç"
              className="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-white cursor-pointer shrink-0"
            >
              <X className="w-4 h-4" />
            </button>
          </div>

          {/* Tam Ekran Sınav Kağıdı Önizlemesi (Silmeden önce yakından kontrol edilebilir) */}
          <div className="flex-1 min-h-0 w-full p-1.5 sm:p-3 overflow-hidden bg-slate-950">
            <ZoomablePageViewport
              src={deleteHighResUrl ?? pendingDeletePage.previewUrl}
              alt={`${pendingDeletePage.label} silme onayı önizlemesi`}
              resetKey={pendingDeletePage.id}
              backgroundClassName="bg-slate-950"
              imageClassName="bg-white rounded border border-rose-700 shadow-2xl"
              hintText="Kontrol için çift dokun (%225)"
            />
          </div>

          {/* Alt Onay Düğmeleri */}
          <div className="px-3 py-2.5 bg-slate-900 border-t border-slate-700 shrink-0 space-y-2">
            <p className="text-center text-xs sm:text-sm font-bold text-white">
              "{pendingDeletePage.label}" sınav kağıdını kalıcı olarak silmek istediğinize emin misiniz?
            </p>
            <div className="grid grid-cols-2 gap-2.5 max-w-lg mx-auto">
              <button
                type="button"
                onClick={() => setPendingDeletePage(null)}
                className="inline-flex items-center justify-center gap-1.5 px-4 py-2.5 rounded-xl bg-slate-700 hover:bg-slate-600 text-white text-sm font-extrabold cursor-pointer"
              >
                <X className="w-4 h-4" />
                Vazgeç
              </button>

              <button
                type="button"
                onClick={() => {
                  const idToDelete = pendingDeletePage.id;
                  setPendingDeletePage(null);
                  onDeletePage(idToDelete);
                }}
                className="inline-flex items-center justify-center gap-1.5 px-4 py-2.5 rounded-xl bg-rose-700 hover:bg-rose-800 text-white text-sm font-extrabold shadow cursor-pointer"
              >
                <Trash2 className="w-4 h-4" />
                Evet, Sil
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
