import React, { useCallback, useEffect, useRef, useState } from 'react';
import { ArrowDownRight, ArrowUpLeft, RotateCcw, ZoomIn, ZoomOut } from 'lucide-react';

interface ZoomablePageViewportProps {
  src: string;
  alt: string;
  resetKey?: string | number;
  backgroundClassName?: string;
  imageClassName?: string;
  showHintPill?: boolean;
  hintText?: string;
  onScaleChange?: (scale: number) => void;
  onSwipeLeft?: () => void;
  onSwipeRight?: () => void;
}

interface TransformState {
  scale: number;
  x: number;
  y: number;
}

const MIN_SCALE = 1;
const MAX_SCALE = 4;
const DOUBLE_TAP_ZOOM = 2.25; // Çift dokunuşta %225 yakınlaştırma ve sol-üst köşeye hizalama
const SWIPE_TRIGGER_PX = 52;

/**
 * Mobil & Masaüstü Dokunmatik Yakınlaştırma, Köşe Kontrolü ve Sayfa Geçiş Görüntüleyicisi:
 * - Çift dokunma / çift tıklama: %100 -> %225 (Sol-Üst köşeye yerleşir) -> %100
 * - Yakınlaştırılmışken çapraz kaydırma (sağ-alt köşe kontrolü) teşviki + tek tık köşe geçişi
 * - İki parmakla kıstırma (pinch-to-zoom): %100 .. %400 arası akıcı yakınlaştırma
 * - Yakınlaştırılmışken tek parmakla her yöne (çapraz dahil) akıcı kaydırma (pan)
 * - %100 görünümdeyken sola/sağa sürükleme (swipe) ile sonraki/önceki sayfaya geçiş
 */
export const ZoomablePageViewport: React.FC<ZoomablePageViewportProps> = ({
  src,
  alt,
  resetKey,
  backgroundClassName = 'bg-slate-950',
  imageClassName = 'rounded-md shadow-xl',
  showHintPill = true,
  hintText,
  onScaleChange,
  onSwipeLeft,
  onSwipeRight,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const imgRef = useRef<HTMLImageElement | null>(null);

  const [transform, setTransform] = useState<TransformState>({ scale: 1, x: 0, y: 0 });
  const [swipeDragX, setSwipeDragX] = useState<number>(0);
  const [animateTransition, setAnimateTransition] = useState<boolean>(false);
  const transformRef = useRef<TransformState>({ scale: 1, x: 0, y: 0 });
  transformRef.current = transform;

  const pointersRef = useRef<Map<number, { x: number; y: number }>>(new Map());
  const pinchStartRef = useRef<{
    dist: number;
    midX: number;
    midY: number;
    scale: number;
    x: number;
    y: number;
  } | null>(null);
  const panStartRef = useRef<{
    pointerId: number;
    startX: number;
    startY: number;
    originX: number;
    originY: number;
    moved: boolean;
    lastDx: number;
    lastDy: number;
  } | null>(null);
  const lastTapRef = useRef<{ time: number; x: number; y: number } | null>(null);

  const canSwipe = Boolean(onSwipeLeft || onSwipeRight);

  const getMaxPan = useCallback((scale: number) => {
    const container = containerRef.current;
    const img = imgRef.current;
    if (!container || !img) return { maxPanX: 0, maxPanY: 0 };
    const cw = container.clientWidth;
    const ch = container.clientHeight;
    const baseW = img.offsetWidth || cw;
    const baseH = img.offsetHeight || ch;
    return {
      maxPanX: Math.max(0, (baseW * scale - cw) * 0.5 + 14),
      maxPanY: Math.max(0, (baseH * scale - ch) * 0.5 + 14),
    };
  }, []);

  const clampTransform = useCallback(
    (nextScale: number, nextX: number, nextY: number): TransformState => {
      const scale = Math.max(MIN_SCALE, Math.min(MAX_SCALE, nextScale));
      if (scale <= 1.01) {
        return { scale: 1, x: 0, y: 0 };
      }
      const { maxPanX, maxPanY } = getMaxPan(scale);
      return {
        scale,
        x: Math.max(-maxPanX, Math.min(maxPanX, nextX)),
        y: Math.max(-maxPanY, Math.min(maxPanY, nextY)),
      };
    },
    [getMaxPan]
  );

  const applyTransform = useCallback(
    (nextScale: number, nextX: number, nextY: number, smooth = false) => {
      const clamped = clampTransform(nextScale, nextX, nextY);
      setAnimateTransition(smooth);
      transformRef.current = clamped;
      setTransform(clamped);
      onScaleChange?.(clamped.scale);
    },
    [clampTransform, onScaleChange]
  );

  const focusCorner = useCallback(
    (corner: 'top-left' | 'bottom-right', targetScale = DOUBLE_TAP_ZOOM) => {
      const { maxPanX, maxPanY } = getMaxPan(targetScale);
      if (corner === 'top-left') {
        // Pozitif x/y görüntüyü sağa-aşağı iterek sol-üst köşeyi kadrajın sol-üstüne getirir
        applyTransform(targetScale, maxPanX, maxPanY, true);
      } else {
        // Negatif x/y görüntüyü sola-yukarı çekerek sağ-alt köşeyi kadrajın sağ-altına getirir
        applyTransform(targetScale, -maxPanX, -maxPanY, true);
      }
    },
    [applyTransform, getMaxPan]
  );

  // Yalnızca sayfa/yön (resetKey) değiştiğinde yakınlaştırmayı sıfırla;
  // aynı sayfanın yüksek çözünürlüklü arşiv görseli sonradan yüklendiğinde kullanıcının yakınlaştırmasını BOZMA!
  useEffect(() => {
    pointersRef.current.clear();
    pinchStartRef.current = null;
    panStartRef.current = null;
    lastTapRef.current = null;
    const resetState = { scale: 1, x: 0, y: 0 };
    transformRef.current = resetState;
    setAnimateTransition(false);
    setTransform(resetState);
    setSwipeDragX(0);
  }, [resetKey]);

  const zoomAtClientPoint = useCallback(
    (targetScale: number, clientX: number, clientY: number, smooth = false) => {
      const container = containerRef.current;
      const cur = transformRef.current;
      if (!container) {
        applyTransform(targetScale, 0, 0, smooth);
        return;
      }
      if (targetScale <= 1.01) {
        applyTransform(1, 0, 0, smooth);
        return;
      }
      const rect = container.getBoundingClientRect();
      const relX = clientX - (rect.left + rect.width * 0.5);
      const relY = clientY - (rect.top + rect.height * 0.5);
      const ratio = targetScale / Math.max(0.01, cur.scale);
      const nextX = relX - (relX - cur.x) * ratio;
      const nextY = relY - (relY - cur.y) * ratio;
      applyTransform(targetScale, nextX, nextY, smooth);
    },
    [applyTransform]
  );

  const handleDoubleTap = useCallback(() => {
    const s = transformRef.current.scale;
    if (s < 1.35) {
      // İlk çift dokunuşta %225 yakınlaştır ve doğrudan sol-üst köşeye yerleştir
      focusCorner('top-left', DOUBLE_TAP_ZOOM);
    } else {
      applyTransform(1, 0, 0, true);
    }
  }, [applyTransform, focusCorner]);

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if ((e.target as HTMLElement)?.closest('button')) return;

    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      // Yoksay
    }
    pointersRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY });

    if (pointersRef.current.size === 2) {
      const pts = Array.from(pointersRef.current.values());
      const p0 = pts[0]!;
      const p1 = pts[1]!;
      const dist = Math.max(10, Math.hypot(p1.x - p0.x, p1.y - p0.y));
      pinchStartRef.current = {
        dist,
        midX: (p0.x + p1.x) * 0.5,
        midY: (p0.y + p1.y) * 0.5,
        scale: transformRef.current.scale,
        x: transformRef.current.x,
        y: transformRef.current.y,
      };
      panStartRef.current = null;
      lastTapRef.current = null;
      setSwipeDragX(0);
      setAnimateTransition(false);
      return;
    }

    if (pointersRef.current.size === 1) {
      pinchStartRef.current = null;
      setAnimateTransition(false);
      panStartRef.current = {
        pointerId: e.pointerId,
        startX: e.clientX,
        startY: e.clientY,
        originX: transformRef.current.x,
        originY: transformRef.current.y,
        moved: false,
        lastDx: 0,
        lastDy: 0,
      };
    }
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!pointersRef.current.has(e.pointerId)) return;
    pointersRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY });

    if (pointersRef.current.size === 2 && pinchStartRef.current) {
      const pts = Array.from(pointersRef.current.values());
      const p0 = pts[0]!;
      const p1 = pts[1]!;
      const dist = Math.max(10, Math.hypot(p1.x - p0.x, p1.y - p0.y));
      const midX = (p0.x + p1.x) * 0.5;
      const midY = (p0.y + p1.y) * 0.5;
      const start = pinchStartRef.current;
      const container = containerRef.current;
      const targetScale = Math.max(
        MIN_SCALE,
        Math.min(MAX_SCALE, start.scale * (dist / start.dist))
      );

      if (container) {
        const rect = container.getBoundingClientRect();
        const startRelX = start.midX - (rect.left + rect.width * 0.5);
        const startRelY = start.midY - (rect.top + rect.height * 0.5);
        const curRelX = midX - (rect.left + rect.width * 0.5);
        const curRelY = midY - (rect.top + rect.height * 0.5);
        const ratio = targetScale / Math.max(0.01, start.scale);
        const nextX = curRelX - (startRelX - start.x) * ratio;
        const nextY = curRelY - (startRelY - start.y) * ratio;
        applyTransform(targetScale, nextX, nextY, false);
      } else {
        applyTransform(targetScale, start.x, start.y, false);
      }
      return;
    }

    if (pointersRef.current.size === 1 && panStartRef.current?.pointerId === e.pointerId) {
      const dx = e.clientX - panStartRef.current.startX;
      const dy = e.clientY - panStartRef.current.startY;
      panStartRef.current.lastDx = dx;
      panStartRef.current.lastDy = dy;
      if (Math.hypot(dx, dy) > 8) {
        panStartRef.current.moved = true;
      }
      if (transformRef.current.scale > 1.01 && panStartRef.current.moved) {
        applyTransform(
          transformRef.current.scale,
          panStartRef.current.originX + dx,
          panStartRef.current.originY + dy,
          false
        );
      } else if (
        transformRef.current.scale <= 1.01 &&
        canSwipe &&
        panStartRef.current.moved &&
        Math.abs(dx) > Math.abs(dy) * 1.15
      ) {
        const hasDir = (dx < 0 && Boolean(onSwipeLeft)) || (dx > 0 && Boolean(onSwipeRight));
        const damped = hasDir ? dx * 0.45 : dx * 0.12;
        setSwipeDragX(Math.max(-96, Math.min(96, damped)));
      }
    }
  };

  const handlePointerUpOrCancel = (e: React.PointerEvent<HTMLDivElement>) => {
    const pan = panStartRef.current;
    const wasSinglePointer =
      pointersRef.current.size === 1 && pan?.pointerId === e.pointerId && !pinchStartRef.current;
    const wasSingleTap = wasSinglePointer && !pan.moved;

    let triggeredSwipe = false;
    if (
      wasSinglePointer &&
      pan.moved &&
      e.type === 'pointerup' &&
      transformRef.current.scale <= 1.01 &&
      canSwipe
    ) {
      const { lastDx, lastDy } = pan;
      if (Math.abs(lastDx) >= SWIPE_TRIGGER_PX && Math.abs(lastDx) > Math.abs(lastDy) * 1.2) {
        if (lastDx < 0 && onSwipeLeft) {
          triggeredSwipe = true;
          setSwipeDragX(0);
          onSwipeLeft();
        } else if (lastDx > 0 && onSwipeRight) {
          triggeredSwipe = true;
          setSwipeDragX(0);
          onSwipeRight();
        }
      }
    }

    if (!triggeredSwipe && swipeDragX !== 0) {
      setSwipeDragX(0);
    }

    pointersRef.current.delete(e.pointerId);

    if (pointersRef.current.size < 2) {
      pinchStartRef.current = null;
    }

    if (pointersRef.current.size === 1) {
      const [remId, remPt] = Array.from(pointersRef.current.entries())[0]!;
      panStartRef.current = {
        pointerId: remId,
        startX: remPt.x,
        startY: remPt.y,
        originX: transformRef.current.x,
        originY: transformRef.current.y,
        moved: true,
        lastDx: 0,
        lastDy: 0,
      };
    } else {
      panStartRef.current = null;
    }

    // Güvenilir çift dokunma / çift tıklama yakalayıcı -> %225 Sol-Üst Köşe
    if (wasSingleTap && e.type === 'pointerup') {
      const now = Date.now();
      const prev = lastTapRef.current;
      if (prev && now - prev.time <= 320 && Math.hypot(e.clientX - prev.x, e.clientY - prev.y) <= 36) {
        lastTapRef.current = null;
        handleDoubleTap();
      } else {
        lastTapRef.current = { time: now, x: e.clientX, y: e.clientY };
      }
    }
  };

  const handleWheel = (e: React.WheelEvent<HTMLDivElement>) => {
    if (e.ctrlKey || transformRef.current.scale > 1.01) {
      e.preventDefault();
    }
    const factor = e.deltaY < 0 ? 1.2 : 0.84;
    zoomAtClientPoint(transformRef.current.scale * factor, e.clientX, e.clientY, false);
  };

  const handleStepZoom = (delta: number) => {
    const cur = transformRef.current.scale;
    if (cur <= 1.05 && delta > 0) {
      focusCorner('top-left', DOUBLE_TAP_ZOOM);
      return;
    }
    const container = containerRef.current;
    const cx = container ? container.getBoundingClientRect().left + container.clientWidth * 0.5 : 0;
    const cy = container ? container.getBoundingClientRect().top + container.clientHeight * 0.5 : 0;
    const next = Math.round((cur + delta) * 100) / 100;
    zoomAtClientPoint(next, cx, cy, true);
  };

  const zoomPct = Math.round(transform.scale * 100);
  const isZoomed = transform.scale > 1.02;
  const isNearTopLeft = transform.x >= 0 && transform.y >= 0;
  const effectiveX = isZoomed ? transform.x : swipeDragX;
  const resolvedHint =
    hintText ??
    (canSwipe
      ? 'Çift dokun (%225 Sol-Üst) • Sola/sağa kaydır'
      : 'Çift dokun (%225 Sol-Üst) • İki parmakla büyüt');

  return (
    <div
      ref={containerRef}
      data-testid="zoomable-page-viewport"
      data-zoom-scale={transform.scale.toFixed(2)}
      data-pan-x={Math.round(transform.x)}
      data-pan-y={Math.round(transform.y)}
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUpOrCancel}
      onPointerCancel={handlePointerUpOrCancel}
      onWheel={handleWheel}
      className={`relative w-full h-full flex items-center justify-center overflow-hidden touch-none select-none ${backgroundClassName}`}
    >
      <img
        ref={imgRef}
        src={src}
        alt={alt}
        draggable={false}
        style={{
          transform: `translate3d(${effectiveX.toFixed(1)}px, ${transform.y.toFixed(
            1
          )}px, 0) scale(${transform.scale.toFixed(3)})`,
          transformOrigin: 'center center',
          willChange: 'transform',
        }}
        className={`max-w-full max-h-full object-contain pointer-events-none ${
          animateTransition ? 'transition-transform duration-200 ease-out' : ''
        } ${imageClassName}`}
      />

      {/* Köşede Minimal Yakınlaştırma Kontrol Çipi */}
      <div className="absolute bottom-2 right-2 z-10 flex items-center gap-1 bg-slate-900 border border-slate-700 rounded-lg px-1.5 py-1 shadow-md">
        <button
          type="button"
          onClick={() => handleStepZoom(-0.5)}
          disabled={!isZoomed}
          title="Uzaklaştır"
          className="p-1 rounded bg-slate-800 hover:bg-slate-700 disabled:opacity-40 text-white cursor-pointer disabled:cursor-not-allowed"
        >
          <ZoomOut className="w-3.5 h-3.5" />
        </button>

        <button
          type="button"
          onClick={() => applyTransform(1, 0, 0, true)}
          title="Yakınlaştırmayı Sıfırla"
          className="px-1.5 py-0.5 rounded text-[11px] font-bold text-white hover:bg-slate-800 cursor-pointer"
        >
          %{zoomPct}
        </button>

        <button
          type="button"
          onClick={() => handleStepZoom(0.5)}
          disabled={transform.scale >= MAX_SCALE - 0.05}
          title="Yakınlaştır (%225 Sol-Üst)"
          className="p-1 rounded bg-slate-800 hover:bg-slate-700 disabled:opacity-40 text-white cursor-pointer disabled:cursor-not-allowed"
        >
          <ZoomIn className="w-3.5 h-3.5" />
        </button>

        {isZoomed && (
          <button
            type="button"
            onClick={() => applyTransform(1, 0, 0, true)}
            title="Tam Ekrana Sığdır"
            className="p-1 rounded bg-emerald-700 hover:bg-emerald-800 text-white cursor-pointer"
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>
        )}
      </div>

      {/* Yakınlaştırılmışken Çapraz Köşe Kontrolü Teşvik Düğmesi (Sol-Üst <-> Sağ-Alt) */}
      {isZoomed ? (
        <button
          type="button"
          data-testid="diagonal-corner-hop-btn"
          onClick={() =>
            focusCorner(isNearTopLeft ? 'bottom-right' : 'top-left', transform.scale)
          }
          className="absolute bottom-2 left-2 z-10 inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-amber-500 hover:bg-amber-600 text-slate-950 text-[11px] font-extrabold shadow-md cursor-pointer"
          title="İki zıt köşedeki yazıları kontrol ederek bulanıklığı hızla doğrulayın"
        >
          {isNearTopLeft ? (
            <>
              <ArrowDownRight className="w-3.5 h-3.5 shrink-0" />
              Çapraz Sağ-Alt Köşeye İn
            </>
          ) : (
            <>
              <ArrowUpLeft className="w-3.5 h-3.5 shrink-0" />
              Sol-Üst Köşeye Dön
            </>
          )}
        </button>
      ) : (
        showHintPill && (
          <div className="absolute bottom-2 left-2 z-10 px-2 py-1 rounded-md bg-slate-900 border border-slate-700 text-[10px] font-semibold text-slate-200 pointer-events-none">
            {resolvedHint}
          </div>
        )
      )}
    </div>
  );
};
