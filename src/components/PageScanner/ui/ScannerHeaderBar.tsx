import React from 'react';
import {
  Cpu,
  HardDrive,
  Maximize2,
  RotateCw,
  Sparkles,
} from 'lucide-react';
import type {
  EdgeMarginPreset,
  ModelLoadStatus,
  ScannerPipelineSettings,
  StorageBackendType,
} from '../types';

interface ScannerHeaderBarProps {
  settings: ScannerPipelineSettings;
  modelStatus: ModelLoadStatus;
  storageBackend: StorageBackendType;
  disabled: boolean;
  onUpdateSettings: (partial: Partial<ScannerPipelineSettings>) => void;
}

export const ScannerHeaderBar: React.FC<ScannerHeaderBarProps> = ({
  settings,
  modelStatus,
  storageBackend,
  disabled,
  onUpdateSettings,
}) => {
  const storageLabel =
    storageBackend === 'opfs'
      ? 'Disk: OPFS (Hızlı)'
      : storageBackend === 'indexeddb'
        ? 'Disk: IndexedDB'
        : 'Bellek: JPEG Havuzu';

  const currentMargin: EdgeMarginPreset = settings.edgeMarginPreset ?? 'balanced';
  const marginLabel =
    currentMargin === 'wide'
      ? 'Geniş (+%4.8)'
      : currentMargin === 'tight'
        ? 'Dar (+%0.8)'
        : 'Dengeli (+%2.5)';

  const handleCycleMargin = () => {
    const next: EdgeMarginPreset =
      currentMargin === 'balanced'
        ? 'wide'
        : currentMargin === 'wide'
          ? 'tight'
          : 'balanced';
    onUpdateSettings({ edgeMarginPreset: next });
  };

  return (
    <div className="bg-white border border-slate-300 rounded-xl p-4 shadow-sm space-y-3">
      <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-2.5">
        <div className="flex items-center gap-2 flex-wrap">
          <h2 className="text-sm sm:text-base font-bold text-slate-900">
            Otomatik Düzeltme &amp; Yapay Zeka Motoru
          </h2>
          <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md text-xs font-semibold bg-slate-900 text-white">
            <HardDrive className="w-3.5 h-3.5" />
            {storageLabel}
          </span>
          <span
            className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md text-xs font-semibold ${
              modelStatus.loading
                ? 'bg-amber-600 text-white'
                : modelStatus.cornerModelLoaded
                  ? 'bg-emerald-700 text-white'
                  : 'bg-sky-700 text-white'
            }`}
          >
            <Cpu className="w-3.5 h-3.5" />
            {modelStatus.statusMessage}
          </span>
        </div>
      </div>

      {/* Görüntü İyileştirme ve Filtre Anahtarları */}
      <div className="flex flex-wrap gap-2 pt-2 border-t border-slate-200">
        <button
          type="button"
          disabled={disabled}
          onClick={() =>
            onUpdateSettings({ enhancePages: !settings.enhancePages })
          }
          className={`inline-flex items-center gap-1.5 px-3 py-2 rounded-lg text-xs font-semibold border cursor-pointer disabled:cursor-not-allowed ${
            settings.enhancePages
              ? 'bg-sky-700 border-sky-700 text-white'
              : 'bg-white border-slate-300 text-slate-800 hover:bg-slate-100'
          }`}
        >
          <Sparkles className="w-3.5 h-3.5" />
          Gölge Sil &amp; Beyazlat: {settings.enhancePages ? 'Açık' : 'Kapalı'}
        </button>

        <button
          type="button"
          disabled={disabled}
          onClick={() =>
            onUpdateSettings({ autoOrientation: !settings.autoOrientation })
          }
          className={`inline-flex items-center gap-1.5 px-3 py-2 rounded-lg text-xs font-semibold border cursor-pointer disabled:cursor-not-allowed ${
            settings.autoOrientation
              ? 'bg-slate-900 border-slate-900 text-white'
              : 'bg-white border-slate-300 text-slate-800 hover:bg-slate-100'
          }`}
        >
          <RotateCw className="w-3.5 h-3.5" />
          Yön (0°/90°/180°): {settings.autoOrientation ? 'Oto' : 'Kapalı'}
        </button>

        <button
          type="button"
          disabled={disabled}
          onClick={handleCycleMargin}
          title="Kağıt kenarlarının kesilmemesi için tespit edilen 4 köşenin dışa doğru genişletme payı"
          className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg text-xs font-semibold border bg-slate-900 border-slate-900 text-white hover:bg-slate-800 cursor-pointer disabled:cursor-not-allowed"
        >
          <Maximize2 className="w-3.5 h-3.5" />
          Kenar Payı: {marginLabel}
        </button>
      </div>
    </div>
  );
};
