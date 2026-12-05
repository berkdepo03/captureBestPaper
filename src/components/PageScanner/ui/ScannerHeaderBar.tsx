import React, { useState } from 'react';
import {
  ChevronDown,
  ChevronUp,
  Cpu,
  Files,
  FileText,
  HardDrive,
  HelpCircle,
  Layers,
  Maximize2,
  RotateCw,
  Sparkles,
} from 'lucide-react';
import type {
  EdgeMarginPreset,
  ModelLoadStatus,
  ScannerPipelineSettings,
  ScanPageMode,
  StorageBackendType,
} from '../types';
import { ScanModeGuidePanel } from './ScanModeGuidePanel';

interface ScannerHeaderBarProps {
  settings: ScannerPipelineSettings;
  modelStatus: ModelLoadStatus;
  storageBackend: StorageBackendType;
  disabled: boolean;
  defaultShowGuide?: boolean;
  onUpdateSettings: (partial: Partial<ScannerPipelineSettings>) => void;
}

export const ScannerHeaderBar: React.FC<ScannerHeaderBarProps> = ({
  settings,
  modelStatus,
  storageBackend,
  disabled,
  defaultShowGuide = false,
  onUpdateSettings,
}) => {
  const [showGuide, setShowGuide] = useState<boolean>(defaultShowGuide);

  const modeOptions: Array<{
    value: ScanPageMode;
    label: string;
    hint: string;
    icon: React.ReactNode;
  }> = [
    {
      value: 'auto',
      label: 'Yığından Çekme / Otomatik',
      hint: 'Üst üste desteden sırayla çek-al',
      icon: <Layers className="w-4 h-4" />,
    },
    {
      value: 'single-sided',
      label: 'Sadece Ön Yüz (Tek Tek)',
      hint: 'Boş zemine koy -> elini çek -> al',
      icon: <FileText className="w-4 h-4" />,
    },
    {
      value: 'double-sided',
      label: 'Arkalı-Önlü (Çift Yüz)',
      hint: 'Ön yüzü çek -> ters çevir -> arkayı çek',
      icon: <Files className="w-4 h-4" />,
    },
  ];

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
    <div className="bg-white border border-slate-300 rounded-xl p-4 shadow-sm space-y-4">
      <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-3">
        <div>
          <div className="flex items-center gap-2 flex-wrap">
            <h2 className="text-lg font-bold text-slate-900">
              Video Belge Ayıklama ve Perspektif Düzeltme Modülü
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
          <p className="text-sm text-slate-700 mt-1">
            A4, A5 ve koparılmış tırtıklı defter yapraklarını el/parmak olmayan en net
            anında yakalar; 4K donanım hızlandırmasıyla doğal oranında düzleştirir.
          </p>
        </div>

        <div className="shrink-0">
          <button
            type="button"
            onClick={() => setShowGuide((prev) => !prev)}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-bold bg-emerald-700 hover:bg-emerald-800 text-white cursor-pointer"
          >
            <HelpCircle className="w-4 h-4" />
            {showGuide ? 'Çekim Rehberi & GIF Gizle' : 'Nasıl Çekilmeli? (GIF Rehberi)'}
            {showGuide ? (
              <ChevronUp className="w-4 h-4" />
            ) : (
              <ChevronDown className="w-4 h-4" />
            )}
          </button>
        </div>
      </div>

      {/* Kağıt Akış Modu Seçici (Yığından Otomatik / Sadece Ön Yüz / Arkalı-Önlü) */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-3 pt-2 border-t border-slate-200 items-center">
        <div className="lg:col-span-7">
          <span className="block text-xs font-bold uppercase tracking-wide text-slate-700 mb-1.5">
            Kağıt Çekim Akışı Modu (Çekim Yönteminize Göre Seçin)
          </span>
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
            {modeOptions.map((opt) => {
              const active = settings.scanMode === opt.value;
              return (
                <button
                  key={opt.value}
                  type="button"
                  disabled={disabled}
                  onClick={() => onUpdateSettings({ scanMode: opt.value })}
                  className={`flex flex-col items-start p-2.5 rounded-lg border text-left transition-colors cursor-pointer disabled:cursor-not-allowed ${
                    active
                      ? 'bg-slate-900 border-slate-900 text-white'
                      : 'bg-slate-50 border-slate-300 text-slate-900 hover:bg-slate-100'
                  }`}
                >
                  <span className="inline-flex items-center gap-1.5 text-xs font-bold">
                    {opt.icon}
                    {opt.label}
                  </span>
                  <span
                    className={`text-xs mt-0.5 ${
                      active ? 'text-slate-200' : 'text-slate-700'
                    }`}
                  >
                    {opt.hint}
                  </span>
                </button>
              );
            })}
          </div>
        </div>

        {/* Görüntü İyileştirme ve Filtre Anahtarları */}
        <div className="lg:col-span-5">
          <span className="block text-xs font-bold uppercase tracking-wide text-slate-700 mb-1.5">
            Otomatik Düzeltme Seçenekleri
          </span>
          <div className="flex flex-wrap gap-2">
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
              Gölge Sil & Beyazlat: {settings.enhancePages ? 'Açık' : 'Kapalı'}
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
      </div>

      {/* Görsel Animasyonlu GIF & Mod Rehberi Paneli */}
      {showGuide && (
        <ScanModeGuidePanel
          activeMode={settings.scanMode}
          disabled={disabled}
          onSelectMode={(mode) => onUpdateSettings({ scanMode: mode })}
        />
      )}
    </div>
  );
};
