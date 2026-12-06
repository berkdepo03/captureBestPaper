import React, { useMemo } from 'react';
import {
  CheckCircle2,
  Cpu,
  Hand,
  HelpCircle,
  Maximize2,
  Sparkles,
  Video,
} from 'lucide-react';
import type { ScanPageMode } from '../types';
import { getScanModeGuideGifUrl } from './gifGuideGenerator';

interface ScanModeGuidePanelProps {
  activeMode: ScanPageMode;
  disabled: boolean;
  onSelectMode: (mode: ScanPageMode) => void;
}

export interface ModeGuideDetail {
  mode: ScanPageMode;
  shortTitle: string;
  shortHint: string;
  badge: string;
  title: string;
  startConditionAnswer: string;
  liveQuickTips: string[];
  steps: string[];
  aiEffects: Array<{
    heading: string;
    detail: string;
  }>;
}

export const MODE_GUIDE_DETAILS: Record<ScanPageMode, ModeGuideDetail> = {
  auto: {
    mode: 'auto',
    shortTitle: 'Yığından Çekme / Otomatik',
    shortHint: 'Üst üste desteden sırayla çek-al',
    badge: 'ÖNERİLEN VARSAYILAN MOD',
    title: 'Yığından Çekme / Otomatik Akış — Nasıl Çekim Yapılmalı?',
    startConditionAnswer:
      'Masada TÜM KAĞIT DESTESİ (YIĞIN) hazır dururken doğrudan kayda başlayın; başta veya sayfalar arasında boş masa göstermenize gerek yoktur.',
    liveQuickTips: [
      'Kağıt destesini üst üste koyun ve 4 kenarı mavi çerçeve içinde görünür tutun.',
      'Yeşil çerçeve dolup 3 kare alındığında "Çekim Alındı" uyarısı çıkar — o anda telefonu rahatça hareket ettirebilirsiniz.',
      'Onaylayıp üstteki kağıdı çekin; alttaki yeni sınav kağıdıyla devam edin.',
    ],
    steps: [
      'Kağıt destesini (yığını) düz zemine üst üste yerleştirin; telefonu yukarıdan dik tutup kağıdın 4 kenarının da ekranda tam görünmesini sağlayın.',
      'Kaydı başlatın; eliniz kağıt üzerinde değilken ~1 saniye sabit bekleyin (en üstteki 1. sayfa otomatik alınır).',
      'Üstteki kağıdı tek hamlede kadrajın dışına çekip alın; alttaki yeni kağıt ortaya çıkınca elinizi çekip ~1 saniye bekleyin ve son kağıda kadar aynı şekilde devam edin.',
    ],
    aiEffects: [
      {
        heading: 'Boş Zemin Görmeden Yaprak Değişimi Algılar',
        detail:
          'Üstteki kağıt çekildiğinde altta hemen yeni bir beyaz kağıt belirdiği için "arada boş masa görme" şartı aramaz; 48x48 hizalı mürekkep haritası ile yeni öğrencinin yazısını anında ayırt eder.',
      },
      {
        heading: 'El & Parmak Çekilme Önceliği',
        detail:
          'Kağıt durağanlaştığı süre boyunca tüm kareleri puanlar; parmak veya elin kağıt kenarına değdiği anları değil, elin tamamen çekildiği en net kareyi seçer.',
      },
      {
        heading: 'Sıralı Sayfa Numaralandırma',
        detail:
          'Yakalanan her farklı yazılı yaprağı sırasıyla "Sayfa 1, Sayfa 2, Sayfa 3..." olarak etiketler; yarım girmiş veya kaydırılan aynı kağıdı mükerrer eklemez.',
      },
    ],
  },
  'single-sided': {
    mode: 'single-sided',
    shortTitle: 'Sadece Ön Yüz (Tek Tek)',
    shortHint: 'Boş zemine koy -> elini çek -> al',
    badge: 'TEK YÜZLÜ KAĞITLAR İÇİN EN TEMİZ AKIŞ',
    title: 'Sadece Ön Yüz (Tek Tek Koy-Çek) — Nasıl Çekim Yapılmalı?',
    startConditionAnswer:
      'En yüksek doğruluk için kayda 0.5 saniye BOŞ ZEMİN ile başlayıp kağıtları tek tek koyup kaldırmanız önerilir (ilk kağıt baştan masadaysa ve eliniz dışarıdaysa ilk sayfayı da yakalar).',
    liveQuickTips: [
      'Kağıdı zıt renkli düz zemine yerleştirip elinizi kadrajdan çekin.',
      'Yeşil kilit ile 3 hızlı kare alınıp "Çekim Alındı" göründüğünde telefonu hareket ettirebilirsiniz.',
      'Onayladıktan sonra kağıdı kaldırıp sıradaki tek yüzlü sınav kağıdını koyun.',
    ],
    steps: [
      'Düz ve kağıtla zıt renkli bir masa/zemin üzerinde kaydı başlatın.',
      '1. kağıdı 4 kenarı da ekrana tam sığacak şekilde ortaya bırakın.',
      'Elinizi kadrajdan tamamen çekin ve ~1 saniye hareketsiz bekleyin.',
      'Kağıdı kadrajdan kaldırın (kısa boş zemin görünsün) ve sıradaki kağıdı koyup tekrar elinizi çekin.',
    ],
    aiEffects: [
      {
        heading: 'Masa & Desenli Zemin Eleme Kilidi',
        detail:
          'Kağıt aralarında görünen boş masa, siyah deri yüzey veya desenli masa örtüleri kağıt dokusu doğrulamasıyla %100 elenir; öğrenci soruları boş bıraksa bile gerçek sınav kağıdı atlanmaz.',
      },
      {
        heading: 'Hızlı Tek-Yüz Sabitlenme Penceresi (300 ms)',
        detail:
          'Kağıdı ters çevirme hareketi beklenmediği için el kadrajdan çekildikten hemen sonra en keskin ön yüz karesini hızlıca kilitler.',
      },
      {
        heading: 'Tek Yüz Etiketleme & Yeniden Ortalama Koruması',
        detail:
          'Tüm çıktıları "Sayfa 1 (Ön), Sayfa 2 (Ön)..." olarak numaralandırır. Kağıdı ilk bıraktığınızda kenardan taşmışsa ve hemen ortaya çektiyseniz, taşmış kareyi tam kareyle otomatik günceller.',
      },
    ],
  },
  'double-sided': {
    mode: 'double-sided',
    shortTitle: 'Arkalı-Önlü (Çift Yüz)',
    shortHint: 'Ön yüzü çek -> ters çevir -> arkayı çek',
    badge: 'ARKALI-ÖNLÜ SINAV YAPRAKLARI',
    title: 'Arkalı-Önlü (Çift Yüz Çevirme) — Nasıl Çekim Yapılmalı?',
    startConditionAnswer:
      'Kayda boş zeminle veya 1. yaprağın ÖN YÜZÜ masada hazırken başlayın. Her yaprağın önce ön yüzünü, ardından aynı yerde ters çevirerek arka yüzünü gösterin.',
    liveQuickTips: [
      'Önce yaprağın ÖN yüzünü çekip onaylayın ("Yaprak 1 • Ön").',
      '"Çekim Alındı" uyarısı çıkınca telefonu rahatça bırakıp aynı kağıdı ters çevirin.',
      'Ardından ARKA yüzü çekin ("Yaprak 1 • Arka") ve sıradaki yaprağa geçin.',
    ],
    steps: [
      '1. yaprağın ÖN YÜZÜNÜ kadrajın ortasına tam sığacak biçimde koyun -> elinizi çekip ~1 saniye bekleyin (Yaprak 1 • Ön).',
      'Aynı kağıdı kaldırıp TERS ÇEVİREREK ARKA YÜZÜNÜ ortaya bırakın -> elinizi çekip ~1 saniye bekleyin (Yaprak 1 • Arka).',
      '1. yaprağı kadrajdan tamamen alın ve 2. yaprağın ÖN YÜZÜ ile aynı sırayla devam edin.',
    ],
    aiEffects: [
      {
        heading: 'Çift Yüzlü Yaprak Eşleştirme Durum Makinesi',
        detail:
          'Ardışık yakalamaları "Yaprak 1 • Ön -> Yaprak 1 • Arka -> Yaprak 2 • Ön" düzeninde eşleştirir; çevirme sırasındaki bulanık ara kareleri atlar.',
      },
      {
        heading: 'Eksiksiz Ön & Arka Sınav Kaydı',
        detail:
          'Öğrenci arka yüzdeki soruları yanıtlamamış olsa bile kağıdı silmez; her sınav yaprağının ön ve arka yüzünü puanlama ve denetim için eksiksiz korur.',
      },
      {
        heading: 'Çevirme Yerleşme Koruması (400 ms)',
        detail:
          'Kağıt ters çevrilip bırakıldığında kağıdın düzleşmesi ve kameranın yeniden odaklanması için genişletilmiş netlik penceresi uygular.',
      },
    ],
  },
};

export const ScanModeGuidePanel: React.FC<ScanModeGuidePanelProps> = ({
  activeMode,
  disabled,
  onSelectMode,
}) => {
  const gifUrl = useMemo(() => getScanModeGuideGifUrl(activeMode), [activeMode]);
  const info = MODE_GUIDE_DETAILS[activeMode];

  return (
    <div className="bg-slate-50 border border-slate-300 rounded-xl p-4 space-y-4">
      {/* Üst Bilgi Başlığı + Hızlı Mod Sekmeleri */}
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-2 pb-3 border-b border-slate-200">
        <div className="flex items-center gap-2 flex-wrap">
          <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md text-xs font-bold bg-emerald-700 text-white">
            <Video className="w-3.5 h-3.5" />
            {info.badge}
          </span>
          <h3 className="text-sm font-bold text-slate-900">{info.title}</h3>
        </div>

        <div className="flex items-center gap-1.5 flex-wrap">
          {(
            [
              { id: 'auto', label: 'GIF: Yığından / Otomatik' },
              { id: 'single-sided', label: 'GIF: Sadece Ön Yüz' },
              { id: 'double-sided', label: 'GIF: Arkalı-Önlü' },
            ] as const
          ).map((tab) => {
            const isSelected = activeMode === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                disabled={disabled}
                onClick={() => onSelectMode(tab.id)}
                className={`px-2.5 py-1 rounded-md text-xs font-bold border cursor-pointer disabled:cursor-not-allowed ${
                  isSelected
                    ? 'bg-slate-900 border-slate-900 text-white'
                    : 'bg-white border-slate-300 text-slate-800 hover:bg-slate-100'
                }`}
              >
                {tab.label}
              </button>
            );
          })}
        </div>
      </div>

      {/* Ana 3 Sütunlu İçerik: Canlı GIF + Çekim Adımları + Yapay Zeka Etkisi */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-stretch">
        {/* Sütun 1: Gerçek Döngüsel Animasyonlu GIF */}
        <div className="lg:col-span-4 flex flex-col justify-between bg-slate-900 rounded-xl p-3 border border-slate-800">
          <div className="rounded-lg overflow-hidden border border-slate-700 bg-slate-950 flex items-center justify-center">
            <img
              src={gifUrl}
              alt={`${info.title} animasyonlu çekim rehberi`}
              className="w-full h-auto object-contain"
              style={{ imageRendering: 'pixelated' }}
            />
          </div>
          <div className="mt-2.5 space-y-1.5 text-xs text-slate-200">
            <div className="flex items-center gap-1.5 font-bold text-white">
              <Hand className="w-3.5 h-3.5 text-amber-400 shrink-0" />
              <span>Turuncu Çerçeve = El / Hareket Var (Bekler)</span>
            </div>
            <div className="flex items-center gap-1.5 font-bold text-white">
              <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
              <span>Yeşil Lazer = El Çekildi, En Net Kare Alındı!</span>
            </div>
          </div>
        </div>

        {/* Sütun 2: Çekim Yapan Kişi İçin Net Kurallar */}
        <div className="lg:col-span-4 bg-white rounded-xl p-3.5 border border-slate-300 flex flex-col justify-between space-y-3">
          <div className="space-y-2.5">
            <div className="bg-sky-50 border border-sky-200 rounded-lg p-2.5">
              <div className="flex items-center gap-1.5 text-xs font-bold text-sky-950 mb-1">
                <HelpCircle className="w-3.5 h-3.5 text-sky-700 shrink-0" />
                <span>Başlangıçta Sahne Boş mu Olmalı, Kağıtlı mı?</span>
              </div>
              <p className="text-xs text-slate-800 leading-relaxed">
                {info.startConditionAnswer}
              </p>
            </div>

            <div>
              <h4 className="text-xs font-bold uppercase tracking-wide text-slate-800 mb-1.5">
                Adım Adım Doğru Video Çekimi
              </h4>
              <ol className="space-y-1.5">
                {info.steps.map((stepText, idx) => (
                  <li
                    key={idx}
                    className="flex items-start gap-2 text-xs text-slate-800 leading-relaxed"
                  >
                    <span className="inline-flex items-center justify-center w-4 h-4 rounded-full bg-slate-900 text-white text-[10px] font-bold shrink-0 mt-0.5">
                      {idx + 1}
                    </span>
                    <span>{stepText}</span>
                  </li>
                ))}
              </ol>
            </div>
          </div>

          <div className="flex items-center gap-2 pt-2 border-t border-slate-200 text-xs text-slate-700 font-medium">
            <Maximize2 className="w-3.5 h-3.5 text-emerald-700 shrink-0" />
            <span>
              <strong>Altın Kural:</strong> Kağıdın 4 köşesi de ekrana sığsın ve her
              sayfada elinizi çekip <strong>~1 sn</strong> bekleyin.
            </span>
          </div>
        </div>

        {/* Sütun 3: Bu Modun Yapay Zeka Motoruna Etkisi */}
        <div className="lg:col-span-4 bg-white rounded-xl p-3.5 border border-slate-300 flex flex-col justify-between space-y-3">
          <div className="space-y-2.5">
            <div className="flex items-center gap-1.5 text-xs font-bold uppercase tracking-wide text-slate-900">
              <Cpu className="w-4 h-4 text-emerald-700 shrink-0" />
              <span>Bu Mod Yapay Zekayı Nasıl Etkiler?</span>
            </div>
            <p className="text-xs text-slate-700 leading-relaxed">
              Ayrı modeller indirilmez; aynı 3 derin öğrenme modeli (
              <strong>YOLO11 + DocAligner + Yön Ağı</strong>) çalışır, ancak seçtiğiniz
              mod motorun <strong>karar kurallarını</strong> şöyle değiştirir:
            </p>

            <div className="space-y-2">
              {info.aiEffects.map((eff, i) => (
                <div
                  key={i}
                  className="bg-slate-50 border border-slate-200 rounded-lg p-2"
                >
                  <div className="flex items-center gap-1.5 text-xs font-bold text-slate-900">
                    <Sparkles className="w-3 h-3 text-emerald-700 shrink-0" />
                    <span>{eff.heading}</span>
                  </div>
                  <p className="text-xs text-slate-700 mt-0.5 leading-relaxed">
                    {eff.detail}
                  </p>
                </div>
              ))}
            </div>
          </div>

          <div className="text-xs text-slate-700 pt-2 border-t border-slate-200">
            Sınav Kağıdı Güvencesi:{' '}
            <strong className="text-slate-900">
              Öğrenci soruları boş bıraksa bile her gerçek kağıt kaydedilir; yalnızca masa/örtü zemini elenir
            </strong>
          </div>
        </div>
      </div>
    </div>
  );
};
