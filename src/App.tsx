import React, { useState } from 'react';
import { CheckCircle2, FileText, FolderCheck } from 'lucide-react';
import {
  VideoPageScannerModule,
  triggerIframeSafeDownload,
  type ExtractedPageItem,
  type ScanCompleteResult,
} from './components/PageScanner';

interface EmittedPayloadSummary {
  pageCount: number;
  pdfSizeBytes: number;
  pdfBlob: Blob | null;
  pages: ExtractedPageItem[];
  receivedAt: string;
}

export const App: React.FC = () => {
  const [lastEmitted, setLastEmitted] = useState<EmittedPayloadSummary | null>(
    null
  );

  const handlePagesExtracted = (pages: ExtractedPageItem[], pdfBlob: Blob) => {
    setLastEmitted({
      pageCount: pages.length,
      pdfSizeBytes: pdfBlob.size,
      pdfBlob,
      pages,
      receivedAt: new Date().toLocaleTimeString('tr-TR'),
    });
  };

  const handleScanComplete = (result: ScanCompleteResult) => {
    if (!result.pdfBlob) {
      setLastEmitted({
        pageCount: result.pageCount,
        pdfSizeBytes: 0,
        pdfBlob: null,
        pages: result.pages,
        receivedAt: new Date().toLocaleTimeString('tr-TR'),
      });
    }
  };

  return (
    <div className="min-h-screen bg-slate-100 text-slate-900">
      {/* Üst Lokal Test Çubuğu */}
      <header className="bg-slate-900 text-white border-b border-slate-800">
        <div className="max-w-7xl mx-auto px-4 py-3.5 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-lg bg-emerald-700 text-white flex items-center justify-center font-bold text-sm">
              SM
            </div>
            <div>
              <h1 className="text-sm sm:text-base font-bold text-white">
                SınavMatik AI — On-Device Video Belge Ayıklayıcı (Lokal Test Kabuğu)
              </h1>
              <p className="text-xs text-slate-300">
                Taşınabilir Modül Klasörü: <code className="text-emerald-300">src/components/PageScanner/</code>
              </p>
            </div>
          </div>

          <span className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-800 text-white text-xs font-semibold border border-slate-700">
            <FolderCheck className="w-3.5 h-3.5 text-emerald-400" />
            Google AI Studio Tek Klasör İzolasyonu Aktif
          </span>
        </div>
      </header>

      {/* Ana İçerik */}
      <main className="max-w-7xl mx-auto px-4 py-6 space-y-6">
        <VideoPageScannerModule
          onPagesExtracted={handlePagesExtracted}
          onScanComplete={handleScanComplete}
        />

        {/* Dışa Aktarılan Veri Sözleşmesi Özeti (SınavMatik AI Entegrasyon Doğrulaması) */}
        {lastEmitted && (
          <section className="bg-white border border-emerald-600 rounded-xl p-4 shadow-sm space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2">
                <CheckCircle2 className="w-5 h-5 text-emerald-700" />
                <div>
                  <h2 className="text-sm font-bold text-slate-900">
                    SınavMatik AI Veri Sözleşmesi Tetiklendi ({lastEmitted.receivedAt})
                  </h2>
                  <p className="text-xs text-slate-700">
                    <code>onPagesExtracted(pages, pdfBlob)</code> ve{' '}
                    <code>onScanComplete(result)</code> ile{' '}
                    <strong>{lastEmitted.pageCount} sayfa</strong> alındı • PDF Boyutu:{' '}
                    <strong>
                      {(lastEmitted.pdfSizeBytes / 1024).toFixed(1)} KB
                    </strong>
                  </p>
                </div>
              </div>

              {lastEmitted.pdfBlob && (
                <button
                  type="button"
                  onClick={() => {
                    if (lastEmitted.pdfBlob) {
                      triggerIframeSafeDownload(
                        lastEmitted.pdfBlob,
                        'sinavmatik-aktarilan.pdf'
                      );
                    }
                  }}
                  className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-slate-900 hover:bg-slate-800 text-white text-xs font-bold cursor-pointer"
                >
                  <FileText className="w-3.5 h-3.5" />
                  Üretilen PDF Çıktısını İndir
                </button>
              )}
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs">
                <thead>
                  <tr className="bg-slate-100 text-slate-900 border-y border-slate-300">
                    <th className="py-2 px-3 font-bold">Etiket</th>
                    <th className="py-2 px-3 font-bold">Doğal Boyut (mm)</th>
                    <th className="py-2 px-3 font-bold">Çözünürlük</th>
                    <th className="py-2 px-3 font-bold">AI JPEG (1800px, q=0.88)</th>
                    <th className="py-2 px-3 font-bold">Dedektör</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200 text-slate-800">
                  {lastEmitted.pages.map((p) => (
                    <tr key={p.id}>
                      <td className="py-2 px-3 font-semibold">{p.label}</td>
                      <td className="py-2 px-3">
                        {p.naturalWidthMm} × {p.naturalHeightMm} mm ({p.paperFormatLabel})
                      </td>
                      <td className="py-2 px-3">
                        {p.widthPx} × {p.heightPx} px
                      </td>
                      <td className="py-2 px-3">
                        {p.aiOptimizedBlob
                          ? `${(p.aiOptimizedBlob.size / 1024).toFixed(1)} KB`
                          : 'Hazır'}
                      </td>
                      <td className="py-2 px-3">{p.detectorUsed}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        )}
      </main>
    </div>
  );
};

export default App;
