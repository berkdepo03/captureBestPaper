# CaptureBestPaper — Cihaz İçi Yapay Zeka Sınav Kağıdı Tarayıcı

Tamamen tarayıcı (istemci) üzerinde çalışan, sıfır sunucu bağımlılıklı sınav/belge tarama uygulaması.

## Canlı Uygulama (GitHub Pages HTTPS)
- **Canlı Adres:** https://berkdepo03.github.io/captureBestPaper/
- Gerçek HTTPS üzerinde çalıştığı için telefon kamerası sertifika uyarısı olmadan doğrudan açılır.

## Öne Çıkan Özellikler
- **Tam Ekran Canlı AI Çekim:** Gerçek zamanlı kenar boşluğu (margin) simetri denetimi, mavi kağıt algılama, yeşil/amber/kırmızı boşluk kılavuzu ve büyük yön okları.
- **5 Kare Otomatik Seri Çekim & Onay Akışı:** En keskin üst+alt kareyi seçer, tam ekranda **`Bulanıklık Kontrolü`** (%225 sol-üst köşe yakınlaştırma + çapraz sağ-alt köşe kontrolü) ile **`Tamam` / `Yeniden Çek`** onayı sunar.
- **Galeriden Video Ayıklama:** 4K WebCodecs / deterministik kare seçimi, DocAligner + YOLO11 perspektif düzeltme, Radon-Sobel `0.0°` eğiklik sıfırlama, kurşun kalem dostu gölge silme ve mükerrer sayfa koruması.
- **Yatay Galeri & Esnek Dışa Aktarım:** En son çekilen en başta yatay şerit, tam ekran silme onayı, sola/sağa sürükleyerek sayfa gezme, **Çekilen Sırayla PDF İndir**, **Ters Sırayla PDF İndir**, **Sırayı Ters Çevir** ve **JPEG ZIP**.

## Yerel Geliştirme
```bash
npm install
npm run dev
```
- Bilgisayar: `http://localhost:5173`
- Yerel ağ mobil kamera testi (HTTPS): `https://<PC-IP>:5443`
