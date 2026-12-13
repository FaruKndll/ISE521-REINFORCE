# ISE 521 — Politika Gradyanları ve REINFORCE

Sakarya Üniversitesi, Bilişim Sistemleri Mühendisliği, lisansüstü programı. Kontrollü iki eylemli/iki boyutlu örnekler ve CartPole-v1 üzerinde standart REINFORCE ile eylemden bağımsız baseline kullanan REINFORCE karşılaştırması.

## Kurulum ve tek komutla deney

Öğrencinin doğrulanmış ortamı Windows 11 ve Python 3.14.11'dir (paket sürümleri sabittir). Windows PowerShell:

    python -m venv .venv
    .venv\Scripts\python.exe -m pip install -r requirements.txt
    .venv\Scripts\python.exe deney.py

Linux/macOS:

    python3 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
    .venv/bin/python deney.py

Sanal ortam zaten etkinse: python deney.py

Yalnız sentetik deney: python deney.py --sentetik
Arşiv verilerinin sayısal kontrolü: python dogrula.py

Yeni sonuçlar sonuclar/ klasörüne yazılır: dört PDF/PNG grafik, CSV verileri, ozet.json ve ortam.json (Python, platform, bağımlılık ve NumPy yapılandırması). Alternatif klasör için --output KLASOR kullan. Arşiv sonuçları değiştirilmez.

## Yapı

- deney.py — NumPy ile açık Softmax, Monte Carlo, politika gradyanı, ridge baseline ve Adam.
- requirements.txt — doğrudan bağımlılıkların sabit sürümleri.
- dogrula.py — iki koşunun ham CSV/JSON tutarlılık denetimi.
- referans_sonuclar/ilk_calistirma/ — vize paketindeki orijinal CSV, JSON, PNG ve PDF.
- referans_sonuclar/ogrenci_tekrar/ — öğrenci bilgisayarındaki güncel koşunun CSV, JSON, PDF/PNG grafikleri ve ortam kaydı; önceki öğrenci grafiği WEBP olarak da saklanır.
- rapor/ — IEEEtran LaTeX kaynakları, şekiller, derlenmiş rapor.
- ek_demos/ — bağımsız HTML oyun ve ajan eğitimi; bilimsel deney sonuçlarının kaynağı değildir.

## Rapor-denklem-kod eşlemesi

| Kod | Rapordaki karşılığı |
|---|---|
| softmax | (8), sayısal kararlı olasılık hesabı |
| returns | (1), sondan başa Monte Carlo getirisi |
| synthetic | (10)–(13), tek adım gradyanı ve baseline |
| features, critic_features | 5 ve 9 özellikli temsil |
| rollout | (5), (8), stokastik politika ile yörünge örnekleme |
| train | (14), batch gradyanı; (15), ridge baseline; (16), Adam |
| cartpole | Tablo II–III, Şekil 4, tohumlar arası ortalama ve standart sapma |

## Deney koşulları

Tohum 42, 43, 44; gamma 0,99; Adam öğrenme oranı 0,03; sekiz tamamlanmış bölüm/batch; 80 güncelleme, toplam 640 bölüm/tohum. Her eğitimden sonra 20 yeni stokastik test bölümü/tohum. Politika ağırlıkları sıfır başlar. Baseline yalnızca önceki batch'ler üzerinden güncellenir. Kontrol grubunda baseline sıfırdır. Rastgelelik açık NumPy Generator ve Gymnasium reset(seed=...) üzerinden yönetilir; PyTorch kullanılmaz.

İlk test ortalamaları: standart 462,05; baseline 491,87.
Öğrencinin tekrar koşusu: standart 462,05; baseline 495,97.
Öğrencinin güncel koşusunun JSON özeti önceki öğrenci koşusuyla sayısal olarak tamamen eşleşmiştir. İki arşivin CSV kayıtları özetlerle doğrulanmıştır. Güncel ortam: Windows 11, Python 3.14.11, OpenBLAS 0.3.30; ayrıntılar ortam.json dosyasındadır. İlk koşuya göre baseline farkının kesin nedeni bilinmemektedir; platform/BLAS farkları olasıdır. Farklı makinelerde bit düzeyinde eşitlik garanti edilmez. Varyansın sıfıra düşmesi yalnızca özel sentetik örneğe aittir.

## IEEE raporunu güncelleme

rapor/ISE521_Final.tex dosyası IEEEtran konferans sınıfıyla hazırlanmıştır. rapor/depo_baglantisi.tex dosyasında yayımlanan gerçek açık depo URL'si eklenmelidir. Overleaf'te rapor/ klasörü içeriğini yükle, ana dosyayı ISE521_Final.tex ve derleyiciyi XeLaTeX seç. Liberation Serif ve Latin Modern Math fontları gerekir. İki kez derle (atıflar ve şekil numaraları için).

GitHub'da yeni Public depo aç; ZIP'i ayıkla ve içeriğini yükle. Depo adresini depo_baglantisi.tex dosyasına \url{...} biçiminde yaz. Raporu yeniden derle, PDF'yi yenile ve gönder. Depo bağlantısı oluşmadan raporun teslim standardı tam karşılanmış değildir.

## Akademik sorumluluk

Çalışma yapay zekâ destekli hazırlanmıştır; teslimden önce öğrenci her denklemi ve kod bloğunu incelemeli, sonuçları kendi ortamında doğrulamalı ve raporu kendi anlatımıyla savunabilmelidir. Kaynaklar raporun kaynakçasındadır.
