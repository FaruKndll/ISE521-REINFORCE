# ISE 521 - Politika Gradyanları ve REINFORCE

Sakarya Üniversitesi Bilişim Sistemleri Mühendisliği lisansüstü programı, Yapay Zekâda Öğrenme Yöntemleri dersi final çalışması.

Bu çalışmada standart REINFORCE algoritması ile baseline (taban çizgisi) eklenmiş REINFORCE algoritmasını karşılaştırdım. İlk olarak sentetik örneklerle algoritmanın eylem olasılıklarını nasıl değiştirdiğini ve baseline'ın gradyan varyansına etkisini inceledim. Daha sonra CartPole-v1 ortamındaki eğitim ve test sonuçlarını karşılaştırdım.

## Kurulum ve çalıştırma

Deneyleri Windows 11 üzerinde Python 3.14.11 ile çalıştırdım. Gerekli kütüphanelerin sürümleri `requirements.txt` dosyasında bulunuyor.

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe deney.py
```

Linux/macOS:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python deney.py
```

Sanal ortam zaten etkinse tüm deneyleri `python deney.py` komutuyla çalıştırabilirsiniz.

Sadece sentetik deneyleri çalıştırmak için:

```bash
python deney.py --sentetik
```

Arşivdeki deney verilerini kontrol etmek için:

```bash
python dogrula.py
```

Yeni grafikler, CSV dosyaları, sonuç özeti (`ozet.json`) ve ortam bilgileri (`ortam.json`) `sonuclar/` klasörüne kaydedilir. Farklı bir çıktı klasörü belirtmek için `--output KLASOR` kullanılabilir. Arşivdeki sonuçlar değişmez.

## Proje dosyaları

- `deney.py`: Sentetik deneyler ve CartPole eğitimi.
- `dogrula.py`: CSV dosyalarının sonuç özetleriyle uyumunu kontrol eder.
- `requirements.txt`: Gerekli Python kütüphaneleri.
- `referans_sonuclar/ilk_calistirma/`: Vize aşamasındaki ilk deneyin verileri ve grafikleri.
- `referans_sonuclar/ogrenci_tekrar/`: Kendi bilgisayarımda yaptığım tekrar deneyinin verileri, grafikleri ve ortam bilgileri.
- `rapor/`: Akademik raporun PDF dosyası ve LaTeX kaynakları.
- `ek_demos/`: CartPole oyunu ve ajan eğitiminin tarayıcı üzerinden izlenebildiği ek uygulamalar. Bunlar Python deneylerinden ayrı görsel demolardır.

## Rapor ve kod ilişkisi

| Fonksiyon | Rapordaki karşılığı |
|---|---|
| `softmax` | Denklem 8: Eylem olasılıkları |
| `returns` | Denklem 1: Monte Carlo getirisi |
| `synthetic` | Denklem 10–13: Gradyan ve baseline deneyleri |
| `features`, `critic_features` | Politika ve baseline özellikleri |
| `rollout` | Denklem 5 ve 8: Yörünge örnekleme |
| `train` | Denklem 14–16: Gradyan, baseline ve Adam |
| `cartpole` | Tablo II–III ve Şekil 4–5: Eğitim ve test sonuçları |

## Deney ayarları

Her iki yöntemin karşılaştırılmasında aynı politika yapısı ve eğitim bütçesi kullanıldı.

| Parametre | Değer |
|---|---|
| Rastgelelik tohumu (seed) | 42, 43, 44 |
| İndirgeme katsayısı (gamma) | 0,99 |
| Öğrenme oranı | 0,03 |
| Batch büyüklüğü | 8 bölüm |
| Güncelleme sayısı | 80 |
| Eğitim bölümü | Her tohum için 640 |
| Test bölümü | Her tohum için 20 |

Standart yöntemde baseline sıfırdır. Baseline kullanılan yöntemde ise referans değer önceki batch'ler üzerinden güncellenir. Politika gradyanları NumPy ile hesaplanır; PyTorch kullanılmamıştır.

## Deney sonuçları

| Test ödülü ortalaması | İlk çalışma | Kendi bilgisayarımda tekrar |
|---|---:|---:|
| Standart REINFORCE | 462,05 | 462,05 |
| Baseline REINFORCE | 491,87 | 495,97 |

Final için tekrar çalıştırdığım deneyde bilgisayarımda daha önce elde ettiğim özet değerler aynen elde edildi. İki arşivdeki CSV verileri sonuç özetleriyle karşılaştırıldı. İlk deney ile tekrar deneyindeki baseline farkının kesin nedeni belirlenemedi. Farklı bilgisayarlarda sonuçlar değişebilir.

Sentetik deneyde baseline ile gradyan varyansı yaklaşık 2'den sıfıra düştü. Bu sonuç kullanılan özel örnek için geçerlidir; tüm problemlerde varyansın sıfır olacağı anlamına gelmez.

## Akademik rapor

Rapor IEEE konferans formatında hazırlanmıştır. PDF ve LaTeX dosyaları `rapor/` klasöründedir. LaTeX kaynağı XeLaTeX ile derlenebilir; Liberation Serif ve Latin Modern Math yazı tipleri kullanılmıştır. Atıflar ve şekil numaraları için iki kez derleme yapılmalıdır.

GitHub: https://github.com/FaruKndll/ISE521-REINFORCE

## Akademik sorumluluk

Yapay zeka destekli hazırlanmıştır.
