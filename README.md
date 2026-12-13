# NesneTakip

Stereo kamerayla nesne algılama, mesafe ve hız takibi.

Program bir **Stereolabs ZED** stereo kameranın iki gözünden gelen görüntüyü kullanır. Nesneleri **YOLO11** ile bulur ve her birinin kameraya **uzaklığını**, 3B **konumunu** ve **hızını** ölçer. Nesneleri zaman içinde kimlikleriyle takip eder. Lazer ya da radar gibi ek bir sensör kullanılmaz; her şey iki görüntüden hesaplanır.

- **Matematiksel dokümantasyon:** [docs/NesneTakip_Matematiksel_Dokumantasyon.pdf](docs/NesneTakip_Matematiksel_Dokumantasyon.pdf)
- **Sunum:** [docs/NesneTakip_Sunum.pptx](docs/NesneTakip_Sunum.pptx)

## Nasıl çalışıyor

Her kamera karesi şu adımlardan geçer:

1. **Görüntü** (`kamera.py`): Sol ve sağ göz tek bir karede yan yana gelir. Okuma ayrı bir iş parçacığında yapılır. Yarım ya da kaymış kareler (USB bant genişliği yetmediğinde) atılır.
2. **Rektifikasyon** (`rektifiye.py`): Fabrika kalibrasyon dosyasıyla lens bükülmesi giderilir ve iki göz satır satır hizalanır.
3. **Algılama:** YOLO11s, sol gözde nesneleri kutular. Takip edilen hedef sınıflar için iki eşik var: yüksek güvenli tespit yeni iz açar, düşük güvenli tespit yalnız var olan bir izi sürdürebilir.
4. **Mesafe** (`mesafe.py`): YOLO kutusunun iç kısmı sağ gözde aynı satırlarda aranır (normalleştirilmiş korelasyon). Bulunan yatay kaymanın (disparity) alt-piksel değeri parabolle hesaplanır. Mesafe `Z = f·B/d`.
5. **Mesafe düzeltmesi:** Bu USB kamerada ham disparity uzaklıkla büyüyen bir hata veriyordu. Bilinen mesafelerdeki ölçümlere `1/Z = A·u + C + D·u²` (`u = d/f`) modeli oturtuldu (`CONF_REKT_DUZELTME`). Model 0.5–3 m arasında %1'in altında hata veriyor.
6. **Takip** (`takip.py`, `kalman.py`): Tespitler, izlerin tahmini 3B konumuna bağlanır. Eşleşme için mesafe kapısı, sınıf grubu ve gerçek kalınlık oranı birlikte kontrol edilir. Her iz sabit hızlı bir 3B Kalman filtresiyle izlenir ve ölçümler Mahalanobis kapısından geçer.
7. **Gösterilen hız:** Hız ekrana yumuşak bir ikinci Kalman filtresinden gelir. Değeri, son 5 ölçümün Theil–Sen (ikili eğimlerin medyanı) hızıyla sınırlanır; böylece art arda gelen hatalı stereo ölçümleri sahte hız sıçraması üretmez.
8. **YOLO kaçırırsa:** İzin tahmini konumu çevresi kırpılıp büyütülerek yeniden aranır (kırpma), olmazsa izin öğrenilmiş rengiyle aranır (`renk.py`). İkisi de olmazsa iz kısa bir süre tahmini konumunda gösterilir.

Topa vuruş algılama ve balistik düşüş noktası tahmini de var (`balistik.py`): çıkış hızı, açılar, uçuş süresi ve düşüş noktası raporlanır.

## Kurulum

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

YOLO ağırlığı (`yolo11s.pt`) ilk çalıştırmada ultralytics tarafından otomatik indirilir.

**USB ZED kalibrasyonu:** Kameranın altındaki seri numarasıyla `https://calib.stereolabs.com/?SN=<seri>` adresinden `SN<seri>.conf` dosyasını indirip `kalibrasyon/` klasörüne koy. Depoda SN15144 için dosya hazır. Açılışta program iki gözün dikey hizasını ölçer ve kalan farkı `kalibrasyon/SN<seri>_<çözünürlük>_hiza.json` dosyasına kaydeder.

## Kullanım

**Masaüstü arayüzü (Mac, USB ZED):**

```bash
python nesne_takip.py --kaynak uvc --arayuz
```

- **Tıkla-seç:** Videodaki bir nesneye tıkla; hedef kartı, grafik ve takip oturumu o nesneye kilitlenir. `Esc` ya da sağ tık seçimi bırakır.
- **Canlı grafik:** Seçili nesnenin son 30 saniyedeki mesafesi ve hızı.
- **Takip oturumu:** Belirli bir süre ya da durdurana kadar izler. Sonunda görünür süre, alınan yol, ortalama/en yakın/en uzak mesafe, ortalama/en yüksek hız ve kayıp sayısını raporlar.
- **Mesafe testi:** Nesneyi bilinen mesafelere koyup ölç; program kalibrasyon katsayısı önerir.
- **Ayarlar:** "Kaydet" ile `arayuz_ayarlari.json` dosyasına yazılır ve bir sonraki açılışta yüklenir.
- **Kamera sağlığı:** Yanlış çözünürlük, düşük FPS, bozuk kare, yavaş işleme ya da görüntünün donması ekranda uyarı olarak çıkar.

**Komut satırı örnekleri:**

```bash
python nesne_takip.py --kaynak uvc                         # OpenCV penceresiyle
python nesne_takip.py --kaynak uvc --hedef bottle          # hedef sınıf: şişe
python nesne_takip.py --kaynak uvc --kalibre 1.0           # 1 m'deki nesneyle katsayı ölç
python nesne_takip.py --kaynak uvc --kayit olcum.csv       # ölçümleri CSV'ye yaz
python nesne_takip.py --kaynak uvc --profil                # aşama süreleri (ms)
python nesne_takip.py --ayar ESLESME_ESIGI=0.6             # config.py değerini ez
```

`--ayar AD=DEGER` ile `config.py`'deki herhangi bir değer dosyayı değiştirmeden ezilebilir. Tüm seçenekler için `python nesne_takip.py --help`.

**Diğer kaynaklar:**
- **ZED X + Jetson Orin** (`--kaynak zedx_sdk`, varsayılan): ZED SDK ve `pyzed` gerekir. `--derinlik sdk` ile SDK'nın derinlik haritası kullanılabilir. TensorRT motoru için `python trt_donustur.py`.
- **Kayıt:** `--svo-oku` / `--svo-yaz` (ZED SVO), `--sbs-yaz` (Mac'te oynatmak için MP4 + JSON).
- **Tarayıcıdan izleme:** `--yayin 8080 --ekransiz`, sonra `http://<ip>:8080` adresini aç. Şifre yok; yalnızca güvendiğin yerel ağda kullan.

**Tuşlar (OpenCV penceresi):** `q` çıkış · `boşluk` duraklat/devam (`n` bir kare ilerletir) · `r` sıfırla

**USB bağlantısı:** Dock ya da hub üzerinden kamera düşük çözünürlüğe ve düşük FPS'e düşebilir, bozuk kare artar. Kamerayı doğrudan bilgisayarın USB 3 portuna tak.

## Dosyalar

| Dosya | İçerik |
|---|---|
| `nesne_takip.py` | ana döngü, komut satırı, komutlar, kayıt |
| `kamera.py`, `rektifiye.py` | görüntü edinme, bozuk kare, rektifikasyon, göz hizası |
| `mesafe.py` | şablon eşleştirme, alt-piksel disparity, düzeltme modeli, 3B konum |
| `kalman.py`, `takip.py` | Kalman filtresi, iz, eşleştirme, gösterilen hız |
| `balistik.py`, `renk.py`, `parlaklik.py` | balistik, renkle arama, karanlıkta parlaklık |
| `oturum.py`, `mesafe_testi.py` | takip oturumu, mesafe testi |
| `arayuz.py`, `masaustu.py` | arayüz köprüsü, ayar doğrulama ve kaydı, Qt penceresi |
| `ekran.py`, `yayin.py`, `anlik.py`, `profil.py` | çizim, tarayıcı yayını, anlık görüntü, süre ölçümü |
| `config.py` | bütün parametreler |
| `tests/` | birim testleri ve sahte ZED ile uçtan uca testler |

## Testler

Testler kamera gerektirmez:

```bash
QT_QPA_PLATFORM=offscreen python -m pytest tests -q
```

80 test var. Birim testleri stereo eşleştirmeyi, düzeltme modelini, Kalman filtresini, eşleştirmeyi, hız sınırını, oturumu, ayar dosyasını ve arayüz panellerini kapsar. Uçtan uca testlerde `tests/sahte_zed/pyzed` gerçek SDK'yı taklit eder: gerçek YOLO, sahte kameradan gelen bir sahneyi işler.

## Sınırlar

- **Uzak mesafe:** 3 m ötesi doğrulanmadı. Düzeltme modeli ≈ 6 m'de doyar.
- **Mesafe hatası uzaklığın karesiyle büyür.** Uzakta küçük hızlar gürültüden ayırt edilemez.
- **Desensiz yüzeyler:** Düz duvar ve ekranlarda stereo eşleşmesi tutmaz.
- **Karanlık:** YOLO karanlıkta zayıflar.
