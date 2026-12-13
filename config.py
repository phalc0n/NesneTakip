"""NesneTakip ayarları. Komut satırı argümanları bu değerleri ezebilir."""

# --- Kamera ---
ARKA_PLAN_OKUMA = True  # canlıda kamerayı ayrı iş parçacığında tam hızda oku (SVO'ya eksiksiz kayıt)
# "zedx_sdk" : ZED X + ZED SDK (pyzed) — rektifiye görüntü, fx/baseline otomatik (önerilen)
# "zedx_gst" : ZED X, SDK'sız; Jetson'da GStreamer nvarguscamerasrc ile iki sensör ayrı okunur
# "uvc"      : USB ZED/ZED 2 (sol|sağ yan yana tek görüntü) — AtlasIDA'daki eski kurulum
# "mono"     : tek kamera (Mac webcam vb.), mesafe bilinen nesne boyutundan
KAYNAK = "zedx_sdk"
KAMERA = 0              # uvc/mono için kamera indeksi ya da video dosyası yolu
# USB ZED (uvc) modu: (iki gözün toplam genişliği, yükseklik, FPS). None = kameranın varsayılanı.
# Mac'teki USB ZED varsayılanı 2560x720 @15. Hızlı top için (1344, 376, 100) ya da (2560, 720, 60).
# 30 FPS: pozlama uzun, görüntü 100 FPS'ten ~3.5 kat parlak ve renkli (Mac zaten ~20 kare/s işliyor).
# Dock üzerinden 720p kare bozuyor; doğrudan bağlıysa (2560, 720, 30). Aydınlık ortamda hızlı vuruş: (1344, 376, 100)
# 2K @15: göz başına 2208x1242; uzak/küçük nesne (teneke 2.6 m'de ~25x45 px). Dock üzerinden de temiz.
UVC_COZUNURLUK = (4416, 1242, 15)
# USB ZED fabrika kalibrasyonu (lens bükülmesi + göz hizası). None = kalibrasyon/SN*.conf aranır.
# İndir: https://calib.stereolabs.com/?SN=<kameranın altındaki seri no>
ZED_KALIBRASYON = None
UVC_FOCAL_720 = 700.0   # px, USB ZED'in 720p'deki odak uzaklığı; diğer çözünürlüklerde yükseklikle ölçeklenir

# ZED X çözünürlük/FPS. Top gibi hızlı nesne için SVGA@120 iyi, HD1080@60 dengeli.
ZEDX_COZUNURLUK = "HD1080"   # HD1200 | HD1080 | SVGA
ZEDX_FPS = 60
GST_GENISLIK, GST_YUKSEKLIK = 1920, 1080

# Mesafe kaynağı (sadece zedx_sdk'da seçilebilir):
# "disparity" : AtlasIDA yöntemi, kutuyu sağ gözde arar — hafif, Jetson'u yormaz
# "sdk"       : ZED SDK NEURAL derinlik haritası, kutunun ortasının medyanı — daha sağlam, GPU ister
DERINLIK = "disparity"
SDK_DERINLIK_MODU = "NEURAL"   # SDK 5'te NEURAL_LIGHT daha hızlı

# Yerçekimi hizalama: ZED X IMU'su kamera eğimini ölçer, böylece "yukarı" ve vuruş
# yükseliş açısı kamera eğik dursa da doğru çıkar. IMU yoksa KAMERA_EGIM kullanılır.
IMU_HIZALA = True
KAMERA_EGIM = 0.0   # derece, kamera aşağı bakıyorsa +

# --- Stereo (SDK modunda fx ve baseline kameradan okunur, bu değerler ezilir) ---
BASELINE = 0.12             # m, ZED X / ZED 2 iki lens arası
FOCAL_LENGTH = 550.0        # px, tek göz için (AtlasIDA DistValCM.py değeri)
CALIBRATION_FACTOR = 1.0    # gerçek / ölçülen; --kalibre ya da arayüzdeki Mesafe testi ile bul
# USB ZED (conf dosyasıyla rektifiye edilen görüntü) için düzeltme, u = disparity / fx:
#   1/Z = A·u + C + D·u²   ve sonra Z × CALIBRATION_FACTOR   (düzeltmesiz: A = 1/BASELINE, C = D = 0)
# SN15144, 2026-12-13: tüpler 0.53 / 0.78 / 1.03 m (merkez) + kapalı kapı ~2.9 m (kullanıcı: 2.8–3.0)
# noktalarına oturtuldu, hepsinde hata < %1. Düzeltmesiz 1 m'de +%16, 2.9 m'de +%90 ölçüyordu.
# Model u→0'da ~6 m'de doyar: 3 m ötesi DOĞRULANMADI.
CONF_REKT_DUZELTME = (8.3047, 0.16660, -3.0804)
MAKS_DISPARITY = 400        # px, sağ gözde aranacak en büyük kayma
SATIR_TOLERANSI = 4         # px; rektifiye olmayan görüntüde (gst/uvc) 10-20 yap
ESLESME_ESIGI = 0.55        # template matching skoru alt sınırı (0-1)
# Ölçüm gürültüsü modeli (Kalman bunlara göre ölçüme ne kadar güveneceğini seçer)
DISPARITY_GURULTUSU_PX = 0.3   # px; ZED X'te 2 m'de ~1 cm derinlik hatası demek
KUTU_GURULTUSU_PX = 5.0        # px, YOLO kutu merkezinin kareden kareye titremesi (USB ZED 2K'da ölçülen 5-7 px)
MONO_BOYUT_HATASI = 0.05       # mono: kutu boyutu hatası -> mesafenin %5'i

# --- Mono (tek kamera, bilinen nesne boyutuyla mesafe) ---
MONO_FOCAL_LENGTH = 950.0   # px, 1280x720 webcam için kaba değer; --kalibre ile bul
# sınıf adı -> (gerçek boyut metre, hangi kenar: "w", "h", "max")
BILINEN_BOYUT = {
    "sports ball": (0.22, "max"),   # futbol topu ~22 cm; tenis topu 0.067
    "person": (1.70, "h"),
    "bottle": (0.25, "h"),
    "cup": (0.10, "h"),
    "cell phone": (0.15, "max"),
    "chair": (0.90, "h"),
    "laptop": (0.32, "w"),
    "book": (0.22, "max"),
    "mouse": (0.11, "max"),
    "remote": (0.18, "max"),
    "cat": (0.45, "w"),
    "dog": (0.60, "w"),
}

# --- Parlaklık: karanlık görüntüyü yazılımda aydınlatır (sadece parlaklık kanalı, renk korunur) ---
PARLAKLIK_DUZELT = True
PARLAKLIK_HEDEF = 0.40   # görüntünün medyan parlaklığı bu orana (0-1) çekilir; zaten aydınlıksa dokunulmaz

# --- YOLO ---
MODEL = "yolo11s.pt"   # small: Mac MPS 2K/1280 ~71 ms (teneke güveni ~0.44). Daha güvenli ama yavaş: yolo11l.pt (~225 ms)
CIHAZ = None           # None = otomatik (cuda > mps > cpu); elle "cpu", "mps", 0
YARIM_HASSASIYET = True  # fp16 (yalnız mps/cuda + .pt): Mac'te ~%10 hızlı, tespitler aynı
GUVEN = 0.35           # hedef sınıfta yeni iz açmak için gereken tespit güveni
DUSUK_GUVEN = 0.10     # bunun üstündeki hedef tespitleri var olan izi sürdürebilir (bulanık top)
HEDEF_SINIFLARI = ["sports ball"]   # --hedef ile değişir; düşük eşikler yalnız bunlara uygulanır
DIGER_GUVEN = 0.60       # hedef dışı sınıflar (insan, sandalye...): yeni iz için. Yanlış tespitleri
DIGER_DUSUK_GUVEN = 0.40 # (dambıla "backpack", "knife") eler; altındaki tespit hiç kullanılmaz
SINIFLAR = None        # None = hepsi; örn. ["sports ball"]
SINIFSIZ_NMS = True   # aynı nesneye iki sınıf kutusu (teneke: bottle + cup) gelirse biri elensin
# YOLO'nun aynı nesneye kareden kareye verdiği karışık etiketler: bu gruplardaki sınıflar
# aynı nesne sayılır (teneke bottle/cup, top sports ball/apple/orange arasında gidip gelir).
# Hedef sınıflar birbirine eşdeğer SAYILMAZ: top ile şişe hedefken izler aralarında atlıyordu.
ESDEGER_SINIFLAR = [["bottle", "cup", "vase", "wine glass"], ["sports ball", "apple", "orange"]]
GORUNTU_BOYUTU = 1280   # 2K görüntüde küçük nesne için; 640'ta teneke kaybolur

# --- Takip / hız ---
IVME_GURULTUSU = 8.0    # m/s², Kalman süreç gürültüsü; top vuruşu için yüksek tutuldu
IZ_BOYUT_ORANI = 1.6    # tespitin kalınlığı izinkinden bu kat farklıysa o ize bağlanmaz
IZ_ZAMAN_ASIMI = 1.0    # s, bu kadar görünmeyen iz silinir (en az GORUNMEZ_TUTMA_SURESI + 0.5)
GORUNMEZ_TUTMA_SURESI = 1.5   # s; YOLO birkaç kare kaçırınca iz kesilmesin: tahmini konumda
                              # "görülmüyor" diye gösterilir, tekrar görülünce aynı kimlikle sürer
# Gösterilen hız (ekran/terminal/CSV): ayrı yumuşak Kalman, bkz. takip.Iz.gorunen_hiz
GORUNEN_IVME_GURULTUSU = 0.5   # m/s²; düşük = duran nesnede sakin hız
GORUNEN_KAPI = 11.3            # Mahalanobis² (3 serbestlik %99); dışına düşen ölçüm = gerçek hareket
GORUNEN_ESITLE_SAYISI = 2      # art arda bu kadar kapı dışı ölçümde hızlı filtreye eşitlenir
SAGLAM_HIZ_ORNEK = 5           # gösterilen hız, son bu kadar ham ölçümün (en fazla 1 s geriye)
SAGLAM_HIZ_PAYI = 1.5          # Theil–Sen hızının bu katını (+ölü bölge) aşamaz: 2 karelik hatalı
                               # stereo hız sıçratmasın (duran tüpte 3 m/s görülmüştü)
GORUNEN_OLU_BOLGE = 0.10       # m/s, altı 0 gösterilir
HAREKETSIZ_ESIK = 0.25  # m/s, altı "duruyor" sayılır (2 m'de stereo gürültüsü ~0.2 m/s)
ESLESME_KAPI = 0.25      # m, tespit izin tahmini konumuna en fazla bu kadar + aşağıdaki pay uzak olabilir
ESLESME_KAPI_MAKS = 1.0  # m, boşluk büyüdükçe artan payın üst sınırı (MAKS_HIZ × boşluk)
TAHMIN_SURESI = 0.3     # s, tespit kaçan nesne bu süre tahmini konumla gösterilir
MAKS_HIZ = 45.0         # m/s, fiziksel üst sınır (sert şut ~35 m/s); üstü hatalı eşleşme sayılır

# --- Vuruş analizi ---
# Vuruş analizi (vuruş tespiti + çıkış hızı + uçuş/iniş tahmini). Kullanıcı istemedi:
# kapalı. Kod duruyor; True yapınca geri gelir (testler açık çalıştırır, tests/conftest.py).
VURUS_ANALIZI = False
VURUS_MIN_HIZ = 3.0          # m/s, bu hızı aşınca vuruş sayılır
VURUS_ONCESI_MAKS_HIZ = 1.5  # m/s, vuruştan önceki pencerede nesne bundan yavaş olmalı
VURUS_PENCERE = 0.4          # s, "önceki" pencere
VURUS_OLCUM_SURESI = 0.12    # s, vuruş sonrası çıkış hızını bu kadar ölç (medyan)
VURUS_BEKLEME = 1.0          # s, aynı nesnede iki vuruş arası en az süre
VURUS_SINIFLARI = ["sports ball"]  # vuruş sadece bunlarda aranır; None = hepsi
VURUS_MIN_OLCUM = 3          # çıkış hızı için en az bu kadar ölçüm beklenir (düşük FPS'te pencere uzar)
VURUS_ONAY_MIN_HIZ = 2.0     # m/s, ham ölçümlere oturtulan çıkış hızı bunun altındaysa vuruş sayılmaz
VURUS_GERI_DONUS_M = 0.15    # m, nesne vuruş noktasının bu kadar yakınına dönerse kutu kaymasıydı
VURUS_MAKS_ARTIK = 6.0       # σ, ölçümler uçuş eğrisinden bundan çok saparsa (kutu kayması) vuruş sayılmaz
VURUS_OLCUM_MAKS = 0.8       # s, ölçüm penceresi en çok bu kadar uzar; VURUS_MIN_OLCUM'dan az ölçüm varsa vuruş atılır
HAVALANMA_HIZI = 0.5         # m/s, dikey hız bunun üstündeyse top havada sayılır (yerçekimi hesaba katılır)

# --- YOLO kaçırınca renkle takip (AtlasIDA HSV fikri, renk otomatik öğrenilir) ---
RENK_TAKIP = True
RENK_SINIFLARI = ["sports ball"]
RENK_OGRENME_GUVENI = 0.35    # YOLO bu güvenin üstündeyken renk öğrenilir
RENK_OGRENME_MAKS_HIZ = 2.0   # m/s, hızlıyken görüntü bulanık: öğrenme
RENK_MAKS_SURE = 0.5          # s, YOLO görmeden en fazla bu kadar renkle takip et

# --- Yörünge / düşüş noktası (vuruş sonrası) ---
BALISTIK_SINIFLARI = ["sports ball"]
KAMERA_YUKSEKLIK = None   # m, kamera merkezinin yerden yüksekliği; None = vuruştan önce
                          # yerde duran topun konumundan otomatik bulunur
HAVA_DIRENCI = True
TOP_CAP = 0.22            # m  (futbol topu; tenis 0.067, basketbol 0.24)
TOP_KUTLE = 0.43          # kg (futbol topu; tenis 0.058, basketbol 0.62)
TOP_CD = 0.25             # sürüklenme katsayısı

# --- Uçuş / iniş ---
UCUS_TAHMIN_SURESI = 0.8      # s, havadaki top bu kadar görülmese de yerçekimli tahminle aranır
INIS_PENCERE = 0.3            # s, tahmini iniş anının ± bu kadar çevresinde gerçek iniş aranır
INIS_YUKSEKLIK_TOLERANSI = 0.25  # m, top zemine bu kadar yakın görüldüyse "indi" sayılır

# --- Kırpmalı tespit: YOLO tam karede kaçırınca tahmini konumdan kırpıp büyüterek tekrar dener ---
KIRPMA_TAKIP = True
KIRPMA_SINIFLARI = ["sports ball"]
KIRPMA_IMGSZ = 320            # kırpılan parça bu boyuta büyütülür (küçük top 2-4 kat büyür)
KIRPMA_MIN, KIRPMA_MAKS = 96, 480   # px, kırpma kenarı sınırları
TAM_YOLO_ARALIGI = 1          # tam kare YOLO her N karede bir; arada hedef izler kırpmayla (~5 ms), diğerleri
                              # Kalman tahminiyle. 1 = her kare tam YOLO. Yeni nesne en çok N-1 kare geç görülür.
KIRPMA_MAKS_ADET = 4          # bir karede en çok bu kadar kırpma (TensorRT kırpma motorunun batch'i)
KIRPMA_MODEL = None           # None = ana model; ana model .engine ise trt_donustur.py'nin kırpma motoru

# --- Top profilleri: --top ile seçilir (çap m, kütle kg, sürüklenme katsayısı) ---
TOP_PROFILLERI = {
    "futbol": (0.22, 0.43, 0.25),
    "tenis": (0.067, 0.058, 0.55),
    "basketbol": (0.24, 0.62, 0.47),
    "voleybol": (0.21, 0.27, 0.30),
    "hentbol": (0.19, 0.45, 0.40),
    "pinpon": (0.040, 0.0027, 0.50),
    "teneke": (0.066, 0.015, 0.90),   # boş 33 cl kutu; dolu ~0.35 kg
}

# --- Ekran ---
# Pencere ana iş parçacığında, işleme ayrı iş parçacığında: macOS'ta imshow+waitKey
# her kareye ~15 ms ekliyordu (ekran yenilemesini bekliyor). False = eski tek döngü.
EKRAN_AYRI_IS_PARCACIGI = True
