"""İz yönetimi, yerçekimi hizalama ve vuruş analizi.

Koordinatlar kamera çerçevesinde: X sağ, Y aşağı, Z ileri (kameradan uzağa).
"Dünya" çerçevesi aynı eksen düzeni ama Y gerçek yerçekimi yönüne hizalı
(kamera eğik dursa da "yukarı" gerçekten yukarı olur).
"""
import copy
import math
from collections import deque

import numpy as np

import config as cfg
from balistik import G, suruklenme_katsayisi, ucus_analizi
from kalman import Kalman3B
from renk import RenkModeli

ASAGI = np.array([0.0, 1.0, 0.0])


def hizalama_matrisi(yukari):
    """Kamera çerçevesindeki 'yukarı' birim vektörünü (0,-1,0)'a döndüren R."""
    a = np.asarray(yukari, float)
    a = a / np.linalg.norm(a)
    b = -ASAGI
    v = np.cross(a, b)
    c = float(a @ b)
    if c < -0.999:  # ters dönmüş kamera, anlamlı hizalama yok
        return np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def egimden_yukari(egim_derece):
    """Kamera aşağı doğru egim_derece eğikse kamera çerçevesindeki 'yukarı' vektörü."""
    t = math.radians(egim_derece)
    return np.array([0.0, -math.cos(t), -math.sin(t)])


def yon_metni(v):
    """Dünya çerçevesindeki hız vektörünü okunur yöne çevirir."""
    n = float(np.linalg.norm(v))
    if n < cfg.HAREKETSIZ_ESIK:
        return "duruyor"
    e = 0.35 * n  # toplam hızın en az %35'i olan bileşenler yazılır
    parcalar = []
    if v[2] < -e:
        parcalar.append("yaklasiyor")
    elif v[2] > e:
        parcalar.append("uzaklasiyor")
    if v[0] > e:
        parcalar.append("saga")
    elif v[0] < -e:
        parcalar.append("sola")
    if v[1] < -e:
        parcalar.append("yukari")
    elif v[1] > e:
        parcalar.append("asagi")
    return ", ".join(parcalar)


def acilar(v):
    """Dünya çerçevesindeki hızdan (yükseliş°, yatay°).
    Yükseliş: yere paralel 0, yukarı +. Yatay: kameradan dümdüz uzağa 0, sağa +, kameraya doğru ±180."""
    yatay_hiz = math.hypot(v[0], v[2])
    return math.degrees(math.atan2(-v[1], yatay_hiz)), math.degrees(math.atan2(v[0], v[2]))



def acma_esigi(sinif):
    """Yeni iz açma güveni: hedef sınıfta düşük (uzak/bulanık teneke-top kaçmasın),
    diğerlerinde yüksek (ekranda gereksiz yanlış tespit olmasın)."""
    return cfg.GUVEN if sinif in cfg.HEDEF_SINIFLARI else cfg.DIGER_GUVEN


def esdeger(a, b):
    """Aynı nesne sayılan sınıflar: YOLO teneke için kareden kareye bottle/cup değiştirir."""
    return a == b or any(a in g and b in g for g in cfg.ESDEGER_SINIFLAR)

class Iz:
    """Bir nesnenin zaman içindeki 3B durumu."""

    def __init__(self, sinif, konum, t):
        self.sinif = sinif
        self.kf = Kalman3B(konum, t, cfg.IVME_GURULTUSU)
        # Ekrana/terminale yazılan hız için yumuşak filtre (bkz. gorunen_hiz). Takip,
        # vuruş ve uçuş hızlı filtreyle (kf) yapılır; bu yalnız gösterim içindir.
        self.kf_gor = Kalman3B(konum, t, cfg.GORUNEN_IVME_GURULTUSU)
        self._gor_sapma = 0
        self._saglam = (None, None)   # (son ham ölçüm zamanı, sağlam hız) önbelleği
        self.son_gorulme = t
        self.son_olcum = np.asarray(konum, float)
        self.maks_hiz = 0.0
        self.olcum_sayisi = 1
        self.reddedilen = []                    # art arda reddedilen (konum, t)
        self.gecmis = deque(maxlen=90)          # (t, konum) — ekranda kuyruk çizmek için
        self.hiz_gecmisi = deque(maxlen=120)    # (t, hız) — vuruş tespiti için
        self.vurus_t = None                     # vuruş başladıysa zamanı
        self.vurus_hizlari = []                 # vuruş sonrası toplanan hız vektörleri
        self.vurus_konum = None
        self.vurus_t0 = None                    # son durgun an (vuruş bu kareden hemen sonra)
        self.ham = deque(maxlen=400)            # (t, konum, sigma) — Kalman'dan geçmemiş ölçümler
        self.ucus_bitis_t = None                # havadaysa tahmini iniş anı (Kalman'da yerçekimi açık)
        self.bekleyen_inis = None               # tahmini iniş: gerçekleşince ölçülüp karşılaştırılır
        self.son_vurus_t = -1e9
        self.son_vurus = None
        self.boyut_m = None                     # gerçek çap/genişlik (m), kutudan
        self.kalinlik_m = None                  # kutunun kısa kenarı (m): eşleştirmede boyut kontrolü
        self.renk = RenkModeli()                # YOLO kaçırınca renkle bulmak için
        self.kaynak = "yolo"                    # son ölçüm nereden: "yolo" | "renk"
        self.son_yolo_t = t

    @property
    def hazir(self):
        """İlk birkaç ölçümde hız henüz oturmadı, gösterme."""
        return self.olcum_sayisi >= 4

    def guncelle(self, konum, t, sigma):
        self.son_gorulme = t
        self.son_olcum = np.asarray(konum, float)
        self.ham.append((t, self.son_olcum, np.asarray(sigma, float)))
        if self.kf.guncelle(konum, t, sigma):
            self.reddedilen.clear()
            self._gor_guncelle(konum, t, sigma)
        else:
            self.reddedilen.append((konum, t))
            if len(self.reddedilen) < 2:
                return
            # Art arda 2 sapma: tek seferlik hatalı eşleşme değil, gerçek ani hareket
            # (ör. topa vuruldu). İzi son iki ölçümden gelen hızla yeniden başlat.
            (k1, t1), (k2, t2) = self.reddedilen[-2:]
            v = (k2 - k1) / max(1e-3, t2 - t1)
            if np.linalg.norm(v) > cfg.MAKS_HIZ:  # fiziksel olarak imkansız: çöp eşleşme
                self.reddedilen.pop(0)
                return
            ivme = self.kf.ivme
            self.kf = Kalman3B(k2, t2, cfg.IVME_GURULTUSU)
            self.kf.x[3:] = v
            self.kf.ivme = ivme
            self.reddedilen.clear()
            self.olcum_sayisi = 2
            self._gor_esitle()
        self.olcum_sayisi += 1
        self.gecmis.append((t, self.kf.konum.copy()))
        if self.hazir:
            self.maks_hiz = max(self.maks_hiz, float(np.linalg.norm(self.gorunen_hiz)))

    def _gor_esitle(self):
        self.kf_gor = copy.deepcopy(self.kf)
        self.kf_gor.q = cfg.GORUNEN_IVME_GURULTUSU ** 2
        self.kf_gor.ivme = np.zeros(3)
        self._gor_sapma = 0

    def _gor_guncelle(self, konum, t, sigma):
        """Yumuşak filtre (düşük ivme gürültüsü): duran nesnede stereo/kutu titremesini
        hız diye göstermez. Gerçek hareket başlayınca ölçümler kapısının dışına düşer;
        art arda GORUNEN_ESITLE_SAYISI kez olursa hızlı filtrenin durumuna eşitlenir —
        yürüyüş/vuruş ~1 karede görünür. Ölçülen (USB ZED 2K, sabit nesne): hızlı filtre
        ort. 0.25-0.43 m/s oynuyordu, bu 0.04-0.07.
        Ayrıca bkz. gorunen_hiz: sağlam (aykırıya dayanıklı) hız sınırı."""
        if self.kf_gor.guncelle(konum, t, sigma, kapi=cfg.GORUNEN_KAPI):
            self._gor_sapma = 0
            return
        self._gor_sapma += 1
        if self._gor_sapma >= cfg.GORUNEN_ESITLE_SAYISI:
            self._gor_esitle()

    def saglam_hiz(self):
        """Son SAGLAM_HIZ_ORNEK ham ölçümden (en fazla 1 s) Theil–Sen hızı (eksen başına ikili
        eğimlerin medyanı). Tek tük hatalı stereo ölçümü bunu oynatmaz; gerçek hareket
        çiftlerin çoğunu etkilediği için hemen yükselir. Yetersiz ölçümde None."""
        if not self.ham:
            return None
        t_son = self.ham[-1][0]
        if self._saglam[0] == t_son:
            return self._saglam[1]
        n = [(tt, k) for tt, k, _ in list(self.ham)[-cfg.SAGLAM_HIZ_ORNEK:] if t_son - tt <= 1.0]
        v = None
        if len(n) >= 4:
            egimler = [(k2 - k1) / (t2 - t1) for i, (t1, k1) in enumerate(n) for t2, k2 in n[i + 1:]
                       if t2 - t1 > 0.02]
            if len(egimler) >= 3:
                v = np.median(np.array(egimler), axis=0)
        self._saglam = (t_son, v)
        return v

    @property
    def gorunen_hiz(self):
        """Gösterilecek hız vektörü (kamera çerçevesi). Uçuşta hızlı filtre (yerçekimli);
        GORUNEN_OLU_BOLGE altı 0 — duran nesnede sayı oynamasın.
        Uçmuyorsa sağlam hızla sınırlanır: canlıda 0.78 m'de duran tüp art arda 0.849,
        0.824 ölçülüp 0.78'e döndü, yumuşak filtre hızlı filtreye eşitlenip 3 m/s gösterdi."""
        if self.ucus_bitis_t:
            v = self.kf.hiz
        else:
            v = self.kf_gor.hiz
            s = self.saglam_hiz()
            if s is not None:
                tavan = cfg.SAGLAM_HIZ_PAYI * float(np.linalg.norm(s)) + cfg.GORUNEN_OLU_BOLGE
                n = float(np.linalg.norm(v))
                if n > tavan:
                    v = v * (tavan / n)
        return np.zeros(3) if np.linalg.norm(v) < cfg.GORUNEN_OLU_BOLGE else v


class Takipci:
    """YOLO tespitlerini 3B izlere bağlar.

    Eşleştirme 2B kutu örtüşmesiyle (ByteTrack gibi) değil, her izin Kalman ile
    tahmin edilen 3B konumuna uzaklıkla yapılır: vurulan top kareden kareye kutusu
    kadar yer değiştirse bile hızı bilindiği için doğru ize bağlanır."""

    def __init__(self, yukari=None):
        self.izler = {}
        self.sonraki_id = 1
        self.reddedilen_vurus = 0   # tetiklenip doğrulanmayan (sahte) vuruş sayısı
        self.bu_kare = set()
        self.yukari = None
        self.R = np.eye(3)
        if yukari is not None:
            self.yukari_guncelle(yukari, alfa=1.0)

    # --- yerçekimi ---
    def yukari_guncelle(self, yukari, alfa=0.05):
        """IMU'dan gelen 'yukarı' vektörünü yumuşatarak hizalamayı günceller."""
        y = np.asarray(yukari, float)
        n = np.linalg.norm(y)
        if n < 1e-6:
            return
        y = y / n
        if y[1] > 0:  # SDK işaret kuralı ne olursa olsun: kamera dik duruyorsa yukarı = -Y
            y = -y
        self.yukari = y if self.yukari is None else (1 - alfa) * self.yukari + alfa * y
        self.R = hizalama_matrisi(self.yukari)

    def dunya(self, v):
        return self.R @ v

    def egim(self):
        """(öne eğim°, yana yatma°) — kurulumu kontrol etmek için."""
        if self.yukari is None:
            return None
        u = self.yukari
        return (math.degrees(math.atan2(-u[2], -u[1])), math.degrees(math.atan2(u[0], -u[1])))

    # --- kare akışı ---
    def kare_basla(self):
        self.bu_kare = set()

    def olcum(self, iz_id, sinif, konum, t, sigma, boyut_m=None, kaynak="yolo", kalinlik_m=None):
        iz = self._olcum(iz_id, sinif, konum, t, sigma)
        if kalinlik_m and kaynak == "yolo":
            iz.kalinlik_m = kalinlik_m if iz.kalinlik_m is None else 0.8 * iz.kalinlik_m + 0.2 * kalinlik_m
        iz.kaynak = kaynak
        if kaynak in ("yolo", "kirpma"):
            iz.son_yolo_t = t
        # Boyutu sadece YOLO'dan ve nesne yavaşken öğren (bulanık kutu şişkin olur)
        if boyut_m and kaynak == "yolo" and np.linalg.norm(iz.kf.hiz) < cfg.RENK_OGRENME_MAKS_HIZ:
            iz.boyut_m = boyut_m if iz.boyut_m is None else 0.9 * iz.boyut_m + 0.1 * boyut_m
        return iz

    def eslestir(self, adaylar, t, yeni_iz=True):
        """Bu karenin tespitlerini izlere atar.

        adaylar: [(sinif, konum_3b, guven, sigma_3b[, kalinlik_m]), ...]
        Dönüş: her aday için iz kimliği; düşük güvenli ve hiçbir ize uymayan aday için None.

        Kapı: tahmin edilen konuma ESLESME_KAPI + (en yüksek hızla boşlukta gidilebilecek yol)
        + 3σ ölçüm belirsizliği (uzaktaki nesnede stereo derinliği metrelerce oynayabilir).
        Çakışmada en yakın çift önce bağlanır (açgözlü atama).
        Boyut: kalınlığı izinkinden IZ_BOYUT_ORANI kattan fazla farklı tespit o ize bağlanmaz
        (yan yana kavanoz ve top birbirinin izini kapmasın).
        Uzun boşlukta (TAHMIN_SURESI üstü) tahmin, eski hızla uzaklaşmayan tahmini_konum'dur.
        Güveni GUVEN altındaki tespit yeni iz açamaz, sadece var olan izi sürdürür —
        bulanık hızlı topun düşük güvenli tespitleri böylece boşa gitmez."""
        ciftler = []
        for i, aday in enumerate(adaylar):
            sinif, konum, _, sigma = aday[:4]
            kalinlik = aday[4] if len(aday) > 4 else None
            belirsizlik = 3 * float(np.linalg.norm(sigma))
            for k, iz in self.izler.items():
                if not esdeger(iz.sinif, sinif) or k in self.bu_kare:
                    continue
                if kalinlik and iz.kalinlik_m:
                    oran = max(kalinlik, iz.kalinlik_m) / max(min(kalinlik, iz.kalinlik_m), 1e-6)
                    if oran > cfg.IZ_BOYUT_ORANI:
                        continue
                bosluk = max(t - iz.son_gorulme, 1e-3)
                kapi = (cfg.ESLESME_KAPI + min(cfg.MAKS_HIZ * bosluk, cfg.ESLESME_KAPI_MAKS)
                        + belirsizlik)
                tahmin = (self.tahmini_konum(iz, t) if bosluk > cfg.TAHMIN_SURESI
                          else iz.kf.tahmin_konum(t))
                d = float(np.linalg.norm(np.asarray(konum) - tahmin))
                if d <= kapi:
                    ciftler.append((d, i, k))
        ciftler.sort()
        sonuc = [None] * len(adaylar)
        kullanilan = set()
        for _, i, k in ciftler:
            if sonuc[i] is None and k not in kullanilan:
                sonuc[i] = k
                kullanilan.add(k)
        for i, aday in enumerate(adaylar):
            guven = aday[2]
            if sonuc[i] is None and yeni_iz and guven >= acma_esigi(adaylar[i][0]):
                sonuc[i] = self.sonraki_id
                self.sonraki_id += 1
        return sonuc

    def _olcum(self, iz_id, sinif, konum, t, sigma):
        iz = self.izler.get(iz_id)
        if iz is None:
            iz = self.izler[iz_id] = Iz(sinif, konum, t)
            self.sonraki_id = max(self.sonraki_id, iz_id + 1)
        else:
            iz.guncelle(konum, t, sigma)
        self.bu_kare.add(iz_id)
        self._vurus_izle(iz, t)
        return iz

    def _vurus_izle(self, iz, t):
        if not cfg.VURUS_ANALIZI:
            return
        if cfg.VURUS_SINIFLARI is not None and iz.sinif not in cfg.VURUS_SINIFLARI:
            return  # insan/TV kutusu titremesi sahte vuruş üretmesin
        hiz = float(np.linalg.norm(iz.kf.hiz))
        if iz.vurus_t is not None:
            iz.vurus_hizlari.append(iz.kf.hiz.copy())
            return
        onceki = [h for tt, h in iz.hiz_gecmisi if t - cfg.VURUS_PENCERE <= tt < t]
        if (hiz >= cfg.VURUS_MIN_HIZ and onceki and min(onceki) <= cfg.VURUS_ONCESI_MAKS_HIZ
                and t - iz.son_vurus_t > cfg.VURUS_BEKLEME):
            iz.vurus_t = t
            # Vuruş noktası: nesnenin son durgun olduğu andaki konumu
            t_durgun = max(tt for tt, h in iz.hiz_gecmisi
                           if t - cfg.VURUS_PENCERE <= tt < t and h <= cfg.VURUS_ONCESI_MAKS_HIZ)
            iz.vurus_konum = next((p for tt, p in reversed(iz.gecmis) if tt <= t_durgun),
                                  iz.kf.konum).copy()
            iz.vurus_t0 = t_durgun
            iz.vurus_hizlari = [iz.kf.hiz.copy()]
        elif iz.hazir:
            iz.hiz_gecmisi.append((t, hiz))

    def kare_bitir(self, t):
        """Süresi dolan vuruş ölçümlerini sonuçlandırır, inişleri ölçer, eski izleri siler.
        Dönüş: bu karede tamamlanan olaylar ("tur": "vurus" | "inis")."""
        olaylar = []
        for k, iz in list(self.izler.items()):
            if iz.vurus_t is not None and t - iz.vurus_t >= cfg.VURUS_OLCUM_SURESI:
                n = sum(1 for o in iz.ham if iz.vurus_t0 < o[0] <= t)
                if n >= cfg.VURUS_MIN_OLCUM or t - iz.vurus_t >= cfg.VURUS_OLCUM_MAKS:
                    olay = self._vurus_sonuclandir(k, iz, t)
                    if olay is not None:
                        olaylar.append(olay)
            if iz.ucus_bitis_t is not None and t > iz.ucus_bitis_t:
                iz.kf.ivme = np.zeros(3)   # yere indi: zemin yerçekimini taşır
                iz.ucus_bitis_t = None
            if iz.bekleyen_inis and t > iz.bekleyen_inis["t_tahmin"] + cfg.INIS_PENCERE:
                olaylar.append(self._inis_olc(k, iz))
            if t - iz.son_gorulme > max(cfg.IZ_ZAMAN_ASIMI, cfg.GORUNMEZ_TUTMA_SURESI + 0.5):
                if iz.bekleyen_inis:   # iz silinmeden önce eldekiyle iniş ölçülsün
                    olaylar.append(self._inis_olc(k, iz))
                del self.izler[k]
        return olaylar

    def firlatma_hizi(self, orneklar, t0):
        """Vuruş sonrası ham ölçümlere balistik eğri oturtur (ağırlıklı en küçük kareler):
            x(τ) = x0 + vx·τ,  z(τ) = z0 + vz·τ,  y(τ) = y0 + vy·τ + ½·g·τ²   (τ = t - t0)
        Kalman hızının medyanından farkı: yerçekiminin ilk 0.1 s'de topu yavaşlatması ve
        filtre gecikmesi sonucu bozmaz; v0 tam temas anındaki hızdır.
        Top havalanmıyorsa (yuvarlanıyor) zemin yerçekimini dengeler, g terimi kullanılmaz.
        Dönüş: (v0 dünya, havada_mi, artik) ya da yeterli ölçüm yoksa None. artik: uyumdan
        sapmaların σ cinsinden karekök ortalaması — gerçek vuruşta ~1-3, kutu bir anlığına
        yandaki nesneye kayıp geri dönünce 10+."""
        if len(orneklar) < 3:
            return None
        tau = np.array([t - t0 for t, _, _ in orneklar])
        P = np.array([self.dunya(p) for _, p, _ in orneklar])
        S = np.array([np.abs(self.R) @ s for _, _, s in orneklar])
        v0 = np.empty(3)
        katsayi = []
        for i in range(3):
            katsayi.append(np.polyfit(tau, P[:, i], 1, w=1 / S[:, i]))
            v0[i] = katsayi[i][0]
        havada = v0[1] < -cfg.HAVALANMA_HIZI  # Y aşağı: negatif = yukarı gidiyor
        hedef = P.copy()
        if havada:
            hedef[:, 1] = P[:, 1] - 0.5 * G * tau ** 2
            katsayi[1] = np.polyfit(tau, hedef[:, 1], 1, w=1 / S[:, 1])
            v0[1] = katsayi[1][0]
        sapma = np.stack([(hedef[:, i] - np.polyval(katsayi[i], tau)) / S[:, i] for i in range(3)], 1)
        return v0, havada, float(np.sqrt(np.mean(sapma ** 2)))

    def _vurus_sonuclandir(self, iz_id, iz, bitis):
        """Tetiklenen vuruşu ham ölçümlerle doğrular ve olayı üretir; doğrulanmazsa None.

        Tetik hızlı Kalman'a bakar; YOLO kutusu 1-2 kare yandaki nesneye kayıp geri dönünce
        (canlıda 3-4 m'deki tenekede) filtre "ani hareket" sanıp yüksek hızla yeniden başlar.
        Kaymada nesne başladığı yere geri döner (ya bu izin son ölçümü, ya da orada açılan
        başka bir iz); gerçek vuruşta dönmez. Ayrıca ölçümler düzgün uçuşa oturmalı (artık
        küçük) ve çıkış hızı VURUS_ONAY_MIN_HIZ'ı geçmeli. 10 FPS'te hızlı top yalnız 2 karede
        görünebildiği için 2 ölçüm de kabul edilir (o zaman Kalman hızı kullanılır)."""
        orneklar = [o for o in iz.ham if iz.vurus_t0 < o[0] <= bitis]
        uyum = self.firlatma_hizi(orneklar, iz.vurus_t0)
        if uyum is not None:
            v, yontem = uyum[0], ("balistik" if uyum[1] else "dogrusal")
        elif orneklar:
            v, yontem = self.dunya(np.median(np.array(iz.vurus_hizlari), axis=0)), "kalman"
        if (len(orneklar) < 2 or self._geri_dondu(iz_id, iz, orneklar)
                or (uyum is not None and uyum[2] > cfg.VURUS_MAKS_ARTIK)
                or np.linalg.norm(v) < cfg.VURUS_ONAY_MIN_HIZ):
            iz.son_vurus_t, iz.vurus_t, iz.vurus_hizlari = iz.vurus_t, None, []
            self.reddedilen_vurus += 1
            return None
        hiz = float(np.linalg.norm(v))
        yukselis, yatay = acilar(v)
        olay = {
            "zaman": iz.vurus_t, "id": iz_id, "sinif": iz.sinif,
            "hiz_ms": hiz, "hiz_kmh": hiz * 3.6,
            "yukselis_derece": yukselis, "yatay_derece": yatay,
            "mesafe_m": float(np.linalg.norm(iz.vurus_konum)),
            "yon": yon_metni(v), "olcum_sayisi": len(orneklar), "yontem": yontem,
        }
        olay["tur"] = "vurus"
        if iz.sinif in cfg.BALISTIK_SINIFLARI:
            olay.update(self._yorunge(iz, v))
            if yontem == "balistik":
                self._ucus_baslat(iz, v, olay)
        iz.son_vurus = olay
        iz.son_vurus_t = iz.vurus_t
        iz.vurus_t = None
        iz.vurus_hizlari = []
        return olay

    def _geri_dondu(self, iz_id, iz, orneklar):
        """Nesne vuruş noktasına geri mi döndü? (YOLO kutusu bir anlığına yandaki nesneye
        kaydı.) Bu izin son ölçümü ya da vuruştan sonra görülen aynı sınıftan başka bir iz
        vuruş noktasının yakınındaysa evet."""
        _, son, sigma = orneklar[-1]
        yaricap = max(cfg.VURUS_GERI_DONUS_M, 3 * float(np.linalg.norm(sigma)))
        if np.linalg.norm(son - iz.vurus_konum) < yaricap:
            return True
        return any(k != iz_id and esdeger(d.sinif, iz.sinif) and d.son_gorulme > iz.vurus_t0
                   and np.linalg.norm(d.son_olcum - iz.vurus_konum) < yaricap
                   for k, d in self.izler.items())

    def _ucus_baslat(self, iz, v0_dunya, olay):
        """Top havada: Kalman'a yerçekimini ver ve hızını balistik uyumdan güncelle.
        Böylece tahmini konum (eşleştirme, kırpma, renk araması) kavisi takip eder."""
        g_dunya = np.array([0.0, G, 0.0])
        iz.kf.ivme = self.R.T @ g_dunya
        iz.kf.x[3:] = self.R.T @ (v0_dunya + g_dunya * (iz.kf.t - iz.vurus_t0))
        sure = olay.get("ucus_suresi_s")
        iz.ucus_bitis_t = iz.vurus_t0 + (sure if sure else 3.0)
        if sure and olay.get("inis_noktasi") is not None:
            iz.bekleyen_inis = {
                "t_tahmin": iz.vurus_t0 + sure, "p0": self.dunya(iz.vurus_konum),
                "zemin_merkez": olay["_zemin_merkez"], "tahmin_m": olay["inis_mesafesi_m"],
                "tahmin_sure": sure, "t0": iz.vurus_t0,
            }

    def _inis_olc(self, iz_id, iz):
        """Topun gerçekte nereye indiğini ölçer (tahminle karşılaştırmak için).

        Uzakta stereo derinliği tek karede ~0.3 m oynar; tek ölçüme güvenilmez.
        1) Zemine değdiği ilk ölçümü bul (yüksekliği zemine tolerans kadar yakın).
        2) Ondan önceki alçalma (≤0.4 s) ölçümlerine balistik eğri oturt, zeminle kesiştir.
        3) Alçalma ölçümü azsa zemindeki ilk ölçümlerin medyanını al."""
        b = iz.bekleyen_inis
        iz.bekleyen_inis = None
        zm = b["zemin_merkez"]
        orn = [(t, self.dunya(p), np.abs(self.R) @ s) for t, p, s in iz.ham
               if b["t_tahmin"] - 2 * cfg.INIS_PENCERE <= t <= b["t_tahmin"] + cfg.INIS_PENCERE]
        olay = {"tur": "inis", "id": iz_id, "sinif": iz.sinif, "zaman": b["t_tahmin"],
                "tahmini_inis_m": b["tahmin_m"], "tahmini_sure_s": b["tahmin_sure"],
                "olculen_inis_m": None, "olculen_sure_s": None, "hata_m": None}
        yerde = [o for o in orn
                 if o[1][1] >= zm - cfg.INIS_YUKSEKLIK_TOLERANSI - 3 * o[2][1]]
        if not yerde:
            return olay   # top yere inerken görülmedi
        t_deg = yerde[0][0]
        alcalma = [o for o in orn if t_deg - 0.4 <= o[0] < t_deg and o[1][1] < zm - 0.05]
        nokta = sure = None
        if len(alcalma) >= 4:
            tau = np.array([o[0] - t_deg for o in alcalma])
            P = np.array([o[1] for o in alcalma])
            S = np.array([o[2] for o in alcalma])
            ax, bx = np.polyfit(tau, P[:, 0], 1, w=1 / S[:, 0])
            az, bz = np.polyfit(tau, P[:, 2], 1, w=1 / S[:, 2])
            ay, by = np.polyfit(tau, P[:, 1] - 0.5 * G * tau ** 2, 1, w=1 / S[:, 1])
            # y(τ) = by + ay·τ + ½Gτ² = zm  ->  inişe en yakın kök
            kokler = np.roots([0.5 * G, ay, by - zm])
            kokler = kokler[np.isreal(kokler)].real
            if kokler.size:
                k = kokler[np.argmin(np.abs(kokler))]
                if abs(k) < 0.3:
                    nokta = (bx + ax * k, bz + az * k)
                    sure = t_deg + k - b["t0"]
        if nokta is None:
            ilk = np.array([o[1] for o in yerde[:5]])
            nokta = (float(np.median(ilk[:, 0])), float(np.median(ilk[:, 2])))
            sure = t_deg - b["t0"]
        olculen = float(math.hypot(nokta[0] - b["p0"][0], nokta[1] - b["p0"][2]))
        olay.update(olculen_inis_m=olculen, olculen_sure_s=float(sure),
                    hata_m=b["tahmin_m"] - olculen)
        return olay

    def _yorunge(self, iz, v_dunya):
        """Düşüş noktası, uçuş süresi, tepe yüksekliği. Zemin: ayardaki kamera
        yüksekliği ya da vuruştan önce yerde duran topun alt noktası."""
        p0 = self.dunya(iz.vurus_konum)
        if cfg.KAMERA_YUKSEKLIK is not None:
            zemin = cfg.KAMERA_YUKSEKLIK
            cap = iz.boyut_m or cfg.TOP_CAP
            zemin_merkez = zemin - cap / 2        # topun merkezi zeminden yarıçap kadar yukarıda
        elif iz.boyut_m:
            zemin_merkez = p0[1]                  # top yerde duruyordu: merkezi zaten o seviyede
            zemin = p0[1] + iz.boyut_m / 2
        else:
            return {}
        k = suruklenme_katsayisi(cfg.TOP_CAP, cfg.TOP_KUTLE, cfg.TOP_CD) if cfg.HAVA_DIRENCI else 0.0
        u = ucus_analizi(p0, v_dunya, zemin_merkez, k)
        tepe = None if u["tepe_m"] is None else u["tepe_m"] + (zemin - zemin_merkez)
        return {"kamera_yuksekligi_m": float(zemin), "_zemin_merkez": float(zemin_merkez),
                "ucus_suresi_s": u["ucus_suresi_s"],
                "inis_mesafesi_m": u["inis_mesafesi_m"], "tepe_m": tepe,
                "yorunge": u["noktalar"], "inis_noktasi": u["inis_noktasi"]}

    def tahmini_konum(self, iz, t):
        """Görülmeyen izin gösterim konumu. Uzun boşlukta hızlı filtrenin hızıyla
        uzaklaşmasın diye yumuşak filtre kullanılır ve en fazla TAHMIN_SURESI kadar ileri
        gidilir (duran/yavaş nesne olduğu yerde bekler). Uçuştaki top: yerçekimli tahmin."""
        if iz.ucus_bitis_t:
            return iz.kf.tahmin_konum(t)
        dt = min(max(t - iz.son_gorulme, 0.0), cfg.TAHMIN_SURESI)
        return iz.kf_gor.konum + iz.gorunen_hiz * dt

    def kayip_izler(self, t):
        """Bu karede görülmeyen ama kısa süre önce görülen izler (tahminle gösterilir)."""
        return [(k, iz) for k, iz in self.izler.items()
                if k not in self.bu_kare and iz.hazir
                and t - iz.son_gorulme <= (cfg.UCUS_TAHMIN_SURESI if iz.ucus_bitis_t else cfg.TAHMIN_SURESI)]
