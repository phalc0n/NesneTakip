"""Masaüstü arayüzünün (--arayuz, bkz. masaustu.py) işleme tarafı.

Kopru: işleme iş parçacığı ile Qt penceresi arasında kare, durum ve komut taşır.
Pencere komutları kuyruğa koyar; ana döngü her karenin başında işler (bkz.
nesne_takip._main). Bu modül ayrıca arayüzden değiştirilebilen ayarları doğrular.
"""
import json
import os
import queue
import threading
from pathlib import Path

import cv2

import config as cfg


class Kopru:
    """Yayin ile aynı arayüz (guncelle/kapat): ana döngü onu yayın gibi besler.
    Kare JPEG'e çevrilmez; pencere en yeni kareyi doğrudan alır. 2K kare burada (işleme
    iş parçacığında, INTER_LINEAR ~0.3 ms; INTER_AREA bu oranda 35 ms sürüyordu) pencere boyutuna küçültülür: Qt'nin
    her karede 2K'yı yumuşak ölçeklemesi ana iş parçacığını meşgul edip işlemeyi
    (parlaklık 1.5 -> 16 ms) ve USB okumasını yavaşlatıyordu."""

    def __init__(self, maks_genislik=1280):
        self.maks_genislik = maks_genislik
        self.komutlar = queue.Queue()
        self._kilit = threading.Lock()
        self._kare, self._kare_no, self._durum = None, 0, {}

    def guncelle(self, img=None, durum=None):
        if img is not None and img.shape[1] > self.maks_genislik:
            o = self.maks_genislik / img.shape[1]
            img = cv2.resize(img, None, fx=o, fy=o, interpolation=cv2.INTER_LINEAR)
        with self._kilit:
            if img is not None:
                self._kare, self._kare_no = img, self._kare_no + 1
            if durum is not None:
                self._durum = durum

    def son_kare(self):
        with self._kilit:
            return self._kare_no, self._kare

    def durum(self):
        with self._kilit:
            return self._durum

    def komut(self, komut, /, **ek):
        """Pencereden: komut("ayar", ad="GUVEN", deger=0.4)"""
        self.komutlar.put({"komut": komut, **ek})

    def kapat(self):
        pass


# Arayüzden değiştirilebilen ayarlar: ad -> (tür, en az, en çok | seçenekler, etiket)
AYARLAR = {
    "GUVEN": (float, 0.05, 0.95, "Hedef: yeni iz güveni"),
    "DUSUK_GUVEN": (float, 0.01, 0.90, "Hedef: izi sürdürme güveni"),
    "DIGER_GUVEN": (float, 0.05, 0.95, "Diğer sınıflar: yeni iz güveni"),
    "DIGER_DUSUK_GUVEN": (float, 0.01, 0.95, "Diğer sınıflar: en düşük güven"),
    "GORUNTU_BOYUTU": (int, [640, 960, 1280, 1600], None, "YOLO giriş boyutu"),
    "TAM_YOLO_ARALIGI": (int, 1, 4, "Tam YOLO her N karede"),
    "GORUNEN_OLU_BOLGE": (float, 0.0, 0.5, "Bu hızın altı 0 (m/s)"),
    "GORUNMEZ_TUTMA_SURESI": (float, 0.0, 5.0, "Görülmeyeni tut (s)"),
    "PARLAKLIK_DUZELT": (bool, None, None, "Karanlıkta aydınlat"),
    "KIRPMA_TAKIP": (bool, None, None, "Kaçanı kırpıp yeniden ara"),
    "RENK_TAKIP": (bool, None, None, "Kaçanı renkle ara"),
    "SINIFSIZ_NMS": (bool, None, None, "Üst üste kutuları birleştir"),
}


def ayar_dogrula(ad, deger):
    """Arayüzden gelen değeri türüne çevirip sınırlarını denetler. Dönüş: değer.
    Geçersizse ValueError (mesajı arayüzde gösterilir)."""
    if ad not in AYARLAR:
        raise ValueError(f"bilinmeyen ayar: {ad}")
    tur, a, b, _ = AYARLAR[ad]
    if tur is bool:
        if not isinstance(deger, bool):
            raise ValueError(f"{ad}: açık/kapalı olmalı")
        return deger
    try:
        d = tur(deger)
    except (TypeError, ValueError):
        raise ValueError(f"{ad}: sayı olmalı") from None
    if isinstance(a, list):
        if d not in a:
            raise ValueError(f"{ad}: {a} değerlerinden biri olmalı")
    elif not a <= d <= b:
        raise ValueError(f"{ad}: {a} ile {b} arasında olmalı")
    return d


def ayarlar_durumu():
    """Arayüzün kontrollerini doldurmak için: ad -> {deger, tur, sinir, etiket}."""
    cikti = {}
    for ad, (tur, a, b, etiket) in AYARLAR.items():
        cikti[ad] = {"deger": getattr(cfg, ad), "tur": tur.__name__, "etiket": etiket,
                     "secenekler": a if isinstance(a, list) else None,
                     "en_az": None if isinstance(a, list) else a, "en_cok": b}
    return cikti


def hedef_ayarla(siniflar, model_siniflari):
    """Hedef sınıfları (vuruş, kırpma, renk, uçuş, düşük eşik) değiştirir; --hedef gibi.
    Hedefler birbirine eşdeğer sayılmaz (bkz. config.ESDEGER_SINIFLAR)."""
    siniflar = [s.strip() for s in siniflar if isinstance(s, str) and s.strip()]
    if not siniflar:
        raise ValueError("en az bir hedef sınıf seç")
    bilinmeyen = [s for s in siniflar if s not in model_siniflari]
    if bilinmeyen:
        raise ValueError(f"modelde olmayan sınıf: {', '.join(bilinmeyen)}")
    for ad in ("HEDEF_SINIFLARI", "VURUS_SINIFLARI", "KIRPMA_SINIFLARI", "RENK_SINIFLARI",
               "BALISTIK_SINIFLARI"):
        setattr(cfg, ad, list(siniflar))
    return siniflar


# ---------------------------------------------------------------- kalıcı ayarlar
# Arayüzde değiştirilen ayarlar, hedef sınıflar ve kalibrasyon katsayısı "Kaydet" ile bu
# dosyaya yazılır; --arayuz açılışında okunur (komut satırı seçenekleri yine üstün gelir).
def ayar_dosyasi():
    return Path(os.environ.get("NESNETAKIP_AYAR_DOSYASI")
                or Path(__file__).with_name("arayuz_ayarlari.json"))


def kalici_anlik():
    return {"ayarlar": {ad: getattr(cfg, ad) for ad in AYARLAR},
            "hedefler": list(cfg.HEDEF_SINIFLARI),
            "CALIBRATION_FACTOR": float(cfg.CALIBRATION_FACTOR)}


VARSAYILAN = kalici_anlik()   # config.py değerleri (modül ilk yüklendiğinde)


def kalici_oku():
    """Kayıtlı ayarlar (dict) ya da dosya yoksa None. Bozuk dosyada ValueError."""
    yol = ayar_dosyasi()
    if not yol.exists():
        return None
    try:
        veri = json.loads(yol.read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise ValueError(f"{yol.name} okunamadı: {e}") from None
    if not isinstance(veri, dict):
        raise ValueError(f"{yol.name} biçimi hatalı")
    return veri


def kalici_uygula(veri, model_siniflari=None):
    """Kayıtlı değerleri config'e uygular; geçersizleri atlar. Dönüş: uyarı listesi.
    model_siniflari None ise hedefler uygulanmaz (model henüz yüklenmedi)."""
    uyarilar = []
    for ad, deger in (veri.get("ayarlar") or {}).items():
        try:
            setattr(cfg, ad, ayar_dogrula(ad, deger))
        except ValueError as e:
            uyarilar.append(str(e))
    if "CALIBRATION_FACTOR" in veri:
        k = veri["CALIBRATION_FACTOR"]
        if isinstance(k, (int, float)) and 0.5 <= k <= 2.0:
            cfg.CALIBRATION_FACTOR = float(k)
        else:
            uyarilar.append(f"CALIBRATION_FACTOR geçersiz: {k}")
    if model_siniflari is not None and veri.get("hedefler"):
        try:
            hedef_ayarla(veri["hedefler"], model_siniflari)
        except ValueError as e:
            uyarilar.append(f"hedefler: {e}")
    return uyarilar


def kalici_yaz():
    yol = ayar_dosyasi()
    gecici = yol.with_suffix(".tmp")
    gecici.write_text(json.dumps(kalici_anlik(), indent=2, ensure_ascii=False))
    gecici.replace(yol)
    _durum_onbellek["anlik"] = None
    return yol


def kalici_sil():
    ayar_dosyasi().unlink(missing_ok=True)
    _durum_onbellek["anlik"] = None


_durum_onbellek = {"anlik": None, "durum": None}


def kalici_durum():
    """'kayitli' (dosyadakiyle aynı), 'degisti' (kaydedilmemiş değişiklik var) ya da
    'varsayilan' (dosya yok, config.py değerleri). Ayarlar değişmedikçe dosya yeniden okunmaz."""
    simdi = kalici_anlik()
    if _durum_onbellek["anlik"] == simdi:
        return _durum_onbellek["durum"]
    _durum_onbellek.update(anlik=simdi, durum=_kalici_durum_hesapla(simdi))
    return _durum_onbellek["durum"]


def _kalici_durum_hesapla(simdi):
    try:
        veri = kalici_oku()
    except ValueError:
        veri = None
    if veri is None:
        return "varsayilan" if simdi == VARSAYILAN else "degisti"
    kayitli = dict(VARSAYILAN, **veri)
    kayitli["ayarlar"] = dict(VARSAYILAN["ayarlar"], **(veri.get("ayarlar") or {}))
    return "kayitli" if simdi == kayitli else "degisti"
