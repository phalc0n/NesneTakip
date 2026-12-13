"""NesneTakip — YOLO ile nesne tespiti + ZED X stereo mesafe + 3B hız/yön + vuruş analizi.

Örnekler:
    python nesne_takip.py                                   # ZED X canlı
    python nesne_takip.py --sinif "sports ball"             # sadece top
    python nesne_takip.py --svo-yaz vurus1.svo2             # canlı izle + SVO'ya kaydet
    python nesne_takip.py --svo-oku vurus1.svo2             # kaydı kamerasız tekrar işle
    python nesne_takip.py --derinlik sdk                    # SDK NEURAL derinlik haritası
    python nesne_takip.py --kalibre 1.0                     # nesneyi 1 m'ye koy, katsayıyı oku
    python nesne_takip.py --kayit olcum.csv                 # ölçüm + vuruş CSV'leri
    python nesne_takip.py --profil                          # aşama süreleri (Jetson FPS ayarı)
    python nesne_takip.py --arayuz                          # masaüstü uygulaması (görüntü + kontroller)
Tuşlar: q çık · boşluk duraklat/devam · n (duraklatılmışken) bir kare · r maks hız/vuruşları sıfırla
"""
import argparse
import ast
import os
import csv
import queue
import re
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

import config as cfg
from anlik import Anlik
from arayuz import (VARSAYILAN, ayar_dogrula, ayarlar_durumu, hedef_ayarla, kalici_durum, kalici_oku,
                    kalici_sil, kalici_uygula, kalici_yaz)
from ekran import Ekran, is_parcaciginda_calistir
from kamera import ArkaPlanOkuyucu, SBSYazici, kamera_ac
from parlaklik import Parlaklik
from profil import Profil
from yayin import Yayin
from mesafe_testi import MesafeTesti
from oturum import TakipOturumu
from mesafe import mono_mesafe, olcum_sigma, piksel_to_3b, sdk_mesafe, stereo_mesafe
from takip import Takipci, acma_esigi, egimden_yukari, esdeger, yon_metni

YAZI = cv2.FONT_HERSHEY_SIMPLEX
YAZI_OLCEK = 1.0  # görüntü genişliğine göre ayarlanır (1920 px -> 1.5)
YESIL, SARI, KIRMIZI, GRI, BEYAZ = (0, 255, 0), (0, 255, 255), (0, 0, 255), (160, 160, 160), (255, 255, 255)
TURUNCU, MAVI, MOR, CAMGOBEGI = (0, 140, 255), (255, 128, 0), (255, 0, 200), (255, 255, 0)
KAYNAK_RENGI = {"yolo": YESIL, "kirpma": CAMGOBEGI, "renk": TURUNCU}

VURUS_ALANLARI = ["zaman", "id", "sinif", "hiz_ms", "hiz_kmh", "yukselis_derece", "yatay_derece",
                  "mesafe_m", "yon", "olcum_sayisi", "inis_mesafesi_m", "ucus_suresi_s",
                  "tepe_m", "kamera_yuksekligi_m", "yontem"]
INIS_ALANLARI = ["zaman", "id", "sinif", "tahmini_inis_m", "olculen_inis_m", "hata_m",
                 "tahmini_sure_s", "olculen_sure_s"]


# ---------------------------------------------------------------- çizim yardımcıları

def projeksiyon(p, fx, cx, cy):
    if p[2] <= 0.05:
        return None
    return int(fx * p[0] / p[2] + cx), int(fx * p[1] / p[2] + cy)


def yazi(img, metin, xy, renk, olcek=0.55, kalin=2):
    """Okunaklı olsun diye siyah gölgeli yazı."""
    olcek *= YAZI_OLCEK
    kalin = max(1, round(kalin * YAZI_OLCEK))
    cv2.putText(img, metin, xy, YAZI, olcek, (0, 0, 0), kalin + 2, cv2.LINE_AA)
    cv2.putText(img, metin, xy, YAZI, olcek, renk, kalin, cv2.LINE_AA)


def ucus_metni(o):
    if o.get("inis_mesafesi_m") is not None:
        return (f"inis {o['inis_mesafesi_m']:.1f} m  ucus {o['ucus_suresi_s']:.2f} s  "
                f"tepe {o['tepe_m']:.2f} m")
    if "yorunge" in o:
        return "yerden vurus (havalanmadi)"
    return None


def vurus_paneli(img, olay, inis=None):
    satirlar = [
        f"VURUS  {olay['sinif']} #{olay['id']}",
        f"{olay['hiz_ms']:.1f} m/s  ({olay['hiz_kmh']:.0f} km/h)",
        f"yukselis {olay['yukselis_derece']:+.0f} deg   yatay {olay['yatay_derece']:+.0f} deg",
        f"{olay['yon']}   vurus mesafesi {olay['mesafe_m']:.2f} m",
    ]
    if ucus_metni(olay):
        satirlar.append(ucus_metni(olay))
    if inis and inis["id"] == olay["id"] and inis["zaman"] > olay["zaman"]:
        satirlar.append("olculen inis: gorulemedi" if inis["olculen_inis_m"] is None else
                        f"olculen inis {inis['olculen_inis_m']:.1f} m (hata {inis['hata_m']:+.2f} m)")
    s = YAZI_OLCEK
    x0, y0, ara = max(10, img.shape[1] - int(480 * s)), int(80 * s), int(30 * s)
    cv2.rectangle(img, (x0 - 10, y0), (img.shape[1] - 10, y0 + 20 + ara * len(satirlar)),
                  (0, 0, 0), -1)
    for i, metin in enumerate(satirlar):
        yazi(img, metin, (x0, y0 + ara * (i + 1)), SARI if i == 0 else BEYAZ, 0.65)


def yorunge_ciz(img, olay, R, fx, cx, cy):
    """Tahmini uçuş yayı ve düşüş noktası (dünya -> kamera -> piksel)."""
    yorunge = olay.get("yorunge")
    if yorunge is None or len(yorunge) < 2:
        return
    noktalar = [projeksiyon(R.T @ p, fx, cx, cy) for p in yorunge]
    noktalar = [n for n in noktalar if n]
    for a, b in zip(noktalar, noktalar[1:]):
        cv2.line(img, a, b, MOR, max(2, round(2 * YAZI_OLCEK)), cv2.LINE_AA)
    if olay.get("inis_noktasi") is not None:
        n = projeksiyon(R.T @ olay["inis_noktasi"], fx, cx, cy)
        if n:
            cv2.drawMarker(img, n, MOR, cv2.MARKER_TILTED_CROSS, int(30 * YAZI_OLCEK), 3)
            yazi(img, f"inis {olay['inis_mesafesi_m']:.1f} m", (n[0] + 12, n[1] - 12), MOR, 0.6)


SECIM_RENGI = (255, 80, 255)   # BGR, macenta


def secim_ciz(img, kutu):
    """Arayüzde seçilen iz: kutunun dışına köşe parantezleri ve SEÇİLİ rozeti."""
    x1, y1, x2, y2 = (int(c) for c in kutu)
    p = 6
    x1, y1, x2, y2 = x1 - p, y1 - p, x2 + p, y2 + p
    u = max(12, min(x2 - x1, y2 - y1) // 4)
    for (ax, ay), (dx, dy) in (((x1, y1), (1, 1)), ((x2, y1), (-1, 1)), ((x1, y2), (1, -1)), ((x2, y2), (-1, -1))):
        cv2.line(img, (ax, ay), (ax + dx * u, ay), SECIM_RENGI, 4)
        cv2.line(img, (ax, ay), (ax, ay + dy * u), SECIM_RENGI, 4)
    yazi(img, "SECILI", (x1, y2 + int(22 * YAZI_OLCEK)), SECIM_RENGI, 0.6)


def iz_ciz(img, iz, kutu, etiket, hiz_kam, hiz, yon, t, fx, cx, cy, renk):
    x1, y1, x2, y2 = (int(c) for c in kutu)
    # Kuyruk: son 0.5 s'deki filtrelenmiş konumlar
    noktalar = [projeksiyon(p, fx, cx, cy) for tt, p in iz.gecmis if t - tt <= 0.5]
    noktalar = [n for n in noktalar if n]
    for a, b in zip(noktalar, noktalar[1:]):
        cv2.line(img, a, b, MAVI, 2)
    # Hız oku: 0.3 s sonraki tahmini konum
    a = projeksiyon(iz.kf.konum, fx, cx, cy)
    b = projeksiyon(iz.kf.konum + hiz_kam * 0.3, fx, cx, cy)
    if a and b and hiz >= cfg.HAREKETSIZ_ESIK:
        cv2.arrowedLine(img, a, b, KIRMIZI, 3, tipLength=0.25)
    cv2.rectangle(img, (x1, y1), (x2, y2), renk, 2)
    yazi(img, etiket, (x1, y1 - int(8 * YAZI_OLCEK)), renk, 0.6)
    yazi(img, f"{hiz:.2f} m/s ({hiz * 3.6:.1f} km/h)  maks {iz.maks_hiz:.1f}",
         (x1, y2 + int(20 * YAZI_OLCEK)), renk)
    yazi(img, yon, (x1, y2 + int(42 * YAZI_OLCEK)), renk)


def inis_yazdir(o):
    if o["olculen_inis_m"] is None:
        print(f"    INIS #{o['id']}: tahmin {o['tahmini_inis_m']:.2f} m — top yere inerken görülemedi\n")
    else:
        print(f"    INIS #{o['id']}: tahmin {o['tahmini_inis_m']:.2f} m, ölçülen {o['olculen_inis_m']:.2f} m "
              f"(hata {o['hata_m']:+.2f} m), uçuş {o['olculen_sure_s']:.2f} s\n")


OTURUM_ALANLARI = ["saat", "siniflar", "sure_s", "gorunur_s", "gorunur_yuzde", "olcum", "kayip",
                   "iz_sayisi", "ort_mesafe", "min_mesafe", "maks_mesafe", "ort_hiz", "maks_hiz",
                   "hareketli_yuzde", "yol_m"]


def oturum_metni(o):
    m = (f"{' + '.join(o['siniflar'])}  {o['sure_s']:.1f} s'de {o['gorunur_s']:.1f} s göründü "
         f"(%{o['gorunur_yuzde']:.0f}), {o['kayip']} kez kayboldu")
    if o.get("ort_mesafe") is not None:
        m += (f"; mesafe ort {o['ort_mesafe']:.2f} m ({o['min_mesafe']:.2f}–{o['maks_mesafe']:.2f}), "
              f"hız ort {o['ort_hiz']:.2f} m/s, maks {o['maks_hiz']:.2f} m/s, yol {o['yol_m']:.2f} m")
    else:
        m += "; hiç ölçülmedi"
    return m


def csv_satiri(o):
    return {k: ("" if v is None else f"{v:.4f}" if isinstance(v, float) else v) for k, v in o.items()}


def kirpma_kutusu(u, v, kenar, W, H):
    """(u, v) merkezli, görüntü içine sığdırılmış kare kırpma."""
    kenar = int(min(kenar, W, H))
    x1 = int(np.clip(u - kenar / 2, 0, W - kenar))
    y1 = int(np.clip(v - kenar / 2, 0, H - kenar))
    return x1, y1, x1 + kenar, y1 + kenar


def vurus_yazdir(o):
    satir = (f"\n*** VURUS {o['sinif']} #{o['id']}: {o['hiz_ms']:.2f} m/s ({o['hiz_kmh']:.1f} km/h)  "
             f"yukselis {o['yukselis_derece']:+.1f}°  yatay {o['yatay_derece']:+.1f}°  "
             f"{o['yon']}  (mesafe {o['mesafe_m']:.2f} m, {o['olcum_sayisi']} olcum)")
    ek = ucus_metni(o)
    if ek:
        satir += f"\n    {ek}  [kamera yuksekligi {o['kamera_yuksekligi_m']:.2f} m]"
    print(satir + "\n")


# ---------------------------------------------------------------- ayarlar

def argumanlar(argv=None):
    a = argparse.ArgumentParser(description="YOLO + ZED X stereo mesafe + hız/yön + vuruş analizi")
    a.add_argument("--kaynak", choices=["zedx_sdk", "zedx_gst", "uvc", "mono"])
    a.add_argument("--kamera", help="kamera indeksi veya video dosyası (uvc/mono)")
    a.add_argument("--svo-oku", metavar="DOSYA", help="ZED SVO kaydını kamera yerine oynat")
    a.add_argument("--svo-yaz", metavar="DOSYA", help="canlı görüntüyü SVO'ya kaydet")
    a.add_argument("--sbs-yaz", metavar="MP4",
                   help="sol|sağ yan yana MP4 + .json dışa aktar (Mac'te --kaynak uvc ile oynat)")
    a.add_argument("--derinlik", choices=["disparity", "sdk"], help="mesafe yöntemi")
    a.add_argument("--model", help="YOLO ağırlığı, örn. yolo11s.pt veya yolo11n.engine")
    a.add_argument("--kirpma-model", metavar="YOL",
                   help="kırpma araması için ayrı ağırlık (trt_donustur.py'nin _kirpma motoru)")
    a.add_argument("--sinif", action="append", help="sadece bu sınıf(lar), tekrar edilebilir")
    a.add_argument("--guven", type=float)
    a.add_argument("--imgsz", type=int, help="YOLO giriş boyutu (uzak küçük top için 960)")
    a.add_argument("--kamera-yuksekligi", type=float, metavar="M",
                   help="kameranın yerden yüksekliği (vermezsen duran toptan otomatik)")
    a.add_argument("--parlaklik-kapali", action="store_true",
                   help="karanlık görüntüyü aydınlatmayı kapat")
    a.add_argument("--renksiz", action="store_true", help="YOLO kaçırınca renkle takibi kapat")
    a.add_argument("--kirpmasiz", action="store_true", help="kaçırılan topu kırpıp yeniden aramayı kapat")
    a.add_argument("--hedef", action="append", metavar="SINIF",
                   help="top gibi işlenecek sınıf(lar): vuruş, kırpma, renk, uçuş. "
                        "Örn. teneke için --hedef bottle --hedef cup")
    a.add_argument("--top", choices=sorted(cfg.TOP_PROFILLERI),
                   help="top tipi: çap, kütle ve hava direncini birlikte ayarlar")
    a.add_argument("--yayin", type=int, metavar="PORT",
                   help="tarayıcıdan canlı izleme, örn. --yayin 8080 -> http://<ip>:8080")
    a.add_argument("--arayuz", action="store_true",
                   help="masaüstü uygulaması: görüntü, ölçümler, vuruşlar ve ayarlar tek pencerede")
    a.add_argument("--kalibre", type=float, metavar="METRE",
                   help="en yakın nesne bu mesafedeyken düzeltme katsayısını göster")
    a.add_argument("--kayit", metavar="CSV", help="ölçümleri CSV'ye yaz (+ _vuruslar.csv)")
    a.add_argument("--ekransiz", action="store_true", help="pencere açma, terminale yaz")
    a.add_argument("--yazdir", action="append", metavar="SINIF",
                   help="bu sınıfın (ve eşdeğerlerinin) mesafe/hızını her işlenen karede terminale yaz. "
                        "Örn. --yazdir bottle")
    a.add_argument("--anlik", metavar="KLASOR",
                   help="her saniye son kareyi (son.jpg, ham.jpg) ve durum.json'u buraya yaz")
    a.add_argument("--profil", action="store_true",
                   help="aşama sürelerini yazdır (her 5 s'de bir ve çıkışta)")
    a.add_argument("--maks-kare", type=int, help="bu kadar kareden sonra dur (test için)")
    a.add_argument("--ayar", action="append", metavar="AD=DEGER", default=[],
                   help="config.py değerini ez, örn. --ayar ZEDX_FPS=120 --ayar HAVA_DIRENCI=False")
    arg = a.parse_args(argv)
    if arg.arayuz:
        if arg.yayin is not None:
            a.error("--arayuz ve --yayin birlikte kullanılamaz")
        arg.ekransiz = True   # görüntü uygulama penceresinde
    return arg


def ayarlari_uygula(arg):
    for ifade in arg.ayar:
        ad, _, deger = ifade.partition("=")
        if not hasattr(cfg, ad):
            raise SystemExit(f"config.py'de böyle bir ayar yok: {ad}")
        try:
            setattr(cfg, ad, ast.literal_eval(deger))
        except (ValueError, SyntaxError):
            setattr(cfg, ad, deger)  # tırnaksız metin
    if arg.kaynak:
        cfg.KAYNAK = arg.kaynak
    if arg.kamera is not None:
        cfg.KAMERA = int(arg.kamera) if arg.kamera.isdigit() else arg.kamera
    if arg.derinlik:
        cfg.DERINLIK = arg.derinlik
    if arg.model:
        cfg.MODEL = arg.model
    if arg.kirpma_model:
        cfg.KIRPMA_MODEL = arg.kirpma_model
    if arg.sinif:
        cfg.SINIFLAR = arg.sinif
    if arg.guven:
        cfg.GUVEN = arg.guven
    if arg.imgsz:
        cfg.GORUNTU_BOYUTU = arg.imgsz
    if arg.kamera_yuksekligi is not None:
        cfg.KAMERA_YUKSEKLIK = arg.kamera_yuksekligi
    if arg.parlaklik_kapali:
        cfg.PARLAKLIK_DUZELT = False
    if arg.renksiz:
        cfg.RENK_TAKIP = False
    if arg.kirpmasiz:
        cfg.KIRPMA_TAKIP = False
    if arg.hedef:
        for ad in ("HEDEF_SINIFLARI", "VURUS_SINIFLARI", "KIRPMA_SINIFLARI", "RENK_SINIFLARI",
                   "BALISTIK_SINIFLARI"):
            setattr(cfg, ad, list(arg.hedef))
    if arg.top:
        cfg.TOP_CAP, cfg.TOP_KUTLE, cfg.TOP_CD = cfg.TOP_PROFILLERI[arg.top]
        cfg.BILINEN_BOYUT = dict(cfg.BILINEN_BOYUT, **{"sports ball": (cfg.TOP_CAP, "max")})
    if cfg.DERINLIK == "sdk" and cfg.KAYNAK != "zedx_sdk":
        raise SystemExit("--derinlik sdk sadece --kaynak zedx_sdk ile kullanılabilir")


# ---------------------------------------------------------------- ana döngü

def cihaz_sec():
    """YOLO'nun çalışacağı cihaz: Jetson'da CUDA, Mac'te MPS (ekran kartı), yoksa CPU."""
    if cfg.CIHAZ is not None:
        return cfg.CIHAZ
    import torch
    if torch.cuda.is_available():
        return 0
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def modelleri_yukle():
    """(ana, kırpma) modelleri. TensorRT motorunun giriş boyutu sabittir; kırpma 320'de
    çalıştığı için ana .engine onu yapamaz -> ayrı kırpma motoru ya da aynı adlı .pt."""
    from ultralytics import YOLO  # ağır import, argparse hatasında beklemeyelim
    model = YOLO(cfg.MODEL, task="detect")
    if not cfg.KIRPMA_TAKIP:
        return model, None
    if cfg.KIRPMA_MODEL:
        return model, YOLO(cfg.KIRPMA_MODEL, task="detect")
    if str(cfg.MODEL).endswith(".pt"):
        return model, model
    yol = Path(cfg.MODEL)
    pt = yol.with_name(re.sub(r"_\d+$", "", yol.stem) + ".pt")
    if pt.exists():
        print(f"Uyarı: ana model {yol.suffix}, kırpma için {pt} (PyTorch, yavaş) kullanılacak. "
              f"Hızlısı: trt_donustur.py ile kırpma motoru üret, --kirpma-model ile ver.")
        return model, YOLO(str(pt), task="detect")
    print(f"Uyarı: ana model {yol.suffix} ve kırpma modeli yok -> kırpmalı arama kapalı.")
    cfg.KIRPMA_TAKIP = False
    return model, None


def main(argv=None):
    arg = argumanlar(argv)
    if arg.arayuz:
        from masaustu import calistir   # Qt yalnız gerekince yüklensin
        return calistir(lambda kopru: _main(argv, None, kopru))
    if arg.ekransiz or not cfg.EKRAN_AYRI_IS_PARCACIGI:
        return _main(argv, None)
    # Pencere ana iş parçacığında, işleme arka planda (bkz. ekran.py: macOS'ta
    # imshow+waitKey her kareye ~15 ms ekliyordu)
    is_parcaciginda_calistir(lambda ekran: _main(argv, ekran), Ekran())


def _main(argv, ekran, kopru=None):
    global YAZI_OLCEK
    arg = argumanlar(argv)
    kayitli, kayit_uyarilari = None, []
    if kopru is not None:   # arayüzde kaydedilmiş ayarlar; komut satırı seçenekleri üstün gelir
        try:
            kayitli = kalici_oku()
        except ValueError as e:
            kayit_uyarilari.append(str(e))
        if kayitli:
            kayit_uyarilari += kalici_uygula(kayitli)
    ayarlari_uygula(arg)
    goster = ekran.goster if ekran else (lambda img: cv2.imshow("NesneTakip", img))
    tus_al = ekran.tus if ekran else cv2.waitKey
    stereo = cfg.KAYNAK != "mono"

    model, kirpma_model = modelleri_yukle()
    if kayitli and kayitli.get("hedefler") and not arg.hedef:
        kayit_uyarilari += kalici_uygula({"hedefler": kayitli["hedefler"]}, set(model.names.values()))
    cihaz = cihaz_sec()
    # fp16: MPS'te 2K/1280 yolo11s 64 -> 57 ms, tespitler aynı. TensorRT motoru kendi hassasiyetinde.
    yarim = bool(cfg.YARIM_HASSASIYET and str(cihaz) != "cpu" and str(cfg.MODEL).endswith(".pt"))
    sinif_idleri = None
    if cfg.SINIFLAR:
        ad_to_id = {v: k for k, v in model.names.items()}
        bilinmeyen = [s for s in cfg.SINIFLAR if s not in ad_to_id]
        if bilinmeyen:
            raise SystemExit(f"Modelde olmayan sınıf: {bilinmeyen}")
        sinif_idleri = [ad_to_id[s] for s in cfg.SINIFLAR]

    kam = kamera_ac(cfg, arg.svo_oku, arg.svo_yaz)
    fx, cx, cy, B = kam.fx, kam.cx, kam.cy, kam.baseline
    conf_rekt = getattr(kam, "conf_rekt", False)
    kalib = cfg.CALIBRATION_FACTOR
    duzeltme = tuple(cfg.CONF_REKT_DUZELTME) if conf_rekt and cfg.CONF_REKT_DUZELTME else None
    if duzeltme and stereo:
        print("Mesafe düzeltmesi (conf rektifikasyonu): 1/Z = {:.4g}·u {:+.4g} {:+.4g}·u²".format(*duzeltme))
    sdk_derinlik = cfg.DERINLIK == "sdk" and cfg.KAYNAK == "zedx_sdk"
    mod = "stereo" if stereo else "mono"
    print(f"YOLO: {cfg.MODEL} @ {cfg.GORUNTU_BOYUTU}  cihaz={cihaz}{'  fp16' if yarim else ''}")
    print(f"Kaynak={cfg.KAYNAK}{' (SVO: ' + arg.svo_oku + ')' if arg.svo_oku else ''}  "
          f"derinlik={'sdk' if sdk_derinlik else ('disparity' if stereo else 'mono')}  "
          f"fx={fx:.1f}px  cx={cx:.1f} cy={cy:.1f}  baseline={B}  model={cfg.MODEL}"
          f"{'  [arka plan okuma]' if isinstance(kam, ArkaPlanOkuyucu) else ''}")
    if arg.svo_yaz:
        print(f"SVO kaydı: {arg.svo_yaz}")
    sbs = None
    if arg.sbs_yaz:
        if not stereo:
            raise SystemExit("--sbs-yaz stereo kaynak ister")
        fps_sbs = cfg.ZEDX_FPS if cfg.KAYNAK.startswith("zedx") else getattr(kam, "video_fps", 30)
        sbs = SBSYazici(arg.sbs_yaz, kam, fps_sbs)
        if isinstance(kam, ArkaPlanOkuyucu):
            print("Uyarı: canlıda atlanan kareler MP4'e girmez, zamanlama kayar; "
                  "SVO kaydedip SVO'dan dışa aktarmak doğru yol.")

    # Başlangıçta elle girilen eğim; IMU okuması gelirse onun yerine geçer
    takipci = Takipci(egimden_yukari(cfg.KAMERA_EGIM))

    yazici = vurus_yazici = inis_yazici = None
    dosyalar = []
    kayit_yolu = None

    def kayit_ac(yol):
        """Ölçüm CSV'si + _vuruslar.csv + _inisler.csv (arayüzden de açılıp kapanır)."""
        nonlocal yazici, vurus_yazici, inis_yazici, kayit_yolu
        yol = Path(yol)
        yol.parent.mkdir(parents=True, exist_ok=True)
        f = open(yol, "w", newline="")
        dosyalar.append(f)
        yazici = csv.writer(f)
        yazici.writerow(["zaman", "id", "sinif", "kaynak", "mesafe_m", "x_m", "y_m", "z_m",
                         "vx", "vy", "vz", "hiz_ms", "yon"])
        f2 = open(yol.with_name(yol.stem + "_vuruslar.csv"), "w", newline="")
        dosyalar.append(f2)
        vurus_yazici = csv.DictWriter(f2, VURUS_ALANLARI, extrasaction="ignore")
        vurus_yazici.writeheader()
        f3 = open(yol.with_name(yol.stem + "_inisler.csv"), "w", newline="")
        dosyalar.append(f3)
        inis_yazici = csv.DictWriter(f3, INIS_ALANLARI, extrasaction="ignore")
        inis_yazici.writeheader()
        kayit_yolu = yol

    def kayit_kapat():
        nonlocal yazici, vurus_yazici, inis_yazici, kayit_yolu
        for f in dosyalar:
            f.close()
        dosyalar.clear()
        yazici = vurus_yazici = inis_yazici = kayit_yolu = None

    if arg.kayit:
        kayit_ac(arg.kayit)

    yayin = None
    komutlar = None
    if kopru is not None:          # masaüstü arayüzü: yayın yerine pencereye
        komutlar, yayin = kopru.komutlar, kopru
    elif arg.yayin is not None:
        yayin = Yayin(arg.yayin)
        print(f"Canlı izleme: http://<bu-bilgisayarın-ip'si>:{yayin.port}  (yerel ağ, şifresiz)")
    KAYIT_KLASORU = Path(os.environ.get("NESNETAKIP_KAYIT") or Path(__file__).with_name("kayitlar"))
    mtest = MesafeTesti(B * fx, KAYIT_KLASORU, duzeltme, fx)
    oturum = None                      # takip oturumu (oturum.py)
    son_kare_t = None                  # komutlar kare zamanıyla çalışsın (kamera saati)
    oturumlar = deque(maxlen=20)       # biten oturumların özetleri

    def oturum_bitir(t_):
        nonlocal oturum
        oturum.bitir(t_)
        o = oturum.ozet()
        oturum = None
        oturumlar.appendleft(o)
        metin = oturum_metni(o)
        print("TAKİP ÖZETİ: " + metin, flush=True)
        if komutlar is not None:
            gunluk_yaz("Takip özeti: " + metin, "olay")
        KAYIT_KLASORU.mkdir(exist_ok=True)
        yol = KAYIT_KLASORU / "takip_ozetleri.csv"
        satir = {k: (" + ".join(v) if isinstance(v, list) else v) for k, v in o.items()}
        yeni = not yol.exists()
        with open(yol, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=OTURUM_ALANLARI, extrasaction="ignore")
            if yeni:
                w.writeheader()
            w.writerow(csv_satiri(satir))

    def mesafe_bul(kare, griler, kutu, ad):
        if sdk_derinlik:
            Z = sdk_mesafe(kare.derinlik, kutu)
        elif stereo:
            r = stereo_mesafe(griler[0], griler[1], kutu, fx, B, kalib, cfg.MAKS_DISPARITY,
                              cfg.ESLESME_ESIGI, cfg.SATIR_TOLERANSI, duzeltme)
            Z = r[0] if r else None
        else:
            Z = mono_mesafe(kutu, ad, fx, cfg.BILINEN_BOYUT)
        return Z if Z is not None and 0.1 < Z < 40 else None

    fps, onceki = 0.0, time.monotonic()
    son_yazdirma = -1e9
    son_olay, son_olay_t, son_inis = None, -1e9, None
    kare_sayisi = 0
    t_baslangic = None
    duraklat = False
    egim_yazildi = False
    profil = Profil()
    parlaklik = Parlaklik(cfg.PARLAKLIK_HEDEF) if cfg.PARLAKLIK_DUZELT else None
    anlik = Anlik(arg.anlik) if arg.anlik else None
    if anlik:
        print(f"Anlık görüntü: {anlik.klasor}/son.jpg, ham.jpg, durum.json (saniyede bir)")
    yeni_vurus = False
    son_profil = time.monotonic()

    # --- arayüz durumu ve komutları
    seri = deque(maxlen=900)          # hedef ölçümleri (t, iz, mesafe, hız): grafik için ~60 s
    vuruslar = deque(maxlen=20)
    gunluk = deque(maxlen=80)
    ui_duraklat = False
    cik = False
    son_ciz = son_sol = None
    son_durum = {}
    secili_iz = None                   # arayüzde tıklanıp kilitlenen iz
    son_kutular, son_boyut = [], None  # son karede çizilen izler (tıklamayı ize çevirmek için)

    def iz_bul(x, y):
        """Görüntü pikselindeki (x, y) izi: içine düşen en küçük kutu, yoksa 40 px yakındaki."""
        icinde = [(float((k[2] - k[0]) * (k[3] - k[1])), i) for i, k in son_kutular
                  if k[0] <= x <= k[2] and k[1] <= y <= k[3]]
        if icinde:
            return min(icinde)[1]
        yakin = [(float(np.hypot(max(k[0] - x, 0, x - k[2]), max(k[1] - y, 0, y - k[3]))), i)
                 for i, k in son_kutular]
        yakin = [a for a in yakin if a[0] <= 40]
        return min(yakin)[1] if yakin else None

    def gunluk_yaz(metin, tur="bilgi"):
        gunluk.appendleft({"saat": time.strftime("%H:%M:%S"), "metin": metin, "tur": tur})

    def ayar_uygula(ad, deger):
        """Doğrulanmış ayarı uygular (yan etkileriyle)."""
        nonlocal parlaklik, kirpma_model
        if ad == "KIRPMA_TAKIP" and deger and kirpma_model is None:
            if not str(cfg.MODEL).endswith(".pt"):
                raise ValueError("kırpma için .pt model ya da --kirpma-model gerekir")
            kirpma_model = model
        if ad == "PARLAKLIK_DUZELT":
            parlaklik = Parlaklik(cfg.PARLAKLIK_HEDEF) if deger else None
        setattr(cfg, ad, deger)

    def komut_isle(istek):
        nonlocal ui_duraklat, cik, son_olay, son_inis, kalib, oturum, secili_iz
        k = istek["komut"]
        if k == "duraklat":
            ui_duraklat = not ui_duraklat
            gunluk_yaz("Duraklatıldı" if ui_duraklat else "Devam ediyor")
        elif k == "sifirla":
            son_olay = son_inis = None
            takipci.izler.clear()
            seri.clear()
            secili_iz = None
            vuruslar.clear()
            gunluk_yaz("İzler, vuruşlar ve grafik sıfırlandı")
        elif k == "kayit":
            if kayit_yolu:
                yol = kayit_yolu
                kayit_kapat()
                gunluk_yaz(f"Kayıt durdu: {yol.name}")
            else:
                kayit_ac(KAYIT_KLASORU / f"olcum_{time.strftime('%Y%m%d_%H%M%S')}.csv")
                gunluk_yaz(f"Kayıt başladı: {kayit_yolu.name}")
        elif k == "foto":
            if son_ciz is None:
                raise ValueError("henüz kare yok")
            KAYIT_KLASORU.mkdir(exist_ok=True)
            ad = f"foto_{time.strftime('%Y%m%d_%H%M%S')}"
            cv2.imwrite(str(KAYIT_KLASORU / f"{ad}.jpg"), son_ciz)
            cv2.imwrite(str(KAYIT_KLASORU / f"{ad}_ham.jpg"), son_sol)
            gunluk_yaz(f"Fotoğraf: kayitlar/{ad}.jpg")
        elif k == "cik":
            cik = True
        elif k == "hedef":
            s = hedef_ayarla(istek.get("siniflar") or [], set(model.names.values()))
            gunluk_yaz(f"Hedef: {', '.join(s)}")
        elif k == "ayar":
            ad = istek.get("ad")
            ayar_uygula(ad, ayar_dogrula(ad, istek.get("deger")))
            gunluk_yaz(f"{ad} = {getattr(cfg, ad)}")
        elif k == "ayarlari_kaydet":
            yol = kalici_yaz()
            gunluk_yaz(f"Ayarlar kaydedildi ({yol.name}); sonraki açılışta yüklenir")
        elif k == "ayarlari_sifirla":
            for ad, deger in VARSAYILAN["ayarlar"].items():
                if getattr(cfg, ad) != deger:
                    ayar_uygula(ad, deger)
            hedef_ayarla(VARSAYILAN["hedefler"], set(model.names.values()))
            cfg.CALIBRATION_FACTOR = VARSAYILAN["CALIBRATION_FACTOR"]
            kalib = cfg.CALIBRATION_FACTOR
            kalici_sil()
            gunluk_yaz("Ayarlar varsayılana döndü (kayıtlı ayar dosyası silindi)")
        elif k == "mesafe_olc":
            if ui_duraklat:
                raise ValueError("mesafe testi için önce devam et")
            mtest.basla(istek.get("gercek", 0), time.monotonic())
            gunluk_yaz(f"Mesafe testi: {mtest.aktif['gercek']:.2f} m ölçülüyor…")
        elif k == "iz_sec":
            if istek.get("id") is not None:
                yeni = int(istek["id"])
            elif istek.get("x") is not None and son_boyut:
                yeni = iz_bul(float(istek["x"]) * son_boyut[0], float(istek["y"]) * son_boyut[1])
            else:
                yeni = None
            if yeni is not None and yeni not in takipci.izler:
                yeni = None
            if yeni != secili_iz:
                secili_iz = yeni
                gunluk_yaz(f"Seçildi: {takipci.izler[yeni].sinif} #{yeni}" if yeni is not None
                           else "Seçim bırakıldı")
        elif k == "oturum_basla":
            sure = float(istek.get("sure") or 0)
            if not 0 <= sure <= 3600:
                raise ValueError("süre 0–3600 s olmalı")
            if oturum is not None:
                oturum_bitir(oturum.t_son)
            if secili_iz is not None and secili_iz in takipci.izler:   # seçili nesneye kilitli
                oturum = TakipOturumu([takipci.izler[secili_iz].sinif], sure, son_kare_t, kilit=secili_iz)
            else:
                oturum = TakipOturumu(cfg.HEDEF_SINIFLARI, sure, son_kare_t)   # None: ilk karede başlar
            gunluk_yaz(f"Takip başladı: {', '.join(oturum.siniflar)}"
                       + (f" #{oturum.kilit}" if oturum.kilit is not None else "")
                       + (f", {sure:.0f} s" if sure else " (elle bitir)"))
        elif k == "oturum_bitir":
            if oturum is not None:
                oturum_bitir(oturum.t_son)
        elif k == "mesafe_iptal":
            mtest.iptal()
            gunluk_yaz("Mesafe testi iptal")
        elif k == "mesafe_temizle":
            mtest.temizle()
            gunluk_yaz("Mesafe testi sonuçları temizlendi")
        elif k == "mesafe_sil":
            mtest.sil(int(istek["sira"]))
        elif k == "kalib_uygula":
            if not stereo or sdk_derinlik:
                raise ValueError("kalibrasyon katsayısı yalnız stereo disparity modunda")
            deger = float(istek["deger"])
            if not 0.5 <= deger <= 2.0:
                raise ValueError(f"katsayı makul değil: {deger:.3f}")
            kalib = deger
            cfg.CALIBRATION_FACTOR = deger
            gunluk_yaz(f"CALIBRATION_FACTOR = {cfg.CALIBRATION_FACTOR:.4f} (kalıcı için Ayarlar > Kaydet)")
        else:
            raise ValueError(f"bilinmeyen komut: {k}")

    def komutlari_isle():
        while True:
            try:
                istek = komutlar.get_nowait()
            except queue.Empty:
                return
            try:
                komut_isle(istek)
            except ValueError as e:
                gunluk_yaz(str(e), "hata")

    def arayuz_durumu():
        return {
            "duraklatildi": ui_duraklat, "kare": kare_sayisi,
            "okunan": getattr(kam, "okunan", None), "atlanan": getattr(kam, "atlanan", None),
            "eksik": getattr(kam, "eksik", 0),
            "gamma": parlaklik.gamma if parlaklik else None,
            "model": str(cfg.MODEL), "cihaz": str(cihaz), "fp16": yarim,
            "kayit": kayit_yolu.name if kayit_yolu else None,
            "hedefler": list(cfg.HEDEF_SINIFLARI), "ayarlar": ayarlar_durumu(),
            "tum_siniflar": sorted(model.names.values()),
            "seri": list(seri), "gunluk": list(gunluk),
            "oturum": oturum.ozet() if oturum else None, "oturumlar": list(oturumlar),
            "secili": secili_iz, "ayar_kayit": kalici_durum(),
            "kamera": {"canli": bool(getattr(kam, "canli", False)) and cfg.KAYNAK == "uvc",
                       "fps": getattr(kam, "video_fps", None),
                       "beklenen": [cfg.UVC_COZUNURLUK[0] // 2, cfg.UVC_COZUNURLUK[1], cfg.UVC_COZUNURLUK[2]]
                       if cfg.KAYNAK == "uvc" and cfg.UVC_COZUNURLUK else None},
            "mesafe_testi": {"ilerleme": mtest.ilerleme(), "sonuclar": list(mtest.sonuclar),
                             "ozet": mtest.ozet(kalib), "kalib": kalib,
                             "csv": mtest.csv_yolu.name if mtest.csv_yolu else None},
        }

    if komutlar is not None:
        gunluk_yaz(f"Başladı: {cfg.MODEL}, hedef {', '.join(cfg.HEDEF_SINIFLARI)}")
        if kayitli:
            gunluk_yaz("Kayıtlı ayarlar yüklendi")
        for u in kayit_uyarilari:
            gunluk_yaz(f"Kayıtlı ayar atlandı: {u}", "hata")
    try:
        while True:
            if arg.maks_kare and kare_sayisi >= arg.maks_kare:
                break
            if komutlar is not None:
                komutlari_isle()
                if cik:
                    print("Arayüzden çıkıldı.")
                    break
                if ui_duraklat:   # kamera arka planda okunmaya devam eder; işleme durur
                    son_durum["arayuz"] = arayuz_durumu()
                    yayin.guncelle(durum=son_durum)
                    time.sleep(0.05)
                    continue
            profil.kare_bitti()
            if arg.profil and time.monotonic() - son_profil > 5.0 and profil.kare:
                print(profil.rapor())
                son_profil = time.monotonic()
            kare = kam.oku()
            if kare is None:
                if kam.bitti:
                    print("Kayıt/video bitti.")
                    break
                continue
            kare_sayisi += 1
            sol, t = kare.sol, kare.t
            son_kare_t = t
            if t_baslangic is None:
                t_baslangic = t
            YAZI_OLCEK = max(1.0, sol.shape[1] / 1280)
            if sbs:
                sbs.yaz(sol, kare.sag)   # kayıt ham kalsın, sonra farklı ayarla işlenebilsin
            profil.isaret("oku")
            if parlaklik is not None:
                sol, sag = parlaklik.uygula(sol, kare.sag)
                kare.sol, kare.sag = sol, sag
                profil.isaret("parlaklik")

            if cfg.IMU_HIZALA and kare.yukari is not None:
                takipci.yukari_guncelle(kare.yukari, alfa=0.05 if egim_yazildi else 1.0)
                if not egim_yazildi:
                    e = takipci.egim()
                    print(f"IMU yukari={np.round(takipci.yukari, 3)}  -> one egim {e[0]:+.1f}°, "
                          f"yana yatma {e[1]:+.1f}°  (duz duran kamerada ~0, ~0 olmali)")
                    egim_yazildi = True

            # Tam YOLO her TAM_YOLO_ARALIGI karede bir; aradaki karelerde hedef izler
            # kırpmalı YOLO ile (2. adım), diğerleri Kalman tahminiyle sürer.
            tam_kare = (cfg.TAM_YOLO_ARALIGI <= 1 or not cfg.KIRPMA_TAKIP
                        or kare_sayisi % cfg.TAM_YOLO_ARALIGI == 1)
            if tam_kare:
                sonuc = model.predict(sol, conf=min(cfg.GUVEN, cfg.DUSUK_GUVEN), classes=sinif_idleri, device=cihaz, agnostic_nms=cfg.SINIFSIZ_NMS,
                                      imgsz=cfg.GORUNTU_BOYUTU, half=yarim, verbose=False)[0]
            profil.isaret("yolo")

            griler = None
            if stereo and not sdk_derinlik:
                griler = (cv2.cvtColor(sol, cv2.COLOR_BGR2GRAY),
                          cv2.cvtColor(kare.sag, cv2.COLOR_BGR2GRAY))
            hsv_onbellek = []

            def hsv():
                if not hsv_onbellek:
                    hsv_onbellek.append(cv2.cvtColor(sol, cv2.COLOR_BGR2HSV))
                return hsv_onbellek[0]

            ciz = None if arg.ekransiz and yayin is None and anlik is None else sol.copy()
            en_yakin = None
            yazdir = arg.ekransiz and not arg.arayuz and t - son_yazdirma > 0.2
            takipci.kare_basla()
            gorunenler = []  # (iz_id, iz, kutu, Z, renk)

            # --- 1) YOLO tespitleri -> 3B konum -> izlerle eşleştir
            tespitler = []  # (kutu, ad, guven, Z, konum)
            test_olcum = None   # mesafe testi: en güvenli hedef tespitinin ham Z'si
            kutular = sonuc.boxes if tam_kare else None
            for kutu, cls, guven in (zip(kutular.xyxy.cpu().numpy(), kutular.cls.int().cpu().tolist(),
                                         kutular.conf.cpu().tolist()) if tam_kare else ()):
                ad = model.names[cls]
                if ad not in cfg.HEDEF_SINIFLARI and guven < cfg.DIGER_DUSUK_GUVEN:
                    continue   # hedef dışı zayıf tespit: büyük olasılıkla yanlış
                Z = mesafe_bul(kare, griler, kutu, ad)
                if Z is None:
                    if ciz is not None and guven >= acma_esigi(ad):
                        x1, y1, x2, y2 = (int(c) for c in kutu)
                        cv2.rectangle(ciz, (x1, y1), (x2, y2), GRI, 2)
                        yazi(ciz, f"{ad}  mesafe yok", (x1, y1 - int(8 * YAZI_OLCEK)), GRI, 0.6)
                    continue
                if mtest.aktif and ad in cfg.HEDEF_SINIFLARI and (test_olcum is None or guven > test_olcum[0]):
                    test_olcum = (guven, Z)
                u, v = (kutu[0] + kutu[2]) / 2, (kutu[1] + kutu[3]) / 2
                tespitler.append((kutu, ad, guven, Z, piksel_to_3b(u, v, Z, fx, cx, cy)))
            if mtest.aktif and tam_kare:
                try:
                    r = mtest.ekle(test_olcum[1] if test_olcum else None, kalib, time.monotonic())
                    if r:
                        gunluk_yaz(f"Mesafe testi {r['gercek']:.2f} m → {r['olculen']:.3f} m "
                                   f"({r['yuzde']:+.1f}%, ±{r['sapma'] * 100:.1f} cm)")
                except ValueError as e:
                    gunluk_yaz(str(e), "hata")
            # kalınlık = kutunun kısa kenarı (m): hareket bulanıklığı kutuyu tek yönde uzatır
            kimlikler = takipci.eslestir([(ad, p, g, olcum_sigma(Z, fx, B, mod, cfg),
                                           min(k[2] - k[0], k[3] - k[1]) * Z / fx)
                                          for k, ad, g, Z, p in tespitler], t)

            for (kutu, ad, guven, Z, konum), iz_id in zip(tespitler, kimlikler):
                if iz_id is not None:
                    boyut_m = ((kutu[2] - kutu[0]) + (kutu[3] - kutu[1])) / 2 * Z / fx
                    iz = takipci.olcum(iz_id, ad, konum, t, olcum_sigma(Z, fx, B, mod, cfg),
                                       boyut_m if guven >= cfg.GUVEN else None, "yolo",
                                       kalinlik_m=min(kutu[2] - kutu[0], kutu[3] - kutu[1]) * Z / fx)
                    if (cfg.RENK_TAKIP and ad in cfg.RENK_SINIFLARI
                            and guven >= cfg.RENK_OGRENME_GUVENI
                            and np.linalg.norm(iz.kf.hiz) < cfg.RENK_OGRENME_MAKS_HIZ):
                        iz.renk.ogren(hsv(), kutu)
                    gorunenler.append((iz_id, iz, kutu, Z))
                    if en_yakin is None or Z < en_yakin[0]:
                        en_yakin = (Z, ad)

            profil.isaret("mesafe")

            # --- 2) Kaçırılan toplar: tahmini konumdan kırp, büyüt, YOLO'yu tekrar çalıştır.
            # Uzaktaki 8-10 px'lik top tam karede (640'a küçültülünce) kaybolur; kırpınca 3-4 kat büyür.
            if cfg.KIRPMA_TAKIP:
                kirpmalar = []  # (iz_id, iz, (x1, y1, x2, y2))
                for k, iz in takipci.kayip_izler(t):
                    if iz.sinif not in cfg.KIRPMA_SINIFLARI or not iz.boyut_m:
                        continue
                    p = iz.kf.tahmin_konum(t)
                    uv = projeksiyon(p, fx, cx, cy)
                    if uv is None or not (0 <= uv[0] < sol.shape[1] and 0 <= uv[1] < sol.shape[0]):
                        continue
                    r_px = fx * iz.boyut_m / 2 / p[2]
                    kayma_px = fx * np.linalg.norm(iz.kf.hiz[:2]) * (t - iz.son_gorulme) / p[2]
                    kenar = np.clip(max(8 * r_px, 4 * r_px + 2 * kayma_px), cfg.KIRPMA_MIN, cfg.KIRPMA_MAKS)
                    kirpmalar.append((k, iz, kirpma_kutusu(uv[0], uv[1], kenar, sol.shape[1], sol.shape[0])))
                if kirpmalar:
                    # En son görülenler önce; batch motorun sınırını aşma
                    kirpmalar.sort(key=lambda x: t - x[1].son_gorulme)
                    kirpmalar = kirpmalar[:cfg.KIRPMA_MAKS_ADET]
                    siniflar = [i for i, a in kirpma_model.names.items() if a in cfg.KIRPMA_SINIFLARI]
                    sonuclar = kirpma_model.predict([sol[y1:y2, x1:x2] for _, _, (x1, y1, x2, y2) in kirpmalar],
                                             conf=cfg.DUSUK_GUVEN, classes=siniflar, device=cihaz,
                                             imgsz=cfg.KIRPMA_IMGSZ, half=yarim, verbose=False)
                    for (k, iz, (x1, y1, x2, y2)), sk in zip(kirpmalar, sonuclar):
                        if len(sk.boxes) == 0:
                            continue
                        # Kırpma merkezine (tahmine) en yakın kutu
                        kutular_k = sk.boxes.xyxy.cpu().numpy() + [x1, y1, x1, y1]
                        merkez = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
                        j = int(np.argmin(np.linalg.norm(
                            (kutular_k[:, :2] + kutular_k[:, 2:]) / 2 - merkez, axis=1)))
                        kutu, guven = kutular_k[j], float(sk.boxes.conf[j])
                        Z = mesafe_bul(kare, griler, kutu, iz.sinif)
                        if Z is None:
                            continue
                        u, v = (kutu[0] + kutu[2]) / 2, (kutu[1] + kutu[3]) / 2
                        konum = piksel_to_3b(u, v, Z, fx, cx, cy)
                        sigma = olcum_sigma(Z, fx, B, mod, cfg)
                        # Kapı kontrolü: sadece bu ize uyuyorsa kabul et, yeni iz açma
                        kalinlik = min(kutu[2] - kutu[0], kutu[3] - kutu[1]) * Z / fx
                        if takipci.eslestir([(iz.sinif, konum, guven, sigma, kalinlik)], t, yeni_iz=False)[0] != k:
                            continue
                        takipci.olcum(k, iz.sinif, konum, t, sigma, kaynak="kirpma")
                        gorunenler.append((k, iz, kutu, Z))

            profil.isaret("kirpma")

            # --- 3) Hâlâ kaçırılan toplar: tahmini konumun çevresinde renkle ara
            if cfg.RENK_TAKIP:
                for k, iz in takipci.kayip_izler(t):
                    if (iz.sinif not in cfg.RENK_SINIFLARI or not iz.renk.hazir or not iz.boyut_m
                            or t - iz.son_yolo_t > cfg.RENK_MAKS_SURE):
                        continue
                    p = iz.kf.tahmin_konum(t)
                    uv = projeksiyon(p, fx, cx, cy)
                    if uv is None:
                        continue
                    r_px = fx * iz.boyut_m / 2 / p[2]
                    kayma_px = fx * np.linalg.norm(iz.kf.hiz[:2]) * (t - iz.son_gorulme) / p[2]
                    arama = float(np.clip(3 * r_px + kayma_px, 20, 400))
                    kutu = iz.renk.ara(hsv(), uv[0], uv[1], r_px, arama)
                    if kutu is None:
                        continue
                    Z = mesafe_bul(kare, griler, np.array(kutu, float), iz.sinif)
                    if Z is None:
                        continue
                    u, v = (kutu[0] + kutu[2]) / 2, (kutu[1] + kutu[3]) / 2
                    # Renk ölçümü kutusu daha kaba: gürültüyü 2 kat say
                    konum = piksel_to_3b(u, v, Z, fx, cx, cy)
                    sigma = 2 * olcum_sigma(Z, fx, B, mod, cfg)
                    # Kapı + boyut kontrolü: renk başka bir nesneye (aynı renkte, başka derinlikte)
                    # oturduysa izi oraya taşıma (9 m'deki iz 0.6 m'ye zıplıyordu)
                    kalinlik = min(kutu[2] - kutu[0], kutu[3] - kutu[1]) * Z / fx
                    if takipci.eslestir([(iz.sinif, konum, 0.0, sigma, kalinlik)], t, yeni_iz=False)[0] != k:
                        continue
                    takipci.olcum(k, iz.sinif, konum, t, sigma, kaynak="renk")
                    gorunenler.append((k, iz, kutu, Z))

            profil.isaret("renk")

            # Ara karede ölçülmeyen izler (insan, sandalye...): son kutu Kalman tahminine
            # taşınıp çizilir, ekranda kare atlayarak yanıp sönmesinler. Kayda yazılmaz.
            for iz_id, iz, kutu, Z in gorunenler:
                iz.son_kutu, iz.son_kutu_Z = np.asarray(kutu, float), Z
            # YOLO her karede çalışsa da nesneyi tek tük kaçırır: iz GORUNMEZ_TUTMA_SURESI
            # boyunca tahmini konumda "görülmüyor" diye gösterilir, takip kesilmez.
            tasinan = set()
            for k, iz in list(takipci.izler.items()):
                if (k in takipci.bu_kare or not iz.hazir or getattr(iz, "son_kutu", None) is None
                        or t - iz.son_gorulme > cfg.GORUNMEZ_TUTMA_SURESI):
                    continue
                p = takipci.tahmini_konum(iz, t)
                uv = projeksiyon(p, fx, cx, cy)
                if (uv is None or p[2] <= 0
                        or not (0 <= uv[0] < sol.shape[1] and 0 <= uv[1] < sol.shape[0])):
                    continue   # kadrajdan çıktı
                o = iz.son_kutu_Z / p[2]
                w2 = (iz.son_kutu[2] - iz.son_kutu[0]) * o / 2
                h2 = (iz.son_kutu[3] - iz.son_kutu[1]) * o / 2
                gorunenler.append((k, iz, np.array([uv[0] - w2, uv[1] - h2, uv[0] + w2, uv[1] + h2]),
                                   float(p[2])))
                tasinan.add(k)

            # --- 4) Kayıt, yazdırma, çizim
            if secili_iz is not None and secili_iz not in takipci.izler:
                gunluk_yaz(f"Seçili #{secili_iz} kayboldu, seçim bırakıldı")
                secili_iz = None
            durum_izler = []
            oturum_gozlem = []
            son_kutular, son_boyut = [], (sol.shape[1], sol.shape[0])
            for iz_id, iz, kutu, Z in gorunenler:
                renk = KAYNAK_RENGI[iz.kaynak]
                if arg.yazdir and iz_id not in tasinan and any(esdeger(iz.sinif, s) for s in arg.yazdir):
                    if iz.hazir:
                        h = float(np.linalg.norm(iz.gorunen_hiz))
                        hiz_metni = f"{h:5.2f} m/s ({h * 3.6:5.1f} km/h)  {yon_metni(takipci.dunya(iz.gorunen_hiz))}"
                    else:
                        hiz_metni = "hız oturuyor..."
                    print(f"[{t - t_baslangic:7.2f} s] {iz.sinif} #{iz_id}  {Z:5.2f} m  {hiz_metni}"
                          + (f"  [{iz.kaynak}]" if iz.kaynak != "yolo" else ""), flush=True)
                secili = iz_id == secili_iz
                if not iz.hazir and iz.sinif not in cfg.HEDEF_SINIFLARI and not secili:
                    continue   # yeni (henüz oturmamış) hedef dışı iz: gösterme, titreşmesin
                etiket = f"{iz.sinif} #{iz_id}  {Z:.2f} m" + (f"  [{iz.kaynak}]" if iz.kaynak != "yolo" else "")
                if iz_id in tasinan:
                    renk = GRI
                    etiket = f"{iz.sinif} #{iz_id}  {Z:.2f} m  (görülmüyor {t - iz.son_gorulme:.1f} s)"
                son_kutular.append((iz_id, kutu))
                if not iz.hazir or np.linalg.norm(iz.kf.hiz) > cfg.MAKS_HIZ:
                    if ciz is not None:
                        x1, y1, x2, y2 = (int(c) for c in kutu)
                        cv2.rectangle(ciz, (x1, y1), (x2, y2), SARI, 2)
                        yazi(ciz, etiket, (x1, y1 - int(8 * YAZI_OLCEK)), SARI, 0.6)
                    continue
                hiz_kam = iz.gorunen_hiz
                hiz_dunya = takipci.dunya(hiz_kam)
                hiz = float(np.linalg.norm(hiz_kam))
                yon = yon_metni(hiz_dunya)
                hedef_mi = iz.sinif in cfg.HEDEF_SINIFLARI
                durum_izler.append({"id": iz_id, "sinif": iz.sinif, "mesafe_m": Z, "hiz_ms": hiz,
                                    "yon": yon, "kaynak": iz.kaynak, "hedef": hedef_mi,
                                    "maks_hiz": iz.maks_hiz, "tahmin": iz_id in tasinan,
                                    "gorulmeyen_s": t - iz.son_gorulme if iz_id in tasinan else 0.0,
                                    "secili": secili})
                if oturum is not None and any(esdeger(iz.sinif, s) for s in oturum.siniflar):
                    oturum_gozlem.append({"id": iz_id, "Z": Z, "hiz": hiz, "konum": iz.kf_gor.konum.copy(),
                                          "hareket": hiz > 0, "olculdu": iz_id not in tasinan})
                if komutlar is not None and (hedef_mi or secili) and iz_id not in tasinan:
                    seri.append((round(t - t_baslangic, 3), iz_id, round(Z, 3), round(hiz, 3)))
                if yazici and iz_id not in tasinan:
                    yazici.writerow([f"{t:.4f}", iz_id, iz.sinif, iz.kaynak, f"{Z:.3f}",
                                     *(f"{c:.3f}" for c in iz.kf.konum),
                                     *(f"{c:.3f}" for c in hiz_dunya), f"{hiz:.3f}", yon])
                if yazdir and iz_id not in tasinan:
                    print(f"{iz.sinif:>12} #{iz_id:<3} {Z:6.2f} m  {hiz:5.2f} m/s  {yon}"
                          + (f"  [{iz.kaynak}]" if iz.kaynak != "yolo" else ""))
                if ciz is not None:
                    iz_ciz(ciz, iz, kutu, etiket, hiz_kam, hiz, yon, t, fx, cx, cy, renk)
                    if secili:
                        secim_ciz(ciz, kutu)

            if oturum is not None and oturum.kare(t, oturum_gozlem):
                oturum_bitir(t)

            # Hâlâ bulunamayanlar: Kalman tahminiyle gri daire
            if ciz is not None:
                for k, iz in takipci.kayip_izler(t):
                    p = projeksiyon(iz.kf.tahmin_konum(t), fx, cx, cy)
                    if p and k not in tasinan:
                        cv2.circle(ciz, p, 14, GRI, 2)
                        yazi(ciz, f"#{k} tahmin", (p[0] + 16, p[1]), GRI, 0.5, 1)

            profil.isaret("cizim")
            for olay in takipci.kare_bitir(t):
                if olay["tur"] == "inis":
                    inis_yazdir(olay)
                    son_inis = olay
                    if komutlar is not None and olay.get("olculen_inis_m") is not None:
                        gunluk_yaz(f"İniş #{olay.get('id')}: ölçülen {olay['olculen_inis_m']:.2f} m"
                                   + (f", tahmin {olay['tahmini_inis_m']:.2f} m"
                                      if olay.get("tahmini_inis_m") is not None else ""), "olay")
                    if inis_yazici:
                        inis_yazici.writerow(csv_satiri(olay))
                    continue
                vurus_yazdir(olay)
                son_olay, son_olay_t = olay, t
                if komutlar is not None:
                    vuruslar.appendleft(dict(olay, saat=time.strftime("%H:%M:%S")))
                    gunluk_yaz(f"Vuruş {olay.get('sinif')} #{olay.get('id')}: "
                               f"{olay.get('hiz_kmh', 0):.1f} km/h, yükseliş "
                               f"{olay.get('yukselis_derece', 0):+.0f}°", "olay")
                yeni_vurus = True
                if vurus_yazici:
                    vurus_yazici.writerow(csv_satiri(olay))

            if yazdir:
                son_yazdirma = t

            simdi = time.monotonic()
            fps = 0.9 * fps + 0.1 / max(1e-3, simdi - onceki)
            onceki = simdi
            e = takipci.egim()
            profil.isaret("olay")
            if yayin is not None:
                son_durum = {
                    "fps": fps, "kaynak": cfg.KAYNAK, "zaman": t, "izler": durum_izler,
                    "egim": f"{e[0]:+.0f}/{e[1]:+.0f}" if e else None,
                    "son_vurus": son_olay, "son_inis": son_inis,
                    "profil_ms": profil.ortalama_ms(), "cozunurluk": [sol.shape[1], sol.shape[0]],
                    "tespit_sayisi": len(tespitler)}
                if komutlar is not None:
                    son_durum["arayuz"] = arayuz_durumu()
                yayin.guncelle(durum=son_durum)
            if ciz is None:
                continue

            ust = f"FPS {fps:.1f}  {cfg.KAYNAK}"
            if e:
                ust += f"  egim {e[0]:+.0f}/{e[1]:+.0f}"
            if isinstance(kam, ArkaPlanOkuyucu):
                ust += f"  atlanan {kam.atlanan}/{kam.okunan}"
                if getattr(kam, "eksik", 0):
                    ust += f"  yarim {kam.eksik}"
            if parlaklik is not None and parlaklik.gamma < 0.98:
                ust += f"  gamma {parlaklik.gamma:.2f}"
            if arg.svo_yaz:
                ust += "  [REC]"
            if not arg.arayuz:   # arayüzün üst çubuğu bunları zaten gösteriyor
                yazi(ciz, ust, (10, int(28 * YAZI_OLCEK)), BEYAZ, 0.8)
            if arg.kalibre and en_yakin:
                oran = arg.kalibre / en_yakin[0]
                if sdk_derinlik:
                    oneri = "SDK derinligi kalibre edilmez (fabrika)"
                elif stereo:
                    oneri = f"CALIBRATION_FACTOR = {kalib * oran:.3f}"
                else:
                    oneri = f"MONO_FOCAL_LENGTH = {fx * oran:.1f}"
                yazi(ciz, f"[{en_yakin[1]} {en_yakin[0]:.2f} m] -> {oneri}",
                     (10, int(60 * YAZI_OLCEK)), SARI, 0.7)
            panelsiz = ciz.copy() if anlik is not None and yeni_vurus else None
            if son_olay and t - son_olay_t < 4.0:
                yorunge_ciz(ciz, son_olay, takipci.R, fx, cx, cy)
                vurus_paneli(ciz, son_olay, son_inis)

            profil.isaret("cizim")
            if yayin is not None:
                yayin.guncelle(img=ciz)
                son_ciz, son_sol = ciz, sol
                profil.isaret("yayin")
            if anlik is not None:
                if yeni_vurus:
                    anlik.vurus(panelsiz if panelsiz is not None else ciz)
                    yeni_vurus = False
                if anlik.zamani_geldi(simdi):
                    anlik.yaz(simdi, ciz, sol, {
                        "fps": fps, "zaman": t, "kare": kare_sayisi,
                        "gamma": parlaklik.gamma if parlaklik else None,
                        "parlaklik_ort": float(sol.mean()),
                        "izler": durum_izler,
                        "tespitler": [{"sinif": ad, "guven": round(g, 3), "mesafe_m": round(Z, 3),
                                       "kutu": [int(c) for c in kutu]}
                                      for kutu, ad, g, Z, _ in tespitler],
                        "son_vurus": son_olay, "son_inis": son_inis,
                        "yarim_kare": getattr(kam, "eksik", 0)})
                profil.isaret("anlik")
            if arg.ekransiz:
                continue
            olcek = min(1.0, 1280 / ciz.shape[1])
            if olcek < 1.0:
                ciz = cv2.resize(ciz, None, fx=olcek, fy=olcek)
            goster(ciz)
            tus = tus_al(1) & 0xFF
            if tus == ord(" "):
                duraklat = True
                tus = 0
            # Duraklatma: ekranda belli olsun, pencere kilitlenmesin (waitKey(0) donma gibi görünüyordu)
            while duraklat:
                d = ciz.copy()
                yazi(d, "DURAKLATILDI  bosluk: devam  n: bir kare  q: cik",
                     (10, d.shape[0] - int(14 * YAZI_OLCEK)), KIRMIZI, 0.7)
                goster(d)
                tus = tus_al(50) & 0xFF
                if tus == ord(" "):
                    duraklat, tus = False, 0
                elif tus in (ord("n"), ord("q"), ord("r")):
                    break
            profil.isaret("ekran")
            if tus == ord("q"):
                break
            if tus == ord("r"):
                son_olay = None
                for iz in takipci.izler.values():
                    iz.maks_hiz = 0.0
    finally:
        kam.kapat()
        if sbs:
            sbs.kapat()
        kayit_kapat()
        if yayin is not None:
            yayin.kapat()
        if arg.profil:
            profil.kare_bitti()
            print(profil.rapor())
        if isinstance(kam, ArkaPlanOkuyucu):
            print(f"Okunan {kam.okunan} kare, işlenemeyip atlanan {kam.atlanan}")
            eksik = getattr(kam, "eksik", 0)
            if eksik:
                oran = 100 * eksik / max(1, kam.okunan + eksik)
                print(f"USB'den yarım gelip atılan {eksik} kare (%{oran:.1f})"
                      + (" — kamerayı hub/dock yerine doğrudan bilgisayara tak" if oran >= 10 else ""))
        if not arg.ekransiz and ekran is None:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
