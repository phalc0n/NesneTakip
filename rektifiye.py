"""USB ZED ham görüntüsünü düzeltir (rektifikasyon) — ZED SDK olmadan, fabrika kalibrasyonuyla.

USB ZED, SDK'sız (UVC) okununca görüntü HAM gelir:
  - geniş açı lensin fıçı bükülmesi düzeltilmemiştir (düz çizgiler eğri),
  - sol ve sağ göz satır satır hizalı değildir -> stereo eşleşme ve mesafe bozulur.

Her ZED'in fabrika kalibrasyonu SN<seri>.conf dosyasındadır:
    https://calib.stereolabs.com/?SN=<seri>     (seri no kameranın altındaki etikette)
Dosyayı kalibrasyon/ klasörüne koy; program kendisi bulur (ya da ZED_KALIBRASYON ayarı).

Dosya biçimi (değerler o çözünürlükte, piksel; Baseline/TY/TZ mm, RX/CV/RZ radyan):
    [LEFT_CAM_HD]  fx fy cx cy k1 k2 p1 p2 k3
    [RIGHT_CAM_HD] ...
    [STEREO]       Baseline TY TZ CV_HD RX_HD RZ_HD
"""
from __future__ import annotations

import configparser
from pathlib import Path

import cv2
import numpy as np

# Tek göz genişliği -> .conf'taki çözünürlük adı
COZUNURLUK_ADI = {2208: "2K", 1920: "FHD", 1280: "HD", 672: "VGA"}


def conf_bul(klasor):
    """Klasördeki ilk SN*.conf (yoksa None)."""
    k = Path(klasor)
    adaylar = sorted(k.glob("SN*.conf")) if k.is_dir() else []
    return adaylar[0] if adaylar else None


def _kamera(bolum):
    K = np.array([[float(bolum["fx"]), 0, float(bolum["cx"])],
                  [0, float(bolum["fy"]), float(bolum["cy"])],
                  [0, 0, 1]])
    D = np.array([float(bolum.get(a, 0)) for a in ("k1", "k2", "p1", "p2", "k3")])
    return K, D


def dikey_fark(sol, sag):
    """Sol-sağ eşleşen noktaların dikey farkı yL - yR (px): (işaretli medyan, |medyan|).
    Düzgün rektifiyede ~0. SIFT varsa o (karanlık/az dokulu sahnede daha güvenilir), yoksa ORB."""
    g = [cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) if x.ndim == 3 else x for x in (sol, sag)]
    g = [cv2.equalizeHist(x) for x in g]
    if hasattr(cv2, "SIFT_create"):
        ozn, norm = cv2.SIFT_create(3000), cv2.NORM_L2
    else:
        ozn, norm = cv2.ORB_create(3000), cv2.NORM_HAMMING
    k1, d1 = ozn.detectAndCompute(g[0], None)
    k2, d2 = ozn.detectAndCompute(g[1], None)
    if d1 is None or d2 is None or len(k2) < 2:
        return None
    es = [m[0] for m in cv2.BFMatcher(norm).knnMatch(d1, d2, k=2)
          if len(m) == 2 and m[0].distance < 0.7 * m[1].distance]   # Lowe oran testi
    p1 = np.array([k1[m.queryIdx].pt for m in es]).reshape(-1, 2)
    p2 = np.array([k2[m.trainIdx].pt for m in es]).reshape(-1, 2)
    dx, dy = p1[:, 0] - p2[:, 0], p1[:, 1] - p2[:, 1]
    s = (dx > -3) & (dx < 0.25 * g[0].shape[1]) & (np.abs(dy) < 40)  # sağ gözde nokta sola kayar
    if s.sum() < 20:
        return None
    return float(np.median(dy[s])), float(np.median(np.abs(dy[s])))


def satir_farki(sol, sag):
    """|dikey fark| medyanı (px) ya da None."""
    r = dikey_fark(sol, sag)
    return None if r is None else r[1]


class Rektifiye:
    """Sol/sağ ham görüntüyü düzeltip satır hizalar. Sonrası: fx, cx, cy, baseline (m).

    .conf'taki öteleme/dönüş işaret kuralı belgelerde net değil; 4 olasılık (T işareti x
    R/Rᵀ) hazırlanır, ilk gerçek karede ayarla() satır farkı en küçük olanı seçer.
    Fabrika kaydından sonra kalan sabit dikey kayma (eski kamerada lens oynaması) da
    aynı karede ölçülüp sağ göze eklenir (dy_ek)."""

    def __init__(self, conf_yolu, genislik, yukseklik):
        ad = COZUNURLUK_ADI.get(int(genislik))
        if ad is None:
            raise ValueError(f"{genislik}x{yukseklik} için ZED kalibrasyonu yok "
                             f"(tek göz genişliği {sorted(COZUNURLUK_ADI)} olmalı)")
        c = configparser.ConfigParser()
        c.optionxform = str  # anahtarlar büyük/küçük harf korunsun (RX_HD, Baseline)
        if not c.read(conf_yolu):
            raise FileNotFoundError(conf_yolu)
        K1, D1 = _kamera(c[f"LEFT_CAM_{ad}"])
        K2, D2 = _kamera(c[f"RIGHT_CAM_{ad}"])
        s = c["STEREO"]
        B_mm = float(s["Baseline"])
        T = np.array([B_mm, float(s.get(f"TY_{ad}", s.get("TY", 0))),
                      float(s.get(f"TZ_{ad}", s.get("TZ", 0)))]) / 1000.0
        rod = np.array([float(s.get(f"RX_{ad}", 0)), float(s.get(f"CV_{ad}", 0)),
                        float(s.get(f"RZ_{ad}", 0))])
        R, _ = cv2.Rodrigues(rod)
        self._girdi = (K1, D1, K2, D2, (int(genislik), int(yukseklik)))
        # Stereolabs örneğindeki kurulum ilk aday: T = (+B, TY, TZ), R
        self.adaylar = [(R, T), (R, -T), (R.T, T), (R.T, -T)]
        self.baseline = B_mm / 1000.0
        self.ad, self.yol = ad, str(conf_yolu)
        self.secilen = None
        self.dy_ek = 0.0
        self._kur(0)

    def _kur(self, i, dy_ek=0.0):
        K1, D1, K2, D2, boyut = self._girdi
        R, T = self.adaylar[i]
        T = T.reshape(3, 1)  # OpenCV 5 sütun vektör ister
        R1, R2, P1, P2, _, _, _ = cv2.stereoRectify(K1, D1, K2, D2, boyut, R, T,
                                                    flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
        self.harita_sol = cv2.initUndistortRectifyMap(K1, D1, R1, P1, boyut, cv2.CV_16SC2)
        P2 = P2.copy()
        P2[1, 2] += dy_ek    # dy_ek < 0: sağ görüntü yukarı kayar
        self.harita_sag = cv2.initUndistortRectifyMap(K2, D2, R2, P2, boyut, cv2.CV_16SC2)
        self.fx, self.cx, self.cy = float(P1[0, 0]), float(P1[0, 2]), float(P1[1, 2])
        self.aday, self.dy_ek = i, dy_ek
        # Düzeltme dönüşü küçük olmalı; ~180° ise görüntü ters/ayna döner (yanlış kural)
        self.donus_derece = float(np.degrees(np.linalg.norm(cv2.Rodrigues(R1)[0])))

    def ayarla(self, sol_ham, sag_ham, kurallar=(0,)):
        """Ham kare çiftiyle en iyi işaret kuralını ve kalan dikey kaymayı seç.
        Her aday için sabit kayma önce giderilir, sonra kalan fark karşılaştırılır (kayma,
        yanlış kuralın dönüşünü kısmen telafi edip seçimi yanıltmasın).
        Varsayılan sadece kural 0 (Stereolabs kuralı): canlı ZED SN15144'te tutarlı seçilen
        oydu; kural 2 bir sahnede satırları da hizaladı ama mesafeyi 2.7 -> 9.7 m bozdu.
        Dönüş: (ham |dy|, düzeltilmiş |dy|) px."""
        ham = satir_farki(sol_ham, sag_ham)
        sonuc = []
        for i in kurallar:
            self._kur(i)
            if self.donus_derece > 30:
                continue
            r = dikey_fark(*self.uygula(sol_ham, sag_ham))
            if r is None:
                continue
            ek = r[0] if abs(r[0]) > 0.5 else 0.0
            if ek:
                self._kur(i, ek)
                r = dikey_fark(*self.uygula(sol_ham, sag_ham))
                if r is None:
                    continue
            sonuc.append((r[1], abs(ek), i, ek))
        if sonuc:
            # Kalan farklar ölçüm gürültüsü kadar yakınsa (0.3 px) daha az ek kayma isteyen
            # kural fiziksel olarak doğru olandır
            esik = min(x[0] for x in sonuc) + 0.3
            en_iyi, _, i, ek = min((x for x in sonuc if x[0] <= esik), key=lambda x: x[1])
        else:
            en_iyi, i, ek = None, 0, 0.0
        self._kur(i, ek)
        self.secilen = i
        return ham, en_iyi

    def uygula(self, sol, sag):
        return (cv2.remap(sol, *self.harita_sol, cv2.INTER_LINEAR),
                cv2.remap(sag, *self.harita_sag, cv2.INTER_LINEAR))
