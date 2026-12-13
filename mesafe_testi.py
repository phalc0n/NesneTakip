"""Mesafe testi: nesneyi metreyle ölçülmüş mesafeye koy, ölçülenle karşılaştır.

Her noktada hedef sınıfın ham stereo ölçümleri (Kalman değil) toplanır; medyan, dağılım ve
hata hesaplanır. Ham disparity saklandığı için sonuçlar kalibrasyon katsayısından bağımsızdır:
katsayı değişse de önceki noktalar geçerli kalır.

Öneriler:
- kalib: tek katsayı, Z_gercek = B·f·k / d  (yüzde hata ortalamasını sıfırlayan medyan oran)
- 2+ farklı mesafede: Z = B·f·k / (d + d0) uyumu. d0 ≠ 0 ise hata mesafeyle büyüyordur
  (göz hizası / odak kayması); yalnız katsayıyla tam düzelmez.
"""
import csv
import time
from pathlib import Path

import numpy as np

from mesafe import disparity_mesafe, mesafe_disparity

ORNEK_SAYISI = 30      # nokta başına ham ölçüm
MAKS_SURE = 8.0        # s; bu sürede yeterli ölçüm gelmezse eldekiyle bitir
EN_AZ_ORNEK = 8


class MesafeTesti:
    def __init__(self, bf, klasor, duzeltme=None, f=None):
        self.bf = bf                # baseline (m) × fx (px)
        self.duzeltme, self.f = duzeltme, f   # bkz. mesafe.disparity_mesafe
        self.klasor = Path(klasor)
        self.sonuclar = []
        self.aktif = None           # {"gercek", "t0", "Z": [], "d": []}
        self.csv_yolu = None

    # ------------------------------------------------------------------ ölçüm
    def basla(self, gercek, t):
        gercek = float(gercek)
        if not 0.2 <= gercek <= 30:
            raise ValueError("gerçek mesafe 0.2–30 m olmalı")
        self.aktif = {"gercek": gercek, "t0": t, "Z": [], "d": []}

    def iptal(self):
        self.aktif = None

    def ekle(self, Z, kalib, t):
        """Bu karedeki hedef ölçümü (yoksa Z=None). Nokta bittiyse sonucu döndürür
        (yetersizse ValueError)."""
        a = self.aktif
        if a is None:
            return None
        if Z is not None:
            a["Z"].append(float(Z))
            a["d"].append(mesafe_disparity(float(Z), self.f or 1.0, self.bf / (self.f or 1.0), kalib, self.duzeltme))
        if len(a["Z"]) < ORNEK_SAYISI and t - a["t0"] < MAKS_SURE:
            return None
        self.aktif = None
        if len(a["Z"]) < EN_AZ_ORNEK:
            raise ValueError(f"mesafe testi: {MAKS_SURE:.0f} sn'de yalnız {len(a['Z'])} ölçüm "
                             "geldi; hedef görünüyor mu?")
        Z = np.array(a["Z"])
        olculen = float(np.median(Z))
        r = {"saat": time.strftime("%H:%M:%S"), "gercek": a["gercek"], "olculen": olculen,
             "sapma": float(np.std(Z)), "n": int(len(Z)), "hata": olculen - a["gercek"],
             "yuzde": 100 * (olculen - a["gercek"]) / a["gercek"],
             "disparity": float(np.median(a["d"])), "kalib": kalib}
        self.sonuclar.append(r)
        self._csv_yaz(r)
        return r

    def ilerleme(self):
        if self.aktif is None:
            return None
        return {"gercek": self.aktif["gercek"], "n": len(self.aktif["Z"]), "hedef": ORNEK_SAYISI}

    def temizle(self):
        self.sonuclar.clear()
        self.csv_yolu = None   # sonraki nokta yeni dosyaya

    def sil(self, i):
        del self.sonuclar[i]

    def _csv_yaz(self, r):
        if self.csv_yolu is None:
            self.klasor.mkdir(exist_ok=True)
            self.csv_yolu = self.klasor / f"mesafe_testi_{time.strftime('%Y%m%d_%H%M%S')}.csv"
            with open(self.csv_yolu, "w", newline="") as f:
                csv.writer(f).writerow(list(r))
        with open(self.csv_yolu, "a", newline="") as f:
            csv.writer(f).writerow([f"{v:.4f}" if isinstance(v, float) else v for v in r.values()])

    # ------------------------------------------------------------------ özet
    def ozet(self, kalib):
        return ozet(self.sonuclar, self.bf, kalib, self.duzeltme, self.f)


def ozet(sonuclar, bf, kalib, duzeltme=None, f=None):
    """Hata istatistiği ve kalibrasyon önerisi."""
    if not sonuclar:
        return None
    G = np.array([r["gercek"] for r in sonuclar])
    d = np.array([r["disparity"] for r in sonuclar])
    f = f or 1.0

    def Z_(k):
        return np.array([disparity_mesafe(x, f, bf / f, k, duzeltme) or np.inf for x in d])
    Z_simdi = Z_(kalib)                            # şimdiki ayarla ölçülen
    yuzde = 100 * (Z_simdi - G) / G
    k_oneri = float(np.median(G / Z_(1.0)))       # Z katsayıyla orantılı: yalnız ölçek
    Z_oneri = Z_(k_oneri)
    o = {"n": len(G), "ort_yuzde": float(np.mean(yuzde)), "ort_mutlak_yuzde": float(np.mean(np.abs(yuzde))),
         "maks_mutlak_yuzde": float(np.max(np.abs(yuzde))), "kalib_simdi": kalib, "kalib_oneri": k_oneri,
         "oneri_mutlak_yuzde": float(np.mean(np.abs(100 * (Z_oneri - G) / G))), "d0": None}
    if len(np.unique(np.round(G, 2))) >= 2:
        # 1/G = (d + d0)/(bf·k)  → doğrusal: 1/G = a·d + b
        a, b = np.polyfit(d, 1 / G, 1)
        if a > 0:
            k2, d0 = 1 / (a * bf), b / a
            Z2 = bf * k2 / (d + d0)
            o.update(d0=float(d0), kalib_d0=float(k2),
                     d0_mutlak_yuzde=float(np.mean(np.abs(100 * (Z2 - G) / G))))
    return o
