"""Takip oturumu: hedef sınıfı bir süre izleyip özetler.

Her karede en fazla bir hedef gözlemi verilir (kilitlenilen iz; o yoksa en yakın hedef).
İz değişirse (nesne kayboldu, yeni kimlikle bulundu) "kayıp" sayılır, istatistik sürer.

Görünme süresi: ardışık ölçülen kareler arası süre (en fazla MAKS_ADIM ya da düşük FPS'te
2.5 kare aralığı; daha uzun boşluk sayılmaz). Yol: yumuşak filtrenin konum değişimi, yalnız nesne hareket ederken
(duran nesnede stereo gürültüsü yol biriktirmesin).
"""
import time

import numpy as np

MAKS_ADIM = 0.35      # s; ölçümler arası daha uzun boşluk "görünmedi" sayılır


class TakipOturumu:
    def __init__(self, siniflar, sure, t=None, kilit=None):
        self.siniflar = list(siniflar)
        self.sure = float(sure) if sure else None   # None = elle bitir
        self.t0 = t
        self.saat = time.strftime("%H:%M:%S")
        self.t_son = t
        self.kilit = kilit            # arayüzde seçilen iz; None: en yakın hedef
        self.kimlikler = [kilit] if kilit is not None else []
        self.kayip = 0
        self.gorunur_sure = 0.0
        self.son_olcum_t = None
        self.son_konum = None
        self.Z, self.hiz = [], []
        self.yol = 0.0
        self.ilk_gorulme = self.son_gorulme = None
        self.bitti = False
        self._t_kare = None
        self.kare_araligi = None     # kareler arası süre (EMA)

    def kare(self, t, gozlemler):
        """gozlemler: [{"id", "Z", "hiz", "konum", "hareket", "olculdu"}] bu karedeki hedefler
        (olculdu=False: görülmedi, tahminle taşındı). Dönüş: süre dolduysa True."""
        if self.bitti:
            return False
        if self.t0 is None:          # ilk kareden önce başlatıldı
            self.t0 = t
        if self._t_kare is not None and t > self._t_kare:
            dt = t - self._t_kare
            self.kare_araligi = dt if self.kare_araligi is None else 0.8 * self.kare_araligi + 0.2 * dt
        self._t_kare = t
        self.t_son = t
        g = next((x for x in gozlemler if x["id"] == self.kilit), None)
        if g is None:
            olculen = [x for x in gozlemler if x["olculdu"]]
            if olculen:
                g = min(olculen, key=lambda x: x["Z"])
                if self.kilit is not None:
                    self.kayip += 1
                self.kilit = g["id"]
                self.kimlikler.append(g["id"])
                self.son_olcum_t = self.son_konum = None   # yeni iz: aradaki yolu sayma
        if g is not None and g["olculdu"]:
            if self.son_olcum_t is not None:
                dt = t - self.son_olcum_t
                if dt <= max(MAKS_ADIM, 2.5 * (self.kare_araligi or 0)):
                    self.gorunur_sure += dt
            konum = np.asarray(g["konum"], float)
            if self.son_konum is not None and g["hareket"]:
                self.yol += float(np.linalg.norm(konum - self.son_konum))
            self.son_konum = konum
            self.son_olcum_t = t
            self.Z.append(float(g["Z"]))
            self.hiz.append(float(g["hiz"]))
            self.ilk_gorulme = t if self.ilk_gorulme is None else self.ilk_gorulme
            self.son_gorulme = t
        if self.sure is not None and t - self.t0 >= self.sure:
            self.bitti = True
            return True
        return False

    def bitir(self, t):
        self.t_son = t
        self.bitti = True

    def ozet(self):
        toplam = max(self.t_son - self.t0, 1e-6) if self.t0 is not None else 1e-6
        o = {"saat": self.saat, "siniflar": self.siniflar, "sure_s": toplam, "hedef_sure_s": self.sure,
             "bitti": self.bitti, "gorunur_s": self.gorunur_sure,
             "gorunur_yuzde": 100 * min(self.gorunur_sure / toplam, 1.0),
             "olcum": len(self.Z), "kayip": self.kayip, "iz_sayisi": len(self.kimlikler),
             "ilk_iz": self.kimlikler[0] if self.kimlikler else None,
             "yol_m": self.yol}
        if self.Z:
            Z, h = np.array(self.Z), np.array(self.hiz)
            o.update(ort_mesafe=float(Z.mean()), min_mesafe=float(Z.min()), maks_mesafe=float(Z.max()),
                     ort_hiz=float(h.mean()), maks_hiz=float(h.max()),
                     hareketli_yuzde=float(100 * np.mean(h > 0)))
        return o
