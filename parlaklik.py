"""Karanlık görüntüyü aydınlatma (yazılımda, kamera ayarı değil).

Mac'te USB ZED'in pozlama/kazanç ayarları açılmıyor; arkadaki aydınlık alan otomatik
pozlamayı yanıltınca ön plan (top, insan) simsiyah kalır ve YOLO göremez.
Çözüm: parlaklık kanalına (YCrCb'nin Y'si) uyarlanır gamma, renk kanalları da aynı
oranda güçlenir (yoksa görüntü solar). Renk tonu korunur
(renk takibi bozulmasın); sol ve sağ göze AYNI tablo uygulanır (stereo eşleşme bozulmasın).
Gamma kareden kareye yumuşak değişir, titreme olmaz. ~1 ms (672x376).
"""
import cv2
import numpy as np


class Parlaklik:
    def __init__(self, hedef=0.40, min_gamma=0.6, yumusatma=0.1):
        self.hedef, self.min_gamma, self.yumusatma = hedef, min_gamma, yumusatma
        self.gamma = None
        self._lut = None

    def _guncelle(self, y):
        m = float(np.median(y[::4, ::4])) / 255
        g = 1.0 if m >= self.hedef else np.log(self.hedef) / np.log(max(m, 1e-3))
        g = float(np.clip(g, self.min_gamma, 1.0))
        self.gamma = g if self.gamma is None else self.gamma + self.yumusatma * (g - self.gamma)
        self._lut = (255 * (np.arange(256) / 255) ** self.gamma).astype(np.uint8)
        # Parlaklık artınca renk aynı kalırsa görüntü solar: renk (Cr, Cb) de aynı oranda güçlenir
        self._k = 1.0 + 1.2 * (1.0 - self.gamma)

    def uygula(self, *goruntuler):
        """İlk görüntüden gamma hesaplar, hepsine aynısını uygular.

        YCrCb'de Y'ye gamma, Cr/Cb'ye k kat demek BGR'de c' = lut(Y) + k·(c − Y) demektir
        (Cr, Cb, c−Y'nin doğrusal fonksiyonu). YCrCb'ye gidip gelmekten ~4 kat hızlı
        (2K göz başına ~5 ms, eskisi ~20 ms); sonuç en fazla 3 seviye farklı (yuvarlama).
        c−Y artı ve eksi kısma ayrılır: bir kanalda biri hep 0, uint8 doyması sonucu bozmaz."""
        cikti = []
        for i, img in enumerate(goruntuler):
            if img is None:
                cikti.append(None)
                continue
            Y = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            if i == 0:
                self._guncelle(Y)
            if self.gamma > 0.98:
                cikti.append(img)
                continue
            Y3 = cv2.merge([Y, Y, Y])
            arti = cv2.convertScaleAbs(cv2.subtract(img, Y3), alpha=self._k)
            eksi = cv2.convertScaleAbs(cv2.subtract(Y3, img), alpha=self._k)
            Yp = cv2.LUT(Y, self._lut)
            cikti.append(cv2.subtract(cv2.add(cv2.merge([Yp, Yp, Yp]), arti), eksi))
        return cikti
