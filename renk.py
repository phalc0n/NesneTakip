"""YOLO'nun kaçırdığı karelerde topu rengiyle bulma.

AtlasIDA'daki HSV maske fikri, ama renk aralığı elle girilmiyor: YOLO topu net
gördüğü karelerde topun Hue-Saturation histogramı öğreniliyor. YOLO kaçırınca
(hızlı top bulanıklaşır) Kalman'ın tahmin ettiği konumun çevresinde bu histogramın
geri izdüşümü (back-projection) ile top aranıyor.

İki mod: renkli top (turuncu, sarı...) için Hue-Saturation, renksiz top (beyaz
futbol topu) için Saturation-Value histogramı. Mod ilk öğrenmede seçilir.
"""
import math

import cv2
import numpy as np

# mod -> (kanallar, kutu sayıları, aralıklar)
MODLAR = {
    "renkli": ([0, 1], [30, 32], [0, 180, 0, 256]),
    "renksiz": ([1, 2], [16, 32], [0, 256, 0, 256]),
}
DOYGUN_ORAN = 0.4  # kutu ortasının en az %40'ı doygunsa renkli mod


class RenkModeli:
    def __init__(self, ogrenme_orani=0.2):
        self.hist = None
        self.ornek = 0
        self.oran = ogrenme_orani
        self.mod = None

    @property
    def hazir(self):
        return self.hist is not None and self.ornek >= 3

    def ogren(self, hsv, kutu, ic_oran=0.6):
        """Kutunun ortasındaki doygun piksellerden renk dağılımını öğren."""
        H, W = hsv.shape[:2]
        x1, y1, x2, y2 = kutu
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        yw, yh = (x2 - x1) * ic_oran / 2, (y2 - y1) * ic_oran / 2
        bolge = hsv[max(0, int(my - yh)):min(H, int(my + yh) + 1),
                    max(0, int(mx - yw)):min(W, int(mx + yw) + 1)]
        if bolge.size == 0:
            return
        doygun = cv2.inRange(bolge, (0, 60, 40), (180, 255, 255))
        if self.mod is None:
            oran = cv2.countNonZero(doygun) / (bolge.shape[0] * bolge.shape[1])
            self.mod = "renkli" if oran >= DOYGUN_ORAN else "renksiz"
        if self.mod == "renkli":
            maske = doygun          # soluk/karanlık pikseller rengi temsil etmez
        else:
            maske = cv2.inRange(bolge, (0, 0, 60), (180, 255, 255))  # siyah desenleri at
        if cv2.countNonZero(maske) < 10:
            return
        kanallar, kutular, aralik = MODLAR[self.mod]
        h = cv2.calcHist([bolge], kanallar, maske, kutular, aralik)
        h /= h.sum()
        self.hist = h if self.hist is None else (1 - self.oran) * self.hist + self.oran * h
        self.ornek += 1

    def ara(self, hsv, u, v, yaricap_px, arama_px, esik=50):
        """(u, v) çevresinde topa benzeyen en yakın lekeyi bulur.
        Dönüş: tam görüntü koordinatında kutu (x1, y1, x2, y2) ya da None."""
        if not self.hazir:
            return None
        H, W = hsv.shape[:2]
        ax1, ay1 = max(0, int(u - arama_px)), max(0, int(v - arama_px))
        ax2, ay2 = min(W, int(u + arama_px)), min(H, int(v + arama_px))
        if ax2 - ax1 < 4 or ay2 - ay1 < 4:
            return None
        roi = hsv[ay1:ay2, ax1:ax2]
        kanallar, _, aralik = MODLAR[self.mod]
        olcekli = (self.hist / self.hist.max() * 255).astype(np.float32)
        bp = cv2.calcBackProject([roi], kanallar, olcekli, aralik, 1)
        _, m = cv2.threshold(bp, esik, 255, cv2.THRESH_BINARY)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        konturlar, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        beklenen = math.pi * yaricap_px ** 2
        en_iyi, en_iyi_d = None, None
        for k in konturlar:
            alan = cv2.contourArea(k)
            # Bulanıklık topu uzatır: beklenenin 0.25-6 katı kabul
            if not 0.25 * beklenen <= alan <= 6 * beklenen:
                continue
            x, y, w, h = cv2.boundingRect(k)
            d = math.hypot(ax1 + x + w / 2 - u, ay1 + y + h / 2 - v)
            if en_iyi_d is None or d < en_iyi_d:
                en_iyi, en_iyi_d = (ax1 + x, ay1 + y, ax1 + x + w, ay1 + y + h), d
        return en_iyi
