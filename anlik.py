"""Anlık görüntü dökümü: program çalışırken son kareyi ve durumu bir klasöre yazar.
Başka bir araç (ya da Claude) bu dosyaları açıp programın ne gördüğünü inceleyebilir.

    KLASOR/son.jpg       kutular/etiketler çizili son kare (ARALIK saniyede bir)
    KLASOR/ham.jpg       aynı karenin çizimsiz hali (düzeltilmiş + aydınlatılmış, YOLO'nun gördüğü)
    KLASOR/durum.json    FPS, gamma, izler, bu karedeki tüm tespitler, son vuruş/iniş
    KLASOR/vurus_N.jpg   her vuruşta o anın görüntüsü

Dosyalar önce geçici ada yazılıp değiştirilir: okuyan taraf yarım dosya görmez.
"""
import json
import os
from pathlib import Path

import cv2

from yayin import _json_temiz


class Anlik:
    def __init__(self, klasor, aralik=1.0):
        self.klasor = Path(klasor)
        self.klasor.mkdir(parents=True, exist_ok=True)
        self.aralik = aralik
        self.son = -1e9
        self.vurus_no = 0

    def _resim(self, ad, img):
        gecici = self.klasor / f".{ad}"
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if ok:
            gecici.write_bytes(buf.tobytes())
            os.replace(gecici, self.klasor / ad)

    def zamani_geldi(self, simdi):
        return simdi - self.son >= self.aralik

    def yaz(self, simdi, ciz, ham, durum):
        self.son = simdi
        if ciz is not None:
            self._resim("son.jpg", ciz)
        if ham is not None:
            self._resim("ham.jpg", ham)
        gecici = self.klasor / ".durum.json"
        gecici.write_text(json.dumps(_json_temiz(durum), ensure_ascii=False, indent=1))
        os.replace(gecici, self.klasor / "durum.json")

    def vurus(self, ciz):
        self.vurus_no += 1
        self._resim(f"vurus_{self.vurus_no}.jpg", ciz)
