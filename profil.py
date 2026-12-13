"""Aşama süreleri: Jetson'da hangi adımın FPS'i düşürdüğünü görmek için.

    p = Profil()
    while ...:
        p.kare_bitti()        # döngü başında: önceki kareyi kapatır
        oku(); p.isaret("oku")   # son işaretten beri geçen süre "oku"ya yazılır
        with p.olc("yolo"):   # ya da blok olarak
            ...
    print(p.rapor())

İlk ISINMA kare sayılmaz (CUDA/TensorRT ısınması ortalamayı bozar).
"""
import time
from contextlib import contextmanager

ISINMA = 5


class Profil:
    def __init__(self):
        self.toplam = {}      # ad -> saniye (ısınma sonrası)
        self.maks = {}
        self._bu_kare = {}
        self.kare = 0         # ısınma sonrası sayılan kare
        self._gelen = 0
        self._kare_t0 = None
        self.kare_toplam = 0.0
        self._son = time.perf_counter()

    def isaret(self, ad):
        simdi = time.perf_counter()
        self._bu_kare[ad] = self._bu_kare.get(ad, 0.0) + simdi - self._son
        self._son = simdi

    @contextmanager
    def olc(self, ad):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            simdi = time.perf_counter()
            self._bu_kare[ad] = self._bu_kare.get(ad, 0.0) + simdi - t0
            self._son = simdi

    def kare_bitti(self):
        simdi = time.perf_counter()
        self._gelen += 1
        sure = None if self._kare_t0 is None else simdi - self._kare_t0
        self._kare_t0 = self._son = simdi
        if self._gelen - 1 > ISINMA and sure is not None:  # kapanan kare = _gelen-1.
            self.kare += 1
            self.kare_toplam += sure
            for ad, s in self._bu_kare.items():
                self.toplam[ad] = self.toplam.get(ad, 0.0) + s
                self.maks[ad] = max(self.maks.get(ad, 0.0), s)
        self._bu_kare = {}

    def ortalama_ms(self):
        if not self.kare:
            return {}
        return {ad: 1000 * s / self.kare for ad, s in self.toplam.items()}

    def rapor(self):
        if not self.kare:
            return "profil: yeterli kare yok"
        kare_ms = 1000 * self.kare_toplam / self.kare
        satirlar = [f"profil ({self.kare} kare, ortalama {kare_ms:.1f} ms/kare = {1000 / kare_ms:.1f} FPS)"]
        ort = self.ortalama_ms()
        for ad in sorted(ort, key=ort.get, reverse=True):
            satirlar.append(f"  {ad:<10} {ort[ad]:7.2f} ms  (%{100 * ort[ad] / kare_ms:4.1f})"
                            f"  en kötü {1000 * self.maks[ad]:6.1f} ms")
        izlenen = sum(ort.values())
        satirlar.append(f"  {'diger':<10} {max(0.0, kare_ms - izlenen):7.2f} ms")
        return "\n".join(satirlar)
