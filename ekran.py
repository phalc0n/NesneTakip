"""Pencereyi ayrı tutar: işleme iş parçacığı kareyi bırakır, ana iş parçacığı gösterir.

Neden: macOS'ta cv2.imshow + waitKey(1) ekran yenilemesine bağlı ~11-16 ms bekler
(pollKey de aynı). İşleme döngüsünün içinde olunca her kareye bu kadar eklenir.
Cocoa penceresi yalnız ana iş parçacığında çalıştığından ters kurulur: işleme
arka planda, pencere döngüsü ana iş parçacığında. İşleme hiç beklemez; ekran
o an elindeki en yeni kareyi gösterir.
"""
import queue
import threading

import cv2


class Ekran:
    def __init__(self, ad="NesneTakip"):
        self.ad = ad
        self._kare = None
        self._yeni = False
        self._kilit = threading.Lock()
        self._tuslar = queue.Queue()
        self._bitti = threading.Event()

    # --- işleme iş parçacığı tarafı (cv2.imshow / cv2.waitKey yerine) ---
    def goster(self, img):
        with self._kilit:
            self._kare, self._yeni = img, True

    def tus(self, bekle_ms=1):
        """cv2.waitKey gibi: basılan tuş kodu, yoksa -1. bekle_ms>1 ise o kadar bekler
        (duraklatma döngüsü işlemciyi yakmasın)."""
        try:
            if bekle_ms > 1:
                return self._tuslar.get(timeout=bekle_ms / 1000)
            return self._tuslar.get_nowait()
        except queue.Empty:
            return -1

    def kapat(self):
        self._bitti.set()

    # --- ana iş parçacığı tarafı ---
    def dongu(self):
        """kapat() çağrılana dek pencereyi günceller ve tuşları kuyruğa atar.
        Ctrl+C gelirse işleme 'q' gönderip düzgün kapanmasını bekler."""
        try:
            while not self._bitti.is_set():
                with self._kilit:
                    img, yeni = self._kare, self._yeni
                    self._yeni = False
                if yeni and img is not None:
                    cv2.imshow(self.ad, img)
                k = cv2.waitKey(5)
                if k != -1:
                    self._tuslar.put(k)
        except KeyboardInterrupt:
            self._tuslar.put(ord("q"))
            self._bitti.wait(5)
        finally:
            cv2.destroyAllWindows()
            cv2.waitKey(1)


def is_parcaciginda_calistir(hedef, ekran):
    """hedef(ekran)'ı arka planda çalıştırır, pencereyi ana iş parçacığında sürer.
    hedefin hatasını ana iş parçacığında yeniden fırlatır."""
    hata = []

    def is_():
        try:
            hedef(ekran)
        except BaseException as e:  # SystemExit dahil
            hata.append(e)
        finally:
            ekran.kapat()

    th = threading.Thread(target=is_, name="isleme", daemon=True)
    th.start()
    ekran.dongu()
    th.join(timeout=10)
    if hata:
        raise hata[0]
