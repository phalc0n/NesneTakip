"""Kamera kaynakları. Hepsi aynı arayüzü verir:

    oku()  -> Kare ya da o an kare yoksa None
    bitti  -> kayıt/video sonuna gelindi mi
    fx, cx, cy, baseline

ArkaPlanOkuyucu herhangi bir kaynağı ayrı iş parçacığında tam hızda okur.
"""
from __future__ import annotations  # Jetson'daki Python 3.8/3.10 için "X | None" tipleri

import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Kare:
    sol: np.ndarray
    sag: np.ndarray | None
    t: float                              # saniye; hız hesabı buna dayanır
    derinlik: np.ndarray | None = None    # SDK derinlik haritası (m)
    yukari: np.ndarray | None = None      # IMU'dan kamera çerçevesinde 'yukarı' birim vektörü


class Kaynak:
    fx = cx = cy = baseline = None
    bitti = False
    canli = True   # kayıttan okuyorsa False (her kare işlenmeli, atlanmamalı)

    def kapat(self):
        pass


class ZedXSDK(Kaynak):
    """ZED X + ZED SDK (pyzed). Rektifiye sol/sağ, fabrika kalibrasyonu, IMU, SVO."""

    def __init__(self, cozunurluk="HD1080", fps=60, svo_oku=None, svo_yaz=None,
                 sdk_derinlik=False, derinlik_modu="NEURAL"):
        import pyzed.sl as sl
        self.sl = sl
        self.zed = sl.Camera()
        p = sl.InitParameters()
        p.camera_resolution = getattr(sl.RESOLUTION, cozunurluk)
        p.camera_fps = fps
        p.coordinate_units = sl.UNIT.METER
        p.coordinate_system = sl.COORDINATE_SYSTEM.IMAGE   # X sağ, Y aşağı, Z ileri
        # Derinliği kendimiz hesaplıyorsak SDK'nın GPU derinliğini kapat
        p.depth_mode = getattr(sl.DEPTH_MODE, derinlik_modu) if sdk_derinlik else sl.DEPTH_MODE.NONE
        self.canli = not svo_oku
        if svo_oku:
            p.set_from_svo_file(str(svo_oku))
            p.svo_real_time_mode = False   # her kare işlenir, hız ölçümü kayıttaki zamandan
        hata = self.zed.open(p)
        if hata != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f"ZED X açılamadı: {hata}")

        bilgi = self.zed.get_camera_information()
        kalib = bilgi.camera_configuration.calibration_parameters
        self.fx, self.cx, self.cy = kalib.left_cam.fx, kalib.left_cam.cx, kalib.left_cam.cy
        self.baseline = kalib.get_camera_baseline()
        self.seri_no = bilgi.serial_number

        if svo_yaz:
            hata = self.zed.enable_recording(
                sl.RecordingParameters(str(svo_yaz), sl.SVO_COMPRESSION_MODE.H264))
            if hata != sl.ERROR_CODE.SUCCESS:
                raise RuntimeError(f"SVO kaydı başlatılamadı: {hata}")

        self.sdk_derinlik = sdk_derinlik
        self._sol, self._sag, self._d = sl.Mat(), sl.Mat(), sl.Mat()
        self._sensor = sl.SensorsData()
        self._rt = sl.RuntimeParameters()

    def oku(self):
        sl = self.sl
        hata = self.zed.grab(self._rt)
        if hata == sl.ERROR_CODE.END_OF_SVOFILE_REACHED:
            self.bitti = True
            return None
        if hata != sl.ERROR_CODE.SUCCESS:
            return None
        self.zed.retrieve_image(self._sol, sl.VIEW.LEFT)
        self.zed.retrieve_image(self._sag, sl.VIEW.RIGHT)
        derinlik = None
        if self.sdk_derinlik:
            self.zed.retrieve_measure(self._d, sl.MEASURE.DEPTH)
            # get_data SDK belleğine bakar, sonraki grab üzerine yazar: kopyala
            derinlik = np.array(self._d.get_data(), copy=True)
        t = self.zed.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds() / 1e9
        sol = cv2.cvtColor(self._sol.get_data(), cv2.COLOR_BGRA2BGR)
        sag = cv2.cvtColor(self._sag.get_data(), cv2.COLOR_BGRA2BGR)
        return Kare(sol, sag, t, derinlik, self._yukari())

    def _yukari(self):
        """İvmeölçer durağanken yerçekimine zıt (yukarı) ivme okur. İşaret kuralı
        Takipci'de düzeltilir; burada sadece ham vektör döner."""
        sl = self.sl
        if self.zed.get_sensors_data(self._sensor, sl.TIME_REFERENCE.IMAGE) != sl.ERROR_CODE.SUCCESS:
            return None
        a = np.array(self._sensor.get_imu_data().get_linear_acceleration(), dtype=float)
        n = np.linalg.norm(a)
        # Sadece ~1 g okunuyorsa (kamera sarsılmıyorsa) güven
        if not 8.0 < n < 11.5:
            return None
        return a / n

    def kapat(self):
        try:
            self.zed.disable_recording()
        finally:
            self.zed.close()


def _argus_pipeline(sensor, w, h, fps):
    return (f"nvarguscamerasrc sensor-id={sensor} ! "
            f"video/x-raw(memory:NVMM),width={w},height={h},framerate={fps}/1 ! "
            "nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! "
            "video/x-raw,format=BGR ! appsink drop=1 max-buffers=1")


class ZedXGStreamer(Kaynak):
    """ZED X, SDK'sız: Jetson'da iki sensör (sensor-id 0 = sol, 1 = sağ) ayrı okunur.
    Görüntüler rektifiye DEĞİL — SATIR_TOLERANSI'nı artır, FOCAL_LENGTH'i kalibre et."""

    def __init__(self, w, h, fps, fx, baseline):
        self.sol = cv2.VideoCapture(_argus_pipeline(0, w, h, fps), cv2.CAP_GSTREAMER)
        self.sag = cv2.VideoCapture(_argus_pipeline(1, w, h, fps), cv2.CAP_GSTREAMER)
        if not (self.sol.isOpened() and self.sag.isOpened()):
            raise RuntimeError("ZED X GStreamer ile açılamadı (ZED X sürücüsü yüklü mü?)")
        self.fx, self.cx, self.cy, self.baseline = fx, w / 2, h / 2, baseline

    def oku(self):
        # grab ikisinde peş peşe, sonra retrieve: iki göz arası zaman farkı minimum
        if not (self.sol.grab() and self.sag.grab()):
            return None
        t = time.monotonic()
        ok1, sol = self.sol.retrieve()
        ok2, sag = self.sag.retrieve()
        return Kare(sol, sag, t) if ok1 and ok2 else None

    def kapat(self):
        self.sol.release()
        self.sag.release()


def eksik_kare(kare, stereo=True):
    """USB bant genişliği yetmezse (dock, makine yükü) UVC karesi bozuk gelir:
      - yarım kare / kayık başlangıç: bir ya da birkaç satır düz yeşil/mor çöp
        (YUV sıfır). Üstte, altta ya da ORTADA rastgele bir satırda olabilir.
      - yatay kayma: kare sağa/sola dönmüş; bir gözün kenarı öbür gözün içine
        taşar -> stereo eşleşme bozulur, mesafe patlar.
    İkisinden biri varsa kare bozuktur."""
    # 1) Yeşil/mor satır: her satırda (sütunlar seyreltilmiş) aşırı yeşil piksel oranı
    b = kare[:, ::8].astype(np.int16)
    yesil = b[..., 1] - (b[..., 0] + b[..., 2]) // 2
    oran = (np.abs(yesil) > 60).mean(axis=1)
    if oran.max() > 0.4:
        return True
    # İnce kesikli yeşil çizgi (altı genelde kaymış): satırın ~%33'ü, ama 5 satır
    # ötesi temiz. Gerçek yeşil nesne (teneke) onlarca satır kaplar, buna takılmaz.
    p = np.pad(oran, 5, mode="edge")
    komsu = np.maximum(p[:-10], p[10:])
    if ((oran > 0.15) & (oran - komsu > 0.12)).any():
        return True
    if not stereo:
        return False
    # 2) Yatay kayma: kare r piksel dönünce r ve r+w sütunlarında tüm yükseklik
    # boyunca süreksizlik (dikiş) oluşur, ikisi tam w aralıklı. Doğal dikey kenarlar
    # satırların çoğunda sürekli olmadığından medyanda kaybolur. Ölçülen (SN15144, 2K):
    # normal kare ≤3.5, kaymış 14-90. Kısmi kaymada (karenin yarısından azı) bu tutmaz
    # ama o karelerde geçiş satırı hep yeşil/mor, 1. kontrol yakalıyor.
    g = kare[::8, :, 1].astype(np.int16)
    w = g.shape[1] // 2
    sc = np.median(np.abs(np.diff(g, axis=1)), axis=0)
    sc = sc / (np.median(sc) + 1.0)
    c = np.arange(8, w - 8)
    return float(np.minimum(sc[c], sc[c + w]).max()) > 8


class UVC(Kaynak):
    """USB ZED / ZED 2 (sol|sağ yan yana), mono kamera ya da video dosyası.
    --sbs-yaz ile dışa aktarılan video yanındaki .json'dan kalibrasyonu okur."""

    def __init__(self, kaynak, stereo, fx, baseline, cozunurluk=None, fx_720=None, kalibrasyon=None):
        self.cap = cv2.VideoCapture(kaynak)
        if not self.cap.isOpened():
            raise RuntimeError(f"Kamera/video açılamadı: {kaynak}")
        if cozunurluk and not isinstance(kaynak, str):
            for _ in range(3):  # kamera az önce kapatıldıysa mod bazen tutmuyor: yeniden dene
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, cozunurluk[0])
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cozunurluk[1])
                self.cap.set(cv2.CAP_PROP_FPS, cozunurluk[2])
                if abs(self.cap.get(cv2.CAP_PROP_FPS) - cozunurluk[2]) < 2:
                    break
                self.cap.release()
                time.sleep(0.5)
                self.cap = cv2.VideoCapture(kaynak)
        self.stereo = stereo
        self.video = isinstance(kaynak, str)
        if stereo and not self.video:
            self._zed_dogrula(kaynak, cozunurluk)
        self.canli = not self.video
        self.video_fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
        self.kare_no = 0
        self.eksik = 0   # USB'den yarım gelip atılan kare sayısı
        w = self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        h = self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        if stereo:
            w /= 2
        if stereo and fx_720 and not isinstance(kaynak, str):
            fx = fx_720 * h / 720   # canlı USB ZED: odak uzaklığı çözünürlükle ölçeklenir
        self.fx, self.cx, self.cy, self.baseline = fx, w / 2, h / 2, baseline
        if self.canli:
            print(f"USB kamera: {int(w * (2 if stereo else 1))}x{int(h)} @ {self.video_fps:.0f} FPS")
        self.rekt = None
        self.conf_rekt = False   # conf'tan rektifiye (USB ZED) -> config CONF_REKT_* düzeltmesi
        if stereo and self.canli:
            if kalibrasyon:
                from rektifiye import Rektifiye
                self.rekt = Rektifiye(kalibrasyon, w, h)
                self.conf_rekt = True
                kare = None
                for _ in range(30):  # pozlama otursun; eksik (yarım) kareyle ayarlama
                    ok, kare = self.cap.read()
                    if ok and _ >= 10 and not eksik_kare(kare):
                        break
                self._hiza_ayarla(kare, Path(kalibrasyon))
                self.fx, self.cx, self.cy, self.baseline = (self.rekt.fx, self.rekt.cx,
                                                            self.rekt.cy, self.rekt.baseline)
                print(f"Rektifikasyon: {Path(kalibrasyon).name} [{self.rekt.ad}]  fx={self.fx:.1f}  "
                      f"baseline={self.baseline * 1000:.1f} mm")
            else:
                print("Uyarı: ZED kalibrasyonu yok -> görüntü HAM (lens bükülmesi, gözler hizasız), "
                      "mesafe hatalı olabilir. kalibrasyon/SN<seri>.conf koy (bkz. rektifiye.py).")
        yan = Path(str(kaynak)).with_suffix(".json") if self.video else None
        if yan and yan.exists():
            k = json.loads(yan.read_text())
            self.fx, self.cx, self.cy = k["fx"], k["cx"], k["cy"]
            self.baseline = k.get("baseline", baseline)
            self.video_fps = k.get("fps", self.video_fps)
            self.conf_rekt = k.get("conf_rekt", False)
            print(f"Kalibrasyon {yan.name} dosyasından okundu")

    def _zed_dogrula(self, kaynak, cozunurluk):
        """USB ZED sol|sağ yan yana verir: genişlik/yükseklik >= 3. Değilse bu indekste başka
        kamera var (ZED USB'den düşünce macOS indeksleri kaydırır, iPhone/FaceTime 0'a geçer)."""
        def oran(cap):
            if cozunurluk:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, cozunurluk[0])
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cozunurluk[1])
            ok, f = cap.read()
            return (f.shape[1] / f.shape[0]) if ok and f is not None else 0
        if oran(self.cap) >= 3:
            return
        self.cap.release()
        for i in range(6):
            if i == kaynak:
                continue
            c = cv2.VideoCapture(i)
            if c.isOpened() and oran(c) >= 3:
                print(f"Uyarı: {kaynak}. indekste ZED yok, ZED {i}. indekste bulundu.")
                self.cap = c
                return
            c.release()
        raise RuntimeError("ZED bulunamadı: hiçbir kamera sol|sağ yan yana görüntü vermiyor. "
                           "USB kablosunu/dock bağlantısını kontrol et (macOS listesinde ZED görünmüyor olabilir).")

    def _hiza_ayarla(self, kare, conf):
        """Göz hizasını sahneden ölç; iyi ölçümü SN..._hiza.json'a yaz, ölçülemezse oradan oku."""
        kayit = conf.with_name(conf.stem + f"_{self.rekt.ad}_hiza.json")
        f = lambda x: "?" if x is None else f"{x:.2f}"
        ham = duz = None
        if kare is not None:
            m = kare.shape[1] // 2
            ham, duz = self.rekt.ayarla(kare[:, :m], kare[:, m:])
        onceki = json.loads(kayit.read_text()) if kayit.exists() else None
        # Kayıtlıdan çok farklı kayma = sahnede yanlış eşleşme (yakın nesne, tekrar eden doku)
        tutarsiz = (onceki is not None and duz is not None
                    and abs(self.rekt.dy_ek - onceki["dy_ek"]) > max(3.0, 0.3 * abs(onceki["dy_ek"])))
        if duz is not None and duz < 1.5 and not tutarsiz:
            kayit.write_text(json.dumps({"aday": self.rekt.secilen, "dy_ek": self.rekt.dy_ek,
                                         "dikey_fark_px": duz}))
            print(f"Göz hizası (dikey fark, px): ham {f(ham)} -> düzeltilmiş {f(duz)}  "
                  f"[kural {self.rekt.secilen}, ek kayma {self.rekt.dy_ek:+.1f} px, kaydedildi]")
        elif onceki is not None:
            k = onceki
            neden = (f"ölçülen kayma {self.rekt.dy_ek:+.1f} px kayıtlıdan çok farklı" if tutarsiz
                     else f"ölçülemedi ({f(duz)} px)")
            self.rekt._kur(k["aday"], k["dy_ek"])
            self.rekt.secilen = k["aday"]
            print(f"Göz hizası bu sahnede {neden}; kayıtlı ayar kullanılıyor: "
                  f"kural {k['aday']}, ek kayma {k['dy_ek']:+.1f} px")
        else:
            self.rekt._kur(0)
            self.rekt.secilen = 0
            print(f"Uyarı: göz hizası ölçülemedi ({f(duz)} px) ve kayıt yok. Kamera önünü boşalt "
                  f"(uzakta dokulu duvar/eşya görsün) ve yeniden başlat.")

    def oku(self):
        ok, kare = self.cap.read()
        if not ok or kare is None:
            if self.video:
                self.bitti = True
            return None
        if self.canli and eksik_kare(kare, self.stereo):
            self.eksik += 1
            return None
        # Video dosyasında gerçek zaman yerine kare zamanı (hız doğru çıksın)
        t = self.kare_no / self.video_fps if self.video else time.monotonic()
        self.kare_no += 1
        if not self.stereo:
            return Kare(kare, None, t)
        w = kare.shape[1] // 2
        sol, sag = kare[:, :w], kare[:, w:]
        if self.rekt is not None:
            sol, sag = self.rekt.uygula(sol, sag)
            return Kare(sol, sag, t)
        return Kare(sol.copy(), sag.copy(), t)

    def kapat(self):
        self.cap.release()


class ArkaPlanOkuyucu:
    """Kaynağı ayrı iş parçacığında durmadan okur, ana döngüye hep en yeni kareyi verir.

    Neden: ZED X 120 FPS verirken YOLO daha yavaşsa, okuma ana döngüde olursa grab
    gecikir — hem kare kaçar hem de SVO kaydına eksik kare girer. Burada grab (ve
    dolayısıyla SVO kaydı) tam hızda sürer; işlenemeyen ara kareler atlanır.
    Hız hesabı kare zaman damgasına dayandığı için atlanan kareler hızı bozmaz."""

    def __init__(self, kaynak):
        self.kaynak = kaynak
        self._son = None
        self._kosul = threading.Condition()
        self._dur = False
        self._kaynak_bitti = False
        self._hata = None
        self.okunan = 0
        self.atlanan = 0
        self._is = threading.Thread(target=self._dongu, name="kamera", daemon=True)
        self._is.start()

    def __getattr__(self, ad):  # fx, cx, cy, baseline... kaynaktan
        return getattr(self.kaynak, ad)

    def _dongu(self):
        try:
            while not self._dur:
                kare = self.kaynak.oku()
                if kare is None:
                    if self.kaynak.bitti:
                        break
                    continue
                with self._kosul:
                    if self._son is not None:
                        self.atlanan += 1
                    self._son = kare
                    self.okunan += 1
                    self._kosul.notify()
        except Exception as e:  # ana döngüde yeniden fırlatılır
            self._hata = e
        finally:
            with self._kosul:
                self._kaynak_bitti = True
                self._kosul.notify_all()

    def oku(self, zaman_asimi=1.0):
        with self._kosul:
            self._kosul.wait_for(lambda: self._son is not None or self._kaynak_bitti, zaman_asimi)
            kare, self._son = self._son, None
        if self._hata:
            raise RuntimeError("Kamera okuma iş parçacığı hata verdi") from self._hata
        return kare

    @property
    def bitti(self):
        return self._kaynak_bitti and self._son is None

    def kapat(self):
        self._dur = True
        self._is.join(timeout=3)
        self.kaynak.kapat()


class SBSYazici:
    """Sol|sağ yan yana MP4 + kalibrasyon JSON'u. SVO'yu Mac'te (ZED SDK'sız)
    --kaynak uvc ile birebir aynı şekilde işlemek için."""

    def __init__(self, yol, kam, fps):
        self.yol, self.fps, self.vw = Path(yol), fps, None
        self.yol.with_suffix(".json").write_text(json.dumps(
            {"fx": kam.fx, "cx": kam.cx, "cy": kam.cy, "baseline": kam.baseline, "fps": fps,
             "conf_rekt": getattr(kam, "conf_rekt", False)},
            indent=2))

    def yaz(self, sol, sag):
        kare = cv2.hconcat([sol, sag])
        if self.vw is None:
            self.vw = cv2.VideoWriter(str(self.yol), cv2.VideoWriter_fourcc(*"mp4v"),
                                      self.fps, (kare.shape[1], kare.shape[0]))
        self.vw.write(kare)

    def kapat(self):
        if self.vw:
            self.vw.release()


def kamera_ac(cfg, svo_oku=None, svo_yaz=None):
    kaynak = _kaynak_ac(cfg, svo_oku, svo_yaz)
    if cfg.ARKA_PLAN_OKUMA and kaynak.canli:
        return ArkaPlanOkuyucu(kaynak)
    return kaynak


def _kaynak_ac(cfg, svo_oku, svo_yaz):
    if cfg.KAYNAK == "zedx_sdk":
        return ZedXSDK(cfg.ZEDX_COZUNURLUK, cfg.ZEDX_FPS, svo_oku, svo_yaz,
                       cfg.DERINLIK == "sdk", cfg.SDK_DERINLIK_MODU)
    if svo_oku or svo_yaz:
        raise SystemExit("SVO kayıt/oynatma sadece --kaynak zedx_sdk ile çalışır")
    if cfg.KAYNAK == "zedx_gst":
        return ZedXGStreamer(cfg.GST_GENISLIK, cfg.GST_YUKSEKLIK, cfg.ZEDX_FPS,
                             cfg.FOCAL_LENGTH, cfg.BASELINE)
    if cfg.KAYNAK == "uvc":
        from rektifiye import conf_bul
        kalib = cfg.ZED_KALIBRASYON or conf_bul(Path(__file__).parent / "kalibrasyon")
        return UVC(cfg.KAMERA, True, cfg.FOCAL_LENGTH, cfg.BASELINE,
                   cfg.UVC_COZUNURLUK, cfg.UVC_FOCAL_720, kalib)
    if cfg.KAYNAK == "mono":
        return UVC(cfg.KAMERA, False, cfg.MONO_FOCAL_LENGTH, None)
    raise ValueError(f"Bilinmeyen kaynak: {cfg.KAYNAK}")
