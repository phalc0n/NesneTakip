"""Testler için sahte pyzed.sl — gerçek ZED SDK API'sinin NesneTakip'in kullandığı kısmı.

Senaryo (ortam değişkenleriyle ayarlanır):
  - Sahne tek derinlikte (ultralytics bus.jpg). Sol görüntü sabit, sağ görüntü
    disparity = fx*B/Z kadar sola kaydırılır; derinlik haritası her yerde Z.
  - SAHTE_DURMA_KARE kare boyunca Z = SAHTE_Z0, sonra SAHTE_HIZ m/s ile uzaklaşır.
  - Kamera SAHTE_EGIM derece aşağı eğik; IMU bunu ivmeölçerden verir.
  - SAHTE_KARE kare sonra END_OF_SVOFILE_REACHED.
"""
import math
import os
from pathlib import Path

import cv2
import numpy as np

FX, B, FPS = 700.0, 0.12, 60
TOPLAM = int(os.environ.get("SAHTE_KARE", 120))
DURMA = int(os.environ.get("SAHTE_DURMA_KARE", 90))
Z0 = float(os.environ.get("SAHTE_Z0", 2.0))
HIZ = float(os.environ.get("SAHTE_HIZ", 8.0))
EGIM = float(os.environ.get("SAHTE_EGIM", 15.0))
SAHNE = os.environ.get("SAHTE_SAHNE", "otobus")   # "otobus" | "top" (bkz. sahne_top.py)


class _Enum:
    def __init__(self, ad):
        self.ad = ad

    def __repr__(self):
        return self.ad


def _enum_sinifi(ad, *uyeler):
    return type(ad, (), {u: _Enum(f"{ad}.{u}") for u in uyeler})


ERROR_CODE = _enum_sinifi("ERROR_CODE", "SUCCESS", "FAILURE", "END_OF_SVOFILE_REACHED")
RESOLUTION = _enum_sinifi("RESOLUTION", "HD1200", "HD1080", "SVGA")
DEPTH_MODE = _enum_sinifi("DEPTH_MODE", "NONE", "NEURAL_LIGHT", "NEURAL", "NEURAL_PLUS")
UNIT = _enum_sinifi("UNIT", "METER")
COORDINATE_SYSTEM = _enum_sinifi("COORDINATE_SYSTEM", "IMAGE")
VIEW = _enum_sinifi("VIEW", "LEFT", "RIGHT")
MEASURE = _enum_sinifi("MEASURE", "DEPTH")
TIME_REFERENCE = _enum_sinifi("TIME_REFERENCE", "IMAGE", "CURRENT")
SVO_COMPRESSION_MODE = _enum_sinifi("SVO_COMPRESSION_MODE", "H264", "H265", "LOSSLESS")


class InitParameters:
    def __init__(self):
        self.camera_resolution = RESOLUTION.HD1080
        self.camera_fps = 30
        self.depth_mode = DEPTH_MODE.NEURAL
        self.coordinate_units = UNIT.METER
        self.coordinate_system = COORDINATE_SYSTEM.IMAGE
        self.svo_real_time_mode = False
        self.svo = None

    def set_from_svo_file(self, yol):
        assert isinstance(yol, str)
        self.svo = yol


class RecordingParameters:
    def __init__(self, video_filename, compression_mode):
        assert isinstance(video_filename, str)
        self.video_filename, self.compression_mode = video_filename, compression_mode


class RuntimeParameters:
    pass


class Mat:
    def __init__(self):
        self._v = None

    def get_data(self):
        return self._v


class Timestamp:
    def __init__(self, ns):
        self._ns = ns

    def get_nanoseconds(self):
        return self._ns


class ImuData:
    def __init__(self, a):
        self._a = a

    def get_linear_acceleration(self):
        return list(self._a)


class SensorsData:
    def __init__(self):
        self._imu = ImuData([0, 0, 0])

    def get_imu_data(self):
        return self._imu


class CameraParameters:
    def __init__(self, fx, cx, cy):
        self.fx, self.fy, self.cx, self.cy = fx, fx, cx, cy


class CalibrationParameters:
    def __init__(self, cam):
        self.left_cam = cam
        self.right_cam = cam

    def get_camera_baseline(self):
        return B


class _Ns:
    def __init__(self, **k):
        self.__dict__.update(k)


class Camera:
    def __init__(self):
        self.acik = False
        self.kayit = None

    def open(self, p):
        assert isinstance(p.depth_mode, _Enum) and isinstance(p.camera_resolution, _Enum)
        self.p = p
        self.kare = -1
        self.acik = True
        if SAHNE == "top":
            import sahne_top
            self.top = sahne_top
            self.h, self.w = sahne_top.H, sahne_top.W
            return ERROR_CODE.SUCCESS
        self.top = None
        img = cv2.imread(str(Path(__import__("ultralytics").__file__).parent / "assets" / "bus.jpg"))
        self.sol = cv2.cvtColor(cv2.resize(img, (540, 720)), cv2.COLOR_BGR2BGRA)
        self.h, self.w = self.sol.shape[:2]
        self.kare = -1
        self.acik = True
        return ERROR_CODE.SUCCESS

    def get_camera_information(self):
        kalib = CalibrationParameters(CameraParameters(FX, self.w / 2, self.h / 2))
        return _Ns(serial_number=12345678,
                   camera_configuration=_Ns(calibration_parameters=kalib))

    def enable_recording(self, rp):
        assert isinstance(rp, RecordingParameters)
        self.kayit = rp.video_filename
        return ERROR_CODE.SUCCESS

    def disable_recording(self):
        self.kayit = None

    def _z(self):
        if self.kare < DURMA:
            return Z0
        return Z0 + HIZ * (self.kare - DURMA) / FPS

    def grab(self, rt):
        assert isinstance(rt, RuntimeParameters)
        self.kare += 1
        if self.kare >= TOPLAM:
            return ERROR_CODE.END_OF_SVOFILE_REACHED
        return ERROR_CODE.SUCCESS

    def _top_kare(self):
        if getattr(self, "_onbellek", (None,))[0] != self.kare:
            self._onbellek = (self.kare, self.top.kare(self.kare, DURMA))
        return self._onbellek[1]

    def retrieve_image(self, mat, view):
        if self.top is not None:
            sol, sag, _ = self._top_kare()
            mat._v = {VIEW.LEFT: sol, VIEW.RIGHT: sag}[view]
            return ERROR_CODE.SUCCESS
        if view is VIEW.LEFT:
            mat._v = self.sol
        elif view is VIEW.RIGHT:
            d = FX * B / self._z()
            M = np.float32([[1, 0, -d], [0, 1, 0]])
            mat._v = cv2.warpAffine(self.sol, M, (self.w, self.h), borderMode=cv2.BORDER_REPLICATE)
        else:
            raise ValueError(view)
        return ERROR_CODE.SUCCESS

    def retrieve_measure(self, mat, measure):
        assert measure is MEASURE.DEPTH
        assert self.p.depth_mode is not DEPTH_MODE.NONE, "derinlik kapalıyken DEPTH istendi"
        if self.top is not None:
            mat._v = self._top_kare()[2]
            return ERROR_CODE.SUCCESS
        d = np.full((self.h, self.w), self._z(), np.float32)
        d[:20] = np.nan  # gerçek haritadaki geçersiz pikselleri taklit et
        mat._v = d
        return ERROR_CODE.SUCCESS

    def get_timestamp(self, ref):
        return Timestamp(int(1_000_000_000 + self.kare * 1e9 / FPS))

    def get_sensors_data(self, sd, ref):
        t = math.radians(EGIM)
        # Gerçek SDK'nın işaret kuralını bilmediğimiz için bilerek ters işaret:
        # Takipci işareti kendisi düzeltmeli.
        sd._imu = ImuData(np.array([0.0, math.cos(t), math.sin(t)]) * 9.81)
        return ERROR_CODE.SUCCESS

    def close(self):
        self.acik = False
