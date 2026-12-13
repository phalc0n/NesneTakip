"""Yörünge, renkle takip ve arka plan okuyucu testleri."""
import math
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config as cfg  # noqa: E402
from balistik import suruklenme_katsayisi, ucus_analizi  # noqa: E402
from kamera import ArkaPlanOkuyucu, Kare, Kaynak  # noqa: E402
from renk import RenkModeli  # noqa: E402
from takip import Takipci, egimden_yukari  # noqa: E402
from test_birim import vurus_senaryosu  # noqa: E402


# ------------------------------------------------------------------ balistik

def test_hava_direncsiz_analitik():
    v, aci = 10.0, math.radians(45)
    v0 = np.array([0.0, -v * math.sin(aci), v * math.cos(aci)])  # Y aşağı
    u = ucus_analizi(np.array([0.0, 1.0, 2.0]), v0, 1.0, k=0.0)
    assert u["inis_mesafesi_m"] == pytest.approx(v * v / 9.81, rel=0.005)
    assert u["ucus_suresi_s"] == pytest.approx(2 * v * math.sin(aci) / 9.81, rel=0.005)
    assert u["tepe_m"] == pytest.approx((v * math.sin(aci)) ** 2 / (2 * 9.81), rel=0.01)


def test_hava_direnci_menzili_kisaltir():
    v0 = np.array([0.0, -14.0, 14.0])
    k = suruklenme_katsayisi(0.22, 0.43)
    assert 0.010 < k < 0.016
    direncsiz = ucus_analizi(np.zeros(3), v0, 0.0, 0.0)["inis_mesafesi_m"]
    direncli = ucus_analizi(np.zeros(3), v0, 0.0, k)["inis_mesafesi_m"]
    assert 0.6 * direncsiz < direncli < 0.95 * direncsiz


def test_yerden_vurus_havalanmaz():
    u = ucus_analizi(np.zeros(3), np.array([0.0, 0.5, 8.0]), 0.0)
    assert u["inis_noktasi"] is None and u["inis_mesafesi_m"] is None


@pytest.mark.parametrize("egim", [0.0, 18.0])
def test_vurustan_inis_tahmini(monkeypatch, egim):
    """Top yerde duruyor (kamera yüksekliği bilinmiyor), 10 m/s 37° vuruluyor."""
    monkeypatch.setattr(cfg, "HAVA_DIRENCI", False)
    monkeypatch.setattr(cfg, "KAMERA_YUKSEKLIK", None)
    tk = Takipci(egimden_yukari(egim))
    hedef = np.array([0.0, -6.0, 8.0])
    o = vurus_senaryosu(tk, hedef, egim=egim)[0]
    beklenen = 2 * 6.0 * 8.0 / 9.81                    # merkez aynı yüksekliğe dönene kadar
    assert o["inis_mesafesi_m"] == pytest.approx(beklenen, rel=0.08)
    assert o["ucus_suresi_s"] == pytest.approx(2 * 6.0 / 9.81, rel=0.08)
    assert o["tepe_m"] == pytest.approx(36 / (2 * 9.81) + 0.11, rel=0.1)
    assert "yorunge" in o and len(o["yorunge"]) > 10


def test_kamera_yuksekligi_ayardan(monkeypatch):
    monkeypatch.setattr(cfg, "HAVA_DIRENCI", False)
    monkeypatch.setattr(cfg, "KAMERA_YUKSEKLIK", 0.41)  # top merkezi y=0.3 -> zemin 0.41
    o = vurus_senaryosu(Takipci(), np.array([0.0, -6.0, 8.0]))[0]
    assert o["kamera_yuksekligi_m"] == pytest.approx(0.41)
    assert o["inis_mesafesi_m"] == pytest.approx(2 * 6 * 8 / 9.81, rel=0.08)


# ------------------------------------------------------------------ renk

def sahne(top_merkez, tohum=0, bulanik=False):
    """Gri dokulu zemin + turuncu top + uzakta mavi dikkat dağıtıcı."""
    rng = np.random.default_rng(tohum)
    gri = (rng.random((360, 480)) * 120 + 60).astype(np.uint8)
    img = cv2.cvtColor(gri, cv2.COLOR_GRAY2BGR)
    cv2.circle(img, (400, 60), 15, (255, 60, 0), -1)          # mavi top
    cv2.circle(img, top_merkez, 15, (0, 120, 255), -1)        # turuncu top
    if bulanik:  # yatay hareket bulanıklığı
        img = cv2.filter2D(img, -1, np.ones((1, 15), np.float32) / 15)
    return cv2.cvtColor(img, cv2.COLOR_BGR2HSV)


def test_renk_ogren_ve_bul():
    m = RenkModeli()
    assert m.ara(sahne((200, 150)), 200, 150, 15, 60) is None  # öğrenmeden aramaz
    for i in range(4):
        m.ogren(sahne((200, 150), tohum=i), (185, 135, 215, 165))
    assert m.hazir
    kutu = m.ara(sahne((236, 162), tohum=9, bulanik=True), 225, 155, 15, 70)
    assert kutu is not None
    u, v = (kutu[0] + kutu[2]) / 2, (kutu[1] + kutu[3]) / 2
    assert abs(u - 236) < 3 and abs(v - 162) < 3


def test_renk_farkli_rengi_almaz():
    m = RenkModeli()
    for i in range(4):
        m.ogren(sahne((200, 150), tohum=i), (185, 135, 215, 165))
    # Turuncu top yok, sadece mavi top var — onu bulmamalı
    rng = np.random.default_rng(3)
    img = cv2.cvtColor((rng.random((360, 480)) * 120 + 60).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    cv2.circle(img, (220, 150), 15, (255, 60, 0), -1)
    assert m.ara(cv2.cvtColor(img, cv2.COLOR_BGR2HSV), 220, 150, 15, 70) is None


# ------------------------------------------------------------------ arka plan okuyucu

class HizliKaynak(Kaynak):
    """1 ms'de bir kare üreten sahte kamera."""

    def __init__(self, n):
        self.n, self.i = n, 0
        self.kapandi = False
        self.is_parcaciklari = set()

    def oku(self):
        self.is_parcaciklari.add(threading.current_thread().name)
        if self.i >= self.n:
            self.bitti = True
            return None
        time.sleep(0.001)
        self.i += 1
        return Kare(np.zeros((4, 4, 3), np.uint8), None, self.i / 1000)

    def kapat(self):
        self.kapandi = True


def test_arka_plan_okuyucu_en_yeni_kareyi_verir():
    kaynak = HizliKaynak(300)
    ok = ArkaPlanOkuyucu(kaynak)
    zamanlar = []
    while True:
        kare = ok.oku()
        if kare is None:
            if ok.bitti:
                break
            continue
        zamanlar.append(kare.t)
        time.sleep(0.01)  # yavaş YOLO
    ok.kapat()
    assert kaynak.is_parcaciklari == {"kamera"}            # okuma ana iş parçacığında değil
    assert all(b > a for a, b in zip(zamanlar, zamanlar[1:]))  # hiç geri gitmez, tekrar yok
    assert ok.okunan == 300 and ok.atlanan > 0
    assert len(zamanlar) + ok.atlanan == 300               # her kare ya işlendi ya atlandı
    assert kaynak.kapandi


def test_arka_plan_okuyucu_hatayi_iletir():
    class Bozuk(Kaynak):
        def oku(self):
            raise OSError("kamera koptu")

    ok = ArkaPlanOkuyucu(Bozuk())
    with pytest.raises(RuntimeError):
        for _ in range(5):
            ok.oku(0.2)


def test_beyaz_top_renksiz_mod():
    rng = np.random.default_rng(0)
    zemin = cv2.cvtColor((rng.random((360, 480)) * 60 + 40).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    zemin[:, :, 1] = np.clip(zemin[:, :, 1].astype(int) + 50, 0, 255)  # yeşilimsi çim

    def beyaz(c):
        img = zemin.copy()
        cv2.circle(img, c, 15, (235, 235, 235), -1)
        cv2.circle(img, c, 4, (20, 20, 20), -1)  # siyah desen
        return cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    m = RenkModeli()
    for _ in range(3):
        m.ogren(beyaz((200, 150)), (185, 135, 215, 165))
    assert m.mod == "renksiz"
    kutu = m.ara(beyaz((240, 170)), 228, 160, 15, 70)
    assert kutu is not None
    assert abs((kutu[0] + kutu[2]) / 2 - 240) < 3 and abs((kutu[1] + kutu[3]) / 2 - 170) < 3


# ------------------------------------------------------------------ uçuş, iniş

def tam_ucus(tk, v_dunya, sure=2.5, tohum=0, kayip=()):
    """Yerde duran top (merkez y=0.3) vurulur, yerçekimiyle uçar, yere iner ve durur.
    kayip: ölçüm gelmeyen zaman aralıkları [(t1, t2)] (YOLO kaçırdı)."""
    from mesafe import olcum_sigma
    rng = np.random.default_rng(tohum)
    g = np.array([0, 9.81, 0])
    p0, v0 = np.array([0.0, 0.3, 2.0]), np.asarray(v_dunya, float)
    t_inis = -2 * v0[1] / 9.81
    olaylar, dt = [], 1 / 60
    for i in range(int(sure * 60)):
        t = i * dt
        tau = min(max(0.0, t - 59 * dt), t_inis)
        p = p0 + v0 * tau + 0.5 * g * tau ** 2
        tk.kare_basla()
        if not any(a <= t <= b for a, b in kayip):
            s = olcum_sigma(p[2], 730.0, 0.12, "stereo", cfg)
            olcum = p + rng.normal(0, s)
            k = tk.eslestir([("sports ball", olcum, 0.9, s)], t)[0]
            if k is not None:
                tk.olcum(k, "sports ball", olcum, t, s, boyut_m=0.22)
        olaylar += tk.kare_bitir(t)
    return olaylar, p0 + v0 * t_inis + 0.5 * g * t_inis ** 2


def test_inis_olculur_ve_tahminle_karsilastirilir(monkeypatch):
    monkeypatch.setattr(cfg, "HAVA_DIRENCI", False)
    tk = Takipci()
    olaylar, inis = tam_ucus(tk, [0.0, -5.0, 7.0])
    turler = [o["tur"] for o in olaylar]
    assert turler == ["vurus", "inis"]
    o = olaylar[1]
    gercek = math.hypot(inis[0], inis[2] - 2.0)
    assert o["olculen_inis_m"] == pytest.approx(gercek, abs=0.3)
    assert o["tahmini_inis_m"] == pytest.approx(gercek, rel=0.08)
    assert o["olculen_sure_s"] == pytest.approx(10 / 9.81, abs=0.05)
    assert list(tk.izler) == [1]                  # uçuş ve iniş boyunca tek iz


def test_ucusta_yercekimli_tahmin_kaybi_kapatir(monkeypatch):
    """Tepe noktası civarında 0.35 s ölçüm yok (YOLO kaçırdı). Yerçekimli tahmin
    sayesinde top tekrar görülünce aynı ize bağlanmalı ve iniş ölçülebilmeli."""
    monkeypatch.setattr(cfg, "HAVA_DIRENCI", False)
    tk = Takipci()
    olaylar, _ = tam_ucus(tk, [0.0, -5.0, 7.0], kayip=[(1.35, 1.70)])
    assert [o["tur"] for o in olaylar] == ["vurus", "inis"]
    assert olaylar[1]["olculen_inis_m"] is not None
    assert list(tk.izler) == [1]


def test_kalman_ivme_tahmini():
    from kalman import Kalman3B
    kf = Kalman3B(np.zeros(3), 0.0)
    kf.x[3:] = [0, -5, 7]
    kf.ivme = np.array([0, 9.81, 0])
    p = kf.tahmin_konum(0.5)
    assert p == pytest.approx([0, -5 * 0.5 + 0.5 * 9.81 * 0.25, 3.5])


# ------------------------------------------------------------------ yayın

def test_yayin_sayfa_durum_ve_akis():
    import json
    import urllib.request
    from yayin import Yayin
    y = Yayin(0, adres="127.0.0.1")
    try:
        img = np.zeros((1080, 1920, 3), np.uint8)
        cv2.circle(img, (960, 540), 100, (0, 200, 255), -1)
        y.guncelle(img=img, durum={"fps": np.float64(30.0), "izler": [], "kaynak": "test",
                                   "son_vurus": {"hiz_ms": 8.6, "yorunge": np.zeros((5, 3)),
                                                 "_zemin_merkez": 0.7, "tepe_m": float("nan")}})
        taban = f"http://127.0.0.1:{y.port}"
        sayfa = urllib.request.urlopen(taban + "/", timeout=5).read().decode()
        assert "/akis" in sayfa
        d = json.loads(urllib.request.urlopen(taban + "/durum.json", timeout=5).read())
        assert d["fps"] == 30.0 and d["son_vurus"] == {"hiz_ms": 8.6, "tepe_m": None}
        with urllib.request.urlopen(taban + "/akis", timeout=5) as r:
            assert r.headers["Content-Type"].startswith("multipart/x-mixed-replace")
            bas = r.read(400)
        assert b"--kare" in bas and b"\xff\xd8" in bas        # JPEG başlangıcı
        jpeg = bas[bas.index(b"\xff\xd8"):]
        assert len(jpeg) > 0
    finally:
        y.kapat()


# ------------------------------------------------------------------ top profili

def test_top_profili(monkeypatch):
    import nesne_takip
    for ad in ("TOP_CAP", "TOP_KUTLE", "TOP_CD", "BILINEN_BOYUT", "KAYNAK"):
        monkeypatch.setattr(cfg, ad, getattr(cfg, ad))
    nesne_takip.ayarlari_uygula(nesne_takip.argumanlar(["--top", "tenis"]))
    assert (cfg.TOP_CAP, cfg.TOP_KUTLE) == (0.067, 0.058)
    assert cfg.BILINEN_BOYUT["sports ball"] == (0.067, "max")
    assert cfg.BILINEN_BOYUT["person"] == (1.70, "h")     # diğerleri bozulmadı


# ------------------------------------------------------------------ profil + model yükleme

def test_profil_isaret_ve_isinma(monkeypatch):
    import profil as pr
    saat = [0.0]
    monkeypatch.setattr(pr.time, "perf_counter", lambda: saat[0])
    p = pr.Profil()
    for i in range(pr.ISINMA + 10):
        p.kare_bitti()
        saat[0] += 0.050 if i < pr.ISINMA else 0.002   # ısınma kareleri yavaş, ortalamaya girmemeli
        p.isaret("oku")
        with p.olc("yolo"):
            saat[0] += 0.010
        p.isaret("cizim")  # olc sonrası işaret sıfırdan başlar
    p.kare_bitti()
    ort = p.ortalama_ms()
    assert p.kare == 10
    assert ort["oku"] == pytest.approx(2.0) and ort["yolo"] == pytest.approx(10.0)
    assert ort["cizim"] == pytest.approx(0.0)
    assert "83.3 FPS" in p.rapor()


@pytest.mark.parametrize("model,kirpma,pt_var,beklenen", [
    ("yolo11n.pt", None, False, ("yolo11n.pt", "yolo11n.pt")),
    ("yolo11n_640.engine", "k.engine", False, ("yolo11n_640.engine", "k.engine")),
    ("yolo11n_640.engine", None, True, ("yolo11n_640.engine", "yolo11n.pt")),
    ("yolo11n_640.engine", None, False, ("yolo11n_640.engine", None)),
])
def test_modelleri_yukle(monkeypatch, tmp_path, model, kirpma, pt_var, beklenen):
    import types
    import nesne_takip

    class SahteYOLO:
        def __init__(self, yol, task=None):
            assert task == "detect"
            self.yol = str(Path(yol).name)

    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=SahteYOLO))
    if pt_var:
        (tmp_path / "yolo11n.pt").write_bytes(b"")
    monkeypatch.setattr(cfg, "MODEL", str(tmp_path / model))
    monkeypatch.setattr(cfg, "KIRPMA_MODEL", kirpma)
    monkeypatch.setattr(cfg, "KIRPMA_TAKIP", True)
    ana, kirp = nesne_takip.modelleri_yukle()
    assert (ana.yol, kirp.yol if kirp else None) == beklenen
    assert cfg.KIRPMA_TAKIP == (beklenen[1] is not None)


# ------------------------------------------------------------------ parlaklık

def test_parlaklik_karanligi_acar_rengi_korur():
    from parlaklik import Parlaklik
    img = np.zeros((60, 80, 3), np.uint8)
    img[:, :40] = (10, 20, 60)       # koyu kırmızımsı
    img[:, 40:] = (40, 40, 40)
    p = Parlaklik(hedef=0.4, yumusatma=1.0)
    sol, sag = p.uygula(img, img.copy())
    assert p.gamma < 0.9 and sol.mean() > img.mean() * 1.5
    assert np.array_equal(sol, sag)                         # iki göze aynı tablo
    h0 = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[5, 5, 0]
    h1 = cv2.cvtColor(sol, cv2.COLOR_BGR2HSV)[5, 5, 0]
    assert abs(int(h0) - int(h1)) <= 3                      # renk tonu korunur
    aydinlik = np.full((60, 80, 3), 180, np.uint8)
    p2 = Parlaklik()
    assert p2.uygula(aydinlik)[0] is aydinlik               # aydınlık görüntüye dokunmaz


def test_hedef_sinif_top_gibi_islenir(monkeypatch):
    import nesne_takip
    for ad in ("VURUS_SINIFLARI", "KIRPMA_SINIFLARI", "RENK_SINIFLARI", "BALISTIK_SINIFLARI",
               "TOP_CAP", "TOP_KUTLE", "TOP_CD", "BILINEN_BOYUT", "ESDEGER_SINIFLAR"):
        monkeypatch.setattr(cfg, ad, getattr(cfg, ad))
    nesne_takip.ayarlari_uygula(nesne_takip.argumanlar(
        ["--hedef", "bottle", "--hedef", "cup", "--top", "teneke"]))
    assert cfg.VURUS_SINIFLARI == cfg.KIRPMA_SINIFLARI == ["bottle", "cup"]
    assert cfg.RENK_SINIFLARI == cfg.BALISTIK_SINIFLARI == ["bottle", "cup"]
    assert cfg.TOP_CAP == 0.066
    from takip import esdeger
    assert esdeger("bottle", "cup")                      # YOLO tenekeyi ikisi arasında değiştirir


def test_anlik_dosyalari_yazar(tmp_path):
    from anlik import Anlik
    a = Anlik(tmp_path / "an", aralik=1.0)
    img = np.zeros((40, 60, 3), np.uint8)
    assert a.zamani_geldi(0.0)
    a.yaz(0.0, img, img, {"fps": np.float32(20.5), "x": float("nan"), "yorunge": [1, 2]})
    assert not a.zamani_geldi(0.5) and a.zamani_geldi(1.0)
    import json
    d = json.loads((tmp_path / "an" / "durum.json").read_text())
    assert d == {"fps": 20.5, "x": None}
    assert (tmp_path / "an" / "son.jpg").exists() and (tmp_path / "an" / "ham.jpg").exists()
    a.vurus(img)
    assert (tmp_path / "an" / "vurus_1.jpg").exists()
