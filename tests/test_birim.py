"""Kamerasız birim testleri: python -m pytest tests -q"""
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config as cfg  # noqa: E402
from mesafe import olcum_sigma, sdk_mesafe, stereo_mesafe  # noqa: E402
from takip import Takipci, acilar, egimden_yukari, hizalama_matrisi, yon_metni  # noqa: E402


def doku(h=480, w=640, tohum=0):
    rng = np.random.default_rng(tohum)
    return cv2.GaussianBlur((rng.random((h, w)) * 255).astype(np.uint8), (5, 5), 0)


@pytest.mark.parametrize("disp", [12.0, 37.4, 88.0, 210.6])
def test_stereo_mesafe_bilinen_disparity(disp):
    sol = doku()
    M = np.float32([[1, 0, -disp], [0, 1, 0]])
    sag = cv2.warpAffine(sol, M, (sol.shape[1], sol.shape[0]), borderMode=cv2.BORDER_REFLECT)
    kutu = (300, 150, 420, 300)
    r = stereo_mesafe(sol, sag, kutu, 700.0, 0.12, 1.0, 400, 0.5)
    assert r is not None
    mesafe, d, _ = r
    assert abs(d - disp) < 0.3
    assert abs(mesafe - 700 * 0.12 / disp) / mesafe < 0.02


def test_stereo_duzeltme_modeli():
    """USB ZED conf düzeltmesi: 1/Z = A·u + C + D·u²; ham disparity aynen döner, ters işlem tutarlı."""
    import config as cfg
    from mesafe import disparity_mesafe, mesafe_disparity
    sol = doku()
    M = np.float32([[1, 0, -88.0], [0, 1, 0]])
    sag = cv2.warpAffine(sol, M, (sol.shape[1], sol.shape[0]), borderMode=cv2.BORDER_REFLECT)
    duz = cfg.CONF_REKT_DUZELTME
    mesafe, d, _ = stereo_mesafe(sol, sag, (300, 150, 420, 300), 700.0, 0.12, 1.0, 400, 0.5, duzeltme=duz)
    assert abs(d - 88.0) < 0.3
    u = d / 700.0
    assert mesafe == pytest.approx(1 / (duz[0] * u + duz[1] + duz[2] * u * u))
    # 2026-12-13 ölçüm noktaları (ham disparity, 2K fx=1414): 0.53 / 0.78 / 1.03 / ~2.9 m
    for d_ham, gercek in ((320.2, 0.529), (201.8, 0.779), (141.4, 1.029), (30.8, 2.9)):
        assert disparity_mesafe(d_ham, 1413.96, 0.12, 1.0, duz) == pytest.approx(gercek, rel=0.01)
        assert mesafe_disparity(gercek, 1413.96, 0.12, 1.0, duz) == pytest.approx(
            d_ham, rel=0.02)
    for x in (5.0, 50.0, 300.0):   # ters dönüşüm
        Z = disparity_mesafe(x, 1414, 0.12, 1.1, duz)
        assert mesafe_disparity(Z, 1414, 0.12, 1.1, duz) == pytest.approx(x)
    assert disparity_mesafe(88.0, 700, 0.12, 1.0) == pytest.approx(700 * 0.12 / 88)


def test_mesafe_testi_duzeltmeyle_oneri():
    import config as cfg
    from mesafe import mesafe_disparity
    from mesafe_testi import ozet
    fx, duz = 1413.96, cfg.CONF_REKT_DUZELTME
    G = np.array([0.53, 0.78, 1.03, 2.9])
    d = np.array([mesafe_disparity(g, fx, 0.12, 1.0, duz) for g in G])   # düzeltme doğruysa hata ~0
    o = ozet([{"gercek": g, "disparity": x} for g, x in zip(G, d)], 0.12 * fx, 1.0, duz, fx)
    assert o["ort_mutlak_yuzde"] < 0.01 and abs(o["kalib_oneri"] - 1.0) < 1e-6


def test_stereo_sol_kenar_reddedilir():
    sol = doku()
    sag = np.roll(doku(tohum=1), 0)  # alakasız görüntü: eşleşme olmamalı
    assert stereo_mesafe(sol, sag, (0, 100, 60, 200), 700, 0.12, 1, 400, 0.55) is None


def test_sdk_mesafe_nan_ve_arka_plan():
    d = np.full((100, 100), 5.0, np.float32)   # arka plan 5 m
    d[30:70, 30:70] = 1.5                       # nesne 1.5 m
    d[48:52, 48:52] = np.nan
    assert sdk_mesafe(d, (25, 25, 75, 75)) == pytest.approx(1.5)
    assert sdk_mesafe(np.full((10, 10), np.nan), (0, 0, 10, 10)) is None


def test_hizalama_egim():
    for egim in (0, 10, 25, -20):
        u = egimden_yukari(egim)
        R = hizalama_matrisi(u)
        assert np.allclose(R @ u, [0, -1, 0], atol=1e-9)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)
    # 15° aşağı bakan kamera, optik eksen boyunca giden cisim: dünyada 15° aşağı iner
    R = hizalama_matrisi(egimden_yukari(15))
    yuk, yatay = acilar(R @ np.array([0, 0, 5.0]))
    assert yuk == pytest.approx(-15, abs=1e-6) and yatay == pytest.approx(0, abs=1e-6)


def test_takipci_imu_isaret_duzeltme():
    tk = Takipci()
    tk.yukari_guncelle(-egimden_yukari(12), alfa=1.0)  # ters işaretli IMU
    on, yan = tk.egim()
    assert on == pytest.approx(12, abs=1e-6) and yan == pytest.approx(0, abs=1e-6)


def test_yon_metni():
    assert yon_metni(np.array([0, 0, 0.05])) == "duruyor"
    assert yon_metni(np.array([2.0, -1.5, -3.0])) == "yaklasiyor, saga, yukari"


def vurus_senaryosu(tk, v_vurus, egim=0.0, tohum=0, guven=0.9):
    """Top 2 m'de 1 s durur, sonra v_vurus ile gider. 60 FPS, gürültülü ölçüm."""
    rng = np.random.default_rng(tohum)
    R_ters = hizalama_matrisi(egimden_yukari(egim)).T  # dünya -> kamera
    v_kam = R_ters @ np.asarray(v_vurus, float)
    # Havalanan top yerçekimiyle yavaşlar; yerde giden topu zemin taşır
    g_kam = R_ters @ np.array([0, 9.81, 0]) if v_vurus[1] < 0 else np.zeros(3)
    p0 = p = np.array([0.0, 0.3, 2.0])
    olaylar, dt = [], 1 / 60
    for i in range(110):
        t = i * dt
        if i >= 60:  # vuruş 59. ile 60. kare arasında
            tau = t - 59 * dt
            p = p0 + v_kam * tau + 0.5 * g_kam * tau ** 2
        sigma = olcum_sigma(p[2], 730.0, 0.12, "stereo", cfg)
        olcum = p + rng.normal(0, sigma)
        tk.kare_basla()
        kimlik = tk.eslestir([("sports ball", olcum, guven, sigma)], t)[0]
        if kimlik is not None:
            tk.olcum(kimlik, "sports ball", olcum, t, sigma, boyut_m=0.22)
        olaylar += tk.kare_bitir(t)
    return olaylar


@pytest.mark.parametrize("hedef", [[4.0, -3.0, 9.0], [10.0, -8.0, 22.0]])
def test_vurus_analizi(hedef):
    """Normal ve sert (~25 m/s) vuruş: iz kopmamalı, tek olay, doğru hız ve açı."""
    tk = Takipci(egimden_yukari(0))
    hedef = np.array(hedef)
    olaylar = vurus_senaryosu(tk, hedef)
    assert len(olaylar) == 1
    o = olaylar[0]
    assert o["id"] == 1 and list(tk.izler) == [1]  # hep aynı iz
    assert o["yontem"] == "balistik"
    assert o["hiz_ms"] == pytest.approx(np.linalg.norm(hedef), rel=0.06)
    beklenen_yuk, beklenen_yatay = acilar(hedef)
    assert o["yukselis_derece"] == pytest.approx(beklenen_yuk, abs=3)
    assert o["yatay_derece"] == pytest.approx(beklenen_yatay, abs=3)
    assert o["mesafe_m"] == pytest.approx(math.hypot(0.3, 2.0), abs=0.1)


S = np.full(3, 0.01)


def test_dusuk_guven_iz_acamaz_ama_surdurur():
    tk = Takipci()
    p = np.array([0.0, 0.3, 2.0])
    assert tk.eslestir([("sports ball", p, 0.2, S)], 0.0) == [None]       # yeni iz yok
    assert tk.eslestir([("sports ball", p, 0.6, S)], 0.0) == [1]
    tk.kare_basla()
    tk.olcum(1, "sports ball", p, 0.0, np.full(3, 0.01))
    tk.kare_basla()
    assert tk.eslestir([("sports ball", p + 0.05, 0.2, S)], 1 / 60) == [1]  # var olanı sürdürür
    tk.kare_basla()
    # Farklı sınıf ve uzaktaki tespit bu ize bağlanmaz
    assert tk.eslestir([("cup", p, 0.9, S), ("sports ball", p + [3, 0, 0], 0.9, S)], 2 / 60) == [2, 3]


def test_iki_nesne_karismaz():
    tk = Takipci()
    a, b = np.array([-0.4, 0.3, 2.0]), np.array([0.4, 0.3, 2.0])
    for i in range(30):
        t = i / 60
        tk.kare_basla()
        pa, pb = a + [i * 0.01, 0, 0], b - [i * 0.01, 0, 0]  # birbirine yaklaşıyorlar
        ids = tk.eslestir([("sports ball", pb, 0.9, S), ("sports ball", pa, 0.9, S)], t)
        for k, p in zip(ids, (pb, pa)):
            tk.olcum(k, "sports ball", p, t, np.full(3, 0.01))
    assert sorted(tk.izler) == [1, 2]
    assert tk.izler[1].kf.konum[0] > tk.izler[2].kf.konum[0]  # ilk görülen sağdaki (b) hep 1


def test_vurus_egik_kamera():
    egim = 20.0
    tk = Takipci(egimden_yukari(egim))
    hedef = np.array([0.0, -4.0, 6.0])  # dünyada ~34° yükseliş
    o = vurus_senaryosu(tk, hedef, egim=egim)[0]
    assert o["yukselis_derece"] == pytest.approx(acilar(hedef)[0], abs=4)


def test_duran_topta_sahte_vurus_yok():
    tk = Takipci()
    assert vurus_senaryosu(tk, [0, 0, 0]) == []


def test_vurus_sadece_top_siniflarinda(monkeypatch):
    """Canlı ZED testinde insan/TV kutusu titremesi 40 sahte vuruş üretti."""
    tk = Takipci(np.array([0.0, -1.0, 0.0]))
    S = np.full(3, 0.01)
    olaylar = []
    for i in range(40):
        t = i / 15
        p = np.array([0.0, 0.0, 3.0]) if i < 20 else np.array([0.0, 0.0, 3.0 + 6.0 * (t - 20 / 15)])
        tk.kare_basla()
        k = tk.eslestir([("person", p, 0.9, S)], t)[0]
        tk.olcum(k, "person", p, t, S)
        olaylar += tk.kare_bitir(t)
    assert not any(o["tur"] == "vurus" for o in olaylar)


def test_vurus_dusuk_fps_en_az_uc_olcum(monkeypatch):
    """15 FPS'te 0.12 s'lik pencereye 1-2 kare düşer; pencere 3 ölçüm olana kadar uzamalı."""
    monkeypatch.setattr(cfg, "BALISTIK_SINIFLARI", [])
    tk = Takipci(np.array([0.0, -1.0, 0.0]))
    S = np.full(3, 0.005)
    olaylar = []
    for i in range(30):
        t = i / 15
        p = np.array([0.0, 0.0, 3.0]) if i < 15 else np.array([0.0, 0.0, 3.0 + 6.0 * (t - 1.0)])
        tk.kare_basla()
        k = tk.eslestir([("sports ball", p, 0.9, S)], t)[0]
        tk.olcum(k, "sports ball", p, t, S, boyut_m=0.22)
        olaylar += tk.kare_bitir(t)
    v = [o for o in olaylar if o["tur"] == "vurus"]
    assert len(v) == 1 and v[0]["olcum_sayisi"] >= 3
    assert v[0]["hiz_ms"] == pytest.approx(6.0, abs=0.3)


def test_esdeger_siniflar_tek_iz(monkeypatch):
    """Teneke bir karede bottle, sonrakinde cup: aynı iz sürmeli."""
    monkeypatch.setattr(cfg, "ESDEGER_SINIFLAR", [["bottle", "cup"]])
    tk = Takipci(np.array([0.0, -1.0, 0.0]))
    S = np.full(3, 0.01)
    p = np.array([0.0, 0.0, 1.0])
    tk.kare_basla()
    k1 = tk.eslestir([("bottle", p, 0.9, S)], 0.0)[0]
    tk.olcum(k1, "bottle", p, 0.0, S)
    tk.kare_basla()
    k2 = tk.eslestir([("cup", p + 0.01, 0.9, S)], 0.1)[0]
    assert k2 == k1
    tk.kare_basla()
    assert tk.eslestir([("person", p, 0.9, S)], 0.2)[0] != k1   # başka sınıf karışmaz


def test_gorunen_hiz_duran_nesnede_sakin_harekette_hizli():
    """Duran nesnede stereo/kutu titremesi hız diye gösterilmez; yürüyüş ve vuruş
    gösterilen hıza ~1-2 karede yansır (hızlı filtre takip için ayrı kalır)."""
    import numpy as np
    from takip import Iz
    rng = np.random.default_rng(0)
    sg = np.array([0.012, 0.012, 0.015])     # USB ZED 2K'da ~4 m'de ölçülen titreme
    x, dt = np.array([0.0, 0.0, 4.0]), 0.08
    iz = Iz("sports ball", x + rng.normal(0, sg), 0.0)
    gor, hizli = [], []
    for i in range(1, 40):                    # 3 s duruyor
        iz.guncelle(x + rng.normal(0, sg), i * dt, sg)
        if i > 5:
            gor.append(np.linalg.norm(iz.gorunen_hiz))
            hizli.append(np.linalg.norm(iz.kf.hiz))
    assert np.mean(gor) < 0.08 and max(gor) < 0.3
    assert np.mean(gor) < 0.5 * np.mean(hizli)
    v = np.array([1.5, 0.0, 0.0])             # yürümeye başladı
    for i in range(40, 44):
        x = x + v * dt
        iz.guncelle(x + rng.normal(0, sg), i * dt, sg)
    assert abs(np.linalg.norm(iz.gorunen_hiz) - 1.5) < 0.5
    v = np.array([0.0, -5.0, -10.0])          # vuruş
    for i in range(44, 47):
        x = x + v * dt
        iz.guncelle(x + rng.normal(0, sg), i * dt, sg)
    assert np.linalg.norm(iz.gorunen_hiz) > 8


def test_arayuz_ayar_dogrulama_ve_hedef():
    import pytest
    import config as cfg
    from arayuz import ayar_dogrula, ayarlar_durumu, hedef_ayarla
    assert ayar_dogrula("GUVEN", "0.4") == 0.4
    assert ayar_dogrula("GORUNTU_BOYUTU", 960) == 960
    assert ayar_dogrula("RENK_TAKIP", False) is False
    for ad, deger in (("GUVEN", 2.0), ("GORUNTU_BOYUTU", 777), ("RENK_TAKIP", "evet"), ("MODEL", "x.pt")):
        with pytest.raises(ValueError):
            ayar_dogrula(ad, deger)
    assert set(ayarlar_durumu()) >= {"GUVEN", "KIRPMA_TAKIP"}
    eski = (cfg.HEDEF_SINIFLARI, cfg.KIRPMA_SINIFLARI, cfg.ESDEGER_SINIFLAR, cfg.VURUS_SINIFLARI,
            cfg.RENK_SINIFLARI, cfg.BALISTIK_SINIFLARI)
    try:
        from takip import esdeger
        hedef_ayarla(["bottle", "sports ball"], {"bottle", "sports ball", "person"})
        assert cfg.KIRPMA_SINIFLARI == ["bottle", "sports ball"]
        assert esdeger("bottle", "cup") and not esdeger("bottle", "sports ball")   # hedefler karışmaz
        with pytest.raises(ValueError):
            hedef_ayarla(["uzayli"], {"bottle"})
        with pytest.raises(ValueError):
            hedef_ayarla([], {"bottle"})
    finally:
        (cfg.HEDEF_SINIFLARI, cfg.KIRPMA_SINIFLARI, cfg.ESDEGER_SINIFLAR, cfg.VURUS_SINIFLARI,
         cfg.RENK_SINIFLARI, cfg.BALISTIK_SINIFLARI) = eski



def test_masaustu_pencere_sahte_durumla_cizilir():
    """Qt penceresi ekransız (offscreen) kurulur; sahte durumla bütün paneller hatasız
    güncellenir ve düğmeler köprüye komut koyar."""
    import os
    import threading
    import numpy as np
    import pytest
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from arayuz import Kopru, ayarlar_durumu
    from masaustu import AnaPencere
    app = QApplication.instance() or QApplication([])
    kopru = Kopru()
    dur = threading.Event()
    th = threading.Thread(target=dur.wait, daemon=True)
    th.start()
    try:
        p = AnaPencere(kopru, th, [])
        kopru.guncelle(img=np.zeros((1242, 2208, 3), np.uint8), durum={
            "fps": 12.3, "cozunurluk": [2208, 1242], "profil_ms": {"yolo": 60.0},
            "izler": [{"id": 3, "sinif": "bottle", "mesafe_m": 0.53, "hiz_ms": 0.0, "yon": "duruyor",
                       "kaynak": "yolo", "hedef": True, "maks_hiz": 0.4, "tahmin": False},
                      {"id": 5, "sinif": "person", "mesafe_m": 2.1, "hiz_ms": 0.6, "yon": "saga",
                       "kaynak": "yolo", "hedef": False, "maks_hiz": 1.0, "tahmin": True}],
            "arayuz": {"duraklatildi": False, "kare": 10, "okunan": 90, "eksik": 10, "gamma": None,
                       "model": "yolo11s.pt", "cihaz": "mps", "fp16": True, "kayit": "olcum_x.csv",
                       "hedefler": ["bottle", "cup"], "ayarlar": ayarlar_durumu(),
                       "tum_siniflar": ["bottle", "cup", "person"],
                       "seri": [(i * 0.1, 3, 0.5 + 0.01 * i, 0.1) for i in range(50)],
                       "vuruslar": [{"sinif": "bottle", "id": 3, "saat": "12:00:00", "hiz_kmh": 20.0,
                                     "yukselis_derece": 10, "yatay_derece": 5, "mesafe_m": 1.0}],
                       "mesafe_testi": {"ilerleme": {"gercek": 2.0, "n": 7, "hedef": 30}, "kalib": 1.0,
                                        "csv": "mesafe_testi_x.csv",
                                        "sonuclar": [{"saat": "12:00:00", "gercek": 1.0, "olculen": 1.04,
                                                      "sapma": 0.004, "n": 30, "hata": 0.04, "yuzde": 4.0,
                                                      "disparity": 163.2, "kalib": 1.0}],
                                        "ozet": {"n": 1, "ort_yuzde": 4.0, "ort_mutlak_yuzde": 4.0,
                                                 "maks_mutlak_yuzde": 4.0, "kalib_simdi": 1.0,
                                                 "kalib_oneri": 0.9615, "oneri_mutlak_yuzde": 0.0, "d0": None}},
                       "oturum": {"saat": "12:00:00", "siniflar": ["bottle", "cup"], "sure_s": 12.0,
                                  "hedef_sure_s": 30.0, "bitti": False, "gorunur_s": 10.5, "gorunur_yuzde": 87.5,
                                  "olcum": 120, "kayip": 1, "iz_sayisi": 2, "yol_m": 0.4, "ort_mesafe": 1.2,
                                  "min_mesafe": 1.1, "maks_mesafe": 1.4, "ort_hiz": 0.1, "maks_hiz": 0.8,
                                  "hareketli_yuzde": 12.0},
                       "oturumlar": [{"saat": "11:59:00", "siniflar": ["bottle"], "sure_s": 30.0,
                                      "hedef_sure_s": 30.0, "bitti": True, "gorunur_s": 3.0, "gorunur_yuzde": 10.0,
                                      "olcum": 30, "kayip": 0, "iz_sayisi": 1, "yol_m": 0.0}],
                       "elenen_vurus": 2, "gunluk": [{"saat": "12:00:01", "metin": "GUVEN: hata", "tur": "hata"},
                                  {"saat": "12:00:00", "metin": "Başladı", "tur": "bilgi"}]}})
        p._kare_guncelle()
        p._durum_guncelle()
        p.grab()   # paintEvent'leri çalıştır
        assert p.tablo.rowCount() == 2 and p.hedef_icerik.isVisibleTo(p)
        assert "0.53" in p.l_mesafe.text() and p.b_kayit.text() == "Kaydı durdur"
        p.b_duraklat.click()
        p.b_foto.click()
        assert [kopru.komutlar.get_nowait()["komut"] for _ in range(2)] == ["duraklat", "foto"]
        p._ayar_kontrolleri["GUVEN"][1].setValue(0.5)
        assert kopru.komutlar.get_nowait() == {"komut": "ayar", "ad": "GUVEN", "deger": 0.5}
        assert p.mt_tablo.rowCount() == 1 and "+4.0" == p.mt_tablo.item(0, 3).text()
        assert p.b_mt_olc.text() == "İptal" and p.b_mt_uygula.isEnabled()
        p.b_mt_uygula.click()
        assert kopru.komutlar.get_nowait() == {"komut": "kalib_uygula", "deger": 0.9615}
        p.b_mt_olc.click()
        assert kopru.komutlar.get_nowait() == {"komut": "mesafe_iptal"}
        assert p.b_ot.text() == "Bitir" and "10.5 s" in p.l_ot.text() and "1.20 m" in p.l_ot.text()
        assert p.ot_tablo.rowCount() == 1 and p.ot_tablo.item(0, 2).text() == "–"
        p.b_ot.click()
        assert kopru.komutlar.get_nowait() == {"komut": "oturum_bitir"}
    finally:
        dur.set()


def test_kalici_ayarlar_kaydet_oku_uygula(monkeypatch):
    import json
    import config as cfg
    import arayuz
    for ad in ("GUVEN", "RENK_TAKIP", "CALIBRATION_FACTOR", "HEDEF_SINIFLARI", "VURUS_SINIFLARI",
               "KIRPMA_SINIFLARI", "RENK_SINIFLARI", "BALISTIK_SINIFLARI"):
        monkeypatch.setattr(cfg, ad, getattr(cfg, ad))       # test sonunda geri alınsın
    monkeypatch.setattr(arayuz, "VARSAYILAN", arayuz.kalici_anlik())
    assert arayuz.kalici_oku() is None and arayuz.kalici_durum() == "varsayilan"
    cfg.GUVEN, cfg.CALIBRATION_FACTOR = 0.5, 1.05
    arayuz.hedef_ayarla(["bottle", "cup"], {"bottle", "cup", "person"})
    assert arayuz.kalici_durum() == "degisti"
    yol = arayuz.kalici_yaz()
    assert arayuz.kalici_durum() == "kayitli"
    veri = json.loads(yol.read_text())
    assert veri["ayarlar"]["GUVEN"] == 0.5 and veri["hedefler"] == ["bottle", "cup"]
    # başka bir açılış: config varsayılanda, dosya okunup uygulanır; geçersizler atlanır
    cfg.GUVEN, cfg.CALIBRATION_FACTOR = 0.35, 1.0
    veri["ayarlar"]["RENK_TAKIP"] = "evet"
    veri["ayarlar"]["YOK_BOYLE"] = 1
    uyarilar = arayuz.kalici_uygula(veri, {"bottle", "cup", "person"})
    assert cfg.GUVEN == 0.5 and cfg.CALIBRATION_FACTOR == 1.05 and cfg.HEDEF_SINIFLARI == ["bottle", "cup"]
    assert len(uyarilar) == 2
    yol.write_text("{bozuk")
    with pytest.raises(ValueError):
        arayuz.kalici_oku()
    arayuz.kalici_sil()
    assert not yol.exists()


def test_masaustu_kamera_sagligi_ve_ayar_kaydi():
    import os
    import threading
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from arayuz import Kopru
    from masaustu import AnaPencere
    app = QApplication.instance() or QApplication([])
    kopru = Kopru()
    dur = threading.Event()
    th = threading.Thread(target=dur.wait, daemon=True)
    th.start()
    try:
        p = AnaPencere(kopru, th, [])
        kam = {"canli": True, "fps": 15.0, "beklenen": [2208, 1242, 15]}
        d = {"fps": 12.0, "cozunurluk": [2208, 1242]}
        # sağlıklı: 5 s boyunca 70 kare, 2 bozuk
        for i in range(6):
            u, bozuk = p._kamera_sagligi(d, {"okunan": 14 * i, "eksik": 0 if i < 5 else 2, "kamera": kam}, 100 + i)
        assert u == [] and bozuk < 10
        # dock: 3840x1080 @ 2 FPS, yarı kareler bozuk, işleme 2 FPS
        p._saglik.clear()
        kam2 = {"canli": True, "fps": 2.0, "beklenen": [2208, 1242, 15]}
        d2 = {"fps": 2.0, "cozunurluk": [1920, 1080]}
        for i in range(7):
            u, bozuk = p._kamera_sagligi(d2, {"okunan": 2 * i, "eksik": 2 * i, "kamera": kam2}, 200 + i)
        assert bozuk == pytest.approx(50)
        metin = " ".join(u)
        assert "3840×1080" in metin and "bozuk" in metin and "yavaş" in metin and "doğrudan" in metin
        # hiç kare gelmedi (USB 20 s'de tek kare vermişti)
        p._t_acilis -= 30
        p._durum_guncelle()
        assert p.l_saglik.isVisibleTo(p) and "görüntü gelmedi" in p.l_saglik.text()
        p._ayar_kayit("degisti")
        assert p.b_ayar_kaydet.isEnabled() and "kaydedilmedi" in p.l_ayar_kayit.text()
        p.b_ayar_kaydet.click()
        assert kopru.komutlar.get_nowait() == {"komut": "ayarlari_kaydet"}
        p._ayar_kayit("kayitli")
        assert not p.b_ayar_kaydet.isEnabled() and p.b_ayar_sifirla.isEnabled()
        p._ayar_kayit("varsayilan")
        assert not p.b_ayar_sifirla.isEnabled()
    finally:
        dur.set()


def test_masaustu_secim_tiklama_ve_grafik():
    """Videoya tıklama iz_sec komutu yollar; seçili iz hedef kartında, tabloda ilk sırada
    ve grafikte gösterilir (hedef sınıfı olmasa da)."""
    import os
    import threading
    import pytest
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from arayuz import Kopru, ayarlar_durumu
    from masaustu import AnaPencere
    app = QApplication.instance() or QApplication([])
    kopru = Kopru()
    dur = threading.Event()
    th = threading.Thread(target=dur.wait, daemon=True)
    th.start()
    try:
        p = AnaPencere(kopru, th, [])
        p.resize(1500, 940)
        kopru.guncelle(img=np.zeros((621, 1104, 3), np.uint8), durum={
            "fps": 12.0, "cozunurluk": [2208, 1242],
            "izler": [{"id": 3, "sinif": "bottle", "mesafe_m": 0.53, "hiz_ms": 0.0, "yon": "duruyor",
                       "kaynak": "yolo", "hedef": True, "maks_hiz": 0.1, "tahmin": False, "secili": False},
                      {"id": 5, "sinif": "person", "mesafe_m": 2.1, "hiz_ms": 0.6, "yon": "saga",
                       "kaynak": "yolo", "hedef": False, "maks_hiz": 1.0, "tahmin": False, "secili": True}],
            "arayuz": {"duraklatildi": False, "kare": 10, "okunan": 90, "eksik": 0, "gamma": None,
                       "model": "yolo11s.pt", "cihaz": "mps", "fp16": True, "kayit": None,
                       "hedefler": ["bottle"], "ayarlar": ayarlar_durumu(), "tum_siniflar": ["bottle", "person"],
                       "seri": [(i * 0.1, 3, 0.53, 0.0) for i in range(50)]
                               + [(i * 0.1, 5, 2.0 + 0.01 * i, 0.6) for i in range(40)],
                       "gunluk": [], "oturum": None, "oturumlar": [], "secili": 5}})
        p._kare_guncelle()
        p._durum_guncelle()
        p.grab()
        assert "person" in p.l_hedef_ust.text() and "seçili" in p.l_hedef_ust.text()
        assert "2.10" in p.l_mesafe.text() and p.b_birak.isVisibleTo(p)
        assert "#5" in p.tablo.item(0, 0).text() and "person #5" in p.l_grafik_iz.text()
        assert "2.00–2.39 m" in p.l_grafik_ozet.text()
        g = p.goruntu
        QTest.mouseClick(g, Qt.LeftButton, Qt.NoModifier, g.rect().center())
        k = kopru.komutlar.get_nowait()
        assert k["komut"] == "iz_sec" and abs(k["x"] - 0.5) < 0.01 and abs(k["y"] - 0.5) < 0.01
        QTest.mouseClick(g, Qt.RightButton, Qt.NoModifier, QPoint(5, 5))
        assert kopru.komutlar.get_nowait() == {"komut": "iz_sec"}
        p._tablo_tik(1, 0)                       # bottle #3 satırı
        assert kopru.komutlar.get_nowait() == {"komut": "iz_sec", "id": 3}
        p._tablo_tik(0, 0)                       # seçili satıra tekrar: bırak
        assert kopru.komutlar.get_nowait() == {"komut": "iz_sec", "id": None}
        p.b_birak.click()
        assert kopru.komutlar.get_nowait() == {"komut": "iz_sec"}
        # fareyle grafikte değer okuma çizimi hata vermesin
        p.g_mesafe._fare = p.g_mesafe.width() - 20
        p.g_mesafe.grab()
    finally:
        dur.set()


@pytest.mark.parametrize("kayma", [0.15, 0.3, 0.5])
def test_kutu_kaymasi_sahte_vurus_uretmez(kayma):
    """Canlıda 3-4 m'deki tenekede YOLO kutusu 2 kare yandaki nesneye kayıp dönünce
    0.01-0.23 m/s'lik 'VURUŞ' olayları çıkıyordu. Gerçek ölçülen gürültüyle, 10 FPS."""
    toplam_red = 0
    for tohum in range(10):
        rng = np.random.default_rng(tohum)
        tk = Takipci(np.array([0.0, -1.0, 0.0]))
        p0 = np.array([0.3, 0.4, 3.5])
        olaylar = []
        for i in range(300):
            t = i * 0.1
            p = p0 + rng.normal(0, [0.019, 0.011, 0.03])
            if i % 100 in (50, 51):
                p = p + [kayma, 0, 0]
            s = olcum_sigma(p[2], 1414, 0.12, "stereo", cfg)
            tk.kare_basla()
            k = tk.eslestir([("sports ball", p, 0.9, s)], t)[0]
            if k is not None:
                tk.olcum(k, "sports ball", p, t, s, boyut_m=0.07)
            olaylar += tk.kare_bitir(t)
        assert not [o for o in olaylar if o["tur"] == "vurus"]
        toplam_red += tk.reddedilen_vurus
    if kayma >= 0.3:
        assert toplam_red > 0   # tetik gerçekten çalıştı ve doğrulama eledi


def test_mesafe_testi_olcum_ve_kalibrasyon_onerisi(tmp_path):
    """Ham ölçümler toplanır, CSV'ye yazılır; katsayı ve disparity kayması geri bulunur."""
    import pytest
    from mesafe_testi import ORNEK_SAYISI, MesafeTesti, ozet
    bf, k_gercek, d0 = 0.12 * 1414.0, 1.05, 2.0
    mt = MesafeTesti(bf, tmp_path)
    rng = np.random.default_rng(0)
    for G in (0.5, 1.0, 2.0, 3.0):
        mt.basla(G, 0.0)
        d_gercek = bf * k_gercek / G - d0           # kameranın gördüğü (kaymış) disparity
        r = None
        for i in range(ORNEK_SAYISI):
            Z = bf * 1.0 / (d_gercek + rng.normal(0, 0.05))   # kalib=1.0 ile ölçülen
            r = mt.ekle(Z, 1.0, i * 0.1)
        assert r and r["n"] == ORNEK_SAYISI and r["gercek"] == G
    o = mt.ozet(1.0)
    assert o["n"] == 4 and o["d0"] == pytest.approx(d0, abs=0.3)
    assert o["kalib_d0"] == pytest.approx(k_gercek, abs=0.01)
    assert o["d0_mutlak_yuzde"] < 0.5 < o["ort_mutlak_yuzde"]
    # tek katsayı ölçeği düzeltir: önerilen katsayıyla hata azalır
    assert o["oneri_mutlak_yuzde"] < o["ort_mutlak_yuzde"]
    # disparity saklandığı için katsayı değişince özet yeniden hesaplanır
    assert ozet(mt.sonuclar, bf, o["kalib_oneri"])["ort_mutlak_yuzde"] == pytest.approx(
        o["oneri_mutlak_yuzde"], abs=1e-6)
    satirlar = mt.csv_yolu.read_text().strip().splitlines()
    assert len(satirlar) == 5 and satirlar[0].startswith("saat,gercek,olculen")


def test_mesafe_testi_hedef_gorunmezse_hata(tmp_path):
    import pytest
    from mesafe_testi import MAKS_SURE, MesafeTesti
    mt = MesafeTesti(169.7, tmp_path)
    mt.basla(1.0, 0.0)
    assert mt.ekle(None, 1.0, 1.0) is None and mt.ilerleme()["n"] == 0
    with pytest.raises(ValueError, match="hedef görünüyor mu"):
        mt.ekle(1.0, 1.0, MAKS_SURE + 0.1)
    assert mt.aktif is None and not mt.sonuclar
    with pytest.raises(ValueError):
        mt.basla(0.05, 0.0)


def test_takip_oturumu_ozet():
    """1 s görünür, 0.5 s boşluk (sayılmaz), yeni kimlikle 1 s daha; hız ve yol."""
    import pytest
    from oturum import TakipOturumu
    o = TakipOturumu(["bottle"], 0, 0.0)
    t = 0.0
    for i in range(11):                       # #1: 0.0–1.0 s duruyor, 2 m
        o.kare(t, [{"id": 1, "Z": 2.0, "hiz": 0.0, "konum": [0, 0, 2.0], "hareket": False, "olculdu": True}])
        t += 0.1
    for i in range(5):                        # görülmüyor (tahminle taşınıyor)
        o.kare(t, [{"id": 1, "Z": 2.0, "hiz": 0.0, "konum": [0, 0, 2.0], "hareket": False, "olculdu": False}])
        t += 0.1
    o.kare(t, [])                             # iz silindi
    t += 0.1
    for i in range(11):                       # #4: 1 m/s ile 1 m yürüyor, 3 m'de
        o.kare(t, [{"id": 4, "Z": 3.0, "hiz": 1.0, "konum": [0.1 * i, 0, 3.0], "hareket": True, "olculdu": True}])
        t += 0.1
    assert not o.kare(t, []) and not o.bitti   # süre 0: elle bitir
    o.bitir(t)
    oz = o.ozet()
    assert oz["gorunur_s"] == pytest.approx(2.0, abs=1e-6)
    assert oz["kayip"] == 1 and oz["iz_sayisi"] == 2 and oz["olcum"] == 22
    assert oz["ort_mesafe"] == pytest.approx(2.5) and oz["min_mesafe"] == 2.0 and oz["maks_mesafe"] == 3.0
    assert oz["ort_hiz"] == pytest.approx(0.5) and oz["maks_hiz"] == 1.0
    assert oz["yol_m"] == pytest.approx(1.0) and oz["hareketli_yuzde"] == pytest.approx(50)
    assert oz["gorunur_yuzde"] == pytest.approx(100 * 2.0 / oz["sure_s"])


def test_takip_oturumu_dusuk_fpste_gorunur_sure():
    """3 FPS'te (0.33-0.5 s aralık) sürekli görülen nesne görünür sayılmalı; kilitli iz korunur."""
    import pytest
    from oturum import TakipOturumu
    o = TakipOturumu(["bottle"], 0, 0.0, kilit=7)
    t = 0.0
    for i in range(10):
        o.kare(t, [{"id": 2, "Z": 1.0, "hiz": 0.0, "konum": [0, 0, 1], "hareket": False, "olculdu": True},
                   {"id": 7, "Z": 0.8, "hiz": 0.0, "konum": [0, 0, 0.8], "hareket": False, "olculdu": True}])
        t += 0.45
    oz = o.ozet()
    assert oz["gorunur_s"] == pytest.approx(9 * 0.45) and oz["ilk_iz"] == 7 and oz["kayip"] == 0
    assert oz["ort_mesafe"] == pytest.approx(0.8)


def _hatali_dizi_maks_hiz():
    """Canlı kayıt (2026-12-13, 0.78 m'de duran tüp, ~7 FPS): stereo art arda 0.849 ve
    0.824 m verdi, sonra yine 0.78 (ve iki tek hatalı kare daha)."""
    from takip import Takipci
    zt = ([(0.13 * i, 0.780) for i in range(12)]
          + [(1.60, 0.849), (1.92, 0.824), (2.11, 0.780), (2.24, 0.814), (2.36, 0.779), (2.49, 0.833)]
          + [(2.62 + 0.13 * i, 0.780) for i in range(20)])
    tk = Takipci()
    sig = np.array([0.003, 0.003, 0.0015])
    maks = 0.0
    for t, z in zt:
        tk.kare_basla()
        p = np.array([0.05, 0.02, z])
        (k,) = tk.eslestir([("bottle", p, 0.9, sig)], t)
        iz = tk.olcum(k, "bottle", p, t, sig)
        if iz.hazir:
            maks = max(maks, float(np.linalg.norm(iz.gorunen_hiz)))
        tk.kare_bitir(t)
    return maks, iz.maks_hiz


def test_art_arda_iki_hatali_olcum_hiz_sicratmaz(monkeypatch):
    import config as cfg
    maks, iz_maks = _hatali_dizi_maks_hiz()
    assert maks < 0.5 and iz_maks < 0.5, maks
    monkeypatch.setattr(cfg, "SAGLAM_HIZ_PAYI", 1e9)      # sınır kapalı: eski sıçrama
    assert _hatali_dizi_maks_hiz()[0] > 1.0


@pytest.mark.parametrize("adim", [0.05, 0.2, 0.5])
def test_gercek_ani_hareket_sinirdan_etkilenmez(adim, monkeypatch):
    """Duran nesne gerçekten hareket etmeye başlarsa gösterilen hız sınırsız hâliyle
    (neredeyse) aynı kalmalı: sağlam hız sınırı gerçek hareketi bastırmaz."""
    import config as cfg
    from takip import Takipci

    def calistir():
        tk = Takipci()
        sig = np.array([0.003, 0.003, 0.0015])
        t, x, hizlar = 0.0, 0.0, []
        for i in range(30):
            if i >= 15:
                x += adim
            tk.kare_basla()
            p = np.array([x, 0.0, 1.0])
            (k,) = tk.eslestir([("sports ball", p, 0.9, sig)], t)
            iz = tk.olcum(k, "sports ball", p, t, sig)
            tk.kare_bitir(t)
            hizlar.append(float(np.linalg.norm(iz.gorunen_hiz)))
            t += 0.1
        return np.array(hizlar)
    yeni = calistir()
    monkeypatch.setattr(cfg, "SAGLAM_HIZ_PAYI", 1e9)
    eski = calistir()
    assert np.all(yeni >= 0.75 * eski - 1e-9), (yeni, eski)
    assert max(yeni[15:]) > 0.3


def test_takip_oturumu_sure_dolunca_biter():
    from oturum import TakipOturumu
    o = TakipOturumu(["person"], 1.0, 10.0)
    assert not o.kare(10.5, [])
    assert o.kare(11.0, []) and o.bitti and o.ozet()["olcum"] == 0


def test_gorulmeyen_iz_tutulur_ve_yerinde_bekler():
    """Duran nesne birkaç kare kaçırılınca iz silinmez, tahmini konum kaymaz; tekrar
    görülünce aynı kimlikle eşleşir."""
    import config as cfg
    from takip import Takipci
    tk = Takipci()
    sig = np.array([0.003, 0.003, 0.02])
    rng = np.random.default_rng(1)
    t = 0.0
    for _ in range(20):
        tk.kare_basla()
        p = np.array([0.0, 0.0, 2.0]) + rng.normal(0, 1, 3) * sig
        (k,) = tk.eslestir([("person", p, 0.9, sig)], t)
        tk.olcum(k, "person", p, t, sig)
        tk.kare_bitir(t)
        t += 0.1
    iz = tk.izler[k]
    for _ in range(int(cfg.GORUNMEZ_TUTMA_SURESI / 0.1)):   # tutma süresi boyunca görülmüyor
        tk.kare_basla()
        tk.kare_bitir(t)
        t += 0.1
    assert k in tk.izler
    assert np.linalg.norm(tk.tahmini_konum(iz, t) - [0, 0, 2.0]) < 0.05
    tk.kare_basla()
    assert tk.eslestir([("person", np.array([0.0, 0.0, 2.0]), 0.9, sig)], t) == [k]


def test_yan_yana_farkli_boyutlu_nesneler_iz_degistirmez():
    """Kavanoz (12 cm) birkaç kare görülmezken yanındaki top (6 cm, aynı grup) tespit edilse
    kavanozun izini kapmaz; kavanoz geri gelince aynı kimlikle sürer."""
    import config as cfg
    from takip import Takipci
    eski = cfg.ESDEGER_SINIFLAR
    cfg.ESDEGER_SINIFLAR = [["bottle", "sports ball"]]   # en kötü durum: sınıflar eşdeğer
    try:
        tk = Takipci()
        sig = np.array([0.003, 0.003, 0.01])
        kavanoz, top = np.array([-0.3, 0.0, 0.73]), np.array([0.05, 0.05, 0.52])
        t = 0.0
        for _ in range(10):                         # yalnız kavanoz görünüyor
            tk.kare_basla()
            (k,) = tk.eslestir([("bottle", kavanoz, 0.9, sig, 0.12)], t)
            tk.olcum(k, "bottle", kavanoz, t, sig, kalinlik_m=0.12)
            tk.kare_bitir(t)
            t += 0.1
        for _ in range(5):                          # kavanoz kaçırılıyor, top beliriyor
            tk.kare_basla()
            (j,) = tk.eslestir([("sports ball", top, 0.9, sig, 0.063)], t)
            assert j != k
            tk.olcum(j, "sports ball", top, t, sig, kalinlik_m=0.063)
            tk.kare_bitir(t)
            t += 0.1
        tk.kare_basla()
        assert tk.eslestir([("bottle", kavanoz, 0.9, sig, 0.12), ("sports ball", top, 0.9, sig, 0.063)], t) == [k, j]
    finally:
        cfg.ESDEGER_SINIFLAR = eski
