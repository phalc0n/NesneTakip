"""USB ZED rektifikasyonu: sentetik ham (bükük + hizasız) stereo çiftini düzeltir mi?"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rektifiye import Rektifiye, conf_bul, satir_farki  # noqa: E402

W, H = 672, 376
SOL = dict(fx=350.0, fy=350.0, cx=338.0, cy=190.0, k1=-0.17, k2=0.025, p1=0.0005, p2=-0.0003, k3=0.0)
SAG = dict(fx=351.0, fy=351.0, cx=334.0, cy=186.0, k1=-0.16, k2=0.022, p1=-0.0004, p2=0.0002, k3=0.0)
STEREO = dict(Baseline=120.0, TY_VGA=0.3, TZ_VGA=-0.2, CV_VGA=0.004, RX_VGA=0.012, RZ_VGA=-0.006)


def conf_yaz(yol):
    satirlar = ["[LEFT_CAM_VGA]"] + [f"{k}={v}" for k, v in SOL.items()]
    satirlar += ["[RIGHT_CAM_VGA]"] + [f"{k}={v}" for k, v in SAG.items()]
    satirlar += ["[STEREO]"] + [f"{k}={v}" for k, v in STEREO.items()]
    yol.write_text("\n".join(satirlar) + "\n")
    return yol


def doku(w, h):
    rng = np.random.default_rng(1)
    img = (rng.random((h // 4, w // 4)) * 255).astype(np.uint8)
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_NEAREST)
    for _ in range(150):
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        cv2.circle(img, (x, y), int(rng.integers(3, 15)), int(rng.integers(0, 255)), -1)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def ham_uret(r, aday, Z=2.0):
    """Gerçek kural `aday` iken düzlem sahnenin HAM sol/sağ görüntüsünü üret:
    düzeltilmiş uzayda sağ = sol, d = fx·B/Z kaydırılmış; sonra rektifikasyonun tersi."""
    r._kur(aday)
    d = r.fx * r.baseline / Z
    duz_sol = doku(W + 200, H)
    duz_sag = duz_sol[:, int(round(d)):]
    duz_sol, duz_sag = duz_sol[:, :W], duz_sag[:, :W]
    K1, D1, K2, D2, boyut = r._girdi
    R, T = r.adaylar[aday]
    T = T.reshape(3, 1)
    R1, R2, P1, P2, *_ = cv2.stereoRectify(K1, D1, K2, D2, boyut, R, T,
                                           flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    pts = np.stack([xx.ravel(), yy.ravel()], 1)[:, None]
    out = []
    for img, K, D, Rr, P in ((duz_sol, K1, D1, R1, P1), (duz_sag, K2, D2, R2, P2)):
        m = cv2.undistortPoints(pts, K, D, R=Rr, P=P).reshape(H, W, 2)
        out.append(cv2.remap(img, m[..., 0], m[..., 1], cv2.INTER_LINEAR))
    return out


def test_conf_bul(tmp_path):
    assert conf_bul(tmp_path) is None
    conf_yaz(tmp_path / "SN12345.conf")
    assert conf_bul(tmp_path).name == "SN12345.conf"


def test_desteklenmeyen_cozunurluk(tmp_path):
    with pytest.raises(ValueError):
        Rektifiye(conf_yaz(tmp_path / "SN1.conf"), 640, 480)


@pytest.mark.parametrize("gercek", [0, 2])
def test_ham_cifti_hizalar_ve_kurali_bulur(tmp_path, gercek):
    r = Rektifiye(conf_yaz(tmp_path / "SN1.conf"), W, H)
    sol_ham, sag_ham = ham_uret(r, gercek)
    r2 = Rektifiye(tmp_path / "SN1.conf", W, H)
    ham, duz = r2.ayarla(sol_ham, sag_ham, kurallar=range(4))
    yanlis = 2 - gercek                   # diğer dönüş kuralı (R <-> Rᵀ)
    r2._kur(yanlis)
    assert satir_farki(*r2.uygula(sol_ham, sag_ham)) > 3   # yanlış kural belirgin hizasız
    r2._kur(r2.secilen)
    assert r2.secilen in (gercek, gercek + 1)              # ±T aynı düzeltmeyi verir
    assert duz < 0.6                      # düzeltince satırlar hizalı
    assert r2.baseline == pytest.approx(0.12)
    assert 300 < r2.fx < 400
    assert satir_farki(*r2.uygula(sol_ham, sag_ham)) < 0.6
    assert r2.donus_derece < 30           # görüntü ters dönmedi


def dogal_doku(w, h):
    """doku()'nun 4 px blokları tüm satırlarda aynı sütunda hizalı (yapay dikiş);
    gerçek sahneye benzesin diye bulanıklaştır."""
    return cv2.GaussianBlur(doku(w, h), (0, 0), 3)


def test_eksik_kare_algilanir():
    from kamera import eksik_kare
    img = dogal_doku(W, H)
    assert not eksik_kare(img)
    img[-9:] = (0, 135, 0)   # YUV sıfır -> BGR yeşil
    assert eksik_kare(img)
    img = doku(W, H)
    img[:4, 0::2] = (0, 200, 0)    # üstte yeşil/mor çizgili çöp
    img[:4, 1::2] = (200, 0, 200)
    assert eksik_kare(img)
    img = doku(W, H)
    img[H // 3] = (0, 135, 0)      # ortada tek satır yeşil çizgi
    assert eksik_kare(img)
    img = dogal_doku(W, H)
    img[H // 2, 0::3] = (0, 135, 0)   # ince kesikli çizgi (~%33 yeşil)
    assert eksik_kare(img)
    img = dogal_doku(W, H)
    img[100:200, 300:420] = (40, 160, 40)   # yeşil teneke: bozuk değil
    assert not eksik_kare(img)


def gercekci_sahne(w, h, paralaks=37):
    """Düz duvar/zemin + nesneler + sensör gürültüsü (doku() gerçek sahneye benzemiyor:
    blokları tüm satırlarda hizalı, yapay dikiş üretir). Sol|sağ SBS döner."""
    rng = np.random.default_rng(2)
    W2 = w + paralaks
    img = (np.linspace(40, 200, W2)[None, :] + np.linspace(0, 40, h)[:, None]).astype(np.uint8)
    for _ in range(60):
        cv2.circle(img, (int(rng.integers(0, W2)), int(rng.integers(0, h))),
                   int(rng.integers(5, 40)), int(rng.integers(0, 255)), -1)
    for _ in range(8):   # kapı kasası / direk gibi uzun dikey kenarlar
        x0 = int(rng.integers(0, W2))
        cv2.rectangle(img, (x0, int(rng.integers(0, h // 2))), (x0 + int(rng.integers(5, 30)), h),
                      int(rng.integers(0, 255)), -1)
    img = cv2.GaussianBlur(img, (0, 0), 1).astype(np.float32)
    img = np.clip(img + rng.normal(0, 2, img.shape), 0, 255).astype(np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return np.hstack([img[:, paralaks:paralaks + w], img[:, :w]])


def test_yatay_kaymis_stereo_kare_algilanir():
    """USB'den kayık gelen SBS kare: tümü yana dönmüş, gözler birbirine taşmış."""
    from kamera import eksik_kare
    sbs = gercekci_sahne(W, H)
    assert not eksik_kare(sbs)
    for r in (140, -301, 37):
        assert eksik_kare(np.roll(sbs, r, axis=1))


def test_kalan_dikey_kayma_duzeltilir(tmp_path):
    """Fabrika kaydına uymayan sabit kayma (gerçek ZED SN15144'te ~8 px) ölçülüp giderilir."""
    r = Rektifiye(conf_yaz(tmp_path / "SN1.conf"), W, H)
    sol_ham, sag_ham = ham_uret(r, 0)
    sag_ham = np.roll(sag_ham, 6, axis=0)   # sağ göz 6 px aşağıda
    r2 = Rektifiye(tmp_path / "SN1.conf", W, H)
    _, duz = r2.ayarla(sol_ham, sag_ham)
    assert r2.dy_ek == pytest.approx(-6, abs=1.0)
    assert duz < 0.6


def test_tutarsiz_kayma_kayitliyla_degistirilir(tmp_path, monkeypatch):
    """Canlıda bir sahne kaymayı -14 yerine -35 px ölçtü, mesafe bozuldu: kayıtlı kullanılmalı."""
    import json
    from kamera import UVC
    conf = conf_yaz(tmp_path / "SN1.conf")
    (tmp_path / "SN1_VGA_hiza.json").write_text(json.dumps({"aday": 0, "dy_ek": -4.0}))
    u = UVC.__new__(UVC)
    u.rekt = Rektifiye(conf, W, H)
    monkeypatch.setattr(u.rekt, "ayarla", lambda *a, **k: (10.0, 0.4) if not u.rekt._kur(0, -12.0) else None)
    u._hiza_ayarla(np.zeros((H, 2 * W, 3), np.uint8), conf)
    assert u.rekt.dy_ek == -4.0
    assert json.loads((tmp_path / "SN1_VGA_hiza.json").read_text())["dy_ek"] == -4.0
