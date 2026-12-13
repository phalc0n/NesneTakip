"""Mesafe hesapları.

Stereo: AtlasIDA'daki mantık — mesafe = BASELINE * f / disparity * CALIBRATION_FACTOR.
Farkı: renk maskesi yerine YOLO kutusu sol gözde bulunur, sağ gözdeki karşılığı
aynı satırlarda template matching ile aranır (alt-piksel hassasiyetli).

Mono: mesafe = f * gerçek_boyut / piksel_boyut (benzer üçgenler).
"""
import cv2
import numpy as np


def disparity_mesafe(d, f, baseline, kalib, duzeltme=None):
    """Disparity (px) -> mesafe (m). duzeltme=(A, C, D): 1/Z = A·u + C + D·u², u = d/f
    (bkz. config.CONF_REKT_DUZELTME); None ise Z = B·f/d. Sonuç kalib ile çarpılır."""
    if duzeltme is None:
        return baseline * f * kalib / d
    A, C, D = duzeltme
    u = d / f
    ters = A * u + C + D * u * u
    return kalib / ters if ters > 1e-6 else None


def mesafe_disparity(Z, f, baseline, kalib, duzeltme=None):
    """disparity_mesafe'nin tersi: ölçülen mesafeden ham disparity (px)."""
    if duzeltme is None:
        return baseline * f * kalib / Z
    A, C, D = duzeltme
    ters = kalib / Z
    if abs(D) < 1e-12:
        return (ters - C) / A * f
    return (-A + (A * A - 4 * D * (C - ters)) ** 0.5) / (2 * D) * f


def stereo_mesafe(sol_gri, sag_gri, kutu, f, baseline, kalib, maks_disp, esik, dy=4, duzeltme=None):
    """Sol gözdeki kutunun sağ gözdeki karşılığını bulup mesafeyi (m) döndürür.

    duzeltme: disparity -> mesafe düzeltmesi (bkz. disparity_mesafe).
    Dönüş: (mesafe_m, ham_disparity_px, skor) ya da None.
    """
    # Önce kutunun %15 içi; olmazsa %25 içi. Dar nesnede (şişe) kutu arkadaki duvarı da
    # alır, arka plan farklı derinlikte olduğundan eşleşme bozulur; çekirdek bölge kurtarır.
    for ic in (0.15, 0.25):
        r = _stereo_eslestir(sol_gri, sag_gri, kutu, f, baseline, kalib, maks_disp, esik, dy, ic, duzeltme)
        if r is not None:
            return r
    return None


def _stereo_eslestir(sol_gri, sag_gri, kutu, f, baseline, kalib, maks_disp, esik, dy, ic, duzeltme=None):
    H, W = sol_gri.shape
    x1, y1, x2, y2 = kutu
    w, h = x2 - x1, y2 - y1
    px, py = int(w * ic), int(h * ic)
    tx1, ty1 = max(0, int(x1 + px)), max(0, int(y1 + py))
    tx2, ty2 = min(W, int(x2 - px)), min(H, int(y2 - py))
    if tx2 - tx1 < 8 or ty2 - ty1 < 8:
        return None
    sablon = sol_gri[ty1:ty2, tx1:tx2]

    # Sağ gözde nesne sola kayar: arama şeridi [tx1 - maks_disp, tx2], ±dy satır tolerans
    sy1, sy2 = max(0, ty1 - dy), min(H, ty2 + dy)
    sx1, sx2 = max(0, tx1 - maks_disp), tx2
    serit = sag_gri[sy1:sy2, sx1:sx2]
    if serit.shape[0] < sablon.shape[0] or serit.shape[1] < sablon.shape[1]:
        return None

    sonuc = cv2.matchTemplate(serit, sablon, cv2.TM_CCOEFF_NORMED)
    _, skor, _, (mx, my) = cv2.minMaxLoc(sonuc)
    if skor < esik:
        return None
    # Eşleşme arama penceresinin sol duvarına yapıştıysa gerçek karşılık görüntü dışında
    # kalmış olabilir (nesne sol kenarda) — güvenme
    if mx == 0 and sx1 == 0:
        return None

    # Parabol ile alt-piksel tepe noktası
    ince = 0.0
    if 0 < mx < sonuc.shape[1] - 1:
        l, c, r = sonuc[my, mx - 1], sonuc[my, mx], sonuc[my, mx + 1]
        payda = l - 2 * c + r
        if payda != 0:
            ince = 0.5 * (l - r) / payda

    disparity = tx1 - (sx1 + mx + ince)
    if disparity <= 0.5:
        return None
    mesafe = disparity_mesafe(disparity, f, baseline, kalib, duzeltme)
    if mesafe is None:
        return None
    return mesafe, disparity, skor


def sdk_mesafe(derinlik, kutu, oran=0.4):
    """ZED SDK derinlik haritasından mesafe (m): kutunun orta bölgesinin medyanı.
    Kenarlar arka plana taşabildiği için sadece ortadaki 'oran' kadarına bakılır."""
    if derinlik is None:
        return None
    H, W = derinlik.shape[:2]
    x1, y1, x2, y2 = kutu
    mx, my = (x1 + x2) / 2, (y1 + y2) / 2
    yw, yh = max(2, (x2 - x1) * oran / 2), max(2, (y2 - y1) * oran / 2)
    bolge = derinlik[max(0, int(my - yh)):min(H, int(my + yh) + 1),
                     max(0, int(mx - yw)):min(W, int(mx + yw) + 1)]
    gecerli = bolge[np.isfinite(bolge) & (bolge > 0)]
    if gecerli.size < 5:
        return None
    return float(np.median(gecerli))


def mono_mesafe(kutu, sinif, f, bilinen_boyut):
    """Bilinen gerçek boyuttan mesafe (m). Sınıf tabloda yoksa None."""
    if sinif not in bilinen_boyut:
        return None
    gercek, kenar = bilinen_boyut[sinif]
    x1, y1, x2, y2 = kutu
    w, h = x2 - x1, y2 - y1
    piksel = {"w": w, "h": h}.get(kenar, max(w, h))
    if piksel < 2:
        return None
    return f * gercek / piksel


def olcum_sigma(Z, f, baseline, mod, cfg):
    """3B ölçümün tahmini standart sapması (m).
    Stereo: σZ = Z² / (f·B) · σd  — derinlik hatası uzaklığın karesiyle büyür.
    Yanal: kutu merkezi titremesi σpx piksel -> Z/f · σpx."""
    yanal = Z / f * cfg.KUTU_GURULTUSU_PX + 0.002
    if mod == "mono":
        derin = cfg.MONO_BOYUT_HATASI * Z
    else:
        derin = Z * Z / (f * baseline) * cfg.DISPARITY_GURULTUSU_PX
    return np.array([yanal, yanal, max(derin, 0.005)])


def piksel_to_3b(u, v, Z, f, cx, cy):
    """Piksel + derinlik -> kamera koordinatı (m). X sağ, Y aşağı, Z ileri."""
    return np.array([(u - cx) * Z / f, (v - cy) * Z / f, Z], dtype=float)
