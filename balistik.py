"""Vuruş sonrası yörünge: yerçekimi + kuadratik hava direnci.

Dünya çerçevesi (takip.py ile aynı): X sağ, Y aşağı (yerçekimi yönü), Z ileri;
orijin kamera. Zemin y = zemin_y düzlemi (kameranın yerden yüksekliği).
"""
import math

import numpy as np

G = 9.81


def suruklenme_katsayisi(cap_m, kutle_kg, cd=0.25, hava_yogunlugu=1.2):
    """a_sürüklenme = -k·|v|·v için k (1/m). Futbol topu ~0.013, tenis topu ~0.009."""
    alan = math.pi * (cap_m / 2) ** 2
    return 0.5 * hava_yogunlugu * cd * alan / kutle_kg


def yorunge(p0, v0, zemin_y, k=0.0, dt=0.002, maks_t=6.0, ornek_araligi=0.02):
    """Topun merkezi zemin_y'ye inene kadar uçuşu benzetir.

    Dönüş: (noktalar [N,3], iniş noktası | None, iniş süresi | None)
    Top yukarı doğru gitmiyorsa (yerden giden/yuvarlanan vuruş) iniş None döner.
    """
    p = np.asarray(p0, float).copy()
    v = np.asarray(v0, float).copy()
    g = np.array([0.0, G, 0.0])
    noktalar = [p.copy()]
    if v[1] >= 0:  # Y aşağı: vy >= 0 havalanmıyor demek
        return np.array(noktalar), None, None
    t, son_ornek = 0.0, 0.0
    while t < maks_t:
        p_eski = p.copy()
        a = g - k * np.linalg.norm(v) * v
        v = v + a * dt          # yarı-örtük Euler: önce hız, sonra konum
        p = p + v * dt
        t += dt
        if p[1] >= zemin_y and v[1] > 0:
            # Zemini kestiği anı doğrusal ara değerle bul
            oran = (zemin_y - p_eski[1]) / (p[1] - p_eski[1])
            inis = p_eski + (p - p_eski) * oran
            noktalar.append(inis)
            return np.array(noktalar), inis, t - dt + dt * oran
        if t - son_ornek >= ornek_araligi:
            noktalar.append(p.copy())
            son_ornek = t
    return np.array(noktalar), None, None


def ucus_analizi(p0, v0, zemin_y, k=0.0):
    """Vuruş için okunur sonuçlar. Zemin, topun merkezinin ineceği yükseklik."""
    noktalar, inis, sure = yorunge(p0, v0, zemin_y, k)
    sonuc = {"noktalar": noktalar, "inis_noktasi": inis, "ucus_suresi_s": sure,
             "inis_mesafesi_m": None, "tepe_m": None}
    if inis is not None:
        sonuc["inis_mesafesi_m"] = float(math.hypot(inis[0] - p0[0], inis[2] - p0[2]))
        # Tepe: zeminden yükseklik (Y aşağı olduğu için en küçük y)
        sonuc["tepe_m"] = float(zemin_y - noktalar[:, 1].min())
    return sonuc
