"""Sahte ZED X için top vuruşu sahnesi.

Kamera düz, yerden KAMERA_H yüksekte. Arka plan (duvar + çim) 8 m'de düz bir levha.
Sarı top yerde durur, DURMA karesinde V0 hızıyla vurulur, yerçekimiyle uçar
(hava direnci yok), yere inince durur. Hareket bulanıklığı ve stereo kayma var.
"""
import numpy as np
import cv2

FX, B, FPS = 700.0, 0.12, 60
W, H = 960, 720
CX, CY = W / 2, H / 2
KAMERA_H = 0.8
TOP_R = 0.11
ARKA_Z = 8.0
G = 9.81
P0 = np.array([-0.3, KAMERA_H - TOP_R, 3.5])   # kamera çerçevesi: X sağ, Y aşağı, Z ileri
V0 = np.array([1.5, -5.0, 7.0])                 # ~8.7 m/s, 35° yükseliş


def top_konumu(t, t_vurus):
    tau = t - t_vurus
    if tau <= 0:
        return P0.copy(), np.zeros(3)
    t_inis = -2 * V0[1] / G
    if tau >= t_inis:  # yere indi, durdu
        tau = t_inis
        return P0 + V0 * tau + 0.5 * np.array([0, G, 0]) * tau ** 2, np.zeros(3)
    return P0 + V0 * tau + 0.5 * np.array([0, G, 0]) * tau ** 2, V0 + np.array([0, G, 0]) * tau


def _arka_plan():
    rng = np.random.default_rng(0)
    img = np.zeros((H, W, 3), np.uint8)
    img[: int(H * 0.55)] = (200, 185, 160)     # duvar
    img[int(H * 0.55):] = (60, 125, 60)        # çim
    gurultu = (rng.random((H, W, 1)) * 40).astype(np.uint8).repeat(3, 2)
    img = cv2.add(img, gurultu)
    for i in range(12):                        # duvarda doku (stereo eşleşme için)
        x = int(rng.integers(0, W)); y = int(rng.integers(0, int(H * 0.5)))
        cv2.rectangle(img, (x, y), (x + 40, y + 25), tuple(int(c) for c in rng.integers(60, 200, 3)), -1)
    return img


ARKA = _arka_plan()
ARKA_DISP = FX * B / ARKA_Z


def _top_sprite(r):
    """Gölgeli sarı küre + koyu desen; (rgb float, alfa) döner."""
    n = 2 * r + 1
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32)
    alfa = (xx ** 2 + yy ** 2 <= r * r).astype(np.float32)
    z = np.sqrt(np.clip(r * r - xx ** 2 - yy ** 2, 0, None)) / max(r, 1)
    isik = np.clip(0.35 + 0.65 * (0.7 * z + 0.3 * (0.5 - (xx + yy) / (4 * r))), 0, 1)
    rgb = np.zeros((n, n, 3), np.float32)
    rgb[..., 0], rgb[..., 1], rgb[..., 2] = 0 * isik, 200 * isik, 255 * isik
    desen = np.zeros((n, n), np.uint8)
    for a in range(0, 360, 72):
        cv2.circle(desen, (int(r + 0.55 * r * np.cos(np.radians(a))),
                           int(r + 0.55 * r * np.sin(np.radians(a)))), max(1, r // 5), 1, -1)
    cv2.circle(desen, (r, r), max(1, r // 5), 1, -1)
    rgb[desen > 0] = 20
    return rgb, alfa


def _yapistir(img, u, v, r, bulanik_px, aci):
    rgb, alfa = _top_sprite(r)
    pay = int(bulanik_px) + 2
    rgb = cv2.copyMakeBorder(rgb, pay, pay, pay, pay, cv2.BORDER_CONSTANT, value=0)
    alfa = cv2.copyMakeBorder(alfa, pay, pay, pay, pay, cv2.BORDER_CONSTANT, value=0)
    if bulanik_px >= 2:
        L = int(bulanik_px) | 1
        k = np.zeros((L, L), np.float32)
        c = L // 2
        dx, dy = np.cos(aci) * c, np.sin(aci) * c
        cv2.line(k, (int(c - dx), int(c - dy)), (int(c + dx), int(c + dy)), 1.0, 1)
        k /= k.sum()
        rgb = cv2.filter2D(rgb * alfa[..., None], -1, k)
        alfa = cv2.filter2D(alfa, -1, k)
        rgb = rgb / np.maximum(alfa[..., None], 1e-3)
    # Alt-piksel konum: gerçek kamerada top tam piksellere oturmaz (yoksa disparity tam sayı çıkar)
    fu, fv = u - np.floor(u), v - np.floor(v)
    M = np.float32([[1, 0, fu], [0, 1, fv]])
    boyut = (rgb.shape[1], rgb.shape[0])
    rgb = cv2.warpAffine(rgb, M, boyut, flags=cv2.INTER_LINEAR)
    alfa = cv2.warpAffine(alfa, M, boyut, flags=cv2.INTER_LINEAR)
    h = rgb.shape[0] // 2
    x0, y0 = int(np.floor(u)) - h, int(np.floor(v)) - h
    x1, y1 = max(0, x0), max(0, y0)
    x2, y2 = min(W, x0 + rgb.shape[1]), min(H, y0 + rgb.shape[0])
    if x2 <= x1 or y2 <= y1:
        return
    a = alfa[y1 - y0:y2 - y0, x1 - x0:x2 - x0, None]
    bolge = img[y1:y2, x1:x2].astype(np.float32)
    img[y1:y2, x1:x2] = (bolge * (1 - a) + rgb[y1 - y0:y2 - y0, x1 - x0:x2 - x0] * a).astype(np.uint8)


def kare(i, durma):
    """i. kare için (sol, sag, derinlik). Hepsi BGRA/float32, ZED SDK gibi."""
    t = i / FPS
    p, v = top_konumu(t, durma / FPS)
    Z = p[2]
    u, vv = FX * p[0] / Z + CX, FX * p[1] / Z + CY
    r = max(3, int(round(FX * TOP_R / Z)))
    # Pozlama ~ yarım kare: bulanıklık = yarım karede ekranda alınan yol
    du = FX * (v[0] * Z - p[0] * v[2]) / Z ** 2
    dv = FX * (v[1] * Z - p[1] * v[2]) / Z ** 2
    bul = 0.5 * np.hypot(du, dv) / FPS
    aci = np.arctan2(dv, du)

    sol = ARKA.copy()
    M = np.float32([[1, 0, -ARKA_DISP], [0, 1, 0]])
    sag = cv2.warpAffine(ARKA, M, (W, H), borderMode=cv2.BORDER_REFLECT)
    _yapistir(sol, u, vv, r, bul, aci)
    _yapistir(sag, u - FX * B / Z, vv, r, bul, aci)

    derinlik = np.full((H, W), ARKA_Z, np.float32)
    cv2.circle(derinlik, (int(u), int(vv)), r, float(Z), -1)
    return (cv2.cvtColor(sol, cv2.COLOR_BGR2BGRA), cv2.cvtColor(sag, cv2.COLOR_BGR2BGRA), derinlik)
