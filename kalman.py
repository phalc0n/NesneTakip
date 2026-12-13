"""3B Kalman filtresi: konum ölçümlerinden düzgün hız çıkarır.

Varsayılan sabit hız; `ivme` verilirse (ör. havadaki topta yerçekimi) tahmin
adımı bilinen ivmeyi de uygular: uçan topun kavisli yolu doğru öngörülür."""
import numpy as np


class Kalman3B:
    """Durum: [x, y, z, vx, vy, vz]. Ölçüm: [x, y, z]."""

    def __init__(self, konum, zaman, ivme_gurultusu=8.0):
        self.x = np.zeros(6)
        self.x[:3] = konum
        self.P = np.diag([0.05, 0.05, 0.1, 4.0, 4.0, 4.0])
        self.q = ivme_gurultusu ** 2
        self.t = zaman
        self.H = np.hstack([np.eye(3), np.zeros((3, 3))])
        self.ivme = np.zeros(3)   # bilinen ivme (kamera çerçevesi, m/s²)

    def _tahmin(self, dt):
        F = np.eye(6)
        F[:3, 3:] = np.eye(3) * dt
        # Beyaz ivme gürültüsü modeli
        g = np.array([0.5 * dt * dt] * 3 + [dt] * 3)
        G = np.zeros((6, 3))
        G[[0, 1, 2], [0, 1, 2]] = g[:3]
        G[[3, 4, 5], [0, 1, 2]] = g[3:]
        Q = G @ G.T * self.q
        self.x = F @ self.x
        self.x[:3] += 0.5 * self.ivme * dt * dt
        self.x[3:] += self.ivme * dt
        self.P = F @ self.P @ F.T + Q

    def guncelle(self, konum, zaman, sigma, kapi=16.0):
        """Ölçümü işler. sigma: (σx, σy, σz) ölçüm standart sapması (m).
        Tahminden çok saparsa (Mahalanobis² > kapi) reddedip False döner."""
        dt = max(1e-3, zaman - self.t)
        x_eski, P_eski, t_eski = self.x.copy(), self.P.copy(), self.t
        self.t = zaman
        self._tahmin(dt)
        R = np.diag(np.square(sigma))
        y = konum - self.H @ self.x
        S = self.H @ self.P @ self.H.T + R
        S_inv = np.linalg.inv(S)
        if kapi and float(y @ S_inv @ y) > kapi:
            self.x, self.P, self.t = x_eski, P_eski, t_eski
            return False
        K = self.P @ self.H.T @ S_inv
        self.x = self.x + K @ y
        self.P = (np.eye(6) - K @ self.H) @ self.P
        return True

    def tahmin_konum(self, zaman):
        """Durumu değiştirmeden verilen andaki konumu tahmin eder (kayıp karelerde)."""
        tau = zaman - self.t
        return self.x[:3] + self.x[3:] * tau + 0.5 * self.ivme * tau * tau

    @property
    def konum(self):
        return self.x[:3]

    @property
    def hiz(self):
        return self.x[3:]
