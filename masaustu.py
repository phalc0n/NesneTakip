"""NesneTakip masaüstü uygulaması (Qt / PySide6): python nesne_takip.py --arayuz

Pencere ana iş parçacığında, görüntü işleme ayrı iş parçacığında çalışır (Cocoa penceresi
yalnız ana iş parçacığında çalışır). İkisi arayuz.Kopru ile konuşur: işleme en yeni kareyi
ve durumu bırakır, pencere komutları kuyruğa koyar.

Kısayollar: Boşluk duraklat/devam · R sıfırla · F fotoğraf · K kayıt başlat/durdur · Esc seçimi bırak
Videoda nesneye tıkla: o iz seçilir (hedef kartı, grafik ve takip özeti onu izler); sağ tık bırakır.
"""
import os
import signal
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QCompleter, QDoubleSpinBox,
                               QFrame, QGridLayout, QHBoxLayout, QHeaderView, QLabel,
                               QListWidget, QListWidgetItem, QMainWindow, QMessageBox,
                               QPushButton, QScrollArea, QSizePolicy, QSpinBox, QSplitter,
                               QTableWidget, QTableWidgetItem, QToolButton, QVBoxLayout, QWidget)

from arayuz import Kopru

ZEMIN, PANEL, PANEL2, CIZGI = "#0e1116", "#161b22", "#1c232d", "#2a3340"
YAZI, SOLUK, VURGU, HIZ = "#e6edf3", "#8b97a6", "#3fb6ff", "#ffb547"
IYI, UYARI, KOTU = "#3fd07f", "#ffcc4d", "#ff5c5c"
SECIM = "#ff50ff"   # videodaki SEÇİLİ çerçevesiyle aynı renk
KAYNAK_AD = {"yolo": "YOLO", "kirpma": "kırpma", "renk": "renk"}

STIL = f"""
QWidget {{ background: {ZEMIN}; color: {YAZI}; font-size: 13px; }}
QFrame#kart {{ background: {PANEL}; border: 1px solid {CIZGI}; border-radius: 10px; }}
QFrame#kart QWidget {{ background: transparent; }}
QFrame#ust {{ background: {PANEL}; border-bottom: 1px solid {CIZGI}; }}
QFrame#ust QWidget {{ background: transparent; }}
QLabel#baslik {{ color: {SOLUK}; font-size: 11px; font-weight: 600; letter-spacing: 1px; }}
QLabel#cip {{ background: {PANEL2}; border: 1px solid {CIZGI}; border-radius: 11px; padding: 3px 10px;
              color: {SOLUK}; }}
QLabel#soluk {{ color: {SOLUK}; }}
QLabel#saglik {{ background: #33260d; color: #ffe2a8; border-bottom: 1px solid #6b4e12;
                 padding: 8px 16px; }}
QPushButton#kaydet {{ background: #13324a; border-color: #1f5d87; color: #cfe9ff; }}
QPushButton {{ background: {PANEL2}; border: 1px solid {CIZGI}; border-radius: 7px; padding: 6px 12px; }}
QPushButton:hover {{ background: #222b37; border-color: #3d4a5c; }}
QPushButton:disabled {{ color: #5d6b7c; }}
QPushButton#kayitAcik {{ background: #3a1e22; border-color: {KOTU}; color: #ffd6d6; }}
QPushButton#tehlike {{ color: #ffb3b3; }}
QPushButton#birak {{ background: transparent; border: 1px solid #6e2f6e; color: #ffb3ff;
                     border-radius: 9px; padding: 1px 8px; font-size: 11px; }}
QPushButton#hedefCip {{ background: #13324a; border: 1px solid #1f5d87; color: #cfe9ff;
                        border-radius: 11px; padding: 2px 10px; }}
QTableWidget, QListWidget {{ background: transparent; border: 0; gridline-color: #202833; }}
QTableWidget::item {{ padding: 3px 4px; border-bottom: 1px solid #202833; }}
QHeaderView::section {{ background: transparent; color: {SOLUK}; border: 0;
                        border-bottom: 1px solid {CIZGI}; padding: 4px; font-size: 12px; }}
QDoubleSpinBox, QSpinBox, QComboBox {{ background: {PANEL2}; border: 1px solid {CIZGI};
                                       border-radius: 6px; padding: 3px 6px; min-width: 80px; }}
QComboBox {{ color: {YAZI}; padding-right: 22px; }}
QComboBox::drop-down {{ subcontrol-origin: padding; subcontrol-position: center right; width: 20px; border: 0; }}
QComboBox::down-arrow {{ image: url(@OK@); width: 10px; height: 6px; }}
QComboBox::down-arrow:on {{ top: 1px; }}
QComboBox:hover, QDoubleSpinBox:hover, QSpinBox:hover {{ border-color: #3d4a5c; }}
QComboBox QAbstractItemView {{ background: {PANEL2}; color: {YAZI}; border: 1px solid {CIZGI};
                               selection-background-color: #1f5d87; selection-color: #ffffff;
                               outline: 0; padding: 2px; }}
/* kart içindeki "transparent" kuralı açılır listelere geçmesin (arkası görünüyordu) */
QFrame#kart QComboBox QFrame, QFrame#kart QComboBox QAbstractItemView,
QFrame#kart QComboBox QAbstractItemView QWidget {{ background: {PANEL2}; }}
QCheckBox::indicator {{ width: 18px; height: 18px; }}
QScrollArea {{ border: 0; }}
QSplitter::handle {{ background: {ZEMIN}; }}
QToolButton {{ border: 0; color: {SOLUK}; font-size: 11px; font-weight: 600; }}
QStatusBar {{ color: {SOLUK}; }}
"""


def stil():
    """STIL + açılır liste oku. Ok, Mac yerel çizimi soluk yazı bastığı için stil sayfasıyla
    çizilen kutuda gerekli; geçici SVG olarak yazılır."""
    import tempfile
    ok = Path(tempfile.gettempdir()) / "nesnetakip_ok.svg"
    ok.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="10" height="6" viewBox="0 0 10 6">'
                  f'<path d="M1 1l4 4 4-4" fill="none" stroke="{SOLUK}" stroke-width="1.6" '
                  f'stroke-linecap="round" stroke-linejoin="round"/></svg>')
    return STIL.replace("@OK@", ok.as_posix())


def oturum_ipucu(o):
    m = (f"{' + '.join(o['siniflar'])} · {o['sure_s']:.1f} s'de {o['gorunur_s']:.1f} s göründü "
         f"(%{o['gorunur_yuzde']:.0f}) · {o['kayip']} kez kayboldu")
    if o.get("ort_mesafe") is not None:
        m += (f"\nmesafe {o['min_mesafe']:.2f}–{o['maks_mesafe']:.2f} m · yol {o['yol_m']:.2f} m · "
              f"hareket halinde %{o['hareketli_yuzde']:.0f}")
    return m


def f2(v):
    return f"{v:.2f}" if isinstance(v, (int, float, np.floating)) and np.isfinite(v) else "–"


def kart(baslik):
    """Başlıklı panel; dönüş (çerçeve, içerik düzeni, sağ başlık etiketi)."""
    c = QFrame()
    c.setObjectName("kart")
    d = QVBoxLayout(c)
    d.setContentsMargins(14, 10, 14, 12)
    d.setSpacing(6)
    ust = QHBoxLayout()
    b = QLabel(baslik.upper())
    b.setObjectName("baslik")
    sag = QLabel()
    sag.setObjectName("soluk")
    ust.addWidget(b)
    ust.addStretch()
    ust.addWidget(sag)
    d.addLayout(ust)
    return c, d, sag


class Goruntu(QWidget):
    """Kareyi en/boy oranını koruyarak çizer (QImage, kopyasız)."""

    def __init__(self):
        super().__init__()
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(480, 270)
        self._img = self._dizi = None
        self.duraklatildi = False
        self.kayit = False
        self.mesaj = "Kamera ve model açılıyor…"
        self.tiklandi = None          # tiklandi(x, y) 0-1 görüntü koordinatı; sağ tık: (None, None)
        self._cizim = None            # görüntünün pencere içindeki dikdörtgeni
        self.setCursor(Qt.CrossCursor)
        self.setToolTip("Nesneye tıkla: seç · sağ tık: seçimi bırak")

    def mousePressEvent(self, e):
        if self.tiklandi is None or self._cizim is None:
            return
        if e.button() == Qt.RightButton:
            self.tiklandi(None, None)
            return
        r, p = self._cizim, e.position()
        if r.contains(p):
            self.tiklandi((p.x() - r.left()) / r.width(), (p.y() - r.top()) / r.height())

    def kare(self, dizi):
        dizi = np.ascontiguousarray(dizi)
        self._dizi = dizi   # QImage belleği bu diziye bağlı: canlı tut
        h, w = dizi.shape[:2]
        self._img = QImage(dizi.data, w, h, dizi.strides[0], QImage.Format_BGR888)
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#000"))
        if self._img is None:
            p.setPen(QColor(SOLUK))
            p.drawText(self.rect(), Qt.AlignCenter, self.mesaj)
            return
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        iw, ih = self._img.width(), self._img.height()
        o = min(self.width() / iw, self.height() / ih)
        hedef = QRectF((self.width() - iw * o) / 2, (self.height() - ih * o) / 2, iw * o, ih * o)
        p.drawImage(hedef, self._img)
        self._cizim = hedef
        f = QFont()
        f.setBold(True)
        p.setFont(f)
        if self.duraklatildi:
            self._rozet(p, hedef.left() + 12, hedef.top() + 12, "DURAKLATILDI", UYARI, "#1a1400")
        if self.kayit:
            self._rozet(p, hedef.right() - 100, hedef.top() + 12, "● KAYIT", KOTU, "#fff")

    @staticmethod
    def _rozet(p, x, y, metin, zemin, yazi):
        r = QRectF(x, y, p.fontMetrics().horizontalAdvance(metin) + 20, 24)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(zemin))
        p.drawRoundedRect(r, 5, 5)
        p.setPen(QColor(yazi))
        p.drawText(r, Qt.AlignCenter, metin)


class Grafik(QWidget):
    """Son 30 s'nin çizgi grafiği; 0.5 s'den uzun boşlukta çizgi kopar."""

    def __init__(self, renk, birim):
        super().__init__()
        self.renk, self.birim = QColor(renk), birim
        self.noktalar = []
        self.setMinimumHeight(110)
        self.setMouseTracking(True)
        self._fare = None             # fare x'i (piksel); o andaki değeri yazar

    def ayarla(self, noktalar):
        self.noktalar = noktalar
        self.update()

    def mouseMoveEvent(self, e):
        self._fare = e.position().x()
        self.update()

    def leaveEvent(self, _):
        self._fare = None
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        sol, alt, ust, sag = 40, 18, 6, 8
        gw, gh = w - sol - sag, h - alt - ust
        f = QFont()
        f.setPointSize(10)
        p.setFont(f)
        if not self.noktalar:
            p.setPen(QColor("#5d6b7c"))
            p.drawText(QRectF(sol, ust, gw, gh), Qt.AlignCenter, "veri yok")
            return
        t_son = self.noktalar[-1][0]
        t0 = t_son - 30
        gorunen = [(t, v) for t, v in self.noktalar if t >= t0]
        vs = [v for _, v in gorunen] or [0]
        hiz = self.birim == "m/s"
        y_min, y_max = (0 if hiz else min(vs)), max(vs)
        pay = max((y_max - y_min) * 0.15, 0.2 if hiz else 0.05)
        y_min = 0 if hiz else max(0, y_min - pay)
        y_max += pay

        def X(t):
            return sol + (t - t0) / 30 * gw

        def Y(v):
            return ust + gh - (v - y_min) / (y_max - y_min) * gh

        p.setPen(QPen(QColor("#232c38"), 1))
        for i in range(4):
            v = y_min + (y_max - y_min) * i / 3
            p.drawLine(QPointF(sol, Y(v)), QPointF(sol + gw, Y(v)))
        p.setPen(QColor("#6b7888"))
        for i in range(4):
            v = y_min + (y_max - y_min) * i / 3
            p.drawText(QRectF(0, Y(v) - 8, sol - 6, 16), Qt.AlignRight | Qt.AlignVCenter, f"{v:.2f}")
        for s in (30, 20, 10, 0):
            p.drawText(QRectF(X(t_son - s) - 30, ust + gh + 2, 60, 16), Qt.AlignCenter,
                       f"-{s} s" if s else "şimdi")
        yol = QPainterPath()
        onceki = None
        for t, v in gorunen:
            if onceki is None or t - onceki > 0.5:
                yol.moveTo(X(t), Y(v))
            else:
                yol.lineTo(X(t), Y(v))
            onceki = t
        p.setPen(QPen(self.renk, 2))
        p.drawPath(yol)
        t, v = gorunen[-1] if gorunen else self.noktalar[-1]
        p.setBrush(self.renk)
        p.drawEllipse(QPointF(X(t), Y(v)), 3.5, 3.5)
        if self._fare is not None and gorunen and sol <= self._fare <= sol + gw:
            tf = t0 + (self._fare - sol) / gw * 30
            t, v = min(gorunen, key=lambda n: abs(n[0] - tf))
            if abs(t - tf) <= 1.0:
                x = X(t)
                p.setPen(QPen(QColor("#5d6b7c"), 1, Qt.DashLine))
                p.drawLine(QPointF(x, ust), QPointF(x, ust + gh))
                p.setPen(Qt.NoPen)
                p.drawEllipse(QPointF(x, Y(v)), 4.5, 4.5)
                metin = f"{v:.2f} {self.birim}  ({t - t_son:+.1f} s)"
                bw = p.fontMetrics().horizontalAdvance(metin) + 12
                kx = min(max(x - bw / 2, sol), sol + gw - bw)
                p.setBrush(QColor("#0b0f14"))
                p.setPen(QPen(self.renk, 1))
                r = QRectF(kx, ust, bw, 18)
                p.drawRoundedRect(r, 4, 4)
                p.setPen(QColor(YAZI))
                p.drawText(r, Qt.AlignCenter, metin)


class AnaPencere(QMainWindow):
    def __init__(self, kopru, is_parcacigi, hata):
        super().__init__()
        self.kopru, self.is_parcacigi, self.hata = kopru, is_parcacigi, hata
        self._son_kare_no = 0
        self._son_gunluk = None
        self._ayarlar_kuruldu = False
        self._ayar_kontrolleri = {}
        self._bekleyen = {}
        self._mt_aktif = False
        self._hedefler = None
        self._kapaniyor = False
        self._secili = None
        self._tablo_idler = []
        self._saglik = deque()   # (zaman, okunan, eksik, işleme fps)
        self._t_acilis = time.monotonic()
        self._kare_izi = (None, None)   # (son kare sayısı, değiştiği an)
        self._ayar_durumu = None
        self._t_ilk = None
        self._iz_adlari = {}
        self.setWindowTitle("NesneTakip")
        self.resize(1500, 940)
        self._arayuzu_kur()
        self._t_kare = QTimer(self, timeout=self._kare_guncelle, interval=30)
        self._t_durum = QTimer(self, timeout=self._durum_guncelle, interval=200)
        self._t_kare.start()
        self._t_durum.start()
        # Hata ayıklama: pencerenin kendi görüntüsü (dışarıdan ekran kaydı izni gerekmez)
        png = os.environ.get("NESNETAKIP_PENCERE_PNG")
        if png:
            self._t_png = QTimer(self, timeout=lambda: self.grab().save(png), interval=3000)
            self._t_png.start()

    # ------------------------------------------------------------------ kurulum
    def _arayuzu_kur(self):
        kok = QWidget()
        d = QVBoxLayout(kok)
        d.setContentsMargins(0, 0, 0, 0)
        d.setSpacing(0)
        d.addWidget(self._ust_cubuk())
        self.l_saglik = QLabel()
        self.l_saglik.setObjectName("saglik")
        self.l_saglik.setTextFormat(Qt.RichText)
        self.l_saglik.setWordWrap(True)
        self.l_saglik.hide()
        d.addWidget(self.l_saglik)

        bol = QSplitter(Qt.Horizontal)
        bol.setChildrenCollapsible(False)
        bol.addWidget(self._sol_taraf())
        bol.addWidget(self._sag_taraf())
        bol.setStretchFactor(0, 1)
        bol.setSizes([1100, 400])
        sarici = QWidget()
        sd = QVBoxLayout(sarici)
        sd.setContentsMargins(14, 14, 14, 10)
        sd.addWidget(bol)
        d.addWidget(sarici, 1)
        self.setCentralWidget(kok)
        self.statusBar().showMessage("Videoda nesneye tıkla: seç · sağ tık / Esc: bırak · "
                                     "Boşluk: duraklat · R: sıfırla · F: fotoğraf · K: kayıt")

    def _ust_cubuk(self):
        c = QFrame()
        c.setObjectName("ust")
        d = QHBoxLayout(c)
        d.setContentsMargins(16, 10, 16, 10)
        logo = QLabel("NesneTakip")
        logo.setStyleSheet("font-weight: 700; font-size: 15px;")
        d.addWidget(logo)
        d.addSpacing(10)
        self.c_durum, self.c_fps, self.c_model, self.c_coz, self.c_bozuk = (QLabel() for _ in range(5))
        for c_ in (self.c_durum, self.c_fps, self.c_model, self.c_coz, self.c_bozuk):
            c_.setObjectName("cip")
            c_.setTextFormat(Qt.RichText)
            d.addWidget(c_)
        self.c_bozuk.setToolTip("Son 5 saniyede USB'den bozuk gelip atılan karelerin oranı")
        self._cip(self.c_durum, "Başlıyor", "#8b97a6", "")
        d.addStretch()
        self.b_duraklat = self._dugme("Duraklat", lambda: self.kopru.komut("duraklat"), "Boşluk")
        self.b_sifirla = self._dugme("Sıfırla", lambda: self.kopru.komut("sifirla"), "R",
                                     "İzleri, vuruşları ve grafiği temizler")
        self.b_foto = self._dugme("Fotoğraf", lambda: self.kopru.komut("foto"), "F",
                                  "Görüntüyü kayitlar/ klasörüne kaydeder")
        self.b_kayit = self._dugme("Kayıt başlat", lambda: self.kopru.komut("kayit"), "K",
                                   "Ölçümleri kayitlar/ klasörüne CSV olarak yazar")
        self.b_cik = self._dugme("Çık", self.close)
        self.b_cik.setObjectName("tehlike")
        for b in (self.b_duraklat, self.b_sifirla, self.b_foto, self.b_kayit, self.b_cik):
            d.addWidget(b)
        return c

    def _dugme(self, metin, islev, kisayol=None, ipucu=None):
        b = QPushButton(metin)
        b.setFocusPolicy(Qt.NoFocus)   # Boşluk tuşu düğmeye değil kısayola gitsin
        b.clicked.connect(islev)
        if kisayol or ipucu:
            b.setToolTip(" · ".join(x for x in (ipucu, f"Kısayol: {kisayol}" if kisayol else None) if x))
        return b

    @staticmethod
    def _cip(etiket, metin, nokta, on_ek):
        etiket.setText(f'{on_ek}<span style="color:{nokta}">●</span> <b style="color:{YAZI}">{metin}</b>'
                       if nokta else f'{on_ek}<b style="color:{YAZI}">{metin}</b>')

    def _sol_taraf(self):
        w = QWidget()
        d = QVBoxLayout(w)
        d.setContentsMargins(0, 0, 0, 0)
        d.setSpacing(14)
        self.goruntu = Goruntu()
        self.goruntu.tiklandi = self._video_tik
        d.addWidget(self.goruntu, 1)
        c, kd, self.l_iz_sayisi = kart("Görülen nesneler")
        self.tablo = QTableWidget(0, 5)
        self.tablo.setHorizontalHeaderLabels(["Nesne", "Mesafe", "Hız", "Yön", "Kaynak"])
        self.tablo.verticalHeader().hide()
        self.tablo.setShowGrid(False)
        self.tablo.setEditTriggers(QTableWidget.NoEditTriggers)
        self.tablo.setSelectionMode(QTableWidget.NoSelection)
        self.tablo.setFocusPolicy(Qt.NoFocus)
        self.tablo.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tablo.setFixedHeight(180)
        self.tablo.setToolTip("Satıra tıkla: o nesneyi seç (tekrar tıkla: bırak)")
        self.tablo.cellClicked.connect(self._tablo_tik)
        kd.addWidget(self.tablo)
        d.addWidget(c)
        return w

    def _sag_taraf(self):
        ic = QWidget()
        d = QVBoxLayout(ic)
        d.setContentsMargins(0, 0, 6, 0)
        d.setSpacing(14)

        # hedef
        c, kd, self.l_hedef_adlari = kart("Hedef")
        self.l_hedef_ust = QLabel()
        self.l_hedef_ust.setTextFormat(Qt.RichText)
        self.l_hedef_ust.setWordWrap(True)
        izgara = QGridLayout()
        self.l_mesafe, self.l_hiz = QLabel("–"), QLabel("–")
        self.l_mesafe.setStyleSheet(f"font-size: 34px; font-weight: 650; color: {VURGU};")
        self.l_hiz.setStyleSheet(f"font-size: 34px; font-weight: 650; color: {HIZ};")
        self.l_mesafe_alt, self.l_hiz_alt = QLabel("mesafe"), QLabel("hız")
        for l_ in (self.l_mesafe_alt, self.l_hiz_alt):
            l_.setObjectName("soluk")
        izgara.addWidget(self.l_mesafe, 0, 0)
        izgara.addWidget(self.l_hiz, 0, 1)
        izgara.addWidget(self.l_mesafe_alt, 1, 0)
        izgara.addWidget(self.l_hiz_alt, 1, 1)
        self.l_yon = QLabel()
        self.l_yon.setStyleSheet("font-size: 15px;")
        self.l_hedef_yok = QLabel("Hedef görünmüyor")
        self.l_hedef_yok.setObjectName("soluk")
        self.l_hedef_yok.setAlignment(Qt.AlignCenter)
        self.hedef_icerik = QWidget()
        hd = QVBoxLayout(self.hedef_icerik)
        hd.setContentsMargins(0, 0, 0, 0)
        ust_s = QHBoxLayout()
        ust_s.addWidget(self.l_hedef_ust)
        ust_s.addStretch()
        self.b_birak = QPushButton("Seçimi bırak")
        self.b_birak.setObjectName("birak")
        self.b_birak.setFocusPolicy(Qt.NoFocus)
        self.b_birak.setToolTip("Kısayol: Esc · videoda sağ tık")
        self.b_birak.clicked.connect(lambda: self._video_tik(None, None))
        self.b_birak.hide()
        ust_s.addWidget(self.b_birak)
        hd.addLayout(ust_s)
        hd.addLayout(izgara)
        hd.addWidget(self.l_yon)
        kd.addWidget(self.hedef_icerik)
        kd.addWidget(self.l_hedef_yok)
        self.hedef_icerik.hide()
        d.addWidget(c)

        # takip özeti
        c, kd, self.l_ot_durum = kart("Takip özeti")
        a_ = QLabel("Seçili nesneyi (videoda tıkla), seçim yoksa hedef sınıfı izler; süre dolunca "
                    "(0 = sen bitirene kadar) ne kadar göründüğünü, ortalama mesafe ve hızını özetler.")
        a_.setObjectName("soluk")
        a_.setWordWrap(True)
        kd.addWidget(a_)
        sat = QHBoxLayout()
        self.ot_sure = QSpinBox()
        self.ot_sure.setRange(0, 3600)
        self.ot_sure.setValue(30)
        self.ot_sure.setSuffix(" s")
        self.ot_sure.setSpecialValueText("elle bitir")
        self.b_ot = QPushButton("Takibi başlat")
        self.b_ot.setFocusPolicy(Qt.NoFocus)
        self.b_ot.clicked.connect(self._ot_tikla)
        sat.addWidget(QLabel("Süre"))
        sat.addStretch()
        sat.addWidget(self.ot_sure)
        sat.addWidget(self.b_ot)
        kd.addLayout(sat)
        self.l_ot = QLabel()
        self.l_ot.setTextFormat(Qt.RichText)
        self.l_ot.setWordWrap(True)
        kd.addWidget(self.l_ot)
        self.ot_tablo = QTableWidget(0, 5)
        self.ot_tablo.setHorizontalHeaderLabels(["Saat", "Göründü", "Ort. mesafe", "Ort. hız", "Maks hız"])
        self.ot_tablo.verticalHeader().hide()
        self.ot_tablo.setShowGrid(False)
        self.ot_tablo.setEditTriggers(QTableWidget.NoEditTriggers)
        self.ot_tablo.setSelectionMode(QTableWidget.NoSelection)
        self.ot_tablo.setFocusPolicy(Qt.NoFocus)
        self.ot_tablo.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.ot_tablo.setFixedHeight(120)
        self.ot_tablo.hide()
        kd.addWidget(self.ot_tablo)
        d.addWidget(c)
        self._ot_aktif, self._ot_imza = False, None

        # grafik
        c, kd, self.l_grafik_iz = kart("Son 30 saniye")
        kd.addWidget(self._grafik_ad("Mesafe (m)", VURGU))
        self.g_mesafe = Grafik(VURGU, "m")
        kd.addWidget(self.g_mesafe)
        kd.addWidget(self._grafik_ad("Hız (m/s)", HIZ))
        self.g_hiz = Grafik(HIZ, "m/s")
        kd.addWidget(self.g_hiz)
        self.l_grafik_ozet = QLabel()
        self.l_grafik_ozet.setTextFormat(Qt.RichText)
        self.l_grafik_ozet.setObjectName("soluk")
        self.l_grafik_ozet.setWordWrap(True)   # uzun satır sağ paneli genişletip kesiyordu
        kd.addWidget(self.l_grafik_ozet)
        d.addWidget(c)

        # mesafe testi
        c, kd, self.l_mt_dosya = kart("Mesafe testi")
        a_ = QLabel("Hedefi metreyle ölçtüğün mesafeye koy (kameranın önünden), "
                    "mesafeyi gir, Ölç'e bas. Birkaç farklı mesafe dene.")
        a_.setObjectName("soluk")
        a_.setWordWrap(True)
        kd.addWidget(a_)
        sat = QHBoxLayout()
        self.mt_gercek = QDoubleSpinBox()
        self.mt_gercek.setRange(0.2, 30)
        self.mt_gercek.setDecimals(2)
        self.mt_gercek.setSingleStep(0.25)
        self.mt_gercek.setValue(1.0)
        self.mt_gercek.setSuffix(" m")
        self.mt_gercek.lineEdit().returnPressed.connect(self._mt_olc)
        self.b_mt_olc = QPushButton("Ölç")
        self.b_mt_olc.clicked.connect(self._mt_olc)
        sat.addWidget(QLabel("Gerçek mesafe"))
        sat.addStretch()
        sat.addWidget(self.mt_gercek)
        sat.addWidget(self.b_mt_olc)
        kd.addLayout(sat)
        self.l_mt_durum = QLabel()
        self.l_mt_durum.setObjectName("soluk")
        kd.addWidget(self.l_mt_durum)
        self.mt_tablo = QTableWidget(0, 5)
        self.mt_tablo.setHorizontalHeaderLabels(["Gerçek", "Ölçülen", "Hata", "%", "± sapma"])
        self.mt_tablo.verticalHeader().hide()
        self.mt_tablo.setShowGrid(False)
        self.mt_tablo.setEditTriggers(QTableWidget.NoEditTriggers)
        self.mt_tablo.setSelectionMode(QTableWidget.NoSelection)
        self.mt_tablo.setFocusPolicy(Qt.NoFocus)
        self.mt_tablo.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.mt_tablo.setMinimumHeight(130)
        kd.addWidget(self.mt_tablo)
        self.l_mt_ozet = QLabel()
        self.l_mt_ozet.setTextFormat(Qt.RichText)
        self.l_mt_ozet.setWordWrap(True)
        kd.addWidget(self.l_mt_ozet)
        sat = QHBoxLayout()
        self.b_mt_uygula = QPushButton("Katsayıyı uygula")
        self.b_mt_uygula.clicked.connect(self._mt_uygula)
        self.b_mt_uygula.setToolTip("Mesafe testinin önerdiği kalibrasyon katsayısını uygular")
        b_sil = QPushButton("Son noktayı sil")
        b_sil.clicked.connect(lambda: self._mt_son and self.kopru.komut("mesafe_sil", sira=self._mt_son - 1))
        b_tem = QPushButton("Temizle")
        b_tem.setObjectName("tehlike")
        b_tem.clicked.connect(lambda: self.kopru.komut("mesafe_temizle"))
        for b in (self.b_mt_uygula, b_sil, b_tem):
            b.setFocusPolicy(Qt.NoFocus)
            sat.addWidget(b)
        kd.addLayout(sat)
        d.addWidget(c)
        self._mt_son, self._mt_imza, self._mt_oneri = 0, None, None

        # ayarlar
        c, kd, self.l_ayar_kayit = kart("Ayarlar")
        self.l_ayar_kayit.setTextFormat(Qt.RichText)
        l_ = QLabel("Hedef sınıflar")
        kd.addWidget(l_)
        a_ = QLabel("YOLO'nun karıştırdığı sınıflar aynı nesne sayılır (bottle/cup, top/elma/portakal)")
        a_.setObjectName("soluk")
        a_.setWordWrap(True)   # tek satırken sağ paneli genişletip kartları kesiyordu
        kd.addWidget(a_)
        self.hedef_cipleri = QHBoxLayout()
        self.hedef_cipleri.setSpacing(6)
        cs = QWidget()
        cs.setLayout(self.hedef_cipleri)
        kd.addWidget(cs)
        ekle = QHBoxLayout()
        self.hedef_secim = QComboBox()
        self.hedef_secim.setEditable(True)
        self.hedef_secim.setInsertPolicy(QComboBox.NoInsert)
        self.hedef_secim.setMaxVisibleItems(12)
        self.hedef_secim.view().window().setAutoFillBackground(True)
        self.hedef_secim.lineEdit().setPlaceholderText("sınıf ekle, ör. sports ball")
        self.hedef_secim.lineEdit().returnPressed.connect(self._hedef_ekle)
        b = QPushButton("Ekle")
        b.clicked.connect(self._hedef_ekle)
        ekle.addWidget(self.hedef_secim, 1)
        ekle.addWidget(b)
        kd.addLayout(ekle)
        self.ayar_izgara = QGridLayout()
        self.ayar_izgara.setVerticalSpacing(8)
        self.ayar_izgara.setColumnStretch(0, 1)
        kd.addSpacing(6)
        kd.addLayout(self.ayar_izgara)
        sat = QHBoxLayout()
        self.b_ayar_kaydet = QPushButton("Kaydet")
        self.b_ayar_kaydet.setObjectName("kaydet")
        self.b_ayar_kaydet.setToolTip("Ayarları, hedef sınıfları ve kalibrasyon katsayısını kaydeder; "
                                      "program bir sonraki açılışta bunlarla başlar")
        self.b_ayar_kaydet.clicked.connect(lambda: self.kopru.komut("ayarlari_kaydet"))
        self.b_ayar_sifirla = QPushButton("Varsayılana dön")
        self.b_ayar_sifirla.setToolTip("config.py değerlerine döner ve kayıtlı ayarları siler")
        self.b_ayar_sifirla.clicked.connect(self._ayar_sifirla)
        for b in (self.b_ayar_kaydet, self.b_ayar_sifirla):
            b.setFocusPolicy(Qt.NoFocus)
        sat.addWidget(self.b_ayar_kaydet)
        sat.addStretch()
        sat.addWidget(self.b_ayar_sifirla)
        kd.addSpacing(4)
        kd.addLayout(sat)
        d.addWidget(c)

        # günlük
        c, kd, _ = kart("Günlük")
        self.gunluk = QListWidget()
        self.gunluk.setFocusPolicy(Qt.NoFocus)
        self.gunluk.setMinimumHeight(150)
        kd.addWidget(self.gunluk)
        d.addWidget(c)

        # aşama süreleri (açılır)
        c, kd, _ = kart("Aşama süreleri (ms/kare)")
        self.l_profil = QLabel()
        self.l_profil.setTextFormat(Qt.RichText)
        self.l_profil.hide()
        ac = QToolButton(text="göster ▾", checkable=True)
        ac.toggled.connect(lambda x: (self.l_profil.setVisible(x), ac.setText("gizle ▴" if x else "göster ▾")))
        kd.addWidget(ac, alignment=Qt.AlignLeft)
        kd.addWidget(self.l_profil)
        d.addWidget(c)
        d.addStretch()

        kaydir = QScrollArea()
        kaydir.setWidgetResizable(True)
        kaydir.setWidget(ic)
        kaydir.setMinimumWidth(380)
        kaydir.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        return kaydir

    @staticmethod
    def _grafik_ad(metin, renk):
        l_ = QLabel(f'<span style="color:{renk}">━</span> {metin}')
        l_.setObjectName("soluk")
        return l_

    # ------------------------------------------------------------------ ayarlar
    def _ayarlari_kur(self, ayarlar):
        for i, (ad, a) in enumerate(ayarlar.items()):
            etiket = QLabel(a["etiket"])
            etiket.setToolTip(ad)
            if a["tur"] == "bool":
                k = QCheckBox()
                k.toggled.connect(lambda x, ad=ad: self._ayar_gonder(ad, bool(x)))
            elif a["secenekler"]:
                k = QComboBox()
                for s in a["secenekler"]:
                    k.addItem(str(s), s)
                k.currentIndexChanged.connect(
                    lambda _, k=k, ad=ad: self._ayar_gonder(ad, k.currentData()))
            elif a["tur"] == "int":
                k = QSpinBox()
                k.setRange(a["en_az"], a["en_cok"])
                k.setKeyboardTracking(False)
                k.valueChanged.connect(lambda v, ad=ad: self._ayar_gonder(ad, int(v)))
            else:
                k = QDoubleSpinBox()
                k.setRange(a["en_az"], a["en_cok"])
                k.setSingleStep(0.05)
                k.setDecimals(2)
                k.setKeyboardTracking(False)   # yazarken her tuşta değil, Enter/odak kaybında gönder
                k.valueChanged.connect(lambda v, ad=ad: self._ayar_gonder(ad, float(v)))
            self.ayar_izgara.addWidget(etiket, i, 0)
            self.ayar_izgara.addWidget(k, i, 1, alignment=Qt.AlignRight)
            self._ayar_kontrolleri[ad] = (a["tur"], k)
        self._ayarlar_kuruldu = True

    def _ayar_kayit(self, durum):
        self._ayar_durumu = durum
        metin, renk = {"kayitli": ("● kaydedildi", IYI), "degisti": ("● kaydedilmedi", UYARI),
                       "varsayilan": ("varsayılan", SOLUK)}.get(durum, ("", SOLUK))
        self.l_ayar_kayit.setText(f"<span style='color:{renk}'>{metin}</span>")
        self.l_ayar_kayit.setToolTip("Değişiklikler kaydedilmedi: program kapanınca kaybolur"
                                     if durum == "degisti" else "")
        self.b_ayar_kaydet.setEnabled(durum == "degisti")
        self.b_ayar_sifirla.setEnabled(durum in ("kayitli", "degisti"))

    def _ayar_sifirla(self):
        if QMessageBox.question(self, "Varsayılana dön",
                                "Ayarlar, hedef sınıflar ve kalibrasyon katsayısı config.py değerlerine "
                                "dönsün ve kayıtlı ayarlar silinsin mi?") == QMessageBox.Yes:
            self.kopru.komut("ayarlari_sifirla")

    def _ayar_gonder(self, ad, deger):
        self._bekleyen[ad] = (deger, time.monotonic())
        self.kopru.komut("ayar", ad=ad, deger=deger)

    def _ayarlari_guncelle(self, ayarlar):
        for ad, a in ayarlar.items():
            tur, k = self._ayar_kontrolleri.get(ad, (None, None))
            if k is None or k.hasFocus():
                continue   # kullanıcı değiştirirken üzerine yazma
            if isinstance(k, QComboBox) and k.view().isVisible():
                continue   # liste açıkken seçimi bozma (Mac'te açılır liste odak almaz)
            if ad in self._bekleyen:
                # gönderilen değer işleme döngüsüne ulaşana kadar eski değeri geri yazma
                deger, t = self._bekleyen[ad]
                if a["deger"] != deger and time.monotonic() - t < 2.0:
                    continue
                del self._bekleyen[ad]
            k.blockSignals(True)
            if tur == "bool":
                k.setChecked(bool(a["deger"]))
            elif isinstance(k, QComboBox):
                k.setCurrentIndex(max(0, k.findData(a["deger"])))
            else:
                k.setValue(a["deger"])
            k.blockSignals(False)

    def _hedefleri_ciz(self, hedefler, tum):
        while self.hedef_cipleri.count():
            w = self.hedef_cipleri.takeAt(0).widget()
            if w:
                w.deleteLater()
        for s in hedefler:
            b = QPushButton(f"{s}  ×")
            b.setObjectName("hedefCip")
            b.setToolTip(f"{s} hedeflerden çıkar")
            b.setEnabled(len(hedefler) > 1)
            b.clicked.connect(lambda _, s=s: self.kopru.komut(
                "hedef", siniflar=[x for x in self._hedefler if x != s]))
            self.hedef_cipleri.addWidget(b)
        self.hedef_cipleri.addStretch()
        if tum and self.hedef_secim.count() == 0:
            self.hedef_secim.addItems(tum)
            self.hedef_secim.setCurrentIndex(-1)
            tamamla = QCompleter(tum, self)
            tamamla.setCaseSensitivity(Qt.CaseInsensitive)
            tamamla.setFilterMode(Qt.MatchContains)
            self.hedef_secim.setCompleter(tamamla)

    def _hedef_ekle(self):
        s = self.hedef_secim.currentText().strip()
        if s and self._hedefler is not None and s not in self._hedefler:
            self.kopru.komut("hedef", siniflar=[*self._hedefler, s])
        self.hedef_secim.setCurrentIndex(-1)
        self.hedef_secim.clearEditText()

    # ------------------------------------------------------------------ takip özeti
    def _ot_tikla(self):
        if self._ot_aktif:
            self.kopru.komut("oturum_bitir")
        else:
            self.ot_sure.interpretText()
            self.kopru.komut("oturum_basla", sure=self.ot_sure.value())

    @staticmethod
    def _ot_html(o, canli):
        def satir(ad, deger):
            return f"<tr><td style='color:{SOLUK}'>{ad}</td><td align=right>{deger}</td></tr>"
        sure = f"{o['sure_s']:.1f} s" + (f" / {o['hedef_sure_s']:.0f} s" if canli and o.get("hedef_sure_s") else "")
        h = [satir("Süre", sure),
             satir("Göründü", f"<b>{o['gorunur_s']:.1f} s</b> (%{o['gorunur_yuzde']:.0f})"),
             satir("Kayboldu", f"{o['kayip']} kez")]
        if o.get("ort_mesafe") is not None:
            h += [satir("Ortalama mesafe", f"<b>{o['ort_mesafe']:.2f} m</b>"),
                  satir("En yakın – en uzak", f"{o['min_mesafe']:.2f} – {o['maks_mesafe']:.2f} m"),
                  satir("Ortalama hız", f"<b>{o['ort_hiz']:.2f} m/s</b> ({o['ort_hiz'] * 3.6:.1f} km/h)"),
                  satir("En yüksek hız", f"{o['maks_hiz']:.2f} m/s ({o['maks_hiz'] * 3.6:.1f} km/h)"),
                  satir("Hareket halinde", f"%{o['hareketli_yuzde']:.0f}"),
                  satir("Aldığı yol", f"{o['yol_m']:.2f} m")]
        else:
            h.append(satir("Ölçüm", "henüz görülmedi"))
        baslik = (f"<span style='color:{IYI}'>● izleniyor</span> · " if canli else
                  f"<span style='color:{SOLUK}'>Son özet {o['saat']}</span> · ") + " + ".join(o["siniflar"])
        if o.get("ilk_iz") is not None:
            baslik += f" <span style='color:{SOLUK}'>#{o['ilk_iz']}</span>"
        return baslik + "<table width='100%' style='margin-top:4px'>" + "".join(h) + "</table>"

    def _takip_ozeti(self, aktif, gecmis):
        self._ot_aktif = aktif is not None
        self.b_ot.setText("Bitir" if aktif else "Takibi başlat")
        self.ot_sure.setEnabled(not aktif)
        self.l_ot_durum.setText("izleniyor" if aktif else "")
        if aktif:
            self.l_ot.setText(self._ot_html(aktif, True))
        elif gecmis:
            self.l_ot.setText(self._ot_html(gecmis[0], False))
        else:
            self.l_ot.setText("")
        imza = (len(gecmis), gecmis[0]["saat"] if gecmis else None)
        if imza == self._ot_imza:
            return
        self._ot_imza = imza
        self.ot_tablo.setVisible(len(gecmis) > 0)
        self.ot_tablo.setRowCount(len(gecmis))
        for r, o in enumerate(gecmis):
            hucreler = [o["saat"], f"{o['gorunur_s']:.1f} s",
                        f"{o['ort_mesafe']:.2f} m" if o.get("ort_mesafe") is not None else "–",
                        f"{o['ort_hiz']:.2f} m/s" if o.get("ort_hiz") is not None else "–",
                        f"{o['maks_hiz']:.2f} m/s" if o.get("maks_hiz") is not None else "–"]
            for s_, metin in enumerate(hucreler):
                h = QTableWidgetItem(metin)
                h.setToolTip(oturum_ipucu(o))
                h.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                h.setForeground(QColor(SOLUK if s_ == 0 else YAZI))
                self.ot_tablo.setItem(r, s_, h)

    # ------------------------------------------------------------------ mesafe testi
    def _mt_olc(self):
        if self._mt_aktif:
            self.kopru.komut("mesafe_iptal")
            return
        self.mt_gercek.interpretText()   # Enter'a basmadan yazılanı da al
        self.kopru.komut("mesafe_olc", gercek=round(self.mt_gercek.value(), 3))

    def _mt_uygula(self):
        if self._mt_oneri:
            self.kopru.komut("kalib_uygula", deger=self._mt_oneri)

    def _mesafe_testi(self, m):
        il = m.get("ilerleme")
        self._mt_aktif = il is not None
        self.b_mt_olc.setText("İptal" if il else "Ölç")
        self.mt_gercek.setEnabled(not il)
        if il:
            self.l_mt_durum.setText(f"{il['gercek']:.2f} m ölçülüyor… {il['n']}/{il['hedef']}")
        else:
            self.l_mt_durum.setText(f"Kalibrasyon katsayısı: {m['kalib']:.4f}")
        self.l_mt_dosya.setText("CSV'ye yazılıyor" if m.get("csv") else "")
        self.l_mt_dosya.setToolTip(f"kayitlar/{m['csv']}" if m.get("csv") else "")
        sonuclar = m.get("sonuclar") or []
        imza = (len(sonuclar), sonuclar[-1]["saat"] if sonuclar else None, m["kalib"])
        if imza == self._mt_imza:
            return
        self._mt_imza, self._mt_son = imza, len(sonuclar)
        self.mt_tablo.setRowCount(len(sonuclar))
        for r, x in enumerate(sonuclar):
            y = abs(x["yuzde"])
            renk = IYI if y < 2 else (UYARI if y < 5 else KOTU)
            hucreler = [(f"{x['gercek']:.2f} m", YAZI), (f"{x['olculen']:.3f} m", YAZI),
                        (f"{x['hata'] * 100:+.1f} cm", renk), (f"{x['yuzde']:+.1f}", renk),
                        (f"{x['sapma'] * 100:.1f} cm", SOLUK)]
            for s, (metin, rk) in enumerate(hucreler):
                h = QTableWidgetItem(metin)
                h.setToolTip(f"{x['saat']} · {x['n']} ölçüm · disparity {x['disparity']:.1f} px")
                h.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                h.setForeground(QColor(rk))
                self.mt_tablo.setItem(r, s, h)
        o = m.get("ozet")
        self._mt_oneri = None
        if not o:
            self.l_mt_ozet.setText("")
            self.b_mt_uygula.setEnabled(False)
            return
        metin = (f"Ortalama hata <b>{o['ort_mutlak_yuzde']:.1f}%</b> "
                 f"<span style='color:{SOLUK}'>(yön {o['ort_yuzde']:+.1f}%, en kötü {o['maks_mutlak_yuzde']:.1f}%)</span><br>"
                 f"Önerilen katsayı <b>{o['kalib_oneri']:.4f}</b> "
                 f"<span style='color:{SOLUK}'>→ ort. hata {o['oneri_mutlak_yuzde']:.1f}%</span>")
        if o.get("d0") is not None:
            metin += (f"<br><span style='color:{SOLUK}'>Disparity kayması {o['d0']:+.1f} px ile "
                      f"→ {o['d0_mutlak_yuzde']:.1f}%"
                      + (" · hata mesafeyle büyüyor, yalnız katsayı yetmez" if abs(o['d0']) > 1.5
                         and o['d0_mutlak_yuzde'] < o['oneri_mutlak_yuzde'] - 1 else "") + "</span>")
        self.l_mt_ozet.setText(metin)
        fark = abs(o["kalib_oneri"] - m["kalib"]) / m["kalib"]
        self._mt_oneri = round(o["kalib_oneri"], 4) if fark > 0.003 else None
        self.b_mt_uygula.setEnabled(self._mt_oneri is not None)

    # ------------------------------------------------------------------ güncelleme
    def _kare_guncelle(self):
        no, img = self.kopru.son_kare()
        if img is not None and no != self._son_kare_no:
            self._son_kare_no = no
            self.goruntu.kare(img)

    def _durum_guncelle(self):
        if not self.is_parcacigi.is_alive():
            self._is_bitti()
            return
        d = self.kopru.durum()
        a = d.get("arayuz")
        simdi = time.monotonic()
        if not a:
            if simdi - self._t_acilis > self.ILK_KARE_SURESI:
                self._saglik_goster([f"{simdi - self._t_acilis:.0f} s'dir görüntü gelmedi", self.TAK])
            return
        dur = a["duraklatildi"]
        if a["kare"] != self._kare_izi[0] or dur:
            self._kare_izi = (a["kare"], simdi)
        self._cip(self.c_durum, "Duraklatıldı" if dur else "Canlı", UYARI if dur else IYI, "")
        self._cip(self.c_fps, f"{d.get('fps', 0):.1f}", None, "FPS ")
        self._cip(self.c_model, f"{a['model']} · {a['cihaz']}{' fp16' if a['fp16'] else ''}", None, "Model ")
        coz = d.get("cozunurluk")
        self._cip(self.c_coz, f"{coz[0]}×{coz[1]}" if coz else "–", None, "Görüntü ")
        uyarilar, bozuk = self._kamera_sagligi(d, a, simdi)
        donuk = simdi - self._kare_izi[1]
        if donuk > self.DONUK_SURE:
            uyarilar = [f"{donuk:.0f} s'dir yeni kare gelmiyor", self.TAK]
        self._cip(self.c_bozuk, f"%{bozuk:.0f}" if bozuk is not None else "–",
                  (KOTU if bozuk >= 10 else IYI) if bozuk is not None else None, "Bozuk kare ")
        self._saglik_goster(uyarilar)
        self.b_duraklat.setText("Devam" if dur else "Duraklat")
        self.b_kayit.setText("Kaydı durdur" if a["kayit"] else "Kayıt başlat")
        self.b_kayit.setObjectName("kayitAcik" if a["kayit"] else "")
        self.b_kayit.style().polish(self.b_kayit)
        self.goruntu.duraklatildi, self.goruntu.kayit = dur, bool(a["kayit"])
        self.goruntu.update()

        if a["hedefler"] != self._hedefler:
            self._hedefler = list(a["hedefler"])
            self._hedefleri_ciz(self._hedefler, a.get("tum_siniflar"))
        self.l_hedef_adlari.setText(" + ".join(self._hedefler))

        self._secili = a.get("secili")
        self._izler(d.get("izler") or [])
        self._grafik(a.get("seri") or [])
        if not self._ayarlar_kuruldu:
            self._ayarlari_kur(a["ayarlar"])
        self._ayarlari_guncelle(a["ayarlar"])
        self._ayar_kayit(a.get("ayar_kayit"))
        self._gunluk(a.get("gunluk") or [])
        self._takip_ozeti(a.get("oturum"), a.get("oturumlar") or [])
        if a.get("mesafe_testi"):
            self._mesafe_testi(a["mesafe_testi"])
        pr = d.get("profil_ms") or {}
        self.l_profil.setText("<table width='100%'>" + "".join(
            f"<tr><td style='color:{SOLUK}'>{k}</td><td align=right>{v:.1f}</td></tr>"
            for k, v in sorted(pr.items(), key=lambda x: -x[1])) + "</table>")

    SAGLIK_PENCERE = 5.0    # s; bozuk kare ve FPS bu pencerede değerlendirilir
    ISINMA = 8.0            # s; açılışta model/kamera ısınırken FPS uyarısı verme
    ILK_KARE_SURESI = 20.0  # s; açılıştan bu kadar sonra hâlâ kare yoksa uyar (model yüklemesi dahil)
    DONUK_SURE = 5.0        # s; çalışırken bu kadar yeni kare gelmezse uyar
    TAK = "→ kamerayı dock/hub yerine <b>doğrudan bilgisayara</b> takıp programı yeniden başlat"

    def _saglik_goster(self, uyarilar):
        self.l_saglik.setVisible(bool(uyarilar))
        if uyarilar:
            self.l_saglik.setText("<b>⚠ Kamera:</b> " + " · ".join(uyarilar))

    def _kamera_sagligi(self, d, a, simdi=None):
        """Kamera/işleme sorunları için uyarı metinleri ve son 5 s bozuk kare yüzdesi."""
        simdi = time.monotonic() if simdi is None else simdi
        self._t_ilk = self._t_ilk or simdi
        self._saglik.append((simdi, a.get("okunan") or 0, a.get("eksik") or 0, d.get("fps") or 0.0))
        while self._saglik and simdi - self._saglik[0][0] > self.SAGLIK_PENCERE:
            self._saglik.popleft()
        uyarilar, usb = [], False
        k = a.get("kamera") or {}
        coz, bek = d.get("cozunurluk"), k.get("beklenen")
        if k.get("canli") and bek and coz and list(coz) != bek[:2]:
            uyarilar.append(f"{coz[0] * 2}×{coz[1]} açıldı (beklenen {bek[0] * 2}×{bek[1]})")
            usb = True
        elif k.get("canli") and bek and k.get("fps") and k["fps"] < 0.6 * bek[2]:
            uyarilar.append(f"kamera {k['fps']:.0f} FPS veriyor (beklenen {bek[2]})")
            usb = True
        (t0, o0, e0, _), (t1, o1, e1, _) = self._saglik[0], self._saglik[-1]
        n = (o1 - o0) + (e1 - e0)
        bozuk = 100 * (e1 - e0) / n if n >= 5 else None
        if bozuk is not None and bozuk >= 10:
            uyarilar.append(f"son 5 s'de karelerin %{bozuk:.0f}'i bozuk")
            usb = True
        yavas = (not a.get("duraklatildi") and simdi - self._t_ilk > self.ISINMA
                 and t1 - t0 >= 0.8 * self.SAGLIK_PENCERE and max(f for *_, f in self._saglik) < 4)
        if yavas:
            uyarilar.append(f"işleme yavaş ({d.get('fps', 0):.1f} FPS)")
        if usb:
            uyarilar.append(self.TAK)
        elif yavas:
            uyarilar.append("→ Mac ısınmış olabilir; Ayarlar'dan YOLO giriş boyutunu küçültmeyi dene")
        return uyarilar, bozuk

    def _izler(self, izler):
        izler = sorted(izler, key=lambda i: (not i.get("secili"), not i.get("hedef"), i["mesafe_m"]))
        self.l_iz_sayisi.setText(f"{len(izler)} iz" if izler else "")
        self.tablo.setRowCount(len(izler))
        self._tablo_idler = [i["id"] for i in izler]
        self._iz_adlari.update({i["id"]: i["sinif"] for i in izler})
        for r, i in enumerate(izler):
            hucreler = [f"{i['sinif']}  #{i['id']}", f"{f2(i['mesafe_m'])} m", f"{f2(i['hiz_ms'])} m/s",
                        i["yon"], "tahmin" if i.get("tahmin") else KAYNAK_AD.get(i["kaynak"], i["kaynak"])]
            for s, metin in enumerate(hucreler):
                h = QTableWidgetItem(metin)
                if s in (1, 2):
                    h.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                renk = VURGU if (s == 0 and i.get("hedef")) else (SOLUK if s == 4 or i.get("tahmin") else YAZI)
                if s == 0 and i.get("secili"):
                    renk = SECIM
                    h.setText("▸ " + metin)
                h.setForeground(QColor(renk))
                if i.get("secili"):
                    h.setBackground(QColor("#2a1630"))
                self.tablo.setItem(r, s, h)

        # seçili iz; yoksa görülen hedef; yoksa kısa süre görülmeyen (tahminle tutulan) hedef
        hedef = (next((i for i in izler if i.get("secili")), None)
                 or next((i for i in izler if i.get("hedef") and not i.get("tahmin")), None)
                 or next((i for i in izler if i.get("hedef")), None))
        self.b_birak.setVisible(self._secili is not None)
        self.hedef_icerik.setVisible(hedef is not None)
        self.l_hedef_yok.setVisible(hedef is None)
        if hedef:
            tahmin = bool(hedef.get("tahmin"))
            durum = (f"<span style='color:{UYARI}'>görülmüyor {hedef.get('gorulmeyen_s', 0):.1f} s · tahmin</span>"
                     if tahmin else KAYNAK_AD.get(hedef['kaynak'], hedef['kaynak']))
            secili = (f"<span style='color:{SECIM}'>● seçili</span> " if hedef.get("secili") else "")
            self.l_hedef_ust.setText(
                f"{secili}<b>{hedef['sinif']}</b> <span style='color:{SOLUK}'>#{hedef['id']} · </span>{durum}")
            self.l_mesafe.setStyleSheet(f"font-size: 34px; font-weight: 650; color: {SOLUK if tahmin else VURGU};")
            self.l_hiz.setStyleSheet(f"font-size: 34px; font-weight: 650; color: {SOLUK if tahmin else HIZ};")
            self.l_mesafe.setText(f"{f2(hedef['mesafe_m'])} <span style='font-size:15px;color:{SOLUK}'>m</span>")
            self.l_hiz.setText(f"{f2(hedef['hiz_ms'])} <span style='font-size:15px;color:{SOLUK}'>m/s</span>")
            self.l_hiz_alt.setText(f"{hedef['hiz_ms'] * 3.6:.1f} km/h · maks {f2(hedef.get('maks_hiz'))} m/s")
            self.l_yon.setText(hedef["yon"])

    def _grafik(self, seri):
        idler = {p[1] for p in seri}
        son_id = self._secili if self._secili in idler else (seri[-1][1] if seri else None)
        iz = [p for p in seri if p[1] == son_id]
        if son_id is None:
            self.l_grafik_iz.setText("")
        else:
            ad = f"{self._iz_adlari.get(son_id, '')} #{son_id}".strip()
            self.l_grafik_iz.setText(f"<span style='color:{SECIM}'>● {ad}</span>" if son_id == self._secili else ad)
        self.g_mesafe.ayarla([(p[0], p[2]) for p in iz])
        self.g_hiz.ayarla([(p[0], p[3]) for p in iz])
        son = [p for p in iz if p[0] >= iz[-1][0] - 30] if iz else []
        if son:
            Z, h = np.array([p[2] for p in son]), np.array([p[3] for p in son])
            self.l_grafik_ozet.setText(
                f"30 s: mesafe {Z.min():.2f}–{Z.max():.2f} m (ort {Z.mean():.2f}, ±{Z.std() * 100:.1f} cm) · "
                f"hız ort {h.mean():.2f}, maks {h.max():.2f} m/s")
        else:
            self.l_grafik_ozet.setText("")

    # ------------------------------------------------------------------ seçim
    def _video_tik(self, x, y):
        if x is None:
            self.kopru.komut("iz_sec")
        else:
            self.kopru.komut("iz_sec", x=round(x, 4), y=round(y, 4))

    def _tablo_tik(self, satir, _):
        if 0 <= satir < len(self._tablo_idler):
            i = self._tablo_idler[satir]
            self.kopru.komut("iz_sec", id=None if i == self._secili else i)

    def _gunluk(self, gunluk):
        ust = (gunluk[0]["saat"], gunluk[0]["metin"]) if gunluk else None
        if ust == self._son_gunluk:
            return
        if self._son_gunluk is not None and gunluk and gunluk[0]["tur"] == "hata":
            self.statusBar().showMessage(f"Hata: {gunluk[0]['metin']}", 5000)
        self._son_gunluk = ust
        self.gunluk.clear()
        renkler = {"hata": "#ff9a9a", "olay": "#ffd591"}
        for g in gunluk:
            it = QListWidgetItem(f"{g['saat']}   {g['metin']}")
            it.setForeground(QColor(renkler.get(g["tur"], YAZI)))
            self.gunluk.addItem(it)

    # ------------------------------------------------------------------ klavye ve kapanış
    def keyPressEvent(self, e):
        tus = e.key()
        if tus == Qt.Key_Space:
            self.kopru.komut("duraklat")
        elif tus == Qt.Key_R:
            self.kopru.komut("sifirla")
        elif tus == Qt.Key_F:
            self.kopru.komut("foto")
        elif tus == Qt.Key_K:
            self.kopru.komut("kayit")
        elif tus == Qt.Key_Escape:
            self.kopru.komut("iz_sec")
        else:
            super().keyPressEvent(e)

    def _is_bitti(self):
        self._t_durum.stop()
        self._t_kare.stop()
        if self.hata and not self._kapaniyor:
            e = self.hata[0]
            QMessageBox.critical(self, "NesneTakip durdu", f"{type(e).__name__}: {e}")
        self._kapaniyor = True
        self.close()

    def closeEvent(self, e):
        if self._kapaniyor or not self.is_parcacigi.is_alive():
            e.accept()
            return
        if self._ayar_durumu == "degisti":
            c = QMessageBox.question(
                self, "Ayarlar kaydedilmedi",
                "Ayarlarda kaydedilmemiş değişiklik var. Kapatmadan önce kaydedilsin mi?",
                QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel, QMessageBox.Save)
            if c == QMessageBox.Cancel:
                e.ignore()
                return
            if c == QMessageBox.Save:
                self.kopru.komut("ayarlari_kaydet")   # kuyrukta "cik"ten önce işlenir
        # işleme döngüsü kamerayı ve kayıt dosyalarını düzgün kapatsın; sonra pencere kapanır
        self._kapaniyor = True
        self.kopru.komut("cik")
        self.goruntu.mesaj = "Kapanıyor…"
        self.statusBar().showMessage("Kapanıyor…")
        e.ignore()
        bitis = time.monotonic() + 8

        def bekle():
            if not self.is_parcacigi.is_alive() or time.monotonic() > bitis:
                QApplication.quit()
            else:
                QTimer.singleShot(100, bekle)
        bekle()


def calistir(isleme):
    """isleme(kopru): ana döngü (nesne_takip._main). Ayrı iş parçacığında çalışır."""
    app = QApplication.instance() or QApplication([])
    app.setApplicationName("NesneTakip")
    app.setStyleSheet(stil())
    kopru = Kopru()
    hata = []

    def is_():
        try:
            isleme(kopru)
        except BaseException as e:  # SystemExit dahil: pencere göstersin
            hata.append(e)

    th = threading.Thread(target=is_, name="isleme", daemon=True)
    pencere = AnaPencere(kopru, th, hata)
    th.start()
    pencere.show()
    # Terminalde Ctrl+C: pencereyi düzgün kapat (Qt döngüsü Python sinyallerini ancak
    # zamanlayıcıyla görür)
    signal.signal(signal.SIGINT, lambda *_: pencere.close())
    QTimer(app, timeout=lambda: None, interval=200).start()
    app.exec()
    th.join(timeout=8)
    if hata and not isinstance(hata[0], SystemExit):
        raise hata[0]
