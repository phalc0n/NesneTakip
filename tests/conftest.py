"""Testler vuruş analizini de denetler; uygulamada kapalı (config.VURUS_ANALIZI)."""
import pytest

import config as cfg


@pytest.fixture(autouse=True)
def vurus_analizi_acik(monkeypatch):
    monkeypatch.setattr(cfg, "VURUS_ANALIZI", True)


@pytest.fixture(autouse=True)
def ayar_dosyasi_gecici(monkeypatch, tmp_path):
    """Kullanıcının kayıtlı arayüz ayarları (arayuz_ayarlari.json) testlere karışmasın."""
    monkeypatch.setenv("NESNETAKIP_AYAR_DOSYASI", str(tmp_path / "arayuz_ayarlari.json"))
