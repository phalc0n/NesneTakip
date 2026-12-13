"""Uçtan uca test: gerçek YOLO + sahte pyzed (tests/sahte_zed). ZED X takılı olmadan
SDK kod yolunu, SVO bitişini, IMU hizalamayı ve vuruş analizini çalıştırır."""
import csv
import os
import subprocess
import sys
from pathlib import Path

import pytest

KOK = Path(__file__).resolve().parents[1]
SAHTE = Path(__file__).resolve().parent / "sahte_zed"
sys.path.insert(0, str(SAHTE))


SABIT = ["--ayar", "VURUS_ANALIZI=True", "--model", "yolo11n.pt", "--imgsz", "640", "--ayar", "CIHAZ=cpu"]  # testler küçük modele göre ayarlı


def calistir(tmp_path, *ek):
    kayit = tmp_path / "olcum.csv"
    env = dict(os.environ, PYTHONPATH=str(SAHTE), SAHTE_EGIM="15", SAHTE_HIZ="8")
    p = subprocess.run([sys.executable, "nesne_takip.py", *SABIT, "--kaynak", "zedx_sdk",
                        "--svo-oku", "sahte.svo2", "--ekransiz", "--kayit", str(kayit),
                        "--ayar", "VURUS_SINIFLARI=None", *ek],
                       cwd=KOK, env=env, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stdout + p.stderr
    with open(kayit) as f:
        olcumler = list(csv.DictReader(f))
    with open(tmp_path / "olcum_vuruslar.csv") as f:
        vuruslar = list(csv.DictReader(f))
    return p.stdout, olcumler, vuruslar


@pytest.mark.parametrize("derinlik", ["disparity", "sdk"])
def test_sahte_zedx_vurus(tmp_path, derinlik):
    cikti, olcumler, vuruslar = calistir(tmp_path, "--derinlik", derinlik)
    assert "Kayıt/video bitti." in cikti
    assert "one egim +15.0°" in cikti, cikti

    # Durma bölümünde mesafe 2 m olmalı (bus.jpg'de birden çok nesne var)
    duran = [float(r["mesafe_m"]) for r in olcumler if float(r["zaman"]) < 1.0 + 80 / 60]
    assert duran and all(abs(m - 2.0) < 0.06 for m in duran)

    # Her nesne için tek vuruş, ~8 m/s (eksen dışı nesnelerde biraz fazla), uzaklaşıyor
    assert vuruslar, cikti
    ids = [v["id"] for v in vuruslar]
    assert len(ids) == len(set(ids))
    for v in vuruslar:
        assert 7.0 < float(v["hiz_ms"]) < 10.5, v
        assert "uzaklasiyor" in v["yon"], v
        # Kamera 15° aşağı bakıyor, cisim optik eksen yönünde gidiyor -> dünyada aşağı iner
        assert -35 < float(v["yukselis_derece"]) < 0, v


def test_svo_disari_aktar_mac_te_oynat(tmp_path):
    """Jetson akışı: SVO -> yan yana MP4 + JSON. Mac akışı: MP4'ü uvc ile işle.
    İki yol aynı vuruş sonucunu vermeli."""
    mp4 = tmp_path / "vurus.mp4"
    _, _, svo_vurus = calistir(tmp_path, "--sbs-yaz", str(mp4))
    assert mp4.exists() and mp4.with_suffix(".json").exists()

    kayit = tmp_path / "mac.csv"
    p = subprocess.run([sys.executable, "nesne_takip.py", *SABIT, "--kaynak", "uvc", "--kamera", str(mp4), "--ayar", "VURUS_SINIFLARI=None",
                        "--ekransiz", "--kayit", str(kayit)],
                       cwd=KOK, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "Kalibrasyon vurus.json" in p.stdout
    with open(tmp_path / "mac_vuruslar.csv") as f:
        mac_vurus = list(csv.DictReader(f))
    # MP4 sıkıştırması yüzünden birebir değil ama yakın olmalı
    svo = {v["sinif"] + v["id"]: float(v["hiz_ms"]) for v in svo_vurus}
    mac = {v["sinif"] + v["id"]: float(v["hiz_ms"]) for v in mac_vurus}
    ortak = svo.keys() & mac.keys()
    assert ortak, (svo, mac)
    for k in ortak:
        assert abs(svo[k] - mac[k]) / svo[k] < 0.1, (k, svo[k], mac[k])


def test_top_vurusu_uctan_uca(tmp_path):
    """Gerçek YOLO + sahte ZED X: yerdeki sarı top 8.7 m/s, 35° vuruluyor, yerçekimiyle
    uçuyor, hareket bulanık. Beklenen: tek iz, YOLO kaçırınca renk takibi, doğru çıkış
    hızı/açıları, otomatik kamera yüksekliği ve düşüş noktası."""
    kayit = tmp_path / "top.csv"
    env = dict(os.environ, PYTHONPATH=str(SAHTE), SAHTE_SAHNE="top", SAHTE_EGIM="0",
               SAHTE_KARE="150", SAHTE_DURMA_KARE="60")
    p = subprocess.run([sys.executable, "nesne_takip.py", *SABIT, "--kaynak", "zedx_sdk", "--svo-oku", "x",
                        "--sinif", "sports ball", "--ayar", "HAVA_DIRENCI=False", "--ekransiz",
                        "--kayit", str(kayit), "--profil"],
                       cwd=KOK, env=env, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "profil (" in p.stdout and " yolo " in p.stdout and " kirpma " in p.stdout
    with open(kayit) as f:
        olcumler = list(csv.DictReader(f))
    with open(tmp_path / "top_vuruslar.csv") as f:
        vuruslar = list(csv.DictReader(f))

    assert {r["id"] for r in olcumler} == {"1"}                  # vuruş boyunca tek iz
    assert any(r["kaynak"] == "renk" for r in olcumler)          # bulanık karelerde renk devrede
    assert len(vuruslar) == 1, p.stdout
    v = {k: float(x) for k, x in vuruslar[0].items() if k not in ("sinif", "yon", "yontem")}
    import sahne_top_beklenen as b
    assert v["hiz_ms"] == pytest.approx(b.HIZ, rel=0.05)
    assert v["yukselis_derece"] == pytest.approx(b.YUKSELIS, abs=3)
    assert v["yatay_derece"] == pytest.approx(b.YATAY, abs=3)
    assert v["kamera_yuksekligi_m"] == pytest.approx(0.80, abs=0.05)
    assert v["ucus_suresi_s"] == pytest.approx(b.UCUS, rel=0.08)
    assert v["inis_mesafesi_m"] == pytest.approx(b.INIS, rel=0.10)
    assert any(r["kaynak"] == "kirpma" for r in olcumler)        # uzak top kırpılarak bulundu
    with open(tmp_path / "top_inisler.csv") as f:
        inisler = list(csv.DictReader(f))
    assert len(inisler) == 1 and inisler[0]["olculen_inis_m"], p.stdout
    assert float(inisler[0]["olculen_inis_m"]) == pytest.approx(b.INIS, abs=0.4)


def test_mesafe_testi_arayuz_komutuyla(tmp_path):
    """Arayüz köprüsünden 'mesafe_olc' komutu: sahte sahnede duran nesneler 2.0 m'de;
    işleme döngüsü ham ölçümleri toplayıp sonucu ve CSV'yi üretmeli."""
    surucu = f"""
import json, sys
sys.argv = ["nesne_takip.py"]
from arayuz import Kopru
import nesne_takip
import mesafe_testi
mesafe_testi.ORNEK_SAYISI = 20
k = Kopru()
k.komut("mesafe_olc", gercek=2.0)
nesne_takip._main({[*SABIT, "--kaynak", "zedx_sdk", "--svo-oku", "sahte.svo2", "--ekransiz",
                    "--derinlik", "disparity", "--hedef", "person", "--maks-kare", "60"]!r}, None, k)
print("SONUC" + json.dumps(k.durum()["arayuz"]["mesafe_testi"]))
"""
    env = dict(os.environ, PYTHONPATH=str(SAHTE), SAHTE_EGIM="15", SAHTE_HIZ="8",
               NESNETAKIP_KAYIT=str(tmp_path))
    p = subprocess.run([sys.executable, "-c", surucu], cwd=KOK, env=env, capture_output=True,
                       text=True, timeout=600)
    assert p.returncode == 0, p.stdout + p.stderr
    import json
    m = json.loads(p.stdout.split("SONUC", 1)[1])
    assert m["ilerleme"] is None and len(m["sonuclar"]) == 1, m
    r = m["sonuclar"][0]
    assert r["n"] == 20 and abs(r["olculen"] - 2.0) < 0.06 and abs(r["yuzde"]) < 3, r
    assert m["csv"] and (tmp_path / m["csv"]).exists()


def test_takip_oturumu_arayuz_komutuyla(tmp_path):
    """'oturum_basla' komutu: sahte sahnede nesneler ilk ~1.3 s 2.0 m'de duruyor; 1 s'lik
    oturum kendiliğinden bitip özet üretmeli."""
    surucu = f"""
import json, sys
sys.argv = ["nesne_takip.py"]
from arayuz import Kopru
import nesne_takip
k = Kopru()
k.komut("oturum_basla", sure=1.0)
nesne_takip._main({[*SABIT, "--kaynak", "zedx_sdk", "--svo-oku", "sahte.svo2", "--ekransiz",
                    "--derinlik", "disparity", "--hedef", "person", "--maks-kare", "70"]!r}, None, k)
print("SONUC" + json.dumps(k.durum()["arayuz"]["oturumlar"]))
"""
    env = dict(os.environ, PYTHONPATH=str(SAHTE), SAHTE_EGIM="15", SAHTE_HIZ="8",
               NESNETAKIP_KAYIT=str(tmp_path))
    p = subprocess.run([sys.executable, "-c", surucu], cwd=KOK, env=env, capture_output=True,
                       text=True, timeout=600)
    assert p.returncode == 0, p.stdout + p.stderr
    import json
    (o,) = json.loads(p.stdout.split("SONUC", 1)[1])
    assert "TAKİP ÖZETİ" in p.stdout
    assert o["bitti"] and 0.95 <= o["sure_s"] <= 1.1, o
    assert o["gorunur_s"] > 0.7 and abs(o["ort_mesafe"] - 2.0) < 0.06, o
    assert o["ort_hiz"] < 0.2 and o["kayip"] == 0, o
    assert (tmp_path / "takip_ozetleri.csv").read_text().startswith("saat,siniflar,sure_s")


def test_iz_secimi_ve_kilitli_oturum(tmp_path):
    """iz_sec ile seçilen iz durumda 'secili' olur; ardından başlayan oturum o ize kilitlenir."""
    surucu = f"""
import json, sys, threading, time
sys.argv = ["nesne_takip.py"]
from arayuz import Kopru
import nesne_takip
k = Kopru()
secilen = []
def sec():
    while True:
        izler = (k.durum() or {{}}).get("izler") or []
        kisi = [i for i in izler if i["sinif"] == "person" and not i["tahmin"]]
        if kisi:
            secilen.append(kisi[-1]["id"])
            k.komut("iz_sec", id=kisi[-1]["id"])
            k.komut("oturum_basla", sure=0.5)
            return
        time.sleep(0.01)
threading.Thread(target=sec, daemon=True).start()
nesne_takip._main({[*SABIT, "--kaynak", "zedx_sdk", "--svo-oku", "sahte.svo2", "--ekransiz",
                    "--derinlik", "disparity", "--hedef", "person", "--maks-kare", "70"]!r}, None, k)
a = k.durum()["arayuz"]
print("SONUC" + json.dumps({{"secilen": secilen, "secili": a["secili"], "oturumlar": a["oturumlar"],
                            "gunluk": a["gunluk"]}}))
"""
    env = dict(os.environ, PYTHONPATH=str(SAHTE), SAHTE_EGIM="15", SAHTE_HIZ="8",
               NESNETAKIP_KAYIT=str(tmp_path))
    p = subprocess.run([sys.executable, "-c", surucu], cwd=KOK, env=env, capture_output=True,
                       text=True, timeout=600)
    assert p.returncode == 0, p.stdout + p.stderr
    import json
    r = json.loads(p.stdout.split("SONUC", 1)[1])
    (sec,) = r["secilen"]
    assert any(g["metin"] == f"Seçildi: person #{sec}" for g in r["gunluk"]), r["gunluk"]
    o = r["oturumlar"][-1]
    assert o["ilk_iz"] == sec and o["siniflar"] == ["person"] and o["olcum"] > 0, o


def test_ayarlar_kaydedilip_sonraki_acilista_yuklenir(tmp_path):
    """Arayüz akışı: ayar + hedef + kaydet; ikinci açılış kayıtlı değerlerle başlar;
    varsayılana dön dosyayı siler."""
    import json
    dosya = tmp_path / "ayarlar.json"

    def calistir(komutlar):
        surucu = f"""
import json, sys
sys.argv = ["nesne_takip.py"]
from arayuz import Kopru
import nesne_takip
k = Kopru()
for kmt in {komutlar!r}:
    k.komut(*kmt[:1], **kmt[1])
nesne_takip._main({[*SABIT, "--kaynak", "zedx_sdk", "--svo-oku", "sahte.svo2", "--ekransiz",
                    "--derinlik", "disparity", "--maks-kare", "5"]!r}, None, k)
a = k.durum()["arayuz"]
print("SONUC" + json.dumps({{"guven": a["ayarlar"]["GUVEN"]["deger"], "hedefler": a["hedefler"],
                            "kayit": a["ayar_kayit"], "gunluk": [g["metin"] for g in a["gunluk"]]}}))
"""
        env = dict(os.environ, PYTHONPATH=str(SAHTE), NESNETAKIP_KAYIT=str(tmp_path),
                   NESNETAKIP_AYAR_DOSYASI=str(dosya))
        p = subprocess.run([sys.executable, "-c", surucu], cwd=KOK, env=env, capture_output=True,
                           text=True, timeout=600)
        assert p.returncode == 0, p.stdout + p.stderr
        return json.loads(p.stdout.split("SONUC", 1)[1])

    r = calistir([("ayar", {"ad": "GUVEN", "deger": 0.55}), ("hedef", {"siniflar": ["person", "bus"]}),
                  ("ayarlari_kaydet", {})])
    assert r["kayit"] == "kayitli" and dosya.exists(), r
    r = calistir([])
    assert r["guven"] == 0.55 and r["hedefler"] == ["person", "bus"] and r["kayit"] == "kayitli", r
    assert "Kayıtlı ayarlar yüklendi" in r["gunluk"]
    r = calistir([("ayarlari_sifirla", {})])
    assert not dosya.exists() and r["kayit"] == "varsayilan" and r["guven"] != 0.55, r
