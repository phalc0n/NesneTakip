"""Ağdan canlı izleme: Jetson ekransız çalışırken tarayıcıdan http://<jetson-ip>:PORT

  /            görüntü + canlı durum paneli
  /akis        MJPEG görüntü akışı
  /durum.json  izler, son vuruş, son iniş (JSON)

Kimlik doğrulama yok: sadece güvendiğin yerel ağda aç.
"""
import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

SAYFA = """<!doctype html><html lang="tr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>NesneTakip</title>
<style>
body{margin:0;background:#111;color:#eee;font:14px system-ui,sans-serif;display:flex;flex-wrap:wrap}
img{max-width:100%;height:auto;flex:1 1 640px}
#panel{flex:0 1 340px;padding:12px;box-sizing:border-box}
h2{font-size:15px;margin:14px 0 6px;color:#ffd24a}
table{border-collapse:collapse;width:100%}td{padding:2px 6px;border-bottom:1px solid #333}
.k{color:#999}
</style></head><body>
<img src="/akis" alt="canli goruntu">
<div id="panel"><div id="ust" class="k">baglaniyor...</div>
<h2>Son vurus</h2><table id="vurus"></table>
<h2>Son inis</h2><table id="inis"></table>
<h2>Izler</h2><table id="izler"></table>
<h2>Sureler (ms/kare)</h2><table id="profil"></table></div>
<script>
const ad={hiz_ms:"hiz (m/s)",hiz_kmh:"hiz (km/h)",yukselis_derece:"yukselis (deg)",
 yatay_derece:"yatay (deg)",mesafe_m:"vurus mesafesi (m)",inis_mesafesi_m:"tahmini inis (m)",
 ucus_suresi_s:"ucus (s)",tepe_m:"tepe (m)",kamera_yuksekligi_m:"kamera yuks. (m)",yon:"yon",
 tahmini_inis_m:"tahmini (m)",olculen_inis_m:"olculen (m)",hata_m:"hata (m)",sinif:"sinif",id:"iz"};
const f=v=>typeof v==="number"?v.toFixed(2):(v??"-");
function tablo(el,o){el.innerHTML=o?Object.keys(ad).filter(k=>k in o)
 .map(k=>`<tr><td class=k>${ad[k]}</td><td>${f(o[k])}</td></tr>`).join(""):"<tr><td class=k>yok</td></tr>"}
async function yenile(){try{const d=await (await fetch("/durum.json")).json();
 document.getElementById("ust").textContent=`FPS ${f(d.fps)} · ${d.kaynak} · egim ${d.egim??"-"}`;
 tablo(document.getElementById("vurus"),d.son_vurus);tablo(document.getElementById("inis"),d.son_inis);
 document.getElementById("izler").innerHTML=(d.izler||[]).map(i=>
  `<tr><td>#${i.id} ${i.sinif}</td><td>${f(i.mesafe_m)} m</td><td>${f(i.hiz_ms)} m/s</td><td>${i.yon}</td></tr>`).join("");
 const pr=d.profil_ms||{};document.getElementById("profil").innerHTML=Object.keys(pr)
  .sort((x,y)=>pr[y]-pr[x]).map(k=>`<tr><td class=k>${k}</td><td>${f(pr[k])}</td></tr>`).join("");
}catch(e){document.getElementById("ust").textContent="baglanti yok"}}
setInterval(yenile,500);yenile();
</script></body></html>"""


def _json_temiz(o):
    """numpy ve NaN'ları JSON'a uygun hale getirir, büyük dizileri (yörünge) atar."""
    if isinstance(o, dict):
        return {k: _json_temiz(v) for k, v in o.items()
                if not k.startswith("_") and k not in ("yorunge", "inis_noktasi")}
    if isinstance(o, (list, tuple)):
        return [_json_temiz(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, float)):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


class Yayin:
    def __init__(self, port, adres="0.0.0.0", maks_genislik=960, kalite=75):
        self.maks_genislik, self.kalite = maks_genislik, kalite
        self._jpeg = None
        self._sayac = 0
        self._durum = {}
        self._kosul = threading.Condition()
        self._acik = True
        yayin = self

        class Isleyici(BaseHTTPRequestHandler):
            def log_message(self, *a):  # terminali kirletme
                pass

            def _gonder(self, kod, tur, govde):
                self.send_response(kod)
                self.send_header("Content-Type", tur)
                self.send_header("Content-Length", str(len(govde)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(govde)

            def do_GET(self):
                if self.path == "/":
                    self._gonder(200, "text/html; charset=utf-8", SAYFA.encode())
                elif self.path == "/durum.json":
                    with yayin._kosul:
                        d = yayin._durum
                    self._gonder(200, "application/json", json.dumps(_json_temiz(d)).encode())
                elif self.path == "/akis":
                    self._akis()
                else:
                    self._gonder(404, "text/plain", b"yok")

            def _akis(self):
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=kare")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                son = -1
                try:
                    while yayin._acik:
                        with yayin._kosul:
                            yayin._kosul.wait_for(lambda: yayin._sayac != son or not yayin._acik, 2.0)
                            if not yayin._acik:
                                break
                            if yayin._sayac == son or yayin._jpeg is None:
                                continue
                            jpeg, son = yayin._jpeg, yayin._sayac
                        self.wfile.write(b"--kare\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass  # izleyici sekmeyi kapattı

        self.sunucu = ThreadingHTTPServer((adres, port), Isleyici)
        self.sunucu.daemon_threads = True
        self.port = self.sunucu.server_address[1]
        threading.Thread(target=self.sunucu.serve_forever, name="yayin", daemon=True).start()

    def guncelle(self, img=None, durum=None):
        jpeg = None
        if img is not None:
            if img.shape[1] > self.maks_genislik:
                o = self.maks_genislik / img.shape[1]
                img = cv2.resize(img, None, fx=o, fy=o, interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.kalite])
            jpeg = buf.tobytes() if ok else None
        with self._kosul:
            if jpeg is not None:
                self._jpeg = jpeg
                self._sayac += 1
            if durum is not None:
                self._durum = durum
            self._kosul.notify_all()

    def kapat(self):
        with self._kosul:
            self._acik = False
            self._kosul.notify_all()
        self.sunucu.shutdown()
        self.sunucu.server_close()
