"""YOLO ağırlığını Jetson Orin'de TensorRT motoruna çevirir (FP16). Sadece Jetson'da çalıştır:
motor o GPU'ya ve TensorRT sürümüne özeldir, Mac'te üretilemez/kopyalanamaz.

    python trt_donustur.py                       # yolo11n.pt -> 640 ana + 320 kırpma motoru
    python trt_donustur.py --model yolo11s.pt --imgsz 960

Sonra çıktıdaki komutla çalıştır. Motorun giriş boyutu sabittir: --imgsz ile aynı olmalı.
"""
import argparse
import shutil
from pathlib import Path


def disa_aktar(pt, imgsz, hedef, **ek):
    from ultralytics import YOLO
    cikti = Path(YOLO(pt).export(format="engine", imgsz=imgsz, half=True, device=0, **ek))
    shutil.move(str(cikti), hedef)
    onnx = cikti.with_suffix(".onnx")
    if onnx.exists():
        onnx.unlink()
    return hedef


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--model", default="yolo11n.pt")
    a.add_argument("--imgsz", type=int, default=640, help="ana tespit giriş boyutu")
    a.add_argument("--kirpma-imgsz", type=int, default=320)
    a.add_argument("--kirpma-batch", type=int, default=4, help="aynı karede en çok kaç kırpma")
    a.add_argument("--kirpmasiz", action="store_true", help="kırpma motoru üretme")
    arg = a.parse_args()
    try:
        import tensorrt  # noqa: F401
    except ImportError:
        raise SystemExit("TensorRT yok. Bu betik Jetson'da (JetPack) çalışır.")

    kok = Path(arg.model).with_suffix("")
    ana = disa_aktar(arg.model, arg.imgsz, f"{kok}_{arg.imgsz}.engine")
    print(f"Ana motor: {ana}")
    komut = f"python nesne_takip.py --model {ana} --imgsz {arg.imgsz}"
    if not arg.kirpmasiz:
        # Kırpmalar toplu (batch) gelir, sayısı kareden kareye değişir: dinamik batch
        kirp = disa_aktar(arg.model, arg.kirpma_imgsz, f"{kok}_kirpma{arg.kirpma_imgsz}.engine",
                          dynamic=True, batch=arg.kirpma_batch)
        print(f"Kırpma motoru: {kirp}")
        komut += f" --kirpma-model {kirp} --ayar KIRPMA_IMGSZ={arg.kirpma_imgsz}"
    print(f"\nÇalıştır:\n  {komut} --profil")


if __name__ == "__main__":
    main()
