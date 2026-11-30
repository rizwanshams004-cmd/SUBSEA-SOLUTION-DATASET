"""Fouling severity and paint-quality classifiers (REAL underwater hull surveys), after run_ext_study.py.

    python scripts/run_ext2_study.py         (log: D:/FYP/.cache/ext2_study.log)

  G10  biofouling severity SLoF 0/1/2       (Mannix / Bloomfield et al. data, split by VESSEL)
  G11  paint quality 1/2/3                  (same images, same vessel split)
  G13  dent detector (in-air car panels: the only open dent data; untestable underwater)
  G12  sacrificial-anode detector (ANODE, INESC TEC; split by inspection session, test = later dives)
Evaluated on VALIDATION only (test once, in the final step). Reported against the majority-class baseline,
because SLoF0 is 76 % of the training images.
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from uwinspect.detection import external as X  # noqa: E402


def say(msg):
    print(f"=== {msg}  ({time.strftime('%Y-%m-%dT%H:%M:%S')})", flush=True)


def busy() -> bool:
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          "(Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'run_(g|ext)_study[.]py' }).Count"],
                         capture_output=True, text=True).stdout.strip()
    return out not in ("", "0")


def main():
    while busy():
        say("waiting for the earlier GPU studies to finish")
        time.sleep(300)
    for name, ds in (("G10_fouling_slof", "ext_fouling_slof"), ("G11_paint_quality", "ext_fouling_paint")):
        root = X.DS / ds
        say(f"{name}")
        try:
            X.train(name, root, model="yolo11s-cls.pt", epochs=30, imgsz=224, batch=64,
                    environment="underwater-real")
            r = X.evaluate_cls(name, root, "val")
            say(f"{name} val: accuracy {r['accuracy']:.3f} (majority {r['majority_class_accuracy']:.3f}), "
                f"macro F1 {r['macro_f1']:.3f}, QWK {r['quadratic_weighted_kappa']}")
        except Exception as exc:
            print(f"WARNING: {name} failed: {exc!r}", flush=True)
    say("G12 anode detector (REAL sea + pool), chronological session split: test = a later inspection")
    try:
        data = X.DS / "ext_anode" / "data.yaml"
        X.train("G12_anode_det", data, model="yolo11s.pt", epochs=30, imgsz=640, batch=16,
                environment="underwater-real (sea) + pool")
        r = X.evaluate("G12_anode_det", data, "val")
        say(f"G12 val: box mAP50-95 {r['box']['map50_95']:.3f}, mAP50 {r['box']['map50']:.3f}")
    except Exception as exc:
        print(f"WARNING: G12 failed: {exc!r}", flush=True)
    say("G5 deployment model: leak classifier trained on ALL tank videos (evaluation = leave-one-video-out, G5)")
    try:
        import os
        full = X.EXT / "G5_leak_full" / "data"
        src = X.DS / "ext_leak_tank"
        for p in src.rglob("*.jpg"):
            if p.parent.parent.name in ("train", "val", "test"):
                for sp in ("train", "val"):       # val = train here: no model selection is done on it
                    d = full / sp / p.parent.name / p.name
                    d.parent.mkdir(parents=True, exist_ok=True)
                    if not d.exists():
                        os.link(p, d)
        X.train("G5_leak_full", full, model="yolo11n-cls.pt", epochs=15, imgsz=224, batch=32,
                environment="underwater-tank")
    except Exception as exc:
        print(f"WARNING: G5 full failed: {exc!r}", flush=True)
    say("G13 dent detector (IN-AIR car body panels; no underwater dent data exists)")
    try:
        data = X.DS / "ext_dent_car" / "data.yaml"
        X.train("G13_dent_det", data, model="yolo11s.pt", epochs=40, imgsz=640, batch=16, environment="in-air (car panels)")
        r = X.evaluate("G13_dent_det", data, "val")
        say(f"G13 val: box mAP50-95 {r['box']['map50_95']:.3f}, mAP50 {r['box']['map50']:.3f}")
    except Exception as exc:
        print(f"WARNING: G13 failed: {exc!r}", flush=True)
    say("ext2 study done")


if __name__ == "__main__":
    main()
