"""Fouling severity and paint-quality classifiers (REAL underwater hull surveys), after run_ext_study.py.

    python scripts/run_ext2_study.py         (log: D:/FYP/.cache/ext2_study.log)

  G10  biofouling severity SLoF 0/1/2       (Mannix / Bloomfield et al. data, split by VESSEL)
  G11  paint quality 1/2/3                  (same images, same vessel split)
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
    say("ext2 study done")


if __name__ == "__main__":
    main()
