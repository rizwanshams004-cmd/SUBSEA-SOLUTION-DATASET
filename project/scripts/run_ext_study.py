"""Transfer, specialised and unified models on the prepared external data (after run_g_study.py).

    python scripts/run_ext_study.py          (log: D:/FYP/.cache/ext_study.log)

Waits until the grouped-split study (run_g_study.py) is finished, so only one GPU job runs at a time.
All model comparisons here use VALIDATION splits only; test splits are evaluated once, in the final step
(G7), for the configurations chosen on validation.

  G3a  corrosion pre-training on IN-AIR corrosion (VT + Ostrava + MaVeCoDD), 1 class
  G3b  LIACi grouped, initialised from G3a            vs G1 (COCO init)       -> does in-air corrosion help?
  G4a  real underwater cracks, COCO init
  G4b  real underwater cracks, initialised from the LIACi G1 model             -> does underwater pre-training help?
  G4c  crack DETECTOR trained only on SYNTHETIC-TINT cracks, tested on real crack boxes (domain gap)
  G5   leak / no-leak classifier (TANK), leave-one-video-out
  G6   corrosion condition states fair / poor / severe (IN-AIR, guideline labels)
  G9   UNIFIED model: LIACi 10 classes + crack, one network   vs specialised G1 (LIACi) and G4a (crack)
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from uwinspect.detection import experiments as EXPS  # noqa: E402
from uwinspect.detection import external as X  # noqa: E402
from uwinspect.paths import RUNS  # noqa: E402

DS = X.DS
G1 = RUNS / "phase0" / "G1_baseline" / "weights" / "best.pt"


def say(msg):
    print(f"=== {msg}  ({time.strftime('%Y-%m-%dT%H:%M:%S')})", flush=True)


def g_study_running() -> bool:
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          "(Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'run_g_study\\.py' }).Count"],
                         capture_output=True, text=True).stdout.strip()
    return out not in ("", "0")


def step(label, fn):
    try:
        return fn()
    except Exception as exc:                      # one failed experiment must not stop the others
        print(f"WARNING: {label} failed: {exc!r}", flush=True)
        return None


def main():
    while g_study_running():
        say("waiting for the grouped-split study (G1/G2) to finish")
        time.sleep(300)
    while not G1.is_file():
        say("G1 weights missing; waiting")
        time.sleep(300)

    say("G3a in-air corrosion pre-training")
    step("G3a", lambda: X.train("G3a_corrosion_inair", DS / "ext_corrosion_inair" / "data.yaml", environment="in-air"))
    step("G3a eval", lambda: X.evaluate("G3a_corrosion_inair", DS / "ext_corrosion_inair" / "data.yaml", "val"))
    g3a = X.EXT / "G3a_corrosion_inair" / "weights" / "best.pt"
    if g3a.is_file():
        say("G3b LIACi grouped, initialised from G3a (sequential transfer)")
        step("G3b", lambda: EXPS.train("G3b_from_inair_corrosion", model=str(g3a), split="grouped"))
        step("G3b eval", lambda: EXPS.evaluate("G3b_from_inair_corrosion", "val"))

    say("G4 crack segmentation on REAL underwater cracks")
    crack = DS / "ext_crack_real" / "data.yaml"
    step("G4a", lambda: X.train("G4a_crack_coco", crack, environment="underwater-real"))
    step("G4a eval", lambda: X.evaluate("G4a_crack_coco", crack, "val"))
    step("G4b", lambda: X.train("G4b_crack_from_liaci", crack, model=str(G1), environment="underwater-real"))
    step("G4b eval", lambda: X.evaluate("G4b_crack_from_liaci", crack, "val"))
    say("G4c detector trained on SYNTHETIC-TINT cracks only, evaluated on real crack boxes")
    step("G4c", lambda: X.train("G4c_crack_tinted_det", DS / "ext_crack_tinted" / "data.yaml", model="yolo11s.pt",
                                environment="synthetic-tint"))
    step("G4c eval tinted", lambda: X.evaluate("G4c_crack_tinted_det", DS / "ext_crack_tinted" / "data.yaml", "val", tag="val_tinted"))
    step("G4c eval real", lambda: X.evaluate("G4c_crack_tinted_det", crack, "val", tag="val_real"))

    say("G5 leak classifier, leave-one-video-out")
    r = step("G5", X.leak_lovo)
    if r:
        say(f"G5 pooled: {json.dumps(r['pooled'])}")

    say("G6 corrosion condition states (in-air)")
    cs = DS / "ext_corrosion_states" / "data.yaml"
    step("G6", lambda: X.train("G6_corrosion_states", cs, epochs=60, environment="in-air"))
    step("G6 eval", lambda: X.evaluate("G6_corrosion_states", cs, "val"))

    say("G9 unified multi-defect model (LIACi + crack)")
    uni = DS / "ext_unified_liaci_crack"
    step("G9", lambda: X.train("G9_unified_liaci_crack", uni / "data.yaml", environment="underwater-real"))
    step("G9 eval liaci", lambda: X.evaluate("G9_unified_liaci_crack", uni / "eval_liaci.yaml", "val", tag="val_liaci"))
    step("G9 eval crack", lambda: X.evaluate("G9_unified_liaci_crack", uni / "eval_crack.yaml", "val", tag="val_crack"))
    say("ext study done")


if __name__ == "__main__":
    main()
