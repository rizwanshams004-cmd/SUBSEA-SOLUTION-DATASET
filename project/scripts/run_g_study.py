"""Grouped-split GPU study (docs/DATASET_SURVEY.md section 6): restart-safe, every step cached.

    python scripts/run_g_study.py            (log: D:/FYP/.cache/g_study.log)

  G1  re-baseline: YOLO11s-seg, 640 px, 40 epochs, seed 0, on the scene-GROUPED LIACi split -> eval on VAL
  S   LSUI VALIDATION benchmark (400 pairs disjoint from the test 400): per-image data for redesigning the
      selective enhancement rule (no test images involved)
  G2  screening on grouped VAL, one change at a time, equal training steps:
      G2a repeat-factor sampling t=0.3 (30 epochs)  G2b class-weighted loss cls_pw=0.5  G2c 1024 px
      decision rule (fixed before any result): keep a change if VAL criteria mask mAP50-95 rises >= 0.005
The test split is NOT evaluated here; it is used once, for the final models (G7).
Training resumes from last.pt after a power cut; finished steps are skipped.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from uwinspect.paths import RUNS, WORKSPACE  # noqa: E402

UW = str(Path(sys.executable).parent / "uwinspect.exe")
EXP = RUNS / "phase0"
G2 = {"G2a_rfs": dict(rfs=0.3, epochs=30), "G2b_clspw": dict(cls_pw=0.5), "G2c_1024": dict(imgsz=1024, batch=4)}


def say(msg):
    print(f"=== {msg}  ({time.strftime('%Y-%m-%dT%H:%M:%S')})", flush=True)


def run(args):
    r = subprocess.run([UW, *args])
    if r.returncode:
        print(f"WARNING: {' '.join(args)} exited with {r.returncode}", flush=True)
    return r.returncode


def train(name, cfg=None, seed=0):
    a = ["experiment", "train", "--name", name, "--seed", str(seed), "--scheme", "grouped"]
    for k, v in (cfg or {}).items():
        a += [f"--{k.replace('_', '-')}", str(v)]
    return run(a)


def val(name):
    run(["experiment", "eval", "--name", name, "--split", "val"])
    p = EXP / name / "eval_val.json"
    return json.loads(p.read_text()) if p.is_file() else None


def main():
    say("G1 re-baseline on the grouped LIACi split")
    train("G1_baseline")
    g1 = val("G1_baseline")
    if g1:
        say(f"G1 val: mask mAP50-95 {g1['mask_map50_95']:.3f}, criteria {g1['criteria_mask_map50_95']:.3f}, "
            + ", ".join(f"{c} {g1['per_class'][c]:.3f}" for c in ("corrosion", "defect", "paint_peel", "marine_growth")))

    if not (WORKSPACE / "stage_e" / "lsui_val400" / "summary.md").is_file():
        say("LSUI validation benchmark (selection-rule design data)")
        run(["evaluate-paired", "lsui", "--n", "400", "--split", "val"])

    if (WORKSPACE / "stage_e" / "lsui_val400" / "summary.md").is_file() and             not (WORKSPACE / "stage_e" / "rule_study.json").is_file():
        say("selective-rule study (CPU): rules compared on validation, chosen rule tested once")
        run(["rule-study"])

    say("G2 screening on grouped VAL (seed 0)")
    res = {}
    for name, cfg in G2.items():
        train(name, cfg)
        res[name] = val(name)
    from uwinspect.detection.experiments import MIN_GAIN, decide_combination
    if g1 and all(res.values()):
        dec = decide_combination(g1, res)
        say(f"G2 decision: gains {dec['gains']} -> keep {dec['keep']} (rule: gain >= {MIN_GAIN})")
        (EXP / "g2_decision.json").write_text(json.dumps(dec, indent=2))
    say("g study done")


if __name__ == "__main__":
    main()
