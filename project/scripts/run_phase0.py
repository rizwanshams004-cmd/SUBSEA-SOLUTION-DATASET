"""Phase 0 study driver: restart-safe, every step cached, decisions made by PRE-REGISTERED rules.

ON HOLD (30 Nov 2026): this plan screens on the official LIACi split, which leaks neighbouring video frames
into the test set. It is replaced by the grouped-split plan G1-G8 in docs/DATASET_SURVEY.md, section 6, and is
no longer started automatically after a reboot. Kept for reference; do not run it as is.

    python scripts/run_phase0.py

Order:
  1. wait until no other GPU study is running
  2. LSUI VALIDATION benchmark (400 pairs disjoint from the test 400): every branch, per-image metrics
  3. detector screening on the LIACi VALIDATION split, one change at a time, seed 0, equal training steps:
       B0 baseline (existing R1 weights) | E1 repeat-factor sampling (t=0.3, 30 epochs = same steps as 40)
       E2 class-weighted loss (cls_pw=0.5) | E3 1024-px input
  4. decision (rule fixed in experiments.MIN_GAIN): changes that raise validation criteria mAP by >= 0.005;
     if two or more helped, E4 combines them
  5. best configuration on validation vs baseline, 3 seeds each, evaluated ONCE on the test split
Writes runs/phase0/phase0_summary.json; logs to the console (redirected to D:/FYP/.cache/phase0.log).
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from uwinspect.paths import RUNS, WORKSPACE  # noqa: E402

UW = str(Path(sys.executable).parent / "uwinspect.exe")
EXP = RUNS / "phase0"
CONFIGS = {   # name -> experiment arguments (seed 0)
    "E1_rfs": dict(rfs=0.3, epochs=30),
    "E2_clspw": dict(cls_pw=0.5),
    "E3_1024": dict(imgsz=1024, batch=4),
}


def say(msg):
    print(f"=== {msg}  ({time.strftime('%Y-%m-%dT%H:%M:%S')})", flush=True)


def run(args):
    r = subprocess.run([UW, *args])
    if r.returncode:
        print(f"WARNING: {' '.join(args)} exited with {r.returncode}", flush=True)
    return r.returncode


def other_study_running() -> bool:
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          "(Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'run_full_study\\.ps1' }).Count"],
                         capture_output=True, text=True).stdout.strip()
    return out not in ("", "0")


def train_args(name, cfg, seed=0):
    a = ["experiment", "train", "--name", name, "--seed", str(seed)]
    for k, v in cfg.items():
        a += [f"--{k.replace('_', '-')}", str(v)]
    return a


def val_of(name):
    return json.loads((EXP / name / "eval_val.json").read_text())


def main():
    EXP.mkdir(parents=True, exist_ok=True)
    while other_study_running():
        say("waiting for the running GPU study to finish"); time.sleep(120)

    if not (WORKSPACE / "stage_e" / "lsui_val400" / "summary.md").is_file():
        say("LSUI validation benchmark (selection-rule design data)")
        run(["evaluate-paired", "lsui", "--n", "400", "--split", "val"])

    # baseline = the existing R1 model (same recipe: 640 px, 40 epochs, seed 0)
    b0 = EXP / "B0_baseline"
    if not (b0 / "weights" / "best.pt").is_file():
        (b0 / "weights").mkdir(parents=True, exist_ok=True)
        shutil.copy2(RUNS / "detector" / "R1_original_conservative_yolo11s-seg_s0" / "weights" / "best.pt",
                     b0 / "weights" / "best.pt")
        (b0 / "config.json").write_text(json.dumps({"imgsz": 640, "batch": 8, "cls_pw": 0.0, "rfs": None,
                                                    "epochs": 40, "seed": 0, "source": "runs/detector/R1"}))
        (b0 / "done.json").write_text("{}")

    say("screening on the VALIDATION split (seed 0)")
    for name, cfg in CONFIGS.items():
        run(train_args(name, cfg))
    for name in ["B0_baseline", *CONFIGS]:
        run(["experiment", "eval", "--name", name, "--split", "val"])

    from uwinspect.detection.experiments import MIN_GAIN, decide_combination
    base = val_of("B0_baseline")
    dec = decide_combination(base, {k: val_of(k) for k in CONFIGS})
    say(f"decision: gains {dec['gains']} -> keep {dec['keep']} (rule: gain >= {MIN_GAIN})")
    candidates = ["B0_baseline", *CONFIGS]
    if len(dec["keep"]) >= 2:
        combo = {}
        for k in dec["keep"]:
            combo.update(CONFIGS[k])
        if "rfs" in combo and "imgsz" not in combo:
            combo["epochs"] = 30
        if "rfs" in combo and "imgsz" in combo:
            combo["epochs"] = 30
        CONFIGS["E4_combo"] = combo
        run(train_args("E4_combo", combo))
        run(["experiment", "eval", "--name", "E4_combo", "--split", "val"])
        candidates.append("E4_combo")
    best = max(candidates, key=lambda n: val_of(n)["criteria_mask_map50_95"])
    say(f"best on validation: {best}")

    # final: best vs baseline, seeds 0-2, test split evaluated once
    final = {"B0_baseline": dict(), best: CONFIGS.get(best, {})}
    for seed in (1, 2):
        for name, cfg in final.items():
            run(train_args(f"{name}_s{seed}", cfg, seed))
    test = {}
    for name in final:
        for run_name in (name, f"{name}_s1", f"{name}_s2"):
            run(["experiment", "eval", "--name", run_name, "--split", "test"])
            test[run_name] = json.loads((EXP / run_name / "eval_test.json").read_text())
    summary = {"validation": {n: val_of(n) for n in candidates}, "decision": dec, "best_on_validation": best,
               "test": test}
    (EXP / "phase0_summary.json").write_text(json.dumps(summary, indent=2))
    say("phase0 done")


if __name__ == "__main__":
    main()
